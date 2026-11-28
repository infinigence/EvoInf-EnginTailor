"""Persistent CUDA-graph replay of the Pi05 flow-matching denoise step.

The A-stage of the π₀.₅ oracle runs the *same* frozen `Pi0Network.denoise_step`
10 times in a Python loop (10 flow-matching steps × 18 Gemma-300M expert layers).
On Jetson Orin (sm_87) that loop is ~80% launch/host-idle-bound: a direct A/B
(`scratch/profile_pi05.py`) measured the isolated A-stage at 726 ms eager vs
145 ms when the identical kernels are replayed from a CUDA graph — a 5.02x
GPU-time floor, bit-identical (relerr 0), because graph replay re-issues the
*same kernels in the same order*.

This helper captures the frozen `net.denoise_step` ONCE (lazily, on the first
normal `forward_candidate` call) against a **persistent** shared KV buffer and a
**persistent** denoise-cache, then replays it every step / every call. The KV is
refilled in place by the eager L-prefix each call, and the denoise-cache is
copied in place — so the graph's captured tensor addresses stay valid while the
content is fresh per input.

Reuse-first: nothing here re-implements the model. It drives the frozen
`denoise_step` / `run_action_expert_forward` verbatim; the graph is a scheduler,
not a kernel. Kill switch: `forward_candidate` sets `ENGINETAILOR_PI05_GRAPH=0` (or any
capture failure) back to the eager loop.

VERDICT: WIN (candidate path). Captures on sm_87 (torch 2.11+cu130 JIT/fallback),
bit-identical to the eager oracle A-stage (gate_pi05 stage-2 relerr 0), and cuts
full B=1 e2e ~876 ms -> ~490 ms. See RESULT.md / EXPERIENCE.md.
"""
from __future__ import annotations

import contextlib

import torch

from enginetailor.models.pi05.model import _get_gemma_config, _KVBuffer


class Pi05DenoiseGraph:
    """Owns the persistent KV + denoise-cache + captured denoise-step graph.

    One instance per `prefix_len` (the fixed B=1 libero workload has a single
    prefix length, 968, so one graph is captured for the whole session — we never
    capture >1 graph, avoiding the pinned-buffer aliasing hazard seen when
    multiple graphs share a process).
    """

    def __init__(self, net, prefix_len: int, device, dtype):
        self.net = net
        self.prefix_len = int(prefix_len)
        self.device = device
        self.dtype = dtype
        ecfg = _get_gemma_config(net.action_expert_variant)
        # Persistent shared KV buffer (fixed addresses; refilled in place by L).
        self.kv = _KVBuffer(
            num_layers=ecfg.depth, num_kv_heads=ecfg.num_kv_heads,
            head_dim=ecfg.head_dim, max_seq_len=self.prefix_len,
            device=device, dtype=dtype,
        )
        self.graph = None
        self.x_static = None       # (B, H, action_dim) current action estimate
        self.cond_static = None    # (1, width) AdaRMSNorm conditioning
        self.v_static = None       # graph output (the velocity v_t)
        self.denoise_cache = None  # persistent (mask_4d, position_ids, (cos, sin))
        # AdaRMS modulation-table precompute (env-gated, tip default ON). When on, the
        # per-site dense projection is hoisted out of the captured step and the norm
        # reads M[step_idx]; these persist for the graph's lifetime so the captured
        # index_select reads valid fixed addresses. See backends/pi05_adarms_table.py.
        self.step_idx = None       # (1,) int64 device tensor advanced per step
        self._adarms_built = None  # [(site, orig_dense, table)] — keeps tables alive
        self._adarms_steps = 0
        self._kvcat_fuser = None   # #5 KV-cat combined-buffer fuser (env-gated, may be None)
        self._quant_wraps = None   # A-stage weight-quant wrappers (env-gated, may be None)

    # ---- persistent denoise-cache: allocate once, refresh in place ---------- #
    def refresh_denoise_cache(self, dc):
        """`dc` = (full_att_2d_4d, position_ids, (cos, sin)) freshly computed by
        `Pi0Network._denoise_cache`. First call clones it into persistent storage
        the graph will capture; later calls copy the fresh values in place."""
        mask, pos_ids, (cos, sin) = dc[0], dc[1], dc[2]
        if self.denoise_cache is None:
            self.denoise_cache = (
                mask.clone(), pos_ids.clone(), (cos.clone(), sin.clone()),
            )
        else:
            self.denoise_cache[0].copy_(mask)
            self.denoise_cache[1].copy_(pos_ids)
            self.denoise_cache[2][0].copy_(cos)
            self.denoise_cache[2][1].copy_(sin)

    # ---- lazy one-time capture --------------------------------------------- #
    def ensure_captured(self, x0, cond0, all_conds=None):
        if self.graph is not None:
            return
        net = self.net
        self.x_static = x0.clone().contiguous()
        self.cond_static = cond0.clone().contiguous()
        # AdaRMS modulation-table precompute (env-gated, tip default ON). Build the
        # per-step modulation table ONCE and swap each adarms norm's `.dense` to a
        # cached step-indexer FOR THE DURATION OF CAPTURE, so the captured step reads
        # M[step_idx] instead of recomputing self.dense(cond) every norm every replay
        # (PhyAI build_modulation_tables). Bit-identical: table[i] == dense(all_conds
        # [i:i+1]). Restored after capture; the persistent tables/step_idx (held here)
        # keep the captured index_select's addresses valid across replays.
        from enginetailor.backends.pi05_adarms_table import (
            adarms_table_enabled, build_modulation_tables, install_modulation_tables)
        table_ctx = contextlib.nullcontext()
        if all_conds is not None and adarms_table_enabled():
            self.step_idx = torch.zeros(1, dtype=torch.long, device=self.device)
            self._adarms_built = build_modulation_tables(net, all_conds)
            self._adarms_steps = int(all_conds.shape[0])
            table_ctx = install_modulation_tables(self._adarms_built, self.step_idx)
        # Fused-A expert-runner glue (env-gated ENGINETAILOR_PI05_FUSED_A, tip default ON).
        # Swaps the expert AdaRMSNorm + RoPE for single fused Triton kernels FOR THE
        # DURATION OF CAPTURE (nested INSIDE table_ctx so the fused norm reads the
        # table gather), collapsing the per-kernel fixed cost the manual A-graph
        # replays 180-370× per call. Restored after capture; the captured graph
        # re-issues the fused kernels. See backends/pi05_fused_a.py.
        # Kill switch ENGINETAILOR_PI05_FUSED_A=0 → pre-lever A-graph bit-for-bit.
        from enginetailor.backends.pi05_fused_a import (
            fused_a_enabled, fused_a2_enabled, install_fused_a, make_kvcat_fuser)
        # #5 KV-cat combined-buffer fuser: built AFTER the L-prefix has filled the KV
        # (ensure_captured runs post-L), so its persistent [prefix|suffix] buffers hold
        # the real prefix at capture. Kept alive on `self` so the captured graph reads
        # valid fixed addresses across replays; `run()` refills the prefix per call.
        self._kvcat_fuser = make_kvcat_fuser(self.kv, net.action_horizon)
        _fused_on = fused_a_enabled() or fused_a2_enabled()
        fused_ctx = (install_fused_a(net, kvcat_fuser=self._kvcat_fuser)
                     if _fused_on else contextlib.nullcontext())
        # A-stage weight-only quant (env-gated ENGINETAILOR_PI05_QUANT, tip default ON = int8
        # on roles gate/up/q). Swaps the
        # net-positive expert projections (gate/up/down/q/o) for a fused W8A16 dequant
        # GEMM FOR THE DURATION OF CAPTURE, so the captured graph re-issues the int8
        # kernels reading the persistent quantised weights (byte-cut on the HBM-reload-
        # bound A GEMMs). Wrappers pinned on `self._quant_wraps` so their weight buffers
        # stay at fixed addresses across replays after the originals are restored.
        # Kill switch ENGINETAILOR_PI05_QUANT=off → pre-lever A-graph bit-for-bit.
        from enginetailor.backends.pi05_quant_a import quant_enabled, install_quant_a
        self._quant_wraps = []
        quant_ctx = (install_quant_a(net, wrap_store=self._quant_wraps)
                     if quant_enabled() else contextlib.nullcontext())
        with table_ctx, fused_ctx, quant_ctx:
            # Warm the exact kernels (workspaces / autotune) in a side stream first —
            # required before capture, and it is what lets the graph re-issue them.
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = net.denoise_step(self.kv, self.x_static,
                                         self.denoise_cache, self.cond_static)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.v_static = net.denoise_step(
                    self.kv, self.x_static, self.denoise_cache, self.cond_static)
            self.graph = g

    # ---- the replay loop (bit-identical to the eager flow-matching loop) ---- #
    def run(self, x0, all_conds, num_flow_steps):
        x = x0
        # #5 KV-cat combined-buffer: copy the freshly-L-filled prefix KV into each
        # layer's persistent [prefix|suffix] buffer ONCE per call (outside the graph);
        # the captured step then writes only the 50 suffix rows and reads the whole
        # buffer, so replay never re-copies the 968-row prefix. No-op when off.
        if self._kvcat_fuser is not None:
            self._kvcat_fuser.refill_prefix()
        use_table = self.step_idx is not None
        last_row = self._adarms_steps - 1
        for step in range(num_flow_steps):
            self.x_static.copy_(x)
            if use_table:
                # Feed the precomputed modulation for this step (the captured norms
                # read M[step_idx]); cond_static is dead under the table path.
                self.step_idx.fill_(step if step <= last_row else last_row)
            else:
                self.cond_static.copy_(all_conds[step:step + 1])
            self.graph.replay()
            x = x - self.v_static / num_flow_steps
        return x
