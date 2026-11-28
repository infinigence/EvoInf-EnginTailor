"""CUDA-graph decode for Qwen3.5 (hybrid Gated-DeltaNet + full attention).

Eager decode on this box runs ~2x above the memory roofline: the GPU work per
token is small, but the CPU relaunches hundreds of tiny kernels and host-syncs
on `int(argmax)` every step. A CUDA graph records that whole launch sequence
ONCE and replays it as a single submission, so the per-token CPU cost collapses.

The wrinkle vs a plain KV-cache model: GDN layers carry *recurrent SSM state*
and a *conv state* that advance IN PLACE every step, and are not indexed by
position. CUDA-graph capture only RECORDS (does not execute), but the warmup
runs before capture DO execute and would step that state. So we snapshot and
restore conv/recurrent state around warmup; after capture the state equals the
post-prefill state, and each replay advances it by exactly one token.

Flow:
  prefill -- run the prompt through the eager oracle `forward`, populating the
             HybridCache (full-attn K/V + per-layer conv/recurrent state).
  capture -- snapshot GDN state, warm on a side stream at a scratch position,
             restore GDN state, capture one `forward_static` step.
  step    -- write input_id/idx, replay, argmax. One host sync for the token id.
"""

from __future__ import annotations

import os

import torch

from enginetailor.models.qwen35.model import HybridCache


class GraphDecoderQwen35:
    def __init__(self, model, max_len):
        self.model = model
        self.max_len = max_len
        dev = model.device
        self.cache = HybridCache(model, max_len)
        self.key_pos = torch.arange(max_len, device=dev)
        self.input_id = torch.zeros(1, dtype=torch.long, device=dev)
        self.idx = torch.zeros(1, dtype=torch.long, device=dev)
        self.graph = None
        self.static_logits = None
        self.cur_len = 0
        # In-graph greedy feedback (sync-free generate): the captured step
        # argmaxes its own logits, writes the token back into `input_id`,
        # advances `idx`, and records the token into `out_tokens[step_ctr]` —
        # all on device. A pure `graph.replay()` loop then autoregresses with
        # ZERO host sync per token (vs step()'s per-token `int(argmax)` stall).
        self.out_tokens = torch.zeros(max_len, dtype=torch.long, device=dev)
        self.step_ctr = torch.zeros(1, dtype=torch.long, device=dev)
        self._gdn_layers = [
            i for i, kind in enumerate(model.layer_types) if kind == "linear_attention"
        ]
        self._prefill_graphs = {}
        # Reclaim the ~3-5 GB of freed bf16/fp32 temporaries that fp8 weight-prep
        # (torch.cat + fp32 amax/divide in quantize_weight) left pinned in the
        # caching allocator. On the 8 GB RTX 5070 they push *reserved* past
        # physical VRAM (8.9-10.5 GB), so under WSL2 the driver silently backs the
        # overflow with host memory and every captured-graph prefill pages over
        # PCIe -> a ~322 prompt_tps crater (25x). One empty_cache before we start
        # capturing graph pools drops reserved 8.9->5.2 GB and prefill recovers to
        # ~10500 prompt_tps warmed. Memory hygiene only (no numeric change); gated
        # to fp8 boards so the bf16 tip path is byte-identical. Kill with
        # ENGINETAILOR_QWEN35_FP8_EMPTY_CACHE=0.
        fp8_resident = (
            getattr(model, "_fp8_prefill", False)
            or getattr(model, "decode_lm_head_backend", "bf16") == "fp8"
            or bool(getattr(model, "decode_fp8_roles", None))
        )
        if (fp8_resident and dev != "cpu"
                and os.environ.get("ENGINETAILOR_QWEN35_FP8_EMPTY_CACHE", "1").strip().lower()
                not in ("0", "false", "off", "no")):
            torch.cuda.empty_cache()

    def _run_static(self):
        return self.model.forward_static(self.input_id, self.idx, self.cache, self.key_pos)

    def _snapshot_gdn(self):
        return {
            i: (self.cache.conv[i].clone(), self.cache.recurrent[i].clone())
            for i in self._gdn_layers
        }

    def _restore_gdn(self, snap):
        for i, (conv, rec) in snap.items():
            self.cache.conv[i].copy_(conv)
            self.cache.recurrent[i].copy_(rec)

    def reset(self):
        """Clear cache state so this decoder can be re-prefilled for a new
        prompt into the SAME buffers the captured graph already references."""
        self.cache.len = 0
        self.step_ctr.zero_()
        for i in self._gdn_layers:
            self.cache.conv[i].zero_()
            self.cache.recurrent[i].zero_()

    @torch.inference_mode()
    def prefill(self, input_ids):
        """Prefill through the optimized task path, populating the HybridCache.

        The oracle `Qwen35.forward` remains the correctness reference used by
        the gate; `forward_prefill` is a task-side SM100 transplant path that
        returns only last-token logits while writing the same cache state.
        The default path replays a fixed-length CUDA graph that resets and
        fills the decoder's fixed HybridCache buffers directly; set
        ENGINETAILOR_QWEN35_PREFILL_EAGER=1 (or ENGINETAILOR_PREFILL_EAGER=1) to rescore the old
        eager prefill through the same public call site."""
        eager = (
            os.environ.get("ENGINETAILOR_QWEN35_PREFILL_EAGER")
            or os.environ.get("ENGINETAILOR_PREFILL_EAGER")
        )
        if input_ids.is_cuda and not eager:
            return self._prefill_graph(input_ids)
        return self._prefill_eager(input_ids)

    @torch.inference_mode()
    def _prefill_eager(self, input_ids):
        """Legacy optimized-eager prefill baseline."""
        self.reset()
        logits = self.model.forward_prefill(input_ids, self.cache)
        self.cur_len = self.cache.len
        return int(logits[-1].argmax())

    @torch.inference_mode()
    def _prefill_graph(self, input_ids):
        """Replay a fixed-length Qwen3.5 prefill CUDA graph.

        VERDICT (candidate / task qwen35-2b-rtx5070-prefill-bucket): transplants
        the Qwen3 SM100 prefill-bucket graph pattern onto GraphDecoderQwen35. The
        graph records reset + `forward_prefill` against this decoder's
        HybridCache, so full-attn KV and GDN conv/recurrent state are written
        directly into the buffers decode will consume. Acceptance is decided by
        `python -m enginetailor.models.qwen35.gate 128` and Ollama-standard PP/TG rows; force
        eager with ENGINETAILOR_QWEN35_PREFILL_EAGER=1 to re-run the prior path.
        """
        T = int(input_ids.numel())
        if T > self.max_len:
            raise ValueError(f"prefill length {T} exceeds decoder max_len {self.max_len}")
        entry = self._prefill_graphs.get(T)
        if entry is None:
            entry = self._capture_prefill_graph(T)
            self._prefill_graphs[T] = entry
        static_ids, graph, logits = entry
        static_ids.copy_(input_ids)
        graph.replay()
        self.cache.len = T
        self.cur_len = T
        return int(logits[-1].argmax())

    @torch.inference_mode()
    def _capture_prefill_graph(self, T):
        m = self.model
        static_ids = torch.empty(T, dtype=torch.long, device=m.device)
        static_ids.copy_(torch.arange(T, device=m.device) % max(m.vocab_size - 100, 1000))

        def run():
            self.reset()
            return m.forward_prefill(static_ids, self.cache)

        # Warm up on a side stream so cuBLAS/Triton workspaces and graph-pool
        # allocations are settled before capture. Warmup mutates GDN state, but
        # the captured run begins with reset tensor ops and each replay starts
        # from a clean prefill state.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = run()
        # One-copy residency: the prefill graph (and the decode graph captured
        # next) read the fp8 weights for the fully-fp8 masked roles, so their
        # bf16 backing is now dead on the graph path. Free it from the GPU
        # (~1680 MiB) here — after the oracle reference trajectory (if any) has
        # already run with bf16 resident. No-op unless ENGINETAILOR_QWEN35_FP8_ONECOPY=1
        # (lazy flags live in model._ensure_onecopy_state — not __init__).
        self.model._apply_onecopy_drop()
        return static_ids, graph, logits

    @torch.inference_mode()
    def capture(self, first_token):
        # Reuse an already-captured graph: it reads `idx` and the cache buffers
        # dynamically, so re-prefilling in place is all that's needed for a new
        # prompt. Capturing a fresh graph here would corrupt this one.
        if self.graph is not None:
            self.input_id[0] = first_token
            self.idx[0] = self.cur_len
            return

        # Snapshot the GDN state so warmup (which executes) can't corrupt it.
        snap = self._snapshot_gdn()

        # Warm up on a side stream (inits cuBLAS workspaces, settles the graph
        # pool). Full-attn K/V writes land at a scratch row we never decode at.
        self.input_id[0] = first_token
        self.idx[0] = self.max_len - 1
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._run_static()
        torch.cuda.current_stream().wait_stream(s)

        self._restore_gdn(snap)

        # Record the graph. Capture RECORDS without executing, so GDN state is
        # untouched here and stays at the post-prefill snapshot; the first
        # replay in step() advances it by one token.
        self.input_id[0] = first_token
        self.idx[0] = self.cur_len
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_logits = self._run_static()
            # On-device greedy feedback so a plain replay loop autoregresses
            # without any host sync. Teacher-forced step() overwrites input_id
            # before the next replay, so this write is harmless there; idx
            # advances every replay (capture RECORDS, so idx stays cur_len until
            # the first replay). out_tokens[step_ctr] logs the produced token.
            argmax = self.static_logits[-1].argmax().view(1)
            self.out_tokens.index_copy_(0, self.step_ctr, argmax)
            self.step_ctr.add_(1)
            self.input_id.copy_(argmax)
            self.idx.add_(1)

    @torch.inference_mode()
    def step(self, token):
        # Teacher-forced / greedy step with a host readback of the token id
        # (used by the gate, which feeds a reference token each call). idx is
        # advanced INSIDE the graph now, so we only overwrite input_id; the
        # graph's own argmax->input_id write is clobbered here before replay.
        self.input_id[0] = token
        self.graph.replay()
        next_id = int(self.static_logits[-1].argmax())
        self.cur_len += 1
        return next_id

    @torch.inference_mode()
    def generate(self, first_token, n):
        """Sync-free greedy decode: seed the first token, then replay the graph
        n-1 times with NO host interaction — the captured step feeds its own
        argmax back and advances idx on device. Returns the n-1 generated token
        ids (positions cur_len+1 .. cur_len+n-1) collected in out_tokens."""
        self.input_id[0] = first_token
        self.idx[0] = self.cur_len
        self.step_ctr.zero_()
        for _ in range(n - 1):
            self.graph.replay()
        self.cur_len += n - 1
        return self.out_tokens[: n - 1]
