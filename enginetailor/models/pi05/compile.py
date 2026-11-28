"""torch.compile (inductor) wrappers for the Pi05 candidate path — the fusion
lever that the manual CUDA-graph could not reach.

Why this exists (mechanism, not a re-run of a loser). The `graph-lprefix` STOP
proved the L-prefix is compute/GEMM-bound to *launch overhead* — capturing and
replaying the identical eager kernels recovered only 1.03×. That measured the
wrong axis for `torch.compile`: inductor **fuses** kernels (norm/activation/
residual into GEMM epilogues, fewer + cheaper kernels), which cuts the *compute/
memory traffic* a graph-replay leaves untouched. On this box (Orin sm_87, torch
2.11+cu130) inductor fires cleanly — 130-147 fused triton kernels, 0 graph
breaks — and the isolated L-prefix drops 277 → 243 ms (sdpa) / 237 ms (eager),
a 12-15% cut where the graph gave 3%. That is the sanctioned reopen of the STOP.

What it wraps (per-stage, mirroring mizar's `embed_prefix`/`denoise_all_steps`
granularity, read for reference only — never imported at runtime):

  * **L-prefix** (`run_language_model_prefix`, ~66% of wall) via `torch.compile`
    in ``default`` mode. reduce-overhead's built-in CUDA graph is *skipped* here
    because the shared `_KVBuffer.copy_` KV write is a mutated input (inductor
    logs "skipping cudagraphs due to mutated inputs") — so default ≡ reduce-
    overhead for L (fusion only, no cudagraph). This is the primary lever.
  * **A-stage** (`denoise_step`, reused in the 10-step loop) via `torch.compile`
    in ``reduce-overhead`` mode — the A-stage reads the KV read-only
    (`use_cache=False`), so no mutation blocks cudagraphs; inductor captures the
    step once + replays, fusing the kernels the manual graph replayed unfused
    (98-115 ms vs the manual graph's 126). **Razor caveat:** the A fusion adds
    drift (candidate-vs-oracle relerr 4.4e-3 → 7.8e-3 > the 5e-3 gate bar) whether
    the attention is sdpa or eager — the fp32-intermediate fusion, not the attn
    backend, is what breaches under a 5e-3 bar. Owner recalibration 2026-07-24
    raised ``AGREE_RELERR_BAR`` to 8e-3, so compiled-A is now **default-ON**
    (``ENGINETAILOR_PI05_COMPILE_STAGES=LA``). Kill-switch stages back to ``L`` (manual
    A-graph) if needed; the bit-identical ``Pi05DenoiseGraph`` remains the
    fallback when A is not listed in STAGES.

Reuse-first: nothing re-implements the model. The compiled callables drive the
FROZEN `run_language_model_prefix` / `denoise_step` verbatim, and the manual-A
path is the existing `Pi05DenoiseGraph`. The oracle `forward` and every frozen
helper are untouched.

Grad mode. `torch.compile` FAILS on this Gemma stack under `torch.inference_mode`
("Inference tensors cannot be saved for backward"); the working path is
`torch.no_grad()` with NORMAL (non-inference) tensors. `forward_candidate` is
`@torch.inference_mode()`, so the compile entry re-enters `inference_mode(False)`
+ `no_grad()` and clones its inputs to normal tensors; all persistent buffers
(the shared KV, the denoise cache) are likewise allocated as normal tensors.

Kill switch: `ENGINETAILOR_PI05_COMPILE=0` → the prior SDPA + manual A-graph tip
(450 ms). The compile path is **DEFAULT-ON** (the merged WIN). Any compile/
capture failure falls back cleanly to the graph tip (unless
`ENGINETAILOR_PI05_COMPILE_STRICT=1`). Env knobs:

  * ``ENGINETAILOR_PI05_COMPILE``        — "1"/on (DEFAULT) | "0"/off → tip.
  * ``ENGINETAILOR_PI05_COMPILE_STAGES`` — which stages inductor-compiles: "LA" (DEFAULT
    after owner bar→8e-3), "L" (compiled-L + manual A-graph), "A", or add "V"
    ("VLA") to also compile the V-stage ``embed_prefix``. Stages not listed run
    their tip path (eager V; eager/sdpa L; manual-graph A).
  * ``ENGINETAILOR_PI05_ATTN_L`` / ``ENGINETAILOR_PI05_ATTN_A`` — per-stage attention; compile-path
    defaults L=eager, A=sdpa (see `compile_attn`).
  * ``ENGINETAILOR_PI05_COMPILE_LMODE``  — L compile mode (default "default").
  * ``ENGINETAILOR_PI05_COMPILE_AMODE``  — A compile mode (default "reduce-overhead").
  * ``ENGINETAILOR_PI05_COMPILE_VMODE``  — V compile mode (default "default"; try
    "reduce-overhead" for cudagraphs — A/B decides; see `compile-v-fullgraph`).
  * ``ENGINETAILOR_PI05_FULLGRAPH_L`` / ``ENGINETAILOR_PI05_FULLGRAPH_A`` — force ``fullgraph=True``
    on L / A (default 0 = breaks allowed). See `compile_fullgraph`.

VERDICT: WIN (default-ON). Owner 2026-07-24 raised the VLA bar 5e-3→8e-3 and
flipped ``ENGINETAILOR_PI05_COMPILE_STAGES`` default to ``LA``. Prior L-only tip was
450.8→414.4 ms (relerr 3.9e-3); STAGES=LA reaches ~384 ms (relerr ~7.8e-3) ≈
owner mizar cold-compile 383 ms. Kill switch: ``ENGINETAILOR_PI05_COMPILE=0`` or
``STAGES=L``. See RESULT.md.
"""
from __future__ import annotations

import os

import torch
import torch._dynamo

from enginetailor.models.pi05.graph import Pi05DenoiseGraph


def compile_stages() -> set[str]:
    """Parse ``ENGINETAILOR_PI05_COMPILE_STAGES`` → a set drawn from {"V","L","A"}.

    Default "LA" after owner raised ``AGREE_RELERR_BAR`` to 8e-3 (accepts the
    ~7.8e-3 A-fusion drift). Set to "L" to force the prior razor-safer tip
    (compiled-L + manual A-graph, relerr ~3.9e-3). Add "V" (e.g. "VLA") to also
    inductor-compile the V-stage ``embed_prefix`` (SigLIP vision + language
    embed, the last eager stage ~13% of wall) — see `Pi0Network._embed_prefix_compiled`.

    Custom-op coupling: the ``ENGINETAILOR_PI05_CUSTOM_OPS=down`` Triton down_proj adds a
    faithful (fp32-accumulate) L-stage bf16 drift that STACKS with the A-fusion
    drift — 7.81e-3 (A) + 3.9e-3 (down) = 1.17e-2 > the 8e-3 bar. The two fusions
    do not both fit under the bar, so when custom ops are on we drop A-fusion and
    keep the A-stage on the bit-identical manual CUDA-graph (relerr 5.86e-3, gate
    PASS). This trades ~28 ms of A-fusion for the ~72 ms down win — net +43 ms /
    +11.2 % (see runs/pi05-enginetailor-orin-bf16-custom-ops/RESULT.md). Kill switch
    ``ENGINETAILOR_PI05_CUSTOM_OPS=off`` restores the STAGES=LA tip.
    """
    raw = os.environ.get("ENGINETAILOR_PI05_COMPILE_STAGES", "LA").strip().upper()
    stages = {c for c in raw if c in ("V", "L", "A")}
    stages = stages or {"L", "A"}
    from enginetailor.backends.pi05_bf16_ops import custom_ops_enabled
    if custom_ops_enabled():
        stages = stages - {"A"}
    return stages or {"L"}


def compile_fullgraph() -> tuple[bool, bool]:
    """(L, A) ``fullgraph`` flags for ``torch.compile``. Default ``(False, False)``
    — the merged WIN tip compiles L/A with graph breaks ALLOWED (HF Gemma layers
    carry data-dependent control flow / cache branches). Set
    ``ENGINETAILOR_PI05_FULLGRAPH_L`` / ``ENGINETAILOR_PI05_FULLGRAPH_A`` = 1 to force
    ``fullgraph=True`` (no breaks): fewer breaks → potentially faster, but if the
    frozen HF stack can't trace whole-graph on sm_87 the compile RAISES and
    `forward_candidate` falls back cleanly (unless ``ENGINETAILOR_PI05_COMPILE_STRICT=1``).
    """
    def _b(name: str) -> bool:
        return os.environ.get(name, "0").strip().lower() in ("1", "true", "on", "yes")
    return _b("ENGINETAILOR_PI05_FULLGRAPH_L"), _b("ENGINETAILOR_PI05_FULLGRAPH_A")


def compile_enabled() -> bool:
    """Is the torch.compile candidate path on? DEFAULT-ON (the merged WIN).

    Kill switch: ``ENGINETAILOR_PI05_COMPILE=0`` (or false/off/no) → the prior SDPA +
    manual A-graph tip. Negative-control / CPU never reach here (they take the
    eager reference body), so the gate still convicts.
    """
    return os.environ.get("ENGINETAILOR_PI05_COMPILE", "1").strip().lower() not in ("0", "", "false", "off", "no")


def compile_attn() -> tuple[str, str]:
    """(L, A) attention backends for the compile path — WIN defaults L=eager,
    A=sdpa. Compiled-L over EAGER attention is both faster than compiled-sdpa on
    this box AND carries only fusion drift (no sdpa reorder), so it clears the
    5e-3 razor (relerr 3.9e-3 < the tip's own 4.4e-3) where compiled-sdpa-L (5.9e-3)
    does not. The A stage keeps SDPA: its manual graph is a bit-identical replay
    (adds no drift) and sdpa is ~19 ms faster than the eager graph. Per-stage
    ``ENGINETAILOR_PI05_ATTN_L`` / ``ENGINETAILOR_PI05_ATTN_A`` override these defaults.
    """
    la = os.environ.get("ENGINETAILOR_PI05_ATTN_L", "eager").strip().lower()
    aa = os.environ.get("ENGINETAILOR_PI05_ATTN_A", "sdpa").strip().lower()
    if la not in ("eager", "sdpa", "flashinfer"):
        raise ValueError(f"ENGINETAILOR_PI05_ATTN_L={la!r} not in {{'eager','sdpa','flashinfer'}}")
    if aa not in ("eager", "sdpa"):
        raise ValueError(f"ENGINETAILOR_PI05_ATTN_A={aa!r} not in {{'eager','sdpa'}}")
    return la, aa


class Pi05Compiled:
    """Owns the persistent shared KV + the per-stage compiled callables.

    Composes the proven `Pi05DenoiseGraph` for (a) the persistent KV buffer that
    the L-prefix refills in place and (b) the bit-identical manual-graph A path
    used when the A-stage is not inductor-compiled. Captured/created lazily on the
    first call and reused across calls (fixed B=1 libero shape: prefix_len 968).
    """

    def __init__(self, net, prefix_len, device, dtype, stages, l_mode, a_mode,
                 fg_l=False, fg_a=False):
        self.net = net
        self.prefix_len = int(prefix_len)
        self.device = device
        self.dtype = dtype
        self.stages = set(stages)
        self.l_mode = l_mode
        self.a_mode = a_mode
        self.fg_l = bool(fg_l)
        self.fg_a = bool(fg_a)
        # Reuse the A-graph helper for the persistent KV + optional manual A.
        # Allocated here under the caller's no_grad / inference_mode(False) scope,
        # so its buffers are NORMAL tensors that torch.compile can consume.
        self.graph = Pi05DenoiseGraph(net, self.prefix_len, device, dtype)
        self.kv = self.graph.kv
        self._compiled_L = None
        # The compile *signature* in model_pi05 keys on the L quant ROLE string
        # (quant_l_mode()) but NOT on the L layer-mask / SmoothQuant alpha. Those
        # select which of the 18 Gemma-2B mlp modules get swapped for the fused
        # int8 _QuantMLP, so a runtime change to ENGINETAILOR_PI05_QUANT_L_LAYERS / _ALPHA
        # would otherwise silently reuse a STALE compiled L-prefix (wrong result).
        # We record the (roles, layer_mask, alpha) the L graph was traced under and
        # retrace when it changes — a compile-correctness fix, inert on the default
        # (quant-off) path where the key is constant None. See backends/pi05_quant_l.
        self._compiled_L_quant_key = None
        self._compiled_step = None

    # ---- lazy compiled callables ------------------------------------------- #
    def _quant_l_compile_key(self):
        """The (roles, layer_mask, alpha) the compiled L-prefix depends on but the
        model-level compile signature omits. ``None`` when the L-quant lever is off,
        so the default path key is constant and the retrace branch never fires."""
        from enginetailor.backends.pi05_quant_l import (
            quant_l_alpha,
            quant_l_enabled,
            quant_l_layer_mask,
            quant_l_roles,
        )
        if not quant_l_enabled():
            return None
        n_l = len(self.net.paligemma_with_expert.paligemma.language_model.layers)
        return (frozenset(quant_l_roles()), quant_l_layer_mask(n_l),
                round(quant_l_alpha(), 6))

    def _lprefix(self):
        # Compile-correctness: if the L-quant layer-mask / alpha changed since the
        # L graph was traced (the model compile signature does not key on them),
        # drop the stale compiled L and force a clean retrace. Global dynamo reset
        # is the safe invalidation because Dynamo guards do not track the swapped
        # submodule identities. Inert on the default path (key stays None).
        key = self._quant_l_compile_key()
        if self._compiled_L is not None and key != self._compiled_L_quant_key:
            self._compiled_L = None
            torch._dynamo.reset()
            self._compiled_step = None
        if self._compiled_L is None:
            net, kv = self.net, self.kv

            def _run_L(embs, mask, position_ids):
                return net.run_language_model_prefix(embs, mask, position_ids, kv)

            self._compiled_L = torch.compile(
                _run_L, mode=self.l_mode, dynamic=False, fullgraph=self.fg_l)
            self._compiled_L_quant_key = key
        return self._compiled_L

    def _step(self):
        if self._compiled_step is None:
            self._compiled_step = torch.compile(
                self.net.denoise_step, mode=self.a_mode, dynamic=False, fullgraph=self.fg_a)
        return self._compiled_step

    # ---- the candidate forward (V already embedded upstream) --------------- #
    def run(self, prefix_embs, prefix_pad_masks, prefix_mask_4d, prefix_position_ids,
            num_flow_steps, noise, bsize, action_horizon, action_dim):
        net = self.net
        # L-stage → persistent KV (fixed address; refilled in place each call).
        if "L" in self.stages:
            self._lprefix()(prefix_embs, prefix_mask_4d, prefix_position_ids)
        else:
            net.run_language_model_prefix(prefix_embs, prefix_mask_4d, prefix_position_ids, self.kv)

        actions_shape = (bsize, action_horizon, action_dim)
        x_t = noise.to(device=self.device, dtype=self.dtype) if noise is not None \
            else net.sample_noise(actions_shape, self.device)
        # Orchestration cache (ENGINETAILOR_PI05_ORCH_CACHE, tip default ON): the A-stage
        # denoise cache (masks/positions/RoPE) and the Euler-schedule all_conds are
        # INVARIANT for the fixed contract → build once, reuse across calls instead
        # of rebuilding every forward. Faithful (keyed on the padding masks). Kill
        # switch OFF = rebuild-per-call (byte-identical). See pi05_orch_cache.py.
        from enginetailor.backends.pi05_orch_cache import orch_cache_enabled, get_orch_cache
        _orch = get_orch_cache(net) if orch_cache_enabled() else None
        if _orch is not None:
            denoise_cache, all_conds = _orch.denoise(
                net, prefix_pad_masks, self.kv, x_t, num_flow_steps)
        else:
            denoise_cache = net._denoise_cache(prefix_pad_masks, self.kv, x_t)
            all_conds = net._all_conds(num_flow_steps, self.device)

        if "A" in self.stages:
            # Inductor-compiled denoise step, reused in the loop (cudagraph via
            # reduce-overhead; A reads KV read-only so no mutation blocks it).
            step = self._step()
            x = x_t
            for i in range(num_flow_steps):
                v = step(self.kv, x, denoise_cache, all_conds[i:i + 1])
                x = x - v / num_flow_steps
            return x
        # Razor-safe A: the bit-identical manual CUDA-graph replay (reuse). Passes
        # all_conds so the graph can (env-gated) precompute the AdaRMS modulation
        # table once and hoist the per-step dense projection out of the captured step.
        # With the orchestration cache the denoise_cache is invariant, so the
        # refresh copy into the persistent graph buffers is done ONCE per graph and
        # skipped thereafter (the captured buffers already hold the constant values).
        if _orch is None or _orch.needs_refresh(self.graph):
            self.graph.refresh_denoise_cache(denoise_cache)
            if _orch is not None:
                _orch.mark_refreshed(self.graph)
        self.graph.ensure_captured(x_t, all_conds[0:1], all_conds)
        return self.graph.run(x_t, all_conds, num_flow_steps)
