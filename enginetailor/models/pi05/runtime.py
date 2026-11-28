"""Pi05 candidate execution: vision, prefix and action denoising.

The owning Pi0Network supplies construction, reference stages and persistent
caches. ``_model`` is its live module context, retaining existing helper and
module bindings for instrumentation. This is not a standalone model export.
"""

import torch


def _candidate_attn_impl():
    """Attention backend(s) for the CANDIDATE path, read from the environment.

    The eager→SDPA lever for this cell lives entirely on the candidate path so
    the frozen oracle `Pi0Network.forward` is never touched (it hard-sets
    ``_attn_implementation='eager'`` in ``__init__`` and does not consult this).

    Returns ``(lm_impl, ex_impl)`` — the backend for the L-stage Gemma-2B prefix
    (``lm``) and the A-stage Gemma-300M denoise expert (``ex``) independently, so
    a subset of the two attention stages can be swapped:

      * ``$ENGINETAILOR_PI05_ATTN``   — default for BOTH stages (back-compat). Default
        ``sdpa`` after owner recalibration 2026-07-23 (bar 5e-3). Set to
        ``eager`` to force Phase-0 identity (candidate == oracle math).
      * ``$ENGINETAILOR_PI05_ATTN_L`` — override the L-stage (prefill) backend only.
      * ``$ENGINETAILOR_PI05_ATTN_A`` — override the A-stage (denoise) backend only.

    ``sdpa`` routes that stage's Gemma attention through torch
    ``F.scaled_dot_product_attention``. On this box (Orin sm_87, head_dim 256,
    additive block mask, GQA 8:1) FLASH and cuDNN SDPA kernels are unavailable,
    so SDPA dispatches to the **mem-efficient** backend — measured ~4.8x
    (prefill) / ~3.5x (denoise) faster than the eager fp32 math per attention
    call (scratch/probe_sdpa_backends.py). Owner-accepted: sdpa-both clears
    `enginetailor.models.pi05.gate` at AGREE_RELERR_BAR=8e-3 (owner 2026-07-24; SDPA class
    ~4.4e-3, compiled-A fusion class ~7.8e-3) and wins
    −42.8 ms / 4.8% vs the eager tip — see RESULT.md.
    """
    import os  # local: keep module-level bindings byte-identical for the guard

    default = os.environ.get("ENGINETAILOR_PI05_ATTN", "sdpa").strip().lower()
    lm = os.environ.get("ENGINETAILOR_PI05_ATTN_L", default).strip().lower()
    ex = os.environ.get("ENGINETAILOR_PI05_ATTN_A", default).strip().lower()
    # flashinfer is an L-stage-only backend (Gemma-2B prefill, head_dim 256 on
    # sm_87 via a vendored/path-pinned FlashInfer build; see
    # backends/pi05_flashinfer_attn.py). It is opaque to torch.compile, so it is
    # only wired on the eager L-prefill; the A-stage denoise expert has no
    # flashinfer path. Registering here is idempotent + cheap.
    if lm == "flashinfer":
        from enginetailor.backends.pi05_flashinfer_attn import register_flashinfer_attention

        if not register_flashinfer_attention():
            raise RuntimeError(
                "ENGINETAILOR_PI05_ATTN_L=flashinfer but flashinfer is unavailable "
                "(set ENGINETAILOR_FLASHINFER_SITE to a pinned sm_87 build)."
            )
    if lm not in ("eager", "sdpa", "flashinfer"):
        raise ValueError(
            f"ENGINETAILOR_PI05_ATTN_L={lm!r} not in {{'eager','sdpa','flashinfer'}}"
        )
    if ex not in ("eager", "sdpa"):
        raise ValueError(f"ENGINETAILOR_PI05_ATTN_A={ex!r} not in {{'eager','sdpa'}}")
    return lm, ex


@torch.inference_mode()
def forward_candidate(
    self,
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    num_flow_steps=10,
    noise=None,
    break_stage=None,
    *,
    _model,
):
    """Phase-0 candidate path — the SAME math as the oracle `forward`
    (`break_stage=None`), so the gate expects exact agreement. `break_stage`
    is the negative-control knob the gate uses to prove it can convict:

      * ``"skip_L"`` — skip the Gemma-2B prefix forward, leaving the shared
        KV all-zeros, so the action expert attends to garbage. Actions must
        then diverge from the oracle and the candidate-vs-oracle stage FAILS.
      * ``"zero_out"`` — zero the action output projection, collapsing every
        action to the bias; also must be convicted.

    The optimized Pi05 path ships two stacked levers on this slot:

      1. **Attention backend** via ``$ENGINETAILOR_PI05_ATTN{,_L,_A}`` (default
         ``sdpa`` after owner recalibration; see `_candidate_attn_impl`).
         Configs are flipped only for this call and restored in ``finally``.
      2. **CUDA-graph replay of the frozen denoise step** (default-ON on
         CUDA; see `enginetailor/graph_pi05.py`). Kill switch: ``ENGINETAILOR_PI05_GRAPH=0``
         → eager denoise loop. Negative-control / CPU always take the eager
         loop so the gate still convicts through the reference body.
    """
    device = images[0].device
    bsize = images[0].shape[0]

    # eager→SDPA lever: flip the CANDIDATE attention backend per stage,
    # restore after. lm = L-stage (Gemma-2B prefix), ex = A-stage expert.
    lm_impl, ex_impl = _model._candidate_attn_impl()
    lm_cfg = self.paligemma_with_expert.paligemma.language_model.config
    ex_cfg = self.paligemma_with_expert.gemma_expert.model.config
    _saved = (lm_cfg._attn_implementation, ex_cfg._attn_implementation)
    lm_cfg._attn_implementation = lm_impl
    ex_cfg._attn_implementation = ex_impl
    # enginetailor custom bf16 op lever (default-ON WIN; ENGINETAILOR_PI05_CUSTOM_OPS=off kills
    # it). Swaps the L-stage Gemma-2B down_proj to a Triton fp32-accumulate
    # GEMM that beats cuBLAS's slow bf16 large-K NT fallback on sm_87 (2.49x
    # microbench). When on, compile_stages() also drops A-fusion (bit-identical
    # manual A-graph) so the combined path stays gate-safe (relerr 5.86e-3);
    # net e2e 340.6 ms vs 383.9 tip (+11.2%). Candidate-only: modules are
    # restored in `finally` before the gate times / re-runs the frozen oracle.
    # Composes with the compiled L-prefix (the swap is a torch.library
    # custom_op) and the eager / A-graph paths. Negative-control / CPU keep the
    # reference body (maybe_custom_ops requires CUDA; the op falls to F.linear
    # off-CUDA and the L-stage is skipped under skip_L anyway).
    from enginetailor.backends.pi05_bf16_ops import maybe_custom_ops

    _cm = maybe_custom_ops(self)
    _cm.__enter__()
    _lq_cm = None  # L-W8A8 quant swap (entered after calibration, below)
    try:
        prefix_embs, prefix_pad_masks, prefix_att_masks = self._embed_prefix_candidate(
            images, img_masks, lang_tokens, lang_masks, device, break_stage
        )
        # Per-call orchestration cache (env-gated ENGINETAILOR_PI05_ORCH_CACHE, tip
        # default ON; kill =0): the block-causal prefix additive mask + position_ids are
        # INVARIANT for the fixed contract (functions of the padding pattern +
        # frozen shapes, not the pixels/tokens/noise), so build them ONCE and
        # reuse across calls as NORMAL tensors — which also lets the compile
        # entry skip its per-call clone. Faithful: keyed on an exact torch.equal
        # of the padding masks, so a changed pattern/shape rebuilds (never a
        # stale reuse). Kill switch OFF = rebuild-per-call (byte-identical tip).
        # See backends/pi05_orch_cache.py; negative-control rebuilds (cache OFF
        # for break_stage) so the gate still convicts through the reference glue.
        from enginetailor.backends.pi05_orch_cache import orch_cache_enabled, get_orch_cache

        _orch = (
            get_orch_cache(self)
            if (orch_cache_enabled() and break_stage is None)
            else None
        )
        if _orch is not None:
            prefix_mask_4d, prefix_position_ids = _orch.prefix(
                self, prefix_pad_masks, prefix_att_masks
            )
        else:
            prefix_att_2d = _model.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = _model.torch.cumsum(prefix_pad_masks, dim=1) - 1
            prefix_mask_4d = self._prepare_attention_masks_4d(prefix_att_2d)

        prefix_len = prefix_embs.shape[1]
        expert_cfg = _model._get_gemma_config(self.action_expert_variant)

        # L-stage W8A8 SmoothQuant (env-gated ENGINETAILOR_PI05_QUANT_L, default OFF).
        # Calibrate the SmoothQuant scales ONCE (an eager L-prefix + hooks on
        # a throwaway KV), then swap the 18 Gemma-2B mlp modules for the fused
        # int8 W8A8 _QuantMLP for the duration of this candidate call — so they
        # trace inside the STAGES=LA inductor compile of the L-prefix (same seam
        # as the custom bf16 down op) and are restored in `finally`. Kill switch
        # / non-CUDA / negative-control keep the bf16 L path (reference math).
        # quant_l_mode() joins the compile signature so toggling rebuilds the
        # compiled L-prefix. See backends/pi05_quant_l.py.
        from enginetailor.backends.pi05_quant_l import (
            quant_l_enabled,
            ensure_l_quant_calibrated,
            install_quant_l,
        )

        if quant_l_enabled() and break_stage is None and device.type == "cuda":
            try:
                ensure_l_quant_calibrated(
                    self,
                    prefix_embs,
                    prefix_mask_4d,
                    prefix_position_ids,
                    prefix_len,
                    device,
                )
                _lq_cm = install_quant_l(self)
                _lq_cm.__enter__()
            except Exception as exc:  # any calib/swap failure → bf16 L fallback
                if _model.os.environ.get("ENGINETAILOR_PI05_QUANT_L_STRICT", "0") == "1":
                    raise
                _lq_cm = None
                if not getattr(self, "_quant_l_warned", False):
                    print(
                        f"[pi05] L-W8A8 quant unavailable, bf16 L fallback: "
                        f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}"
                    )
                    self._quant_l_warned = True

        # torch.compile (inductor) path — default-OFF kill switch
        # ENGINETAILOR_PI05_COMPILE (see enginetailor/compile_pi05.py). Drives the FROZEN
        # L-prefix / denoise-step through inductor fusion; the L-prefix is the
        # ~66%-of-wall lever the manual graph could not reach (compute-bound to
        # launch overhead, but fusible). Takes precedence over the A-graph when
        # enabled; falls back cleanly on any compile/capture failure. Only the
        # normal path on CUDA takes it; negative-control / CPU use the eager
        # body so the gate still convicts.
        from enginetailor.models.pi05.compile import compile_enabled

        use_compile = (
            break_stage is None and device.type == "cuda" and compile_enabled()
        )
        if use_compile:
            try:
                return self._denoise_compile_forward(
                    prefix_embs,
                    prefix_pad_masks,
                    prefix_mask_4d,
                    prefix_position_ids,
                    prefix_len,
                    num_flow_steps,
                    noise,
                    device,
                    bsize,
                )
            except Exception as exc:  # unsupported compile → clean fallback
                if _model.os.environ.get("ENGINETAILOR_PI05_COMPILE_STRICT", "0") == "1":
                    raise
                self._pi05_compiled = None
                if not getattr(self, "_compile_warned", False):
                    print(
                        f"[pi05] torch.compile path unavailable, falling back: "
                        f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}"
                    )
                    self._compile_warned = True

        # CUDA-graph denoise (default-ON; ENGINETAILOR_PI05_GRAPH=0 kills it). Only the
        # normal path on CUDA replays the graph; negative-control / CPU fall
        # through to the eager reference loop below.
        use_graph = (
            break_stage is None
            and device.type == "cuda"
            and _model.os.environ.get("ENGINETAILOR_PI05_GRAPH", "1") != "0"
        )
        if use_graph:
            try:
                return self._denoise_graph_forward(
                    prefix_embs,
                    prefix_pad_masks,
                    prefix_mask_4d,
                    prefix_position_ids,
                    prefix_len,
                    num_flow_steps,
                    noise,
                    device,
                    bsize,
                )
            except Exception as exc:  # capture unsupported → clean eager fallback
                if _model.os.environ.get("ENGINETAILOR_PI05_GRAPH_STRICT", "0") == "1":
                    raise
                self._denoise_graph = None
                if not getattr(self, "_graph_warned", False):
                    print(
                        f"[pi05] CUDA-graph denoise unavailable, eager fallback: "
                        f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}"
                    )
                    self._graph_warned = True

        kv_buffer = _model._KVBuffer(
            num_layers=expert_cfg.depth,
            num_kv_heads=expert_cfg.num_kv_heads,
            head_dim=expert_cfg.head_dim,
            max_seq_len=prefix_len,
            device=device,
            dtype=self._torch_dtype,
        )
        if break_stage != "skip_L":  # negative control skips the L-stage
            self.run_language_model_prefix(
                prefix_embs, prefix_mask_4d, prefix_position_ids, kv_buffer
            )

        actions_shape = (bsize, self.action_horizon, self.action_dim)
        x_t = (
            noise.to(device=device, dtype=self._torch_dtype)
            if noise is not None
            else self.sample_noise(actions_shape, device)
        )
        denoise_cache = self._denoise_cache(prefix_pad_masks, kv_buffer, x_t)
        all_conds = self._all_conds(num_flow_steps, device)
        for step in range(num_flow_steps):
            v_t = self.denoise_step(
                kv_buffer, x_t, denoise_cache, all_conds[step : step + 1]
            )
            x_t = x_t - v_t / num_flow_steps
        if break_stage == "zero_out":
            x_t = _model.torch.zeros_like(x_t)
        return x_t
    finally:
        _cm.__exit__(None, None, None)
        if _lq_cm is not None:
            _lq_cm.__exit__(None, None, None)
        lm_cfg._attn_implementation, ex_cfg._attn_implementation = _saved


def _embed_prefix_candidate(
    self, images, img_masks, lang_tokens, lang_masks, device, break_stage, *, _model
):
    """Return `embed_prefix` (SigLIP vision + language embed, the V-stage),
    inductor-compiled when ``"V" in ENGINETAILOR_PI05_COMPILE_STAGES`` and the compile
    path is live. The V-stage is the last eager stage (~49 ms / ~13% of the
    383.9 ms tip); compiling it fuses the SigLIP norms/activations the eager
    path launches unfused. Negative-control / CPU take the eager oracle so the
    gate still convicts. Falls back cleanly on any compile failure (unless
    ``ENGINETAILOR_PI05_COMPILE_STRICT=1``)."""
    from enginetailor.models.pi05.compile import compile_enabled, compile_stages

    v_active = (
        break_stage is None
        and device.type == "cuda"
        and compile_enabled()
        and "V" in compile_stages()
    )
    if not v_active:
        return self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    try:
        return self._embed_prefix_compiled(images, img_masks, lang_tokens, lang_masks)
    except Exception as exc:  # unsupported compile → clean eager fallback
        if _model.os.environ.get("ENGINETAILOR_PI05_COMPILE_STRICT", "0") == "1":
            raise
        self._v_compiled = None
        if not getattr(self, "_v_compile_warned", False):
            print(
                f"[pi05] torch.compile V-stage unavailable, eager fallback: "
                f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}"
            )
            self._v_compile_warned = True
        return self.embed_prefix(images, img_masks, lang_tokens, lang_masks)


def _embed_prefix_compiled(self, images, img_masks, lang_tokens, lang_masks, *, _model):
    """Inductor-compiled `embed_prefix`. Same grad-mode dance as
    `_denoise_compile_forward`: torch.compile cannot trace under
    `torch.inference_mode`, so re-enter `inference_mode(False)` + `no_grad()`
    and clone the inference-mode inputs to NORMAL tensors first. The compiled
    callable is persistent (reused across calls; rebuilt only when the V mode
    changes). ``fullgraph=False`` because `embed_prefix` builds the att-mask
    list in Python (graph-broken glue) around the SigLIP/embed compute.
    VERDICT: see runs/pi05-enginetailor-orin-compile-v-fullgraph/RESULT.md."""
    v_mode = _model.os.environ.get("ENGINETAILOR_PI05_COMPILE_VMODE", "default").strip()
    sig = (v_mode,)
    with _model.torch.inference_mode(False), _model.torch.no_grad():
        c = getattr(self, "_v_compiled", None)
        if c is None or getattr(self, "_v_compiled_sig", None) != sig:
            c = _model.torch.compile(
                self.embed_prefix, mode=v_mode, dynamic=False, fullgraph=False
            )
            self._v_compiled = c
            self._v_compiled_sig = sig
        imgs = [im.clone() for im in images]
        imms = [m.clone() for m in img_masks]
        lt = lang_tokens.clone()
        lm = lang_masks.clone()
        pe, ppm, pam = c(imgs, imms, lt, lm)
        return pe.clone(), ppm.clone(), pam.clone()


def _denoise_graph_forward(
    self,
    prefix_embs,
    prefix_pad_masks,
    prefix_mask_4d,
    prefix_position_ids,
    prefix_len,
    num_flow_steps,
    noise,
    device,
    bsize,
    *,
    _model,
):
    """Persistent-graph twin of the eager denoise loop. Reuses one persistent
    shared KV buffer (refilled in place by the L-prefix each call) and a
    persistent denoise-cache, so a single captured graph replays every step of
    every call. Bit-identical to the non-graph loop at the same attn backend.
    """
    from enginetailor.models.pi05.graph import Pi05DenoiseGraph

    g = getattr(self, "_denoise_graph", None)
    if g is None or g.prefix_len != prefix_len or g.dtype != self._torch_dtype:
        g = Pi05DenoiseGraph(self, prefix_len, device, self._torch_dtype)
        self._denoise_graph = g
    # Refill the persistent shared KV in place (L-prefix, fixed address).
    self.run_language_model_prefix(
        prefix_embs, prefix_mask_4d, prefix_position_ids, g.kv
    )
    actions_shape = (bsize, self.action_horizon, self.action_dim)
    x_t = (
        noise.to(device=device, dtype=self._torch_dtype)
        if noise is not None
        else self.sample_noise(actions_shape, device)
    )
    # Orchestration cache (ENGINETAILOR_PI05_ORCH_CACHE, tip default ON): the A-stage
    # denoise cache (masks/positions/RoPE) + Euler-schedule all_conds are
    # invariant → build once, reuse; skip the refresh copy once this graph's
    # persistent buffers already hold the (constant) values.
    from enginetailor.backends.pi05_orch_cache import orch_cache_enabled, get_orch_cache

    _orch = get_orch_cache(self) if orch_cache_enabled() else None
    if _orch is not None:
        denoise_cache, all_conds = _orch.denoise(
            self, prefix_pad_masks, g.kv, x_t, num_flow_steps
        )
        if _orch.needs_refresh(g):
            g.refresh_denoise_cache(denoise_cache)
            _orch.mark_refreshed(g)
    else:
        denoise_cache = self._denoise_cache(prefix_pad_masks, g.kv, x_t)
        g.refresh_denoise_cache(denoise_cache)
        all_conds = self._all_conds(num_flow_steps, device)
    g.ensure_captured(x_t, all_conds[0:1], all_conds)
    return g.run(x_t, all_conds, num_flow_steps)


def _denoise_compile_forward(
    self,
    prefix_embs,
    prefix_pad_masks,
    prefix_mask_4d,
    prefix_position_ids,
    prefix_len,
    num_flow_steps,
    noise,
    device,
    bsize,
    *,
    _model,
):
    """Inductor-compiled twin of the candidate forward (see enginetailor/compile_pi05.py).

    torch.compile cannot trace this Gemma stack under `torch.inference_mode`
    ("Inference tensors cannot be saved for backward"), so this re-enters
    `inference_mode(False)` + `no_grad()` and clones the (inference-mode)
    inputs to NORMAL tensors before handing them to the compiled callables;
    the persistent KV / denoise-cache the compiled path allocates are likewise
    normal tensors. Reuses one `Pi05Compiled` per (prefix_len, dtype, stages,
    modes) — rebuilt only when that signature changes.
    """
    from enginetailor.models.pi05.compile import (
        Pi05Compiled,
        compile_stages,
        compile_attn,
        compile_fullgraph,
    )

    stages = compile_stages()
    fg_l, fg_a = compile_fullgraph()
    l_mode = _model.os.environ.get("ENGINETAILOR_PI05_COMPILE_LMODE", "default").strip()
    a_mode = _model.os.environ.get("ENGINETAILOR_PI05_COMPILE_AMODE", "reduce-overhead").strip()
    # Compile-path attention: WIN defaults L=eager (fusion-only drift, fast),
    # A=sdpa (fast bit-identical graph). Overrides the sdpa-both that
    # forward_candidate set from _candidate_attn_impl; the caller's `finally`
    # restores the frozen oracle 'eager' values, so nothing leaks.
    l_attn, a_attn = compile_attn()
    # flashinfer L attention is an opaque custom op → it cannot live inside
    # the inductor-compiled L-prefix (graph break / untraceable plan()). When
    # selected, register the HF backend and DROP "L" from the compiled stages
    # so run_language_model_prefix runs EAGER with flashinfer attention (the
    # A-stage graph/compile is untouched). This is the honest graph-coverage
    # tradeoff: a 1.5× attn kernel bought at the cost of whole-L-prefix fusion
    # — see backends/pi05_flashinfer_attn.py + RESULT.md. Env-gated, default
    # OFF; kill-switch = ENGINETAILOR_PI05_ATTN_L=eager.
    if l_attn == "flashinfer":
        from enginetailor.backends.pi05_flashinfer_attn import register_flashinfer_attention

        if not register_flashinfer_attention():
            raise RuntimeError(
                "ENGINETAILOR_PI05_ATTN_L=flashinfer but flashinfer is unavailable "
                "(set ENGINETAILOR_FLASHINFER_SITE to a pinned sm_87 build)."
            )
        stages = stages - {"L"}
    self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = (
        l_attn
    )
    self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = a_attn
    # Custom-op mode joins the compile signature: toggling ENGINETAILOR_PI05_CUSTOM_OPS
    # must rebuild Pi05Compiled so the L-prefix retraces with (or without) the
    # swapped Triton down_proj custom op baked into the inductor graph.
    from enginetailor.backends.pi05_bf16_ops import custom_ops_mode

    # L-W8A8 quant mode also joins the signature: toggling ENGINETAILOR_PI05_QUANT_L must
    # rebuild Pi05Compiled so the L-prefix retraces with (or without) the fused
    # int8 _QuantMLP swapped into the 18 Gemma-2B layers.
    from enginetailor.backends.pi05_quant_l import quant_l_mode

    sig = (
        prefix_len,
        self._torch_dtype,
        frozenset(stages),
        l_mode,
        a_mode,
        l_attn,
        a_attn,
        fg_l,
        fg_a,
        custom_ops_mode(),
        quant_l_mode(),
    )
    with _model.torch.inference_mode(False), _model.torch.no_grad():
        c = getattr(self, "_pi05_compiled", None)
        if c is None or getattr(self, "_pi05_compiled_sig", None) != sig:
            c = Pi05Compiled(
                self,
                prefix_len,
                device,
                self._torch_dtype,
                stages,
                l_mode,
                a_mode,
                fg_l,
                fg_a,
            )
            self._pi05_compiled = c
            self._pi05_compiled_sig = sig

        # Clone the inference-mode inputs into normal tensors for compile.
        # Cached orchestration tensors (ENGINETAILOR_PI05_ORCH_CACHE) are already NORMAL
        # (built once under inference_mode(False)) → skip their per-call clone;
        # content-varying inputs (embs, noise) always clone.
        def _norm(t):
            return t if (t is None or not t.is_inference()) else t.clone()

        pe = prefix_embs.clone()
        ppm = _norm(prefix_pad_masks)
        pm4 = _norm(prefix_mask_4d)
        ppos = _norm(prefix_position_ids)
        nz = noise.clone() if noise is not None else None
        out = c.run(
            pe,
            ppm,
            pm4,
            ppos,
            num_flow_steps,
            nz,
            bsize,
            self.action_horizon,
            self.action_dim,
        )
        return out.clone()
