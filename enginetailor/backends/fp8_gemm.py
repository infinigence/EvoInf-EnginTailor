"""Opt-in fp8 (e4m3) GEMM for the B=1 prefill path — the reopened lever for
task qwen3-4b-sm100-pp-absolute-fp8.

Rationale (roofline, from task pp-tg-4k8k RESULT): PP@4k/8k wall is ~58% GEMM,
and those GEMMs already run at ~99% of SM100 *bf16* tensor-core peak (measured
1608 TF/s vs 1622 peak). There is zero bf16 GEMM headroom left, so the only way
to move the GEMM roofline is to drop bitwidth. SM100 fp8 tensor-core peak is ~2x
bf16.

Recipe = the standard vLLM/SGLang dynamic rowwise fp8 (the same one SGLang's
`USE_ROWWISE_TORCH_SCALED_MM` path uses):
  * weights quantized ONCE (offline, in Qwen3.__init__) to e4m3 with a
    per-output-channel scale (amax/448 over the in-features axis);
  * activations quantized per-token (per-row) at GEMM time with the FUSED
    ``sgl_per_token_quant_fp8`` kernel (one pass bf16 -> fp8 + scale);
  * ``torch._scaled_mm`` does the fp8 x fp8 -> bf16 matmul with both scales.

The fused activation quant is load-bearing: a naive fp32 amax+divide+cast quant
(probe v1) made fp8 SLOWER than bf16 (0.4x); the fused single-pass kernel
(probe v2) is what turns the raw 1.3-1.8x GEMM win into a net 1.1-1.3x. When
several GEMMs share one input (q/k/v off the input norm), quantize that input
ONCE and feed all of them, so the quant cost is amortized.

Every op is device-side (fused quant kernel, scaled_mm) with NO host sync, so
the whole sequence is CUDA-graph capturable — required because the prefill path
replays a captured graph.

Numerics: rowwise dynamic fp8 is the faithful class the teacher-forced top-1
gate (>=98%) accepts for a 4B model; correctness is proven by the gate, never
by this module. The bf16 path stays the default and the correctness reference;
fp8 is opt-in behind ENGINETAILOR_PREFILL_GEMM=fp8.
"""

from __future__ import annotations

import importlib
import os
import sys

import torch

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0

try:
    import sgl_kernel
    _HAS_SGL = True
except ImportError:  # fused quant unavailable -> fall back to the torch quant
    _HAS_SGL = False


# --------------------------------------------------------------------------- #
# DeepGEMM dense fp8 backend for BATCHED prefill (default-on under fp8)
# --------------------------------------------------------------------------- #
# Under ENGINETAILOR_PREFILL_GEMM=fp8, the *batched* path defaults to NVIDIA DeepGEMM
# block-scaled fp8 (`fp8_gemm_nt`: 1×128 act / 128×128 weight, UE8M0 on SM100).
# Measured WIN (2026-07-21): B16×512 38.94→33.68 ms (−13.5%). B=1 + lm_head keep
# the accepted rowwise `sgl_per_token_quant_fp8` + `torch._scaled_mm` (UE8M0 is
# too coarse for short B=1 stage-1). Kill switch: ENGINETAILOR_FP8_GEMM=rowwise|scaled_mm|0.
#
# Weight prep happens once in Qwen3.__init__ as a parallel block-scaled copy
# (~+4 GB); act quant uses SGL's fused group-128 kernel (TMA-aligned UE8M0).
# Falls back to rowwise if DeepGEMM is absent.
_DG = None  # None = not yet probed; False = unavailable; (deep_gemm, quant_fn) = loaded


def deepgemm_fp8_prerequisites_available() -> bool:
    """Read-only probe for the exact DeepGEMM FP8 closure used below.

    This deliberately does not call :func:`_load_dg`: capability observation
    must not bind or poison the process-global ``_DG`` cache.  Merely importing
    ``deep_gemm`` is insufficient because the FP8 path also needs its weight
    conversion helper and SGLang's group-128 activation quantizer.
    """
    try:
        deepgemm = importlib.import_module("deep_gemm")
        math_helpers = importlib.import_module("deep_gemm.utils.math")
        fp8_kernel = importlib.import_module(
            "sglang.srt.layers.quantization.fp8_kernel"
        )
    except Exception:  # noqa: BLE001 - an incomplete optional stack is absent
        return False
    return all(
        callable(symbol)
        for symbol in (
            getattr(deepgemm, "fp8_gemm_nt", None),
            getattr(deepgemm, "transform_sf_into_required_layout", None),
            getattr(
                deepgemm,
                "get_mn_major_tma_aligned_packed_ue8m0_tensor",
                None,
            ),
            getattr(math_helpers, "per_block_cast_to_fp8", None),
            getattr(fp8_kernel, "sglang_per_token_group_quant_fp8", None),
        )
    )


def _dg_requested() -> bool:
    # Default ON (empty / auto / deepgemm). Kill: rowwise|scaled_mm|0|off|false|no.
    v = os.environ.get("ENGINETAILOR_FP8_GEMM", "deepgemm").strip().lower()
    if v in ("0", "off", "false", "no", "rowwise", "scaled_mm", "smm", "torch"):
        return False
    return v in ("", "auto", "deepgemm", "dg", "1", "on", "true", "yes")


def _load_dg(*, requested: bool | None = None, strict: bool | None = None):
    """Lazily import DeepGEMM + the SGL fused group-128 quant. Returns
    ``(deep_gemm, sglang_per_token_group_quant_fp8)`` or ``False``."""
    global _DG
    if requested is None:
        requested = _dg_requested()
    if not requested:
        # Do not poison the process-global import cache merely because one
        # legacy/plan-bound engine selected rowwise GEMM.
        return False
    if _DG is not None:
        if _DG is False and strict:
            raise RuntimeError(
                "DeepGEMM was previously probed as unavailable in this process"
            )
        return _DG
    try:
        import deep_gemm  # noqa: PLC0415

        # graph-safe fused group-128 quant that emits DeepGEMM's required
        # column-major, TMA-aligned, UE8M0-packed scale layout in ONE kernel
        # (no separate transform_sf_into_required_layout at act time).
        from sglang.srt.layers.quantization.fp8_kernel import (  # noqa: PLC0415
            sglang_per_token_group_quant_fp8,
        )
        _DG = (deep_gemm, sglang_per_token_group_quant_fp8)
    except Exception as e:  # noqa: BLE001
        fail_closed = (
            os.environ.get("ENGINETAILOR_FP8_GEMM_STRICT") == "1"
            if strict is None
            else strict
        )
        if fail_closed:
            raise
        print(f"[enginetailor] ENGINETAILOR_FP8_GEMM=deepgemm requested but unavailable, "
              f"falling back to _scaled_mm: {type(e).__name__}: {e}",
              file=sys.stderr)
        _DG = False
    return _DG


def dg_available(
    *,
    requested: bool | None = None,
    strict: bool | None = None,
) -> bool:
    """True iff DeepGEMM fp8 is selected (default under fp8; kill via
    ``ENGINETAILOR_FP8_GEMM=rowwise``) AND importable. Scoped to BATCHED prefill only —
    B=1 / lm_head stay on accepted rowwise ``_scaled_mm`` (UE8M0 coarseness
    flips short B=1 stage-1 below 98%; see RESULT.md)."""
    return bool(_load_dg(requested=requested, strict=strict))


# DeepGEMM's block-scaled path builds a PARALLEL fp8 copy of every projection
# weight in ``__init__`` (~+4 GB for a 2-4B model), held ALONGSIDE the bf16
# weights. On a large card (SM100, ~180 GB free) that is "well within" budget;
# on an 8 GB-class card it is a footgun — the copy can exhaust VRAM and thrash.
# ``dg_available()` already forces rowwise when ``deep_gemm`` is *unimportable*
# (import-first in ``_load_dg``). This adds the second guard the 8 GB board
# needs: refuse the +4 GB weight-prep — and fall back to the no-extra-weights
# rowwise ``_scaled_mm`` path — when free VRAM is below a safe threshold, EVEN
# IF ``deep_gemm`` is importable. Threshold is env-tunable and defaults high
# enough (12 GB) that SM100/SM90 keep DeepGEMM (no regression) while every
# 8 GB-class box downgrades to rowwise. Runs once at load, off the
# graph-captured prefill path, so there is no host sync on the hot path.
_DG_VRAM_WARNED = False


def dg_weightprep_allowed(
    device=None,
    *,
    requested: bool | None = None,
    min_free_gb: float | None = None,
    strict: bool | None = None,
) -> bool:
    """True iff the DeepGEMM +4 GB block-scaled weight-prep is BOTH selected/
    importable (``dg_available()``) AND safe to allocate given free VRAM.

    Guards the 8 GB-class footgun: ``ENGINETAILOR_FP8_DG_MIN_FREE_GB`` (default 12.0) is
    the minimum free VRAM required to build the parallel fp8 weight copy. Below
    it we log once and return False so the caller keeps the rowwise
    ``_scaled_mm`` path (no extra weights). ``ENGINETAILOR_FP8_DG_MIN_FREE_GB=0`` opts
    out of the VRAM guard entirely (import guard still applies)."""
    global _DG_VRAM_WARNED
    if not dg_available(requested=requested, strict=strict):
        return False
    dev = device
    if isinstance(dev, str) and dev == "cpu":
        return False
    if not torch.cuda.is_available():
        return False
    if min_free_gb is None:
        try:
            min_free_gb = float(os.environ.get("ENGINETAILOR_FP8_DG_MIN_FREE_GB", "12.0"))
        except ValueError:
            min_free_gb = 12.0
    if min_free_gb <= 0.0:
        return True
    idx = dev.index if isinstance(dev, torch.device) and dev.index is not None else None
    free, _total = torch.cuda.mem_get_info(idx)
    free_gb = free / 1e9
    if free_gb < min_free_gb:
        if not _DG_VRAM_WARNED:
            print(
                f"[enginetailor] DeepGEMM fp8 weight-prep skipped: free VRAM "
                f"{free_gb:.1f} GB < ENGINETAILOR_FP8_DG_MIN_FREE_GB={min_free_gb:.1f} GB "
                f"(the +4 GB block-scaled copy would thrash an 8 GB-class card); "
                f"falling back to rowwise _scaled_mm (no extra weights).",
                file=sys.stderr,
            )
            _DG_VRAM_WARNED = True
        return False
    return True


try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # CPU smoke/import portability
    triton = None
    tl = None
    _HAS_TRITON = False


# Keep the optional-backend interface stable even when Triton is absent. Tests
# and capability binding can replace/probe these names without importing a
# second compatibility module; execution remains guarded by ``_HAS_TRITON``.
_per_token_quant_fp8_kernel = None
_swiglu_quant_kernel = None


if _HAS_TRITON:
    @triton.jit
    def _per_token_quant_fp8_kernel(x_ptr, xq_ptr, xs_ptr, K: tl.constexpr,
                                    BLOCK_K: tl.constexpr):
        """One-pass rowwise (per-token) fp8 quant: bf16 (M,K) -> e4m3 (M,K) +
        (M,1) f32 scale. Bit-class-identical to the torch amax/divide/cast
        fallback in ``quantize_act``.

        VERDICT (ENABLE / task prefill-fp8-triton-fused-act-quant, C6): on the
        8 GB RTX 5070 fp8-mask board ``sgl_kernel`` is absent, so ``quantize_act``
        took the torch amax/divide/cast fallback (C4 kineto: +30 ms, ~6% of the
        486 ms fp8 prefill wall). This Triton kernel replaces it: op-level 39.7x
        (0.717->0.018 ms @M=4096,K=2048), clean e2e PP@4k 8833->9112 t/s (~+3.2%;
        ≥5% WIN not reproducible under 8GB PP noise); GATE PASS stage-1 126/128 ==
        torch tip; bit-exact (scale + fp8 bits) at board K=hidden=2048. Routed
        default-on when ``_HAS_TRITON and x.is_cuda and not _HAS_SGL``; kill via
        ``ENGINETAILOR_FP8_ACT_QUANT=torch``. Reopen/replace if sgl-kernel or NVRTC (C2)
        later lands the fused per_token_quant_fp8 kernel — then compare against it.

        Load bf16 -> f32, row amax over |x|, clamp AMAX (not the scale) to 1e-12,
        scale = amax/448, xq = (x/scale) cast to e4m3 with explicit rtne to match
        torch. One program per row, single BLOCK_K tile (mirrors
        ``_swiglu_quant_kernel``). All device-side, no host sync -> graph-capturable.
        """
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(x_ptr + row * K + offs, mask=mask, other=0.0).to(tl.float32)
        abs_x = tl.abs(x)
        amax = tl.max(tl.where(mask, abs_x, 0.0), axis=0)
        amax = tl.maximum(amax, 1.0e-12)
        scale = amax / 448.0
        tl.store(xs_ptr + row, scale)
        tl.store(xq_ptr + row * K + offs,
                 (x / scale).to(tl.float8e4nv, fp_downcast_rounding="rtne"),
                 mask=mask)


    @triton.jit
    def _swiglu_quant_kernel(gate_up, xq, xs, K: tl.constexpr, BLOCK_K: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        base = row * (K * 2)
        gate = tl.load(gate_up + base + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gate_up + base + K + offs, mask=mask, other=0.0).to(tl.float32)
        # Match the existing two-kernel path: FlashInfer SwiGLU materializes a
        # bf16 activation, and SGL's rowwise quant kernel reads that bf16 tensor.
        y = ((gate * tl.sigmoid(gate)) * up).to(tl.bfloat16).to(tl.float32)
        abs_y = tl.abs(y)
        amax = tl.max(tl.where(mask, abs_y, 0.0), axis=0)
        scale = tl.maximum(amax / 448.0, 1.0e-12)
        tl.store(xs + row, scale)
        tl.store(xq + row * K + offs, y / scale, mask=mask)


def act_quant_backend_available(backend: str) -> bool:
    """Whether an explicitly planned rowwise activation quantizer can execute."""
    if backend == "sgl":
        return _HAS_SGL
    if backend == "triton":
        return _HAS_TRITON
    return backend == "torch"


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _dg_quantize_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(N,K) bf16 -> DeepGEMM block-scaled fp8 weight. Done ONCE at init.

    ``per_block_cast_to_fp8`` gives (N,K) e4m3 + a (N/128, K/128) UE8M0 block
    scale; ``transform_sf_into_required_layout`` re-tiles that scale into the
    exact layout ``fp8_gemm_nt``'s B operand expects (recipe (1,128,128),
    is_sfa=False)."""
    dg, _ = _load_dg(requested=True, strict=True)
    from deep_gemm.utils.math import per_block_cast_to_fp8  # noqa: PLC0415

    w = w.contiguous()
    N, K = w.shape
    bq, bsf = per_block_cast_to_fp8(w, use_ue8m0=True)
    bsf = dg.transform_sf_into_required_layout(
        bsf, mn=N, k=K, recipe=(1, 128, 128), is_sfa=False)
    return bq, bsf


def _dg_quantize_act(x: torch.Tensor, fuse_silu_and_mul: bool = False):
    """(M,K) bf16 -> DeepGEMM group-128 fp8 activation + ready-to-use scale.

    Uses the fused SGL kernel that writes DeepGEMM's column-major/TMA-aligned/
    UE8M0-packed scale in one device pass (graph-capturable, no host sync). When
    ``fuse_silu_and_mul`` the input is a concatenated [gate|up] of width 2K and
    the kernel folds ``silu(gate)*up`` into the same pass (down_proj prelude)."""
    _, gquant = _load_dg(requested=True, strict=True)
    return gquant(x, group_size=128, column_major_scales=True,
                  scale_tma_aligned=True, scale_ue8m0=True,
                  fuse_silu_and_mul=fuse_silu_and_mul)


def _dg_mm(a, wq: torch.Tensor, w_scale: torch.Tensor,
           out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """DeepGEMM fp8 x fp8 -> bf16. ``a`` is the (aq, asf) act pair from
    ``_dg_quantize_act``; ``(wq, w_scale)`` the weight pair from
    ``_dg_quantize_weight``. Allocates the (M,N) output the kernel writes."""
    dg, _ = _load_dg(requested=True, strict=True)
    aq = a[0]
    out = torch.empty((aq.shape[0], wq.shape[0]), dtype=out_dtype, device=aq.device)
    dg.fp8_gemm_nt(a, (wq, w_scale), out)
    return out


# ---- public DeepGEMM API (used only by the batched prefill path) ---------- #
def dg_quantize_weight(w: torch.Tensor):
    """(N,K) bf16 -> DeepGEMM block-scaled fp8 weight pair (bq, bsf). Init-time."""
    return _dg_quantize_weight(w)


def dg_quantize_act(x: torch.Tensor):
    """(M,K) bf16 -> DeepGEMM group-128 fp8 act pair (aq, asf). Share across the
    q/k/v GEMMs off one attn-input norm, like the rowwise ``quantize_act``."""
    return _dg_quantize_act(x)


def dg_mm_prequant(a, wq: torch.Tensor, w_scale: torch.Tensor,
                   out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """DeepGEMM fp8 GEMM with a PRE-quantized act pair ``a=(aq, asf)``."""
    return _dg_mm(a, wq, w_scale, out_dtype)


def dg_linear(x: torch.Tensor, wq: torch.Tensor, w_scale: torch.Tensor,
              out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """One-shot DeepGEMM fp8 linear (group-128 quant + fp8_gemm_nt)."""
    return _dg_mm(_dg_quantize_act(x), wq, w_scale, out_dtype)


def dg_swiglu_quant_act(gate_up: torch.Tensor):
    """Fused SwiGLU + DeepGEMM group-128 fp8 act quant for the batched down_proj
    prelude: SGL's group-128 kernel folds ``silu(gate)*up`` into the same pass
    and emits the DeepGEMM-ready scale directly (the fp8 twin of the Triton
    ``swiglu_quant_act``)."""
    return _dg_quantize_act(gate_up, fuse_silu_and_mul=True)


def quantize_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(N,K) bf16 weight -> (N,K) e4m3 weight + (1,N) f32 per-channel scale.

    Per-output-channel (per-row of the HF (out,in) weight) amax scaling. The
    scale is returned shaped (1,N) so it drops straight into ``_scaled_mm``'s
    ``scale_b`` for the ``w.t()`` (K,N) column-major operand.
    """
    amax = w.abs().to(torch.float32).amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = amax / FP8_MAX
    wq = (w.to(torch.float32) / scale).to(FP8_DTYPE)
    return wq.contiguous(), scale.reshape(1, -1).contiguous()


def quantize_act(
    x: torch.Tensor,
    *,
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(M,K) bf16 activation -> (M,K) e4m3 + (M,1) f32 per-token scale.

    Backend order (CUDA): fused ``sgl_per_token_quant_fp8`` if sgl-kernel is
    present; else a one-pass Triton per-token quant (``_per_token_quant_fp8_kernel``,
    bit-class-identical to the torch fallback, graph-capturable, no host sync);
    else a plain torch amax/divide/cast (slower, kept for CPU/import portability).
    ``ENGINETAILOR_FP8_ACT_QUANT=torch`` forces the fallback (A/B kill switch); ``=sgl``/
    ``=triton`` pin a backend. Call ONCE per shared input and reuse ``(xq, xs)``
    across every GEMM that consumes it (q/k/v share the attn input norm output).
    """
    M, K = x.shape
    plan_bound = backend is not None
    selected = (
        os.environ.get("ENGINETAILOR_FP8_ACT_QUANT", "auto").strip().lower()
        if backend is None
        else backend
    )
    force_torch = selected in ("torch", "fallback", "0", "off")
    if plan_bound and selected == "sgl" and (not _HAS_SGL or not x.is_cuda):
        raise RuntimeError(
            "execution plan binds fp8 activation quantization to sgl-kernel, "
            "but that backend is unavailable for this tensor"
        )
    if plan_bound and selected == "triton" and (
        not _HAS_TRITON or not x.is_cuda
    ):
        raise RuntimeError(
            "execution plan binds fp8 activation quantization to Triton, "
            "but that backend is unavailable for this tensor"
        )
    if plan_bound and selected not in {"sgl", "triton", "torch"}:
        raise ValueError(f"invalid plan-bound fp8 activation backend {selected!r}")
    if not force_torch and _HAS_SGL and x.is_cuda and selected != "triton":
        xq = torch.empty((M, K), dtype=FP8_DTYPE, device=x.device)
        xs = torch.empty((M, 1), dtype=torch.float32, device=x.device)
        sgl_kernel.sgl_per_token_quant_fp8(x, xq, xs)
        return xq, xs
    if not force_torch and _HAS_TRITON and x.is_cuda and selected != "sgl":
        if not x.is_contiguous():
            x = x.contiguous()
        xq = torch.empty((M, K), dtype=FP8_DTYPE, device=x.device)
        xs = torch.empty((M, 1), dtype=torch.float32, device=x.device)
        _per_token_quant_fp8_kernel[(M,)](
            x, xq, xs, K, BLOCK_K=_next_power_of_2(K), num_warps=4
        )
        return xq, xs
    amax = x.abs().to(torch.float32).amax(dim=1, keepdim=True).clamp_min(1e-12)
    xs = amax / FP8_MAX
    xq = (x.to(torch.float32) / xs).to(FP8_DTYPE)
    return xq, xs


def mm_prequant(xq: torch.Tensor, xs: torch.Tensor,
                wq: torch.Tensor, w_scale: torch.Tensor,
                out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """fp8 x fp8 -> bf16 with a PRE-quantized activation (xq, xs from
    ``quantize_act``). ``wq`` is (N,K) e4m3; ``wq.t()`` gives the (K,N)
    column-major operand ``_scaled_mm`` requires; ``w_scale`` is (1,N)."""
    return torch._scaled_mm(xq, wq.t(), scale_a=xs, scale_b=w_scale,
                            out_dtype=out_dtype)


def linear_fp8(x: torch.Tensor, wq: torch.Tensor, w_scale: torch.Tensor,
               out_dtype: torch.dtype = torch.bfloat16, *,
               act_quant_backend: str | None = None) -> torch.Tensor:
    """One-shot fp8 linear (quantize activation + matmul). For GEMMs whose input
    is not shared with another GEMM."""
    xq, xs = quantize_act(x, backend=act_quant_backend)
    return mm_prequant(xq, xs, wq, w_scale, out_dtype)


def swiglu_quant_act(
    gate_up: torch.Tensor,
    *,
    act_quant_backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SwiGLU + rowwise fp8 activation quant for prefill MLP down.

    VERDICT (MERGED / task qwen3-4b-sm100-fp8-epilogue-numerics): the original
    B=1 + batched wiring won latency but failed gate 125/128. The accepted
    repair keeps this helper only on batched fp8 prefill, where it replaces
    ``silu_and_mul(gate_up)`` plus ``sgl_per_token_quant_fp8(h)`` with one
    Triton pass that computes ``silu(gate) * up``, row amax, fp8 cast, and row
    scale. E2E gate PASS: fp8 127/128 and default bf16 127/128. Same-session
    B16x512 fp8 improved 44.709 -> 41.913 ms (-6.3%). Keep the fallback so
    import and CPU smoke remain valid; only the CUDA/Triton path is optimized.
    """
    M, two_k = gate_up.shape
    if two_k % 2 != 0:
        raise ValueError(f"expected concatenated [gate|up], got shape {tuple(gate_up.shape)}")
    K = two_k // 2
    if (
        act_quant_backend is not None
        and act_quant_backend not in {"sgl", "triton", "torch"}
    ):
        raise ValueError(
            f"invalid plan-bound fp8 activation backend {act_quant_backend!r}"
        )
    use_fused_triton = act_quant_backend in (None, "triton")
    if use_fused_triton and _HAS_TRITON and gate_up.is_cuda:
        xq = torch.empty((M, K), dtype=FP8_DTYPE, device=gate_up.device)
        xs = torch.empty((M, 1), dtype=torch.float32, device=gate_up.device)
        _swiglu_quant_kernel[(M,)](
            gate_up, xq, xs, K, BLOCK_K=_next_power_of_2(K), num_warps=4
        )
        return xq, xs
    if act_quant_backend == "triton":
        raise RuntimeError(
            "execution plan binds fp8 activation quantization to Triton, "
            "but that backend is unavailable for this tensor"
        )
    gate, up = gate_up.chunk(2, dim=-1)
    return quantize_act(
        torch.nn.functional.silu(gate) * up,
        backend=act_quant_backend,
    )


# --------------------------------------------------------------------------- #
# Llama B=16 continuous-batch DECODE gate/up + down fp8 GEMM path
#   (env-gated default-OFF — task llama31-sm100-serve-fp8-gate-probe, backlog LS11)
# --------------------------------------------------------------------------- #
# Evidence (runs/llama31-sm100-serve-postattn-scoreboard + .../serve-struct-gap-probe):
# the served B=16 decode step is GEMM-dominated (gate_up 1.334 + down 0.776 =
# ~2.11 ms/step, 49.5% of the post-attention step); GEMM is δ≈0 identical
# cuBLAS nvjet vs SGLang and MEMORY-bound (reads ~the weights every token). gate/up
# and down are the two largest weight loads. Rowwise dynamic fp8 (per-output-
# channel weight scale, per-token act scale, torch._scaled_mm) ~halves their
# weight-load traffic. Scoped to gate/up + down ONLY — qkv/o_proj/lm_head and k/v
# stay bf16 (small or accuracy-sensitive).
#
# REUSE: the accepted rowwise helpers above (quantize_weight / quantize_act /
# mm_prequant) — the SAME faithful class the teacher-forced gate accepts (rowwise
# fp32-scale kept stage-1 99.2% at small M where UE8M0 block-scaling flipped to
# 96.9%, recipe blockscaled-fp8-scope-by-M). DeepGEMM/UE8M0 is deliberately NOT
# used here (coarser mantissa; the B=16 decode M=16 is a small-M regime).
#
# RAZOR (recipe fp8-b1-stage1-razor-rejects-faithful-fusion): that ANTI is a B=1
# SINGLE-prefill-KV amplifier (one perturbed prefill K feeds ALL teacher-forced
# steps). The batched decode path has each row's KV feeding only its own short
# decode, and this change is MLP-only (does not touch q/k rotation or the KV
# write) — so the amplifier is absent (recipe's own "batched" note). Must still
# be qualified fresh: the acceptance is the focused B=16 fp8-vs-bf16 teacher-
# forced top-1 >=98% (RESULT.md sets the ENABLE|STOP verdict).
#
# Weights are quantized LAZILY on first use and cached here (id-keyed) — NEVER in
# Llama.__init__ (a frozen root). The cache is populated during the decode
# graph's eager warmup, so capture sees only fp8 GEMMs (no weight alloc under
# capture). Kill switch ENGINETAILOR_LLAMA_DECODE_GEMM_FP8 (default OFF) => the caller
# keeps its byte-identical bf16 ``linear`` MLP.
_LLAMA_DECODE_FP8_WCACHE: dict = {}   # id(bf16 weight) -> rowwise (wq e4m3 (N,K), scale (1,N))
_LLAMA_DECODE_DG_WCACHE: dict = {}    # id(bf16 weight) -> DeepGEMM block-scaled (bq, bsf)


def llama_decode_gemm_fp8_enabled() -> bool:
    """Kill switch ``ENGINETAILOR_LLAMA_DECODE_GEMM_FP8``. **DEFAULT ON** (WIN, backlog
    LS15 / task llama31-sm100-serve-fp8-decode-impl): the served Llama B=16
    continuous-batch decode gate/up + down GEMMs run the improved DeepGEMM
    block-scaled fp8 path — +7.24% pooled VibeSys c16 (pair1 +7.44% / pair2
    +5.82%, opposite-order same-session, 0 failed) at faithful B=16 top-1 98.71%
    (+18-tok margin). **Byte-identical bf16 rollback:**
    ``ENGINETAILOR_LLAMA_DECODE_GEMM_FP8=0`` (or off/false/no) => the exact prior bf16
    ``linear`` decode MLP. Read ONCE per ``forward_static_batched`` call so it
    bakes into the captured decode graph. NB: only ``forward_static_batched``
    consumes this; ``forward`` / ``forward_fast`` / the gate stay bf16 unchanged."""
    v = os.environ.get("ENGINETAILOR_LLAMA_DECODE_GEMM_FP8", "1").strip().lower()
    return v not in ("0", "off", "false", "no")


def _llama_decode_fp8_backend() -> str:
    """Which fp8 GEMM kernel the (already-enabled) decode MLP uses.

    ``ENGINETAILOR_LLAMA_DECODE_FP8_BACKEND`` = ``deepgemm`` (default) | ``rowwise``.
    Default picks the improved DeepGEMM block-scaled path when DeepGEMM is
    importable (task llama31-sm100-serve-fp8-decode-impl: at decode M=16 the
    rowwise ``_scaled_mm`` reclaims only ~0.21 ms/step of the ~2.11 ms bf16
    gate/up+down; DeepGEMM's TMA/UE8M0 block-scaled kernel reclaims ~0.35 ms/step
    — a +63% larger GEMM saving). Falls back to the accepted rowwise path when
    DeepGEMM is absent, so import portability / CPU smoke is preserved. Read ONCE
    per call (baked into the captured graph)."""
    v = os.environ.get("ENGINETAILOR_LLAMA_DECODE_FP8_BACKEND", "deepgemm").strip().lower()
    if v in ("rowwise", "scaled_mm", "smm", "torch"):
        return "rowwise"
    if v in ("deepgemm", "dg", "blockscale", "block-scale", "", "auto"):
        return "deepgemm" if dg_available() else "rowwise"
    return "deepgemm" if dg_available() else "rowwise"


def _cached_fp8_weight(w: torch.Tensor):
    """Lazily rowwise-quantize a bf16 weight (N,K) -> (e4m3 (N,K), f32 scale
    (1,N)) and cache it by tensor identity. Idempotent: after the first
    (eager-warmup) call it is a dict hit, so no allocation happens under CUDA
    graph capture."""
    key = id(w)
    hit = _LLAMA_DECODE_FP8_WCACHE.get(key)
    if hit is None:
        hit = quantize_weight(w)
        _LLAMA_DECODE_FP8_WCACHE[key] = hit
    return hit


def _cached_dg_weight(w: torch.Tensor):
    """Lazily DeepGEMM-block-scale-quantize a bf16 weight (N,K) -> (bq e4m3 (N,K),
    bsf UE8M0 packed scale) and cache it by tensor identity. Same lazy/eager-
    warmup contract as ``_cached_fp8_weight`` — the first call (eager warmup)
    builds + caches the fp8 weight; capture sees only a dict hit, so no weight
    allocation happens under CUDA graph capture."""
    key = id(w)
    hit = _LLAMA_DECODE_DG_WCACHE.get(key)
    if hit is None:
        hit = dg_quantize_weight(w)
        _LLAMA_DECODE_DG_WCACHE[key] = hit
    return hit


def _llama_decode_swiglu(gate_up, fuse_silu: bool):
    """Select the retained Llama decode SwiGLU variant.

    VERDICT: ``flashinfer.silu_and_mul`` is REJECTED and default-OFF: archived
    focused B=16 teacher forcing scored 97.93% top-1, below the 98% floor.
    ``fuse_silu=False`` is the shipped path and preserves the exact existing
    BF16 ``F.silu(gate) * up`` operations.  The reject remains runnable only
    through the explicit LS18R component selector.
    """
    if fuse_silu:
        from .nongemm_fusion import rejected_silu_and_mul

        return rejected_silu_and_mul(gate_up)
    gate, up = gate_up.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


def _llama_decode_mlp_fp8_rowwise(
    x, gate_up_w, down_w, fuse_silu: bool = False
):
    """The LS11 accepted rowwise path (per-token act quant + ``_scaled_mm``),
    byte-identical to backlog LS11. Kept as the DeepGEMM-absent fallback and the
    A/B reference (``ENGINETAILOR_LLAMA_DECODE_FP8_BACKEND=rowwise``)."""
    gu_wq, gu_s = _cached_fp8_weight(gate_up_w)
    dn_wq, dn_s = _cached_fp8_weight(down_w)
    gate_up = linear_fp8(x, gu_wq, gu_s)              # per-token quant + scaled_mm
    h_act = _llama_decode_swiglu(gate_up, fuse_silu)
    return linear_fp8(h_act, dn_wq, dn_s)


def _llama_decode_mlp_fp8_deepgemm(
    x, gate_up_w, down_w, fuse_silu: bool = False
):
    """VERDICT (WIN, served default-ON via ``llama_decode_gemm_fp8_enabled``):
    the DeepGEMM block-scaled fp8 gate/up + down for the Llama B=16
    continuous-batch decode MLP.

    Same contract as the rowwise path — ``x`` is the post-attention-norm
    activation (B, hidden), returns the down_proj output (B, hidden) that EXACTLY
    replaces the bf16 ``linear(silu(gate)*up, down_w)``. The two projection GEMMs
    run DeepGEMM ``fp8_gemm_nt`` (group-128 UE8M0 act quant + 128×128 block-scaled
    weight); the SwiGLU ``silu(gate)*up`` stays bf16, so OFF vs ON differ ONLY by
    the two GEMM kernels' bitwidth+scale-granularity (no attention/RoPE/KV/SwiGLU
    change). Weights are block-scaled + cached LAZILY (``_cached_dg_weight``)
    during the decode graph's eager warmup; the act quant + GEMM are all device-
    side (no host sync), so the whole path is CUDA-graph capturable — the same
    accepted mechanism the batched fp8 prefill already replays under graph.

    Faithfulness note: DeepGEMM's UE8M0 block scale is COARSER than rowwise's
    per-token/per-channel fp32 scale (recipe blockscaled-fp8-scope-by-M flagged
    it razor-prone at short M). The batched B=16 decode has each row's KV feeding
    only its own short decode (the B=1 single-KV-feeds-all-steps amplifier is
    ABSENT), and this change is MLP-only — but the acceptance is a fresh focused
    B=16 fp8-vs-bf16 teacher-forced top-1 >=98% WITH margin (RESULT.md)."""
    gu_bq, gu_bsf = _cached_dg_weight(gate_up_w)
    dn_bq, dn_bsf = _cached_dg_weight(down_w)
    gate_up = dg_linear(x, gu_bq, gu_bsf)            # group-128 quant + fp8_gemm_nt
    h_act = _llama_decode_swiglu(gate_up, fuse_silu)
    return dg_linear(h_act, dn_bq, dn_bsf)


def llama_decode_mlp_fp8(x: torch.Tensor, gate_up_w: torch.Tensor,
                         down_w: torch.Tensor,
                         fuse_silu: bool = False,
                         backend: str | None = None) -> torch.Tensor:
    """Env-gated fp8 gate/up + down for the Llama B=16 continuous-batch decode
    MLP (served default-ON through ``llama_decode_gemm_fp8_enabled()``).

    Dispatches on ``_llama_decode_fp8_backend()``: the improved DeepGEMM block-
    scaled path (default when DeepGEMM is importable) or the accepted rowwise
    ``_scaled_mm`` path (fallback / A/B reference). Both keep the existing BF16
    SwiGLU unless the independently selectable, default-OFF LS18R reject is
    explicitly requested. Graph-capturable after an eager warmup (weights cached
    per backend)."""
    selected_backend = _llama_decode_fp8_backend() if backend is None else backend
    if selected_backend not in {"deepgemm", "rowwise"}:
        raise ValueError(f"unsupported Llama FP8 backend {selected_backend!r}")
    if selected_backend == "rowwise":
        return _llama_decode_mlp_fp8_rowwise(
            x, gate_up_w, down_w, fuse_silu=fuse_silu
        )
    return _llama_decode_mlp_fp8_deepgemm(
        x, gate_up_w, down_w, fuse_silu=fuse_silu
    )
