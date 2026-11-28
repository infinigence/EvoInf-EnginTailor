"""Qwen3 -- a real decoder LLM, wired from the ops you already benchmarked.

This is the payoff of the op library: the exact same `rmsnorm` and `rope`
reference implementations from ops/ are what run here, and attention is the
`sdpa` path. Reading this file, you can see a whole transformer with nothing
hidden -- embeddings, 36 identical decoder layers, a final norm, and the LM head.

Qwen3 vs a vanilla Llama-style decoder, the two things to notice:
  1. **q/k norm**: Qwen3 RMSNorms each attention head (over head_dim) *after*
     the q/k projections and *before* RoPE. (See `q_norm`/`k_norm` below.)
  2. **GQA**: 32 query heads share 8 key/value heads, so we repeat each kv head
     4x before attention. Fewer KV heads = a smaller KV cache = faster decode.

Per layer, the residual stream is the standard:
    h = h + attn(rmsnorm(h))
    h = h + mlp(rmsnorm(h))
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from enginetailor.backends import attention as attn_backends
from enginetailor.backends import (
    attn_backend_from_env,
    gemm_backend_from_env,
    mlp_backend_from_env,
    norm_backend_from_env,
    prefill_gemm_backend_from_env,
    qk_backend_from_env,
    rope_backend_from_env,
)
from enginetailor.backends import fp8_gemm as fp8_backends
from enginetailor.backends import gemm as gemm_backends
from enginetailor.backends import mlp as mlp_backends
from enginetailor.backends import norm as norm_backends
from enginetailor.backends import rope as rope_backends

try:
    # Source-fused dense gate_up->SwiGLU epilogue (patched DeepGEMM headers).
    from enginetailor.backends import dg_swiglu
except Exception:  # pragma: no cover - optional, CPU/reference path never needs it
    dg_swiglu = None
try:
    # Fused (residual-add) RMSNorm + group-128 UE8M0 fp8 quant for the fp8
    # DeepGEMM batched-prefill folds (task qwen3-4b-sm100-fp8-quant-fuse).
    from enginetailor.backends import fused_add_rmsnorm_quant as fused_norm_quant
except Exception:  # pragma: no cover - optional; fp8 path falls back to two kernels
    fused_norm_quant = None
from enginetailor.ops.rmsnorm import reference as rmsnorm
from enginetailor.ops.rope import reference as _rope_reference

try:
    import flashinfer  # fused rmsnorm kernel for the graph (decode) path
    import flashinfer.activation  # fused SwiGLU (silu_and_mul) for batched prefill

    _HAS_FLASHINFER = True
except ImportError:  # reference/eager path never needs it
    _HAS_FLASHINFER = False

try:
    __import__("sgl_kernel")  # fused qk-norm+RoPE for the graph (decode) path

    _HAS_SGL = True
except ImportError:  # reference/eager path never needs it
    _HAS_SGL = False

try:
    from enginetailor.backends import sgl_jit_ops

    _HAS_SGLANG_JIT = True
except (ImportError, RuntimeError):  # falls back to existing FlashInfer kernels
    _HAS_SGLANG_JIT = False

try:
    # Repo-vendored single kernel that fuses q/k RMSNorm + RoPE + KV-store
    # (TASK qwen3-4b-sm100-bf16-qknorm-rope-store-fuse). Compiled via SGLang's
    # load_jit over the vendored .cuh in enginetailor/kernels/qknorm_rope_store/.
    from enginetailor.backends import sgl_fused_qknorm_rope_store as sgl_jit_qk_fuse

    _HAS_SGL_QK_FUSE = _HAS_SGLANG_JIT
except ImportError:
    _HAS_SGL_QK_FUSE = False


def _bind_optional_plan_backend(
    model_plan,
    *,
    requested: bool,
    available: bool,
    name: str,
) -> bool:
    """Bind a residual backend without allowing a plan-aware silent fallback."""
    if model_plan is not None and requested and not available:
        raise RuntimeError(
            f"Qwen3 execution plan selects {name}, but its qualified backend "
            "is unavailable for this model"
        )
    return requested and available


def linear(x, w):
    # HF stores weights as (out_features, in_features); y = x @ W^T.
    return x @ w.t()


def apply_rope(q, cos, sin, k=None, positions=None, theta=None, backend="reference"):
    """RoPE entry point — the module-global the op profiler labels as ``rope``.

    Per-tensor form ``apply_rope(q, cos, sin)`` (``k is None``): the reference
    rotate_half rotation, exactly ``ops.rope.reference``. The ORACLE ``forward``
    calls only this form, so its rope behaviour is unchanged — and the
    teacher-forced gate still compares a graph rope against the reference rope.

    Fused form ``apply_rope(q, cos, sin, k=k, positions=p, theta=t, backend=...)``:
    rotates q AND k for one graph decode step. ``backend='flashinfer'`` launches a
    single fused flashinfer.rope kernel over all heads (collapsing the many tiny
    pointwise rope launches/token); ``'reference'`` applies the per-tensor
    reference to each. Returns ``(q_rot, k_rot)``. Routing the fused path through
    this same module global keeps the op profiler attributing its GPU kernels to
    the ``rope`` role, so the before/after share is measured honestly."""
    if k is None:
        return _rope_reference(q, cos, sin)
    return rope_backends.get(backend)(q, k, cos, sin, positions, theta)


def fused_rmsnorm(x, weight, eps):
    """Single-kernel RMSNorm for the decode graph path. flashinfer's kernel
    fuses the ~7 pointwise/reduction ops of `ops.rmsnorm.reference` into one
    launch (bit-exact vs the fp32 reference here: max_err 0.0 on SM100/bf16).
    Fewer kernels = fewer inter-launch gaps under a CUDA graph, where the win
    is super-linear. Normalizes over the last dim; head tensors (…, n, d) are
    flattened to (…*n, d) and restored so the (d,) weight broadcasts correctly."""
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    out = flashinfer.norm.rmsnorm(x2d, weight, eps)
    return out.reshape(orig_shape)


def fused_add_rmsnorm(delta, residual, weight, eps):
    """Fold the residual ADD into the RMSNorm — one kernel instead of two, so the
    launch-bound decode graph records 72 fewer add kernels/token (2/layer x 36).

    flashinfer.norm.fused_add_rmsnorm(input, residual, w, eps) mutates IN PLACE:
        residual := residual + input        (the new residual stream)
        input    := rmsnorm(residual) * w   (the normed projection input)
    so we pass the pre-projection `delta` as `input` and the running `residual`,
    and read the normed value back out of `delta`. Returns (normed, residual).

    Numerics (micro-tested on SM100/bf16, ops.rmsnorm.add_selftest): the residual
    written back is BIT-EXACT to the reference's `residual+delta` (bf16 add); the
    normed output is <=1 bf16 ULP off on ~22% of elements (the kernel reduces the
    fp32 sum instead of the bf16-rounded residual). Same faithful-under-top-1
    class as the merged plain rmsnorm — the residual stream stays bit-exact, so
    error does not accumulate across layers. Gated by teacher-forced top-1 >=98%."""
    flashinfer.norm.fused_add_rmsnorm(delta, residual, weight, eps)
    return delta, residual


def fused_add_rmsnorm_sgl(delta, residual, weight, eps):
    """SGLang JIT twin of `fused_add_rmsnorm` — same in-place contract, same
    faithful class, ~24% less time on the batched-prefill (N=B*T, hidden) shape.

    VERDICT (WIN, MERGED / task qwen3-4b-sm100-bf16-gemm-tail): bf16 batched
    prefill default. `sglang.jit_kernel.norm.fused_add_rmsnorm` mutates exactly
    like the FlashInfer one (residual := residual+input; input := rmsnorm(...)*w),
    so it is a drop-in. This is the largest NON-GEMM kernel left on the B16x512
    profile (2.55 ms of ~52 ms) now that the SGL qk/rope prelude and the DeepGEMM
    SwiGLU epilogue landed.

    Microbench (scratch/bench_add_rmsnorm_backends.py, M=8192 x hidden=2560,
    72 calls/prefill): flashinfer 0.03533 ms (3562 GB/s) vs sgl-jit 0.02850 ms
    (4416 GB/s) => -0.492 ms/prefill.

    NUMERICS — same faithful class, not a widening: against the fp32 reference
    BOTH backends land at out maxabs 3.125e-02 and residual maxabs **0.0**
    (bit-exact residual stream, so nothing accumulates across the 36 layers).
    The two kernels differ from each other only by that same <=1-ULP normed-output
    rounding. Restricted to the bf16 batched-prefill path: the fp8 board keeps
    the FlashInfer residual stack, which EXPERIENCE 2026-07-20 showed is load-
    bearing for fp8 stage-4 top-1 (reference-exact norms there cost 0.7pp).
    Falls back to FlashInfer when the JIT hidden_size is unsupported."""
    sgl_jit_ops.fused_add_rmsnorm(delta, residual, weight, eps)
    return delta, residual


def add_rmsnorm_ref(delta, residual, weight, eps):
    """Reference fallback for `fused_add_rmsnorm` when flashinfer is absent
    (e.g. CPU import). Two launches (add + norm); same math the eager `forward`
    residual stream uses. Returns (normed, new_residual)."""
    residual = residual + delta
    return rmsnorm(residual, weight, eps), residual


def fused_silu_mul(gate_up):
    """Fused SwiGLU activation: ``silu(gate) * up`` in ONE flashinfer kernel.

    `gate_up` is the concatenated ``[gate | up]`` projection (…, 2*intermediate);
    returns (…, intermediate) = ``silu(gate_up[..., :d]) * gate_up[..., d:]``,
    matching the `gate_up_w = cat([gate_proj, up_proj])` layout. Replaces the
    unfused `F.silu(gate) * up` — two large elementwise launches (~27% of
    batched-prefill GPU time on SM100) — with one kernel that reads gate_up once
    and writes the product once (roughly half the activation memory traffic).
    flashinfer computes SiLU in fp32 then multiplies, output bf16: same
    <=1-ULP faithful class as the fused norm, gated by teacher-forced top-1."""
    return flashinfer.activation.silu_and_mul(gate_up)


def silu_mul_ref(gate_up):
    """Reference SwiGLU activation (two launches) when flashinfer is absent."""
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def fused_qk_norm_rope_sgl(
    qkv,
    q_size,
    kv_size,
    n_heads,
    n_kv,
    head_dim,
    q_weight,
    k_weight,
    eps,
    theta,
    positions,
):
    """SGL fused Q/K RMSNorm + NeoX RoPE candidate for B=1 graph decode.

    VERDICT (KEPT / task qwen3-4b-sm100-layer-megakernel): this is the cheapest
    reuse-first layer-prelude fusion available on this box. It replaces the
    separate q_norm, k_norm, and fused q+k RoPE calls with
    ``sgl_kernel.fused_qk_norm_rope`` mutating the combined QKV tensor in place;
    V is copied through unchanged. Microprobe at the real Qwen3 decode shape
    matches the existing FlashInfer norm+RoPE composition within the same bf16
    ULP class (max_err 1.56e-2, V exact). Kept behind ``ENGINETAILOR_QK_BACKEND=sgl-fused``
    for e2e re-scoring; default remains the prior separate kernels.
    """
    import sgl_kernel

    sgl_kernel.fused_qk_norm_rope(
        qkv,
        n_heads,
        n_kv,
        n_kv,
        head_dim,
        eps,
        q_weight,
        k_weight,
        float(theta),
        True,
        positions.to(torch.int32),
        1.0,
        0.0,
        0.0,
        1.0,
    )
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    return (
        q.view(1, n_heads, head_dim),
        k.view(1, n_kv, head_dim),
        v.view(1, n_kv, head_dim),
    )


def fused_qk_norm_rope_sgl_batched(
    qkv,
    q_size,
    kv_size,
    n_heads,
    n_kv,
    head_dim,
    q_weight,
    k_weight,
    eps,
    theta,
    positions,
    B,
):
    """Batched SGL fused Q/K RMSNorm + NeoX RoPE for B>=2 static graph decode.

    VERDICT (task qwen3-4b-sm100-fair-distinct-v2): batched sibling of the merged
    B=1 ``fused_qk_norm_rope_sgl``. ``sgl_kernel.fused_qk_norm_rope`` treats dim 0
    of the combined QKV tensor as tokens, so a ``(B, q_size+2*kv_size)`` decode
    batch maps one row per sequence: q/k are per-head RMSNorm'd then NeoX-RoPE'd
    in place using each row's ``positions[b]``, v is copied through unchanged.
    Collapses the separate flashinfer q-norm + k-norm + rope launches (3 kernels)
    into one. Mutating ``qkv`` in place is graph-safe (it is a fresh per-layer
    GEMM output living in the capture pool, exactly like the B=1 path). Kept
    behind ``ENGINETAILOR_QK_BACKEND=sgl-fused`` on the batched path; default stays the
    separate flashinfer kernels.
    """
    import sgl_kernel

    sgl_kernel.fused_qk_norm_rope(
        qkv,
        n_heads,
        n_kv,
        n_kv,
        head_dim,
        eps,
        q_weight,
        k_weight,
        float(theta),
        True,
        positions.to(torch.int32),
        1.0,
        0.0,
        0.0,
        1.0,
    )
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    return (
        q.view(B, n_heads, head_dim),
        k.view(B, n_kv, head_dim),
        v.view(B, n_kv, head_dim),
    )


class Qwen3:
    def __init__(self, cfg, weights, device, *, model_plan=None):
        if model_plan is not None and getattr(model_plan, "kind", None) != "qwen3":
            raise ValueError("Qwen3 requires a qwen3 model plan")
        if model_plan is not None:
            flashinfer_choices = {
                model_plan.attention_backend,
                model_plan.norm_backend,
                model_plan.rope_backend,
                model_plan.mlp_backend,
                model_plan.prefill_mlp_backend,
            }
            if not _HAS_FLASHINFER and any(
                "flashinfer" in choice for choice in flashinfer_choices
            ):
                raise RuntimeError(
                    "Qwen3 execution plan selects FlashInfer, but it is unavailable"
                )
            if not _HAS_SGL and (
                model_plan.qk_backend == "sgl-fused"
                or model_plan.mlp_backend == "sgl-swiglu"
                or model_plan.prefill_mlp_backend == "sgl-swiglu"
            ):
                raise RuntimeError(
                    "Qwen3 execution plan selects sgl-kernel, but it is unavailable"
                )
            if (
                model_plan.fp8_act_quant_backend != "disabled"
                and not fp8_backends.act_quant_backend_available(
                    model_plan.fp8_act_quant_backend
                )
            ):
                raise RuntimeError(
                    "Qwen3 execution plan selects fp8 activation backend "
                    f"{model_plan.fp8_act_quant_backend!r}, but it is unavailable"
                )
            if model_plan.source_swiglu_enabled and dg_swiglu is None:
                raise RuntimeError(
                    "Qwen3 execution plan selects source-fused SwiGLU, "
                    "but its backend module is unavailable"
                )
            if model_plan.source_swiglu_enabled and dg_swiglu is not None:
                dg_swiglu.bind_impl(model_plan.source_swiglu_impl)
        self.model_plan = model_plan
        plan_options = getattr(model_plan, "options", None)
        if model_plan is not None and _HAS_SGLANG_JIT:
            jit_option_names = (
                "ENGINETAILOR_B1_FUSED_NORM_QUANT",
                "ENGINETAILOR_B1_QK_FUSE",
                "ENGINETAILOR_BP_FUSED_NORM_QUANT",
                "ENGINETAILOR_BP_SGL_ADD_NORM",
                "ENGINETAILOR_BP_SGL_QK_FUSE",
                "ENGINETAILOR_BP_SGL_QK_ROPE_STORE",
            )
            sgl_jit_ops.bind_plan_compatibility(
                require_jit_assets=any(
                    plan_options.enabled(name, False)
                    for name in jit_option_names
                )
            )
        self._fp8_act_quant_backend = (
            None
            if model_plan is None or model_plan.fp8_act_quant_backend == "disabled"
            else model_plan.fp8_act_quant_backend
        )
        self._source_swiglu_min_tokens = (
            model_plan.source_swiglu_min_tokens
            if model_plan is not None
            else 2048
        )
        self._source_swiglu_shape_fallback = (
            model_plan.source_swiglu_shape_fallback
            if model_plan is not None
            else True
        )

        def _runtime_value(name, default=""):
            if plan_options is not None:
                return plan_options.get(name, default)
            return os.environ.get(name, default)

        def _runtime_explicit(name):
            if plan_options is not None:
                return plan_options.explicit(name)
            return name in os.environ

        def _runtime_on(name, default):
            default_on = str(default).strip().lower() not in ("0", "false", "off", "no")
            if plan_options is not None:
                return plan_options.enabled(name, default_on)
            value = os.environ.get(name, str(default)).strip().lower()
            return value not in ("0", "false", "off", "no")

        self.w = weights
        self.device = device
        self.n_layers = cfg["num_hidden_layers"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = cfg.get("head_dim", cfg["hidden_size"] // self.n_heads)
        self.hidden_size = cfg["hidden_size"]
        self.intermediate_size = cfg["intermediate_size"]
        self.vocab_size = cfg["vocab_size"]
        self.eps = cfg["rms_norm_eps"]
        self.rep = self.n_heads // self.n_kv  # GQA repeat factor
        self.scale = self.head_dim**-0.5
        self.dtype = weights["model.embed_tokens.weight"].dtype
        # Task-side toggles (graph/batched only). Eager `forward` always uses
        # oracle rmsnorm + `_attn`. Default: fused flashinfer norm+add when
        # available (SM100 D1/D2 wins); override via ENGINETAILOR_NORM_BACKEND /
        # ENGINETAILOR_ATTN_BACKEND for A/B on the progress ladder.
        self.attn_backend = (
            model_plan.attention_backend
            if model_plan is not None
            else attn_backend_from_env("sdpa")
        )
        default_norm = "flashinfer" if _HAS_FLASHINFER else "reference"
        self.norm_backend = (
            model_plan.norm_backend
            if model_plan is not None
            else norm_backend_from_env(default_norm)
        )
        if self.norm_backend == "flashinfer" and _HAS_FLASHINFER:
            self._norm = fused_rmsnorm
            self._add_norm = fused_add_rmsnorm
        elif self.norm_backend == "torch_fused":
            self._norm = norm_backends.torch_fused
            self._add_norm = add_rmsnorm_ref
        else:
            self._norm = rmsnorm
            self._add_norm = add_rmsnorm_ref
        # RoPE backend (graph/batched decode only; oracle `forward` always uses the
        # per-tensor reference). Default to the fused flashinfer rope when available
        # — one kernel over all heads vs the ~dozen pointwise launches/token of the
        # reference — override via ENGINETAILOR_ROPE_BACKEND for A/B on the progress ladder.
        default_rope = "flashinfer" if _HAS_FLASHINFER else "reference"
        self.rope_backend = (
            model_plan.rope_backend
            if model_plan is not None
            else rope_backend_from_env(default_rope)
        )
        # QK-norm+RoPE fusion is the DECODE default on this target (SM100 vLLM
        # decode-gap). `sgl_kernel.fused_qk_norm_rope` collapses the separate
        # q-norm / k-norm / RoPE launches (and the strided qkv.split→view copy)
        # into one kernel; measured B=16 distinct decode 3.14→2.86 ms/step, and
        # it also helps B=1 (2.66→2.60) and B=64. It is per-token independent, so
        # the B=1 gate top-1 validates it for the batched path too. Only the two
        # decode paths (`forward_static`, `forward_static_batched`) read
        # `qk_backend`; `forward_prefill` never does (sgl-fused was rejected for
        # prefill: max_err 0.125). Needs the flashinfer RoPE default + sgl_kernel;
        # override with ENGINETAILOR_QK_BACKEND=separate.
        default_qk = (
            "sgl-fused"
            if (_HAS_SGL and self.rope_backend == "flashinfer")
            else "separate"
        )
        self.qk_backend = (
            model_plan.qk_backend
            if model_plan is not None
            else qk_backend_from_env(default_qk)
        )
        self.gemm_backend = (
            model_plan.gemm_backend
            if model_plan is not None
            else gemm_backend_from_env("torch")
        )
        self._gemm = gemm_backends.get(self.gemm_backend)
        # Decode SwiGLU default: fused silu_and_mul (one kernel vs torch's
        # silu+mul pair). Verified faithful (top-1 ≥98%); B=16 decode 3.14→2.99
        # standalone, and it composes with qk-fusion for 2.71. `forward_static` /
        # `forward_static_batched` use `self._swiglu`; prefill has its own
        # `_prefill_swiglu` / `_batched_swiglu`. Override with ENGINETAILOR_MLP_BACKEND=torch.
        default_mlp = (
            "flashinfer-swiglu" if (_HAS_FLASHINFER and device != "cpu") else "torch"
        )
        self.mlp_backend = (
            model_plan.mlp_backend
            if model_plan is not None
            else mlp_backend_from_env(default_mlp)
        )
        self._swiglu = mlp_backends.get(self.mlp_backend)
        # Prefill-only SwiGLU: fuse silu*up into one kernel. `forward_prefill` runs
        # the activation over the full T-token gate_up whose chunk() views are
        # STRIDED, so torch's two elementwise launches are slow; flashinfer's
        # silu_and_mul reads the contiguous gate_up once. Decode keeps its own
        # `self._swiglu` default (torch) — flashinfer-swiglu was PARTIAL on decode.
        # Override with ENGINETAILOR_MLP_BACKEND for A/B; else default fused when available.
        default_prefill_mlp = "flashinfer-swiglu" if _HAS_FLASHINFER else "torch"
        self._prefill_swiglu = mlp_backends.get(
            model_plan.prefill_mlp_backend
            if model_plan is not None
            else _runtime_value("ENGINETAILOR_PREFILL_MLP_BACKEND", "").strip()
            or default_prefill_mlp
        )
        # Fused SwiGLU activation for the batched prefill path (silu(gate)*up in
        # one kernel). Opt-out via ENGINETAILOR_BATCHED_SWIGLU=0 for A/B. Oracle `forward`
        # and the B=1 prefill path are untouched (they keep F.silu(gate)*up).
        _swiglu_fused = (
            _HAS_FLASHINFER
            and device != "cpu"
            and _runtime_on("ENGINETAILOR_BATCHED_SWIGLU", "auto")
        )
        self._batched_swiglu = fused_silu_mul if _swiglu_fused else silu_mul_ref

        # --- batched-prefill residual levers (task qwen3-4b-sm100-batched-prefill
        # -residual). Each closes a NON-GEMM slice of the B=16xT prefill wall,
        # measured against the same-day SGLang one_batch anchor; GEMMs are already
        # at ~99% bf16 MFU. Env-gated so the baseline batched path is recoverable
        # for A/B; defaults chosen after the gate re-run (see RESULT.md).
        def _bp_on(name, default):
            return _runtime_on(name, default)

        # split-QKV: 3 contiguous GEMMs (q_w/k_w/v_w) instead of the fused-qkv
        # GEMM + strided .split(), so q_norm/k_norm get CONTIGUOUS inputs (no
        # hidden per-head reshape copy). Numerically identical (same weights, row
        # -cat views). Transfers the B=1 forward_prefill split-QKV win.
        # VERDICT (WIN, MERGED / task ...-batched-prefill-residual): default ON.
        # The fused-qkv split fed fused_rmsnorm STRIDED (N,H,D) views whose
        # reshape(-1,D) forced a per-head copy — the single biggest non-GEMM
        # elementwise on the B=16xT prefill (profile: 5.86 ms strided-copy ->
        # 1.59 ms after split). e2e B=16x512 59.8 -> 56.5 ms (-3.2 ms/-5.4%),
        # B=64x128 60.3 -> 56.7 ms; B=1/decode untouched. GATE PASS top-1
        # 126/128=98.4%, batched-rows-identical, decode 2.80 ms/tok. Same faithful
        # class as the merged B=1 forward_prefill (bit-exact GEMM decomposition).
        self._bp_split_qkv = device != "cpu" and _bp_on("ENGINETAILOR_BP_SPLIT_QKV", "1")
        # KV-copy overlap (OPT-IN, default OFF): issue the per-layer KV mirror
        # copies on a side stream to overlap the following attention/GEMM work.
        # VERDICT (task ...-batched-prefill-residual, opt-in): the strided KV
        # mirror copy is only ~0.8 ms total (36 layers) — a micro-probe showed a
        # side-stream copy (0.90 ms over gemm-only) is NOT faster than the serial
        # copy (0.79 ms), and the e2e delta was within noise (B=16x512 59.0 vs
        # 59.8 ms). Not a reliable lever; kept behind ENGINETAILOR_BP_KV_OVERLAP=1 for
        # re-score. The big elementwise copy the prior task saw (5.9 ms) was the
        # strided norm-reshape, removed by split-QKV, not this copy.
        self._bp_kv_overlap = device != "cpu" and _bp_on("ENGINETAILOR_BP_KV_OVERLAP", "0")
        self._bp_side_stream = None
        # Prefill fp8 portfolio: q/o/gate_up/down is the merged baseline; k/v is
        # this task's widened-coverage candidate. It reuses q's per-token
        # activation quantization, so the only added work is two tiny fp8 GEMMs.
        # Set ENGINETAILOR_PREFILL_FP8_KV=0 to re-run the previous q-only fp8 variant.
        # VERDICT (MERGED / task qwen3-4b-sm100-fp8-widen-linears): gate PASS
        # (127/128 top-1). B16x512 improved 44.324 -> 43.335 ms with k/v alone,
        # and 43.138 ms with lm_head also on; not enough for 41 ms, but a
        # verified no-regress coverage win. Disable with ENGINETAILOR_PREFILL_FP8_KV=0.
        self._prefill_fp8_kv = device != "cpu" and _bp_on("ENGINETAILOR_PREFILL_FP8_KV", "1")
        # Same task, second candidate: the last-token lm_head is the only large
        # Linear left bf16 on the optimized prefill paths after q/k/v/o + MLP.
        # Keep it independently switchable because logits are correctness-hot.
        # VERDICT (MERGED / task qwen3-4b-sm100-fp8-widen-linears): after making
        # the last-token slice contiguous, fp8 gate PASS (127/128 top-1). Adds a
        # small B16x512 win (43.335 -> 43.138 ms); B1x8192 regresses versus k/v
        # alone (55.679 -> 56.305 ms) but remains faster than q-only 57.477 ms
        # and inside the task guardrail. Disable with ENGINETAILOR_PREFILL_FP8_LM_HEAD=0.
        self._prefill_fp8_lm_head = device != "cpu" and _bp_on(
            "ENGINETAILOR_PREFILL_FP8_LM_HEAD", "1"
        )
        # Batched-prefill fused MLP fp8 down epilogue (OPT-IN): compute SwiGLU
        # and rowwise fp8 activation quant in one Triton kernel, then feed the
        # prequantized activation to down_proj. This removes the bf16 h write/read
        # plus the separate quant pass in
        # `linear_fp8(self._batched_swiglu(gate_up), down)`.
        # VERDICT (KEPT / task qwen3-4b-sm100-fp8-epilogue-numerics): the original
        # branch also wired this into B=1 `forward_prefill`, but stage-1 gate
        # failed 125/128 because three graph decode steps became exact argmax ties
        # after the fused prefill state. The accepted B=1 fp8 path (FlashInfer
        # SwiGLU + SGL quant) is 127/128 and remains unchanged; the fused epilogue
        # is retained only for `forward_prefill_batched`, where the task latency
        # target lives and prior gate stages already passed. Disable with
        # ENGINETAILOR_BP_FUSED_SWIGLU_QUANT=0 for A/B.
        self._bp_fused_swiglu_quant = device != "cpu" and _bp_on(
            "ENGINETAILOR_BP_FUSED_SWIGLU_QUANT", "1"
        )
        # Fused (residual-add) RMSNorm + group-128 UE8M0 fp8 quant for the fp8
        # DeepGEMM batched-prefill folds (task qwen3-4b-sm100-fp8-quant-fuse). On
        # the fp8_dg path the qkv-input and gate_up-input act quants each read the
        # bf16 output of an SGL fused_add_rmsnorm; this vendored kernel folds the
        # residual-add + norm + group-128 quant into ONE launch (no bf16-x
        # write/reread), emitting DeepGEMM's A operand directly. Byte-identical to
        # the two-kernel [SGL fused_add_rmsnorm -> v2 quant] path (scratch/
        # check_fused_norm_quant.py: residual/xq/scale all bit-exact), so it
        # inherits that path's accepted numerics. Default-ON under fp8; kill with
        # ENGINETAILOR_BP_FUSED_NORM_QUANT=0. Requires the shared-input fp8 k/v (default).
        _fused_norm_quant_fp8_board = (
            model_plan.prefill_gemm in ("fp8", "auto")
            if model_plan is not None
            else prefill_gemm_backend_from_env("bf16") in ("fp8", "auto")
        )
        _bp_fused_norm_quant_requested = (
            device != "cpu"
            and _fused_norm_quant_fp8_board
            and _bp_on("ENGINETAILOR_BP_FUSED_NORM_QUANT", "1")
        )
        _fused_norm_quant_supported = (
            _bp_fused_norm_quant_requested
            and fused_norm_quant is not None
            and fused_norm_quant.can_use(self.dtype, self.hidden_size)
        )
        self._bp_fused_norm_quant = _bind_optional_plan_backend(
            model_plan,
            requested=_bp_fused_norm_quant_requested,
            available=_fused_norm_quant_supported,
            name="batched fused norm-quant",
        )
        # Batched-prefill SOURCE-fused gate_up->SwiGLU candidate (bf16 only):
        # a patched DeepGEMM SM100 dense kernel whose epilogue computes
        # silu(gate)*up and writes only `intermediate`, deleting the standalone
        # `silu_and_mul` kernel. The fusion is a library SOURCE edit living in
        # vendor/deep_gemm_enginetailor (NVRTC-compiled headers); see
        # enginetailor/backends/dg_swiglu.py. Opt-in via ENGINETAILOR_BP_SRC_SWIGLU=1.
        if model_plan is not None:
            source_swiglu_requested = (
                device != "cpu" and model_plan.source_swiglu_enabled
            )
            source_swiglu_shape_ok = dg_swiglu is not None and dg_swiglu.supports_n(
                2 * self.intermediate_size
            )
            if source_swiglu_requested and not source_swiglu_shape_ok:
                raise RuntimeError(
                    "Qwen3 execution plan selects source-fused SwiGLU, "
                    "but the model shape is unsupported"
                )
            source_swiglu_available = (
                bool(dg_swiglu.available())
                if source_swiglu_requested and dg_swiglu is not None
                else False
            )
            if source_swiglu_requested and not source_swiglu_available:
                raise RuntimeError(
                    "Qwen3 execution plan selects source-fused SwiGLU, "
                    "but the qualified backend cannot be loaded"
                )
            self._bp_src_swiglu = (
                source_swiglu_requested
                and source_swiglu_shape_ok
                and source_swiglu_available
            )
        else:
            self._bp_src_swiglu = (
                device != "cpu"
                and dg_swiglu is not None
                and dg_swiglu.enabled()
                and dg_swiglu.available()
                and 2 * self.intermediate_size == dg_swiglu.SWIGLU_N
            )
        # B=1 `forward_prefill` PORT of the same SOURCE-fused DeepGEMM SwiGLU
        # epilogue (task qwen3-4b-sm100-b1-pp-deepgemm-swiglu-port). Identical
        # mechanism, interleaved weights (`gate_up_w_swiglu`), grow-only scratch
        # (`_src_swiglu_buf`) and per-M `shape_ok` probe as the batched twin —
        # here the GEMM M is the prompt length T, so long PP@4k/8k lands in the
        # same fusible regime (M>=2048, BLOCK_N=256). bf16 only; the fp8 prefill
        # board keeps FlashInfer SwiGLU (the fp8 fused-swiglu-quant into B=1
        # forward_prefill already gate-failed 125/128, EXPERIENCE 2026-07-20).
        # `ENGINETAILOR_BP_SRC_SWIGLU=0` is the master kill switch (shared with batched);
        # `ENGINETAILOR_PP_SRC_SWIGLU=0` disables just the B=1 path for same-session A/B.
        self._pp_src_swiglu = self._bp_src_swiglu and _bp_on("ENGINETAILOR_PP_SRC_SWIGLU", "1")
        # Batched-prefill SGLang JIT prelude candidate: q/k RMSNorm via
        # `fused_inplace_qknorm`, then RoPE + KV store via
        # `apply_rope_inplace_with_kvcache`. It keeps q/k/v as separate
        # contiguous GEMM outputs, unlike the older `sgl_kernel.fused_qk_norm_rope`
        # prefill reject, whose packed-QKV kernel corrupted K at this shape.
        # VERDICT (task qwen3-4b-sm100-sglang-qk-rope-store-port, 2026-07-20):
        # MERGED for bf16 (MODE=full) and fp8 (auto rope_store). Shared float32
        # cos/sin cache makes FI/SGL RoPE bit-exact. SGL qknorm == reference
        # (maxabs=0) but under the FI residual stack fp8 stage-4 drops to 97.5%;
        # aligning residuals to reference recovers correctness but regresses
        # B16x512 ~41→56 ms (unfused), so fp8 keeps FlashInfer qk-norm via
        # rope_store. Opt-in ENGINETAILOR_BP_SGL_REF_RESIDUAL=1 + MODE=full for the slow
        # coherent stack. Disable: ENGINETAILOR_BP_SGL_QK_ROPE_STORE=0.
        _bp_sgl_mode_policy = _runtime_value(
            "ENGINETAILOR_BP_SGL_MODE",
            "auto" if model_plan is not None else "full",
        )
        _bp_sgl_preflight_mode = _bp_sgl_mode_policy
        if model_plan is not None and _bp_sgl_mode_policy == "auto":
            if model_plan.prefill_gemm == "bf16":
                _bp_sgl_preflight_mode = "full"
            elif model_plan.prefill_gemm == "fp8":
                _bp_sgl_preflight_mode = "rope_store"
        _bp_sgl_qk_rope_store_requested = (
            device != "cpu" and _bp_on("ENGINETAILOR_BP_SGL_QK_ROPE_STORE", "1")
        )
        _bp_sgl_qk_rope_store_available = _HAS_SGLANG_JIT and (
            model_plan is None
            or not _bp_sgl_qk_rope_store_requested
            or sgl_jit_ops.preflight_qk_rope_store(
                _bp_sgl_preflight_mode,
                head_dim=self.head_dim,
                kv_row_bytes=(
                    self.n_kv * self.head_dim
                    * weights["model.embed_tokens.weight"].element_size()
                ),
                dtype=self.dtype,
            )
        )
        self._bp_sgl_qk_rope_store = _bind_optional_plan_backend(
            model_plan,
            requested=_bp_sgl_qk_rope_store_requested,
            available=_bp_sgl_qk_rope_store_available,
            name="the SGL QK/RoPE/KV prelude",
        )
        # Component ablation (ENGINETAILOR_BP_SGL_MODE):
        #   full       = SGL qk-norm + fused RoPE+KV-store (bf16 default)
        #   qknorm     = SGL qk-norm only; FlashInfer RoPE + torch.copy_ store
        #   rope       = FlashInfer qk-norm; SGL RoPE only; torch.copy_ store
        #   store      = FlashInfer qk-norm+RoPE; SGL store_cache only
        #   rope_store = FlashInfer qk-norm; SGL fused RoPE+KV-store (fp8 default)
        self._bp_sgl_mode = (
            "full" if _bp_sgl_mode_policy == "auto" else _bp_sgl_mode_policy
        )
        # fp8: default-ON; an ExecutionPlan `auto` policy (or an implicit legacy
        # `full`) changes to rope_store only for shapes that actually enter the
        # fp8 path. A fixed plan/legacy mode remains exact.
        self._bp_sgl_fp8 = device != "cpu" and _bp_on("ENGINETAILOR_BP_SGL_FP8", "1")
        self._bp_sgl_mode_explicit = (
            _bp_sgl_mode_policy != "auto"
            if model_plan is not None
            else _runtime_explicit("ENGINETAILOR_BP_SGL_MODE")
        )
        # Slow opt-in: reference residual layernorms under fp8 so SGL qknorm is
        # numerically coherent (research / ENGINETAILOR_BP_SGL_MODE=full only).
        self._bp_sgl_ref_residual = device != "cpu" and _bp_on(
            "ENGINETAILOR_BP_SGL_REF_RESIDUAL", "0"
        )
        # SGL JIT fused_add_rmsnorm for the BF16 batched-prefill residual norms
        # (see fused_add_rmsnorm_sgl). Default ON when the JIT is importable and
        # supports this hidden_size; bf16 only — fp8 keeps the FlashInfer stack
        # (EXPERIENCE 2026-07-20: fp8 stage-4 top-1 is sensitive to the residual
        # norm backend). Kill switch: ENGINETAILOR_BP_SGL_ADD_NORM=0.
        _bp_sgl_add_norm_requested = (
            device != "cpu" and _bp_on("ENGINETAILOR_BP_SGL_ADD_NORM", "1")
        )
        _bp_sgl_add_norm_supported = (
            _HAS_SGLANG_JIT
            and self.norm_backend == "flashinfer"
            and sgl_jit_ops.is_supported_jit_fused_add_rmsnorm_hidden_size(
                self.hidden_size
            )
            and (
                model_plan is None
                or not _bp_sgl_add_norm_requested
                or sgl_jit_ops.preflight_fused_add_rmsnorm(self.dtype)
            )
        )
        self._bp_sgl_add_norm = _bind_optional_plan_backend(
            model_plan,
            requested=_bp_sgl_add_norm_requested,
            available=_bp_sgl_add_norm_supported,
            name="SGL fused add-norm",
        )
        # Merged-QKV batched-prefill GEMM (see forward_prefill_batched). Default
        # ON for bf16 when the stride-generic SGL prelude is active; fp8 keeps
        # split q/k/v (its quantized path has no stride-generic consumer).
        # Kill switch: ENGINETAILOR_BP_MERGED_QKV=0.
        self._bp_merged_qkv = (
            device != "cpu"
            and self._bp_sgl_qk_rope_store
            and _bp_on("ENGINETAILOR_BP_MERGED_QKV", "1")
        )
        # Single fused q/k RMSNorm + RoPE + KV-store kernel (TASK
        # qwen3-4b-sm100-bf16-qknorm-rope-store-fuse). Collapses the two-kernel
        # prelude (sgl_jit_norm.fused_inplace_qknorm + sgl_jit_rope fused
        # rope+store) into ONE kernel, eliminating the Q/K intermediate
        # write+reread. bf16 MODE=full only (fp8 auto-downgrades to rope_store,
        # which keeps FlashInfer qk-norm — EXPERIENCE 2026-07-20 STOP). Byte-exact
        # cos/sin cache reused; <=1-ULP faithful class vs the two-kernel path.
        # Kill switch: ENGINETAILOR_BP_SGL_QK_FUSE=0.
        _bp_sgl_qk_fuse_requested = (
            device != "cpu" and _bp_on("ENGINETAILOR_BP_SGL_QK_FUSE", "1")
        )
        _bp_sgl_qk_fuse_supported = (
            _HAS_SGL_QK_FUSE
            and self._bp_sgl_qk_rope_store
            and (
                model_plan is None
                or not _bp_sgl_qk_fuse_requested
                or sgl_jit_qk_fuse.can_use(True, self.head_dim, self.dtype)
            )
        )
        self._bp_sgl_qk_fuse = _bind_optional_plan_backend(
            model_plan,
            requested=_bp_sgl_qk_fuse_requested,
            available=_bp_sgl_qk_fuse_supported,
            name="fused QK/RoPE/KV",
        )
        # B=1 forward_prefill twin of the batched _bp_sgl_qk_fuse: wire the SAME
        # vendored FusedQKNormRopeStoreKernel into the single-sequence prefill
        # path, collapsing q_norm + k_norm + RoPE + the two D2D KV slice-copies
        # (cache.append) into ONE kernel that writes rotated K + raw V straight
        # into the KVCache slots. B=1 q/k are bf16 regardless of ENGINETAILOR_PREFILL_GEMM
        # (only the projection GEMMs are fp8), so the fuse fires identically on
        # the fp8 board. Kill switch: ENGINETAILOR_B1_QK_FUSE (default OFF).
        #
        # VERDICT (KEPT, env-gated OFF / task qwen3-4b-sm100-b1-qknorm-rope-kvstore-fuse):
        #   Real win, gate-blocked on the fp8 board. Same-session interleaved A/B
        #   (fp8, GPU0 idle, 3 rounds md-of-5): PP@8k 51.7 -> 49.1 ms (-2.6/-5.0%,
        #   clears the -2.0 stretch bar), PP@4k 23.0 -> 21.8 ms (-1.2%). bf16
        #   gate PASS all 8 stages (stage-1 B=1 126/128=98.4%; -1 token vs tip).
        #   fp8 dual-gate FAIL stage-1 ONLY: B=1 top-1 124/128=96.9% (tip 127/128
        #   =99.2%) -- the fused in-kernel RMSNorm's <=1-ULP q/k drift feeds all
        #   128 teacher-forced decode steps and flips 3 on the 3-token-margin fp8
        #   B=1 razor (the identical 96.9% that STOP'd the DeepGEMM B=1 fp8 port).
        #   fp8-baseline parity 512/512=100% (byte-identical to accepted fp8 path
        #   on the batched stages -> not a bug, purely the numeric margin). Every
        #   fp8-safe fallback is dominated: rope_store-only still perturbs rope on
        #   the same razor; store-only is byte-safe but <0.5 ms (below STOP floor).
        #   REOPEN when: the kernel RMSNorm reduction is made bit-exact to
        #   FlashInfer's (q/k drift -> 0), the fp8 B=1 stage-1 margin widens, or
        #   bf16 B=1 prefill becomes an SLA target (fuse is already faithful there).
        #
        # SALVAGE (task qwen3-4b-sm100-b1-bf16-qk-fuse-salvage, 2026-07-23):
        #   the third reopen condition fired -- bf16 B=1 PP is a board. The fuse
        #   is bf16-faithful (gate PASS 126/128, one token of the 1-token bf16
        #   slack) and delivers -1.2/-2.6 ms @4k/8k. So make it DEFAULT-ON when
        #   the prefill projection GEMMs are bf16, and HARD-GUARD it OFF under
        #   fp8/auto (where the B=1 stage-1 razor rejects the <=1-ULP q/k drift
        #   -> 124/128; recipe fp8-b1-stage1-razor-rejects-faithful-fusion, which
        #   itself states this "Does NOT transfer to the bf16 board").
        #     bf16 board (ENGINETAILOR_PREFILL_GEMM=bf16, the default GEMM env):
        #        unset/1/on -> ON (default-ON WIN),  0/off -> OFF (kill switch)
        #     fp8/auto board: ALWAYS OFF -- the `_b1_qk_bf16_board` factor is a
        #        HARD GUARD, so no ENGINETAILOR_B1_QK_FUSE value (silent OR explicit) can
        #        arm the fuse on the razor-edge fp8 path (criterion 3). To re-run
        #        the fp8 fuse A/B (recipe's WIN-flip condition), flip this factor
        #        in source -- deliberately not env-reachable.
        #   Read ENGINETAILOR_PREFILL_GEMM via the same env helper self.prefill_gemm uses
        #   (that attribute is assigned later in __init__), so the policy tracks
        #   the actual GEMM board without an __init__ ordering dependency.
        _b1_qk_bf16_board = (
            model_plan.prefill_gemm == "bf16"
            if model_plan is not None
            else prefill_gemm_backend_from_env("bf16") == "bf16"
        )
        _b1_qk_fuse_requested = (
            device != "cpu"
            and _b1_qk_bf16_board
            and _bp_on("ENGINETAILOR_B1_QK_FUSE", "1")
        )
        self._b1_qk_fuse = _bind_optional_plan_backend(
            model_plan,
            requested=_b1_qk_fuse_requested,
            available=(
                _HAS_SGL_QK_FUSE
                and (
                    model_plan is None
                    or not _b1_qk_fuse_requested
                    or sgl_jit_qk_fuse.can_use(True, self.head_dim, self.dtype)
                )
            ),
            name="B=1 fused QK/RoPE/KV",
        )
        if self.gemm_backend in ("tinygemm-narrow", "torch-out") and device != "cpu":
            self._tiny_o_out = torch.empty(
                (1, self.hidden_size), device=device, dtype=self.dtype
            )
            self._tiny_down_out = torch.empty(
                (1, self.hidden_size), device=device, dtype=self.dtype
            )
        else:
            self._tiny_o_out = None
            self._tiny_down_out = None
        if self.gemm_backend == "torch-out" and device != "cpu":
            self._torch_qkv_out = torch.empty(
                (1, self.n_heads * self.head_dim + 2 * self.n_kv * self.head_dim),
                device=device,
                dtype=self.dtype,
            )
            self._torch_gate_up_out = torch.empty(
                (1, 2 * self.intermediate_size), device=device, dtype=self.dtype
            )
            self._torch_lm_out = torch.empty(
                (1, self.vocab_size), device=device, dtype=self.dtype
            )
            self._torch_batched_out = {}
        else:
            self._torch_qkv_out = None
            self._torch_gate_up_out = None
            self._torch_lm_out = None
            self._torch_batched_out = None
        self.rope_theta = cfg["rope_theta"]
        self._fi_decode = None
        self._fi_decode_batched = {}
        # RoPE frequencies (precomputed once, exactly like the rope op).
        d = self.head_dim
        self.inv_freq = 1.0 / (
            cfg["rope_theta"] ** (torch.arange(0, d, 2, device=device).float() / d)
        )
        self._sgl_cos_sin_cache = None
        # Fuse the per-layer projections into single GEMMs: q/k/v -> qkv and
        # gate/up -> gate_up. Same math as the separate matmuls (concat the
        # weights, split the output back), but one larger GEMM per block instead
        # of 3+2 -- fewer kernel launches on the launch-bound decode path, and
        # better tensor-core tiling. The op harness proves this fusion is exact
        # and faster (ops/mlp.py `single_gemm`, 1.29x at decode shapes). We pop
        # the originals so weight memory stays flat -- nothing else reads them.
        self.q_size = self.n_heads * self.head_dim
        self.kv_size = self.n_kv * self.head_dim
        self.qkv_w = []
        self.gate_up_w = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            self.qkv_w.append(
                torch.cat(
                    [
                        weights.pop(p + "self_attn.q_proj.weight"),
                        weights.pop(p + "self_attn.k_proj.weight"),
                        weights.pop(p + "self_attn.v_proj.weight"),
                    ],
                    dim=0,
                )
            )
            self.gate_up_w.append(
                torch.cat(
                    [
                        weights.pop(p + "mlp.gate_proj.weight"),
                        weights.pop(p + "mlp.up_proj.weight"),
                    ],
                    dim=0,
                )
            )
        # Source-fused SwiGLU epilogue: permute [gate|up] ONCE so each gate/up
        # pair lands in the same GEMM accumulator tile (granularity BLOCK_N/2).
        # `_src_swiglu_buf` is a full-width scratch the patched kernel writes the
        # left half of -- the host builds the output TMA descriptor from the real
        # tensor shape, so it must be the full pre-activation width.
        self.gate_up_w_swiglu = []
        self._src_swiglu_buf = None
        self._src_swiglu_m_ok = {}
        if self._bp_src_swiglu:
            for gw in self.gate_up_w:
                self.gate_up_w_swiglu.append(dg_swiglu.interleave_gate_up_w(gw))
        # Prefill-only: split views of the fused QKV weight into contiguous q/k/v
        # projections. `forward_prefill` runs 3 separate GEMMs off these so
        # q_norm/k_norm receive CONTIGUOUS (T,H,D) tensors. The fused-qkv path
        # feeds the norm STRIDED column slices whose internal reshape forces a
        # per-head copy — measured ~3 ms/pf @8k MORE than 3 GEMMs + contiguous
        # norm (10.23 -> 7.25 ms for the qkv+norm block). qkv_w is row-cat, so
        # these are contiguous row-slices == free views (no extra memory). The
        # decode graph path keeps using the fused self.qkv_w.
        self.q_w = [w_[: self.q_size] for w_ in self.qkv_w]
        self.k_w = [w_[self.q_size : self.q_size + self.kv_size] for w_ in self.qkv_w]
        self.v_w = [w_[self.q_size + self.kv_size :] for w_ in self.qkv_w]

        # --- opt-in fp8 (e4m3) prefill GEMMs (task qwen3-4b-sm100-pp-absolute-fp8) ---
        # Under ENGINETAILOR_PREFILL_GEMM=fp8|auto, the B=1 `forward_prefill` runs the four
        # FLOP-heavy projection GEMMs (q, o_proj, gate_up, down) in rowwise
        # dynamic fp8. bf16 prefill GEMMs already sit at ~99% of SM100 bf16 peak,
        # so the only roofline move is bitwidth: fp8 tensor cores are ~2x. k/v
        # projections stay bf16 (tiny N=1024, and they feed the KV cache -> keep
        # attention numerics tight). Weights are quantized ONCE here (per-output
        # -channel scale); activations are quantized per-token at GEMM time.
        #
        #   bf16 (default): fp8 never runs; the correctness reference.
        #   fp8           : force fp8 at every prompt length (what the gate
        #                   validated -- ENGINETAILOR_PREFILL_GEMM=fp8 gate = 99.2/99.6%).
        #   auto          : best-of dispatch -- fp8 only when T >=
        #                   ENGINETAILOR_PREFILL_FP8_MIN_T (default 1024), bf16 below, so
        #                   short prefill (fp8 regresses +13.6% @T=64 where the
        #                   per-token quant is not amortized) keeps the bf16 path
        #                   while long PP@4k/8k takes the -16% fp8 win.
        self.prefill_gemm = (
            model_plan.prefill_gemm
            if model_plan is not None
            else prefill_gemm_backend_from_env("bf16")
        )
        self._fp8_prefill = self.prefill_gemm in ("fp8", "auto") and device != "cpu"
        self._fp8_min_t = (
            0
            if self.prefill_gemm == "fp8"
            else (
                model_plan.prefill_fp8_min_tokens
                if model_plan is not None
                else int(_runtime_value("ENGINETAILOR_PREFILL_FP8_MIN_T", "1024"))
            )
        )
        if self._fp8_prefill:
            self.q_w_fp8, self.q_w_scale = [], []
            self.k_w_fp8, self.k_w_scale = [], []
            self.v_w_fp8, self.v_w_scale = [], []
            self.o_w_fp8, self.o_w_scale = [], []
            self.gate_up_w_fp8, self.gate_up_w_scale = [], []
            self.down_w_fp8, self.down_w_scale = [], []
            self.lm_head_w_fp8, self.lm_head_w_scale = fp8_backends.quantize_weight(
                weights["lm_head.weight"]
            )
            for i in range(self.n_layers):
                p = f"model.layers.{i}."
                qq, qs = fp8_backends.quantize_weight(self.q_w[i].contiguous())
                self.q_w_fp8.append(qq)
                self.q_w_scale.append(qs)
                kq, ks = fp8_backends.quantize_weight(self.k_w[i].contiguous())
                self.k_w_fp8.append(kq)
                self.k_w_scale.append(ks)
                vq, vs = fp8_backends.quantize_weight(self.v_w[i].contiguous())
                self.v_w_fp8.append(vq)
                self.v_w_scale.append(vs)
                oq, os_ = fp8_backends.quantize_weight(
                    weights[p + "self_attn.o_proj.weight"]
                )
                self.o_w_fp8.append(oq)
                self.o_w_scale.append(os_)
                gq, gs = fp8_backends.quantize_weight(self.gate_up_w[i])
                self.gate_up_w_fp8.append(gq)
                self.gate_up_w_scale.append(gs)
                dq, ds = fp8_backends.quantize_weight(
                    weights[p + "mlp.down_proj.weight"]
                )
                self.down_w_fp8.append(dq)
                self.down_w_scale.append(ds)

            # DeepGEMM dense fp8 backend (default-on under ENGINETAILOR_PREFILL_GEMM=fp8;
            # kill ENGINETAILOR_FP8_GEMM=rowwise), SCOPED to the batched prefill path.
            # SM100 block-scaled (UE8M0) fp8 is ~0.81x the _scaled_mm latency at
            # long batched shapes (M=8192) but slightly coarser in scale -- the
            # short B=1 stage-1 teacher-forced top-1 drops below 98% under it,
            # while the batched stage-4 is unaffected (even +1 step). So B=1 /
            # lm_head keep the accepted rowwise weights above; the batched path
            # gets a parallel set of block-scaled weights here. Extra memory:
            # ~one more fp8 copy of the projection weights (~4 GB), well within
            # SM100.
            # ``dg_weightprep_allowed`` adds an 8 GB-class VRAM guard on top of
            # the importability check: it refuses this +4 GB block-scaled copy
            # (and keeps the no-extra-weights rowwise path) when free VRAM is
            # below ENGINETAILOR_FP8_DG_MIN_FREE_GB. SM100/SM90 clear the threshold and
            # keep DeepGEMM; an 8 GB card downgrades to rowwise instead of
            # thrashing. Runs at load, off the graph-captured prefill path.
            if model_plan is not None:
                planned_deepgemm = model_plan.prefill_fp8_gemm_backend == "deepgemm"
                self._bp_fp8_dg = (
                    device != "cpu"
                    and planned_deepgemm
                    and fp8_backends.dg_weightprep_allowed(
                        device,
                        requested=True,
                        min_free_gb=model_plan.deepgemm_min_free_gb,
                        strict=True,
                    )
                )
                if device != "cpu" and planned_deepgemm and not self._bp_fp8_dg:
                    raise RuntimeError(
                        "Qwen3 execution plan binds DeepGEMM, but its planned "
                        "weight-preparation memory requirement is not satisfied"
                    )
            else:
                self._bp_fp8_dg = (
                    device != "cpu" and fp8_backends.dg_weightprep_allowed(device)
                )
            if self._bp_fp8_dg:
                self.q_w_dg, self.q_w_dgs = [], []
                self.k_w_dg, self.k_w_dgs = [], []
                self.v_w_dg, self.v_w_dgs = [], []
                self.o_w_dg, self.o_w_dgs = [], []
                self.gate_up_w_dg, self.gate_up_w_dgs = [], []
                self.down_w_dg, self.down_w_dgs = [], []
                for i in range(self.n_layers):
                    p = f"model.layers.{i}."
                    for name, w in (
                        ("q", self.q_w[i].contiguous()),
                        ("k", self.k_w[i].contiguous()),
                        ("v", self.v_w[i].contiguous()),
                        ("o", weights[p + "self_attn.o_proj.weight"]),
                        ("gate_up", self.gate_up_w[i]),
                        ("down", weights[p + "mlp.down_proj.weight"]),
                    ):
                        bq, bsf = fp8_backends.dg_quantize_weight(w)
                        getattr(self, f"{name}_w_dg").append(bq)
                        getattr(self, f"{name}_w_dgs").append(bsf)
        else:
            self._bp_fp8_dg = False

        # --- B=1-only SELECTIVE DeepGEMM for forward_prefill (task
        #     qwen3-4b-sm100-b1-selective-deepgemm) --------------------------- #
        # Default OFF. The accepted B=1 path is rowwise `sgl_per_token_quant_fp8`
        # + `torch._scaled_mm`; full-role B=1 DeepGEMM FAILS the short-prompt
        # stage-1 gate (124/128 = 96.9%), the coarse 1x128/128x128 block scale
        # losing ~3 teacher-forced argmaxes vs per-row/per-out-channel rowwise
        # (see docs/fp8-precision-rowwise-vs-blockscale.md — the difference is
        # block GRANULARITY, not the UE8M0 mantissa). But at B=1 T=4096/8192 the
        # projection GEMMs have the SAME M=8192 shapes where DeepGEMM is ~0.81x
        # rowwise, and GEMM rows are independent so a role's per-row numerics are
        # identical at short (gated) and long (deployed) M. So a role/layer
        # SUBSET may stay gate-green while still taking the long-M latency win.
        #
        # `ENGINETAILOR_B1_FP8_DG_ROLES` selects which of {qkv,o,gate_up,down} run
        # DeepGEMM in the B=1 forward_prefill (aliases: all, attn=qkv+o,
        # mlp=gate_up+down). Default ON = `down` (2026-07-21 WIN, closes the
        # SGLang FP8 PP@4k/8k SLA). Kill: ENGINETAILOR_B1_FP8_DG_ROLES=0|off|rowwise.
        # `ENGINETAILOR_B1_FP8_DG_LAYERS=lo:hi` optionally restricts it to a layer band
        # (Python-slice semantics, e.g. 12:36). Reuses the already-built batched
        # block-scale weights (`*_w_dg` / `*_w_dgs`) — NO extra ~4 GB copy.
        # `_b1_fp8_dg` is the boolean master toggle the dual gate flips
        # (`--fp8-baseline-attr=_b1_fp8_dg`): False -> pure rowwise.
        self._b1_dg_roles, self._b1_dg_layers, self._b1_dg_role_bands = (
            self._parse_b1_dg_env(plan_options)
        )
        self._b1_fp8_dg = bool(self._b1_dg_roles) and self._bp_fp8_dg
        # B=1 PORT of the batched fused (residual-add) RMSNorm + group-128 UE8M0
        # quant (task qwen3-4b-sm100-b1-norm-quant-fold-gate-up-dg). On the B=1
        # fp8 forward_prefill, where a role runs DeepGEMM its act quant reads the
        # bf16 output of `_add_norm`; this folds residual-add + post-attn/input
        # norm + group-128 quant into ONE kernel, emitting DeepGEMM's A operand
        # directly (no bf16-x write/reread). Turns gate_up-DG from B29's +kernel
        # (net 0.881x, quant cancels the GEMM win) into a -kernel like `down`, so
        # the 0.758x raw-GEMM saving is exposed. Same vendored bit-exact kernel as
        # the batched fold (byte-identical to [SGL fused_add_rmsnorm -> v2 quant]).
        # Default OFF (kill/enable via ENGINETAILOR_B1_FUSED_NORM_QUANT); only fires on a
        # layer whose role is DeepGEMM (fold produces a quantized A operand, so a
        # rowwise consumer cannot use it). Requires shared-input fp8 k/v.
        #
        # VERDICT (STOP, KEPT default-OFF / task qwen3-4b-sm100-b1-norm-quant-fold-
        # gate-up-dg): the port is CORRECT and GATE-PASSes (fp8 gate stage-1
        # 127/128, all 8 stages, with down,gate_up@18:36) and the fold IS a
        # -kernel in isolation (M=8192 two-kernel 0.351 -> fold 0.332 ms, 0.945x).
        # But at B=1 it exposes ~0 ms @8k: paired A/B gate_up@18:36+fold +0.067 ms,
        # and the MAX ceiling (qkv@all+gate_up@all, 72 folds) is -0.356 ms. The B=1
        # prefill wall is attention + high-MFU projection GEMMs, not the quant
        # launches, so removing them (plus a host packed-UE8M0 pack/fold) nets <=0.
        # Confirms B29's roofline diagnosis and EXHAUSTS its reopen (a). Reopens at
        # larger batch (projection GEMM = wall) or a finer graph-capturable block
        # path. See runs/qwen3-4b-sm100-b1-norm-quant-fold-gate-up-dg/RESULT.md.
        _b1_fused_norm_quant_requested = (
            device != "cpu"
            and _fused_norm_quant_fp8_board
            and _bp_on("ENGINETAILOR_B1_FUSED_NORM_QUANT", "0")
        )
        if (
            _b1_fused_norm_quant_requested
            and not _fused_norm_quant_supported
            and fused_norm_quant is not None
        ):
            _fused_norm_quant_supported = fused_norm_quant.can_use(
                self.dtype,
                self.hidden_size,
            )
        self._b1_fused_norm_quant = _bind_optional_plan_backend(
            model_plan,
            requested=_b1_fused_norm_quant_requested,
            available=_fused_norm_quant_supported,
            name="B=1 fused norm-quant",
        )

    @staticmethod
    def _parse_b1_dg_env(options=None):
        """Parse ENGINETAILOR_B1_FP8_DG_ROLES / ENGINETAILOR_B1_FP8_DG_LAYERS into a role set, an
        optional global layer band (None = all layers), and an optional PER-ROLE
        layer band map.

        Default ``down`` (MERGED-DEFAULT 2026-07-21). Explicit empty is not
        reachable via getenv default; use 0|off|none|no|false|rowwise to kill.

        A role token may carry a per-role band as ``role@lo:hi`` (Python-slice
        semantics), e.g. ``down,gate_up@18:36`` runs `down` on all layers and
        `gate_up` only on layers 18..35. This expresses the second-role
        accuracy-unlock mask from task qwen3-4b-sm100-b1-gate-up-dg-accuracy-unlock
        (see ``_b1_use_dg`` VERDICT). Per-role bands override the global
        ENGINETAILOR_B1_FP8_DG_LAYERS for that role."""

        def _value(name, default):
            if options is not None:
                return options.get(name, default)
            return os.environ.get(name, default)

        raw = _value("ENGINETAILOR_B1_FP8_DG_ROLES", "down").strip().lower()
        roles: set[str] = set()
        role_bands: dict[str, range] = {}

        def _band(spec):
            if ":" not in spec:
                return None
            lo_s, hi_s = spec.split(":", 1)
            lo = int(lo_s) if lo_s else 0
            hi = int(hi_s) if hi_s else 1 << 30
            # Keep open-ended legacy bands constant-memory.  Plan-aware callers
            # reject open bounds during compilation, but direct benchmark users
            # historically accepted them and must not allocate a billion-entry
            # frozenset merely to express membership.
            return range(lo, hi)

        for tok in raw.replace(";", ",").split(","):
            tok = tok.strip()
            if not tok or tok in ("0", "off", "none", "no", "false", "rowwise"):
                continue
            tok, _, bandspec = tok.partition("@")
            tok = tok.strip()
            expanded: set[str] = set()
            if tok == "all":
                expanded |= {"qkv", "o", "gate_up", "down"}
            elif tok == "attn":
                expanded |= {"qkv", "o"}
            elif tok == "mlp":
                expanded |= {"gate_up", "down"}
            elif tok in ("qkv", "q", "o", "gate_up", "down"):
                expanded.add("qkv" if tok == "q" else tok)
            roles |= expanded
            b = _band(bandspec.strip()) if bandspec else None
            if b is not None:
                for r in expanded:
                    role_bands[r] = b
        layers = _band(_value("ENGINETAILOR_B1_FP8_DG_LAYERS", "").strip())
        return frozenset(roles), layers, role_bands

    def _b1_use_dg(self, role, i):
        """True iff the B=1 forward_prefill should route ``role`` at layer ``i``
        through DeepGEMM (master toggle on, role selected, layer in band).

        VERDICT (WIN → MERGED-DEFAULT ENGINETAILOR_B1_FP8_DG_ROLES=down / task
        qwen3-4b-sm100-b1-selective-deepgemm, 2026-07-21). Full role/layer matrix
        on the same stage-1 trajectory (bar 98% = 126/128) + same-session
        interleaved A/B PP@4k/8k (SLA ≤24.71 / ≤54.92 ms):

            mask     stage-1        PP@4k   PP@8k    verdict
            rowwise  127/128 99.2%  25.2    56.3     baseline
            all      124/128 96.9%  22.0    49.4     FAIL (gate)
            qkv      126/128 98.4%  25.3    56.4     green, ~0 win
            o        124/128 96.9%  25.3    57.0     FAIL + no win (poison)
            gate_up  127/128 99.2%  24.7    54.0     green, thin 4k margin
            down     126/128 98.4%  23.5    53.6     WIN (both SLA, gate PASS)
            mlp      124/128 96.9%  22.9    50.5     FAIL (gate)
            attn     126/128 98.4%  25.0    56.0     green, ~0 win

        `o` is the single poison role: gate-RED alone AND no latency benefit
        (its 2560×4096 GEMM is DeepGEMM's worst shape, dg/rowwise≈1.19). Every
        multi-role combo (down+qkv, gate_up+qkv, qkv+gate_up+down) drops to
        123-125/128 FAIL — the residual-stack sensitivity is DIFFUSE/compounding
        across roles at the 98% edge, not localizable to one role. So the maximal
        gate-green subset that also clears the external SGLang SLA is exactly
        **down**: same-session median 23.672/52.953 ms (paired Δ vs rowwise
        +2.47/+4.96 ms), full gate PASS (stage-1 126/128), dual fp8 gate PASS
        (100% impl parity, batched path inert), bf16 default gate PASS. Default
        ON under fp8; kill with ENGINETAILOR_B1_FP8_DG_ROLES=0|off|rowwise. Layer banding
        retained for re-score but unused. Reuses batched `*_w_dg` (no +4 GB).

        VERDICT (STOP — no latency / task qwen3-4b-sm100-b1-gate-up-dg-accuracy-
        unlock, 2026-07-21). Attempted `gate_up` as a SECOND role on top of
        `down`. Whole-model `mlp` (down+gate_up) is stage-1 124/128 FAIL, but the
        PER-ROLE band `ENGINETAILOR_B1_FP8_DG_ROLES=down,gate_up@18:36` (gate_up on the
        late 18 layers) holds stage-1 **127/128 = 99.2%** — a REAL accuracy
        unlock (the sensitivity is layer-POSITION dependent: late-layer gate_up
        errors have fewer subsequent layers to compound). max green coverage is
        `gate_up@15:36` (21 layers, 126/128). HOWEVER, under clean interleaved
        median-of-9 A/B on an idle SM100, the latency win is ABSENT: the CEILING
        `gate_up@all` (all 36 layers) is **+0.000 ms @8k** vs down-only; the green
        masks 15:36 / 18:36 give −0.10 / +0.26 ms @8k — all far under the ≥1.0 ms
        WIN bar (and <0.5 ms STOP floor). Root cause (microbench, M=8192):
        gate_up DG raw GEMM is 0.758× rowwise, but the added group-128 act-quant
        kernel it needs cancels that (net dg_linear/rowwise = 0.881); UNLIKE
        `down`, whose DG path FUSES silu+mul+quant (`dg_swiglu_quant_act`, 0.707×)
        and thereby REMOVES a kernel. gate_up ADDS a kernel, so at B=1 its GEMM
        win washes out in the pipeline. The `~2.5 ms @8k headroom` in
        runs/explore-8/sm100-gemm-frontier/REPORT.md §5.1 was a SEQUENTIAL
        single-shot timing artifact (drift), not a real paired win. Accuracy was
        never the binding constraint — latency headroom simply does not exist at
        B=1. REOPEN only if gate_up's input group-128 quant gets FOLDED into its
        producer fused_add_rmsnorm (the norm-quant-fold-blockscale-fp8 recipe, so
        the DG path REMOVES rather than ADDS a kernel) — then the 0.758× GEMM win
        would survive and could be re-measured; a bigger batch where the GEMM is
        the wall would also reopen it. The `role@lo:hi` band env is retained as
        the re-scorable variant. Default stays `down`-only, unchanged."""
        band = self._b1_dg_role_bands.get(role, self._b1_dg_layers)
        return (
            self._b1_fp8_dg
            and role in self._b1_dg_roles
            and (band is None or i in band)
        )

    def _torch_out_buffer(self, name, rows, cols):
        """Persistent ``torch.mm(..., out=...)`` buffer for graph decode variants.

        VERDICT (REJECTED/KEPT / task qwen3-4b-sm100-fair-distinct-decode): this
        extends the existing ``ENGINETAILOR_GEMM_BACKEND=torch-out`` candidate from the
        B=1 graph path to the batched graph path. Correctness stayed green, but
        distinct B=64 e2e timing was flat/regressed (3.622 ms short, 6.354 ms
        long versus default ~3.61/6.34) and missed the task SLA; keep opt-in for
        future re-score, default remains regular torch matmul.
        """
        if self._torch_batched_out is None:
            return None
        key = (name, rows, cols)
        out = self._torch_batched_out.get(key)
        if out is None:
            out = torch.empty((rows, cols), device=self.device, dtype=self.dtype)
            self._torch_batched_out[key] = out
        return out

    def _cos_sin(self, positions):
        freqs = positions[:, None].float() * self.inv_freq[None, :]  # (T, d/2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (T, d)
        return emb.cos().to(self.dtype), emb.sin().to(self.dtype)

    def _sgl_rope_cache(self, max_position):
        """Float32 SGLang/vLLM RoPE cache: [cos_half | sin_half].

        Shared by the FlashInfer cos_sin_cache path and the SGL JIT rope kernels
        so they stay bit-exact with each other (verified: maxabs=0). The previous
        FlashInfer on-the-fly `apply_rope_pos_ids` differed by ~2 ULPs and that
        gap alone flipped fp8 batched-prefill below the 98% floor.
        """
        need = int(max_position)
        cache = self._sgl_cos_sin_cache
        if cache is not None and cache.shape[0] >= need:
            return cache
        positions = torch.arange(need, device=self.device)
        freqs = positions[:, None].float() * self.inv_freq[None, :]
        self._sgl_cos_sin_cache = torch.cat(
            (freqs.cos(), freqs.sin()), dim=-1
        ).contiguous()
        return self._sgl_cos_sin_cache

    def _rope_qk_cos_sin_cache(self, q, k, positions, max_position):
        """FlashInfer RoPE via the shared float32 cos/sin cache (SGL-compatible)."""
        import flashinfer

        cache = self._sgl_rope_cache(max_position)
        q = q.contiguous()
        k = k.contiguous()
        N = q.shape[0]
        flashinfer.rope.apply_rope_with_cos_sin_cache_inplace(
            positions.to(torch.int32),
            q.view(N, -1),
            k.view(N, -1),
            self.head_dim,
            cache,
            is_neox=True,
        )
        return q, k

    def _bp_sgl_qknorm_rope_store(
        self, q, k, v, q_weight, k_weight, positions, out_loc, k_buf, v_buf, T
    ):
        """SGLang JIT q/k norm plus fused RoPE+KV-store for batched prefill.

        Mutates q/k in place and writes the rotated K plus original V into the
        flattened row-major cache slots used by `k_buf[:, :T]` / `v_buf[:, :T]`.
        """
        sgl_jit_ops.fused_inplace_qknorm(
            q, k, q_weight, k_weight, self.eps, head_dim=self.head_dim
        )
        sgl_jit_ops.apply_rope_inplace_with_kvcache(
            q,
            k,
            v,
            k_buf.reshape(-1, self.kv_size),
            v_buf.reshape(-1, self.kv_size),
            self._sgl_rope_cache(T),
            positions,
            out_loc,
            is_neox=True,
            rope_dim=self.head_dim,
        )
        return q, k

    def _fi_session(self, batch_size, max_len):
        """Lazy FlashInfer paged-decode session (CUDA-graph friendly).

        VERDICT (REJECTED / task qwen3-4b-sm100-batched-decode-throughput):
        `ENGINETAILOR_ATTN_BACKEND=flashinfer` remains a re-scoreable attention backend,
        but same-session B=64 measurements did not reproduce the launch-task
        long-context win (short ~4.27 ms, long ~6.97-7.24 ms versus SDPA
        4.04/6.63 ms). Sessions are keyed by `(batch_size, max_len)` so future
        bucket or long-context re-runs do not accidentally reuse a wrapper
        planned for the wrong KV length.
        """
        if batch_size == 1:
            if self._fi_decode is None:
                self._fi_decode = attn_backends.FlashInferDecodeSession(
                    batch_size=1,
                    max_len=max_len,
                    n_heads=self.n_heads,
                    n_kv=self.n_kv,
                    head_dim=self.head_dim,
                    dtype=self.dtype,
                    device=self.device,
                    sm_scale=self.scale,
                )
            return self._fi_decode
        key = (batch_size, max_len)
        sess = self._fi_decode_batched.get(key)
        if sess is None:
            sess = attn_backends.FlashInferDecodeSession(
                batch_size=batch_size,
                max_len=max_len,
                n_heads=self.n_heads,
                n_kv=self.n_kv,
                head_dim=self.head_dim,
                dtype=self.dtype,
                device=self.device,
                sm_scale=self.scale,
            )
            self._fi_decode_batched[key] = sess
        return sess

    def _attn(self, q, k_all, v_all):
        # q: (T, n_heads, d);  k_all/v_all: (L, n_kv, d).  L may exceed T when a
        # prefix is already cached (chunked / prefix-cached prefill).
        T, L = q.shape[0], k_all.shape[0]
        past = L - T  # cached tokens before this call's queries
        k = k_all.repeat_interleave(self.rep, dim=1)  # (L, n_heads, d)  -- GQA
        v = v_all.repeat_interleave(self.rep, dim=1)
        qh = q.transpose(0, 1).unsqueeze(0)
        kh = k.transpose(0, 1).unsqueeze(0)
        vh = v.transpose(0, 1).unsqueeze(0)
        # Explicit causal mask by GLOBAL position: query i lives at position
        # past+i and may attend keys 0..past+i. (sdpa's is_causal only aligns
        # correctly when L==T, so it breaks the moment a prefix is cached.)
        q_pos = torch.arange(T, device=q.device) + past
        k_pos = torch.arange(L, device=q.device)
        mask = torch.where(
            k_pos.unsqueeze(0) <= q_pos.unsqueeze(1),
            torch.zeros((), dtype=q.dtype, device=q.device),
            torch.full((), torch.finfo(q.dtype).min, dtype=q.dtype, device=q.device),
        )
        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=mask, scale=self.scale
        )
        return out.squeeze(0).transpose(0, 1)  # (T, n_heads, d)

    def _attn_prefill(self, q, k_all, v_all):
        """Attention for optimized prefill.

        The frozen oracle `_attn` uses an explicit additive float mask and
        materializes repeated KV heads. For pure prefill (`L == T`), causal SDPA
        with in-kernel GQA is the same triangle and avoids both costs. Cached or
        chunked prefill (`L != T`) falls back to the oracle path to preserve the
        offset causal alignment.

        VERDICT (winner, MERGED): causal SDPA + enable_gqa fast path for
        `forward_prefill`; verified on SM100 long-prefill task with gate 128
        top-1 128/128 and CONTROL PASS. Prefill 2048/4096: 23.73/54.75 ->
        18.995/38.738 ms.
        """
        paged_decode = getattr(k_all, "decode_attention", None)
        if callable(paged_decode):
            if v_all is not k_all or q.shape[0] != 1:
                raise RuntimeError("paged decode view violated the candidate contract")
            return paged_decode(q, scale=self.scale)
        T, L = q.shape[0], k_all.shape[0]
        if L != T:
            return self._attn(q, k_all, v_all)
        qh = q.transpose(0, 1).unsqueeze(0)  # (1, n_heads, T, d)
        kh = k_all.transpose(0, 1).unsqueeze(0)  # (1, n_kv,   T, d)
        vh = v_all.transpose(0, 1).unsqueeze(0)
        out = F.scaled_dot_product_attention(
            qh, kh, vh, is_causal=True, scale=self.scale, enable_gqa=True
        )
        return out.squeeze(0).transpose(0, 1)  # (T, n_heads, d)

    def _attn_prefill_batched(self, q, k, v, B, T):
        """Per-row causal attention for BATCHED prefill (B uniform-length rows).

        q: (B*T, n_heads, d);  k/v: (B*T, n_kv, d), laid out row-major so row b's
        T tokens are contiguous. Reshape to (B, heads, T, d) and let SDPA's
        `is_causal` + `enable_gqa` run the same causal triangle per row that
        `_attn_prefill` runs for B=1 -- attention is BLOCK-DIAGONAL (row b sees
        only its own T keys), never cross-sequence. This is the batched twin of
        `_attn_prefill`; each (B, head, T, d) slice is bit-identical to the B=1
        `(1, head, T, d)` call, so batching changes no per-row numerics."""
        qh = q.view(B, T, self.n_heads, self.head_dim).transpose(
            1, 2
        )  # (B, n_heads, T, d)
        kh = k.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)  # (B, n_kv,   T, d)
        vh = v.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            qh, kh, vh, is_causal=True, scale=self.scale, enable_gqa=True
        )
        return out.transpose(1, 2).reshape(B * T, self.n_heads, self.head_dim)

    def forward(self, input_ids, cache):
        w = self.w
        T = input_ids.shape[0]
        positions = torch.arange(cache.len, cache.len + T, device=self.device)
        cos, sin = self._cos_sin(positions)
        h = w["model.embed_tokens.weight"][input_ids]  # (T, hidden)

        for i in range(self.n_layers):
            p = f"model.layers.{i}."

            # --- attention block ---
            res = h
            x = rmsnorm(h, w[p + "input_layernorm.weight"], self.eps)
            qkv = linear(x, self.qkv_w[i])
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = q.view(T, self.n_heads, self.head_dim)
            k = k.view(T, self.n_kv, self.head_dim)
            v = v.view(T, self.n_kv, self.head_dim)
            # Qwen3 q/k norm: per-head RMSNorm over head_dim (weight is (head_dim,)).
            q = rmsnorm(q, w[p + "self_attn.q_norm.weight"], self.eps)
            k = rmsnorm(k, w[p + "self_attn.k_norm.weight"], self.eps)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            k_all, v_all = cache.append(i, k, v)
            o = self._attn(q, k_all, v_all)
            o = o.reshape(T, self.n_heads * self.head_dim)
            h = res + linear(o, w[p + "self_attn.o_proj.weight"])

            # --- swiglu mlp block ---
            res = h
            x = rmsnorm(h, w[p + "post_attention_layernorm.weight"], self.eps)
            gate_up = linear(x, self.gate_up_w[i])
            gate, up = gate_up.chunk(2, dim=-1)
            h = res + linear(F.silu(gate) * up, w[p + "mlp.down_proj.weight"])

        cache.advance(T)
        h = rmsnorm(h, w["model.norm.weight"], self.eps)
        return linear(h, w["lm_head.weight"])  # (T, vocab)

    def forward_prefill(self, input_ids, cache):
        """Route the selected B=1 implementation through one compatibility seam.

        The independent BF16 subset has an explicit target runtime; FP8 and
        other existing portfolios retain their original candidate bodies.
        VERDICT: code organization only, no new hardware/performance claim.
        """
        from enginetailor.models.qwen3.target_adapter import forward_prefill
        return forward_prefill(self, input_ids, cache)

    @torch.inference_mode()
    def forward_prefill_batched(
        self, input_ids, k_bufs, v_bufs, attn=None, lengths=None
    ):
        """TRUE batched prefill for B uniform-length prompts (B>1) -- the path
        this task adds to replace the host-side per-row `forward` loop.

        PAD-TO-BUCKET (task qwen3-4b-sm100-serve-cbatch-pad): `lengths` is an
        optional per-row real-length tensor/list (len B). When given, rows may
        be PADDED to a common bucket width T (pad tokens APPENDED after each
        row's real tokens); the last-token logits are gathered at each row's
        REAL last position ``lengths[b]-1`` instead of the uniform ``T-1``.
        Correctness: attention is causal + block-diagonal, so a real query at
        position p<lengths[b] attends only keys 0..p (all real) -- pad tokens
        sit AFTER the real tokens and never enter a real position's attention.
        RoPE positions for real tokens are unchanged (0..lengths[b]-1). Callers
        must copy back only ``[:lengths[b]]`` of the KV per row (pad KV is
        discarded), so the real rows are numerically identical to the unpadded
        B=1 `forward_prefill`. When ``lengths is None`` behaviour is the exact
        prior uniform path (last = T-1).

        `input_ids`: (B, T) long. `k_bufs`/`v_bufs`: per-layer (B, max_len, n_kv,
        head_dim) buffers into which each row's `[:, :T]` KV is written (the
        post-qk-norm / post-rope k and projected v -- identical SEMANTICS to
        `forward_prefill`'s cache append). Returns (B, vocab) LAST-token logits
        (only the last token of each row is needed for TTFT, so lm_head runs on
        B rows, not B*T).

        Runs the SAME fused kernels as `forward_prefill` (flashinfer norm /
        fused_add_rmsnorm / fused rope, and fused SwiGLU silu_and_mul) over the
        flattened N=B*T token axis, one set of GEMMs for all rows instead of B
        sequential eager `forward`s.

        Attention: `attn` is an optional per-row causal attention callable
        `attn(q, k, v) -> (N, n_heads, d)` in packed token-major (NHD) layout
        (flashinfer ragged/varlen prefill -- no transpose/reshape copy). When
        `attn is None`, falls back to `_attn_prefill_batched` (F.sdpa over
        (B, heads, T, d) with a transpose+reshape). Both compute the same
        block-diagonal causal triangle (row b attends only its own T tokens).

        NUMERICS: every op here is per-row independent -- a GEMM output row
        depends only on its own input row, norm/rope are per-token, attention is
        block-diagonal -- so this is the batched twin of `forward_prefill`, same
        <=1-ULP faithful class the teacher-forced gate accepts."""
        w = self.w
        B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
        N = B * T
        # Each row spans positions 0..T-1 (fresh prefill, no cached prefix),
        # laid out row-major so the tile matches input_ids.reshape(N).
        positions = torch.arange(T, device=self.device).repeat(B)  # (N,)
        src_swiglu = self._bp_src_swiglu
        if src_swiglu:
            if self._src_swiglu_buf is None or self._src_swiglu_buf.shape[0] < N:
                # Grow-only so a captured graph keeps a stable pointer across
                # replays. Compact width + one row of headroom for the
                # over-declared output view (see dg_swiglu.gate_up_swiglu).
                self._src_swiglu_buf = torch.empty(
                    (N + 1, self.intermediate_size),
                    device=self.device,
                    dtype=self.dtype,
                )
            # DeepGEMM's tile heuristics are M-dependent, and the fused epilogue
            # only tiles some BLOCK_N. Probe each new M ONCE (this runs on the
            # eager warmup call, before any graph capture) and fall back to the
            # unfused path rather than risking a JIT failure mid-replay.
            ok = self._src_swiglu_m_ok.get(N)
            if ok is None:
                # DeepGEMM only picks a fusible BLOCK_N at large M; below that
                # the JIT compile fails loudly (by design). Skip the pointless
                # doomed compile for short prefills, then probe once at large M
                # and fall back if the tile still isn't fusible.
                if N < self._source_swiglu_min_tokens:
                    ok = False
                else:
                    ok = dg_swiglu.shape_ok(
                        torch.zeros(
                            (N, self.hidden_size), device=self.device, dtype=self.dtype
                        ).normal_(0, 0.02),
                        self.gate_up_w_swiglu[0],
                        self.gate_up_w[0],
                        self._src_swiglu_buf,
                    )
                self._src_swiglu_m_ok[N] = ok
            if (
                not ok
                and self.model_plan is not None
                and not self._source_swiglu_shape_fallback
            ):
                raise RuntimeError(
                    "Qwen3 execution plan forbids source-SwiGLU shape fallback "
                    f"for batched prefill M={N}"
                )
            src_swiglu = ok
        # Opt-in fp8 projection GEMMs, the batched twin of forward_prefill's fp8
        # path (task qwen3-4b-sm100-batched-prefill-fp8). The FLOP-heavy q/o/
        # gate_up/down GEMMs run rowwise dynamic fp8 over the flattened N=B*T
        # token axis; k/v stay bf16 (tiny N, feed the KV cache). The per-token
        # activation quant amortizes over N rows, so the auto gate is on N here
        # (the GEMM M dimension) rather than T. Forced fp8 mode has _fp8_min_t=0.
        # Define fp8 BEFORE any use (SGL qk/rope/store path may run under fp8).
        fp8 = self._fp8_prefill and N >= self._fp8_min_t
        # DeepGEMM block-scaled fp8 for the batched projection GEMMs (opt-in,
        # ENGINETAILOR_FP8_GEMM=deepgemm). Batched-only: the B=1 forward_prefill keeps the
        # accepted rowwise _scaled_mm (see __init__ / RESULT.md). The activation
        # is group-128 quantized ONCE per shared attn/mlp input and reused across
        # q/k/v, exactly like the rowwise path.
        fp8_dg = fp8 and self._bp_fp8_dg
        # Fold the qkv-input / gate_up-input act quants into the residual-add norm
        # (task qwen3-4b-sm100-fp8-quant-fuse). Only on the fp8 DeepGEMM path with
        # shared-input fp8 k/v (so the normed bf16 x is needed by nothing but the
        # quant) and the split-QKV layout that calls dg_quantize_act.
        fold_nq = (
            self._bp_fused_norm_quant
            and fp8_dg
            and self._prefill_fp8_kv
            and self._bp_split_qkv
        )
        # SGL prelude: default-on for bf16 and fp8. Under fp8, MODE=full
        # auto-downgrades to rope_store (FlashInfer qk-norm) unless ENGINETAILOR_BP_SGL_MODE
        # is set explicitly — SGL qknorm needs ENGINETAILOR_BP_SGL_REF_RESIDUAL=1 to be
        # correct, and that path is too slow for default.
        # Merged-QKV is bf16-only and needs the SGL prelude (the stride-generic
        # consumer that makes the strided q/k/v views free). See the projection
        # block below for the VERDICT.
        merged_qkv = self._bp_merged_qkv and not fp8
        if (
            self._bp_sgl_qk_rope_store
            and (self._bp_split_qkv or merged_qkv)
            and (not fp8 or self._bp_sgl_fp8)
        ):
            row_base = torch.arange(
                B, device=self.device, dtype=torch.int32
            ).repeat_interleave(T)
            sgl_out_loc = row_base * int(k_bufs[0].shape[1]) + positions.to(torch.int32)
        else:
            sgl_out_loc = None
        if sgl_out_loc is not None:
            mode = self._bp_sgl_mode
            if fp8 and not self._bp_sgl_mode_explicit and mode == "full":
                mode = "rope_store"
        else:
            mode = ""
        rope_backend = self.rope_backend
        if rope_backend == "flashinfer":
            cos, sin, rope_pos = None, None, positions.to(torch.int32)
        else:
            cos, sin, rope_pos = *self._cos_sin(positions), positions
        # Opt-in coherent stack for SGL qknorm under fp8 (slow: unfused reference
        # residuals). Dual-gate baseline also uses reference qk-norm when set.
        use_ref_residual = bool(
            fp8
            and self._bp_sgl_fp8
            and self._bp_sgl_ref_residual
            and self._bp_sgl_mode in ("full", "qknorm")
        )
        bp_norm = rmsnorm if use_ref_residual else self._norm
        if use_ref_residual:
            bp_add_norm = add_rmsnorm_ref
        elif self._bp_sgl_add_norm and not fp8:
            # bf16 only — the fp8 board's top-1 depends on the FlashInfer stack.
            bp_add_norm = fused_add_rmsnorm_sgl
        else:
            bp_add_norm = self._add_norm
        flat_ids = input_ids.reshape(N)
        h = w["model.embed_tokens.weight"][flat_ids]  # (N, hidden)
        residual = h
        delta = None
        side = None
        if self._bp_kv_overlap:
            if self._bp_side_stream is None:
                self._bp_side_stream = torch.cuda.Stream()
            side = self._bp_side_stream
        for i in range(self.n_layers):
            p = f"model.layers.{i}."

            # --- attention block ---
            # Fold residual-add + input norm + qkv-input group quant into ONE
            # kernel on the fp8 DeepGEMM path (a_qkv = DeepGEMM A operand); the
            # bf16 normed x is never materialized. Layer 0 (delta is None) has no
            # residual add -> two-kernel path.
            a_qkv = None
            if fold_nq and delta is not None:
                a_qkv, residual = fused_norm_quant.fused_add_rmsnorm_group_quant(
                    delta, residual, w[p + "input_layernorm.weight"], self.eps
                )
                x = None
            elif delta is None:
                x = bp_norm(residual, w[p + "input_layernorm.weight"], self.eps)
            else:
                x, residual = bp_add_norm(
                    delta, residual, w[p + "input_layernorm.weight"], self.eps
                )
            if merged_qkv:
                # ONE (N, q+2kv) GEMM instead of three, handing the SGL prelude
                # STRIDED q/k/v views of the fused buffer -- no .contiguous().
                #
                # VERDICT (WIN, MERGED / task qwen3-4b-sm100-bf16-gemm-tail):
                # bf16 batched-prefill default. This is NOT a retry of the
                # rejected packed-qkv retile -- the PRECONDITION FLIPPED. The
                # split-QKV win (2026-07-17) existed because FlashInfer's
                # fused_rmsnorm reshape(-1,D)'d its input, so a strided (N,H,D)
                # view cost a per-head COPY. The SGL prelude that landed on
                # 2026-07-20 replaced that consumer: `fused_inplace_qknorm` and
                # `apply_rope_inplace_with_kvcache` take INDEPENDENT SYMBOLIC
                # q/k/v row strides (csrc TensorMatcher .with_strides({Sq,D,1});
                # qknorm.cuh even pre-offsets k by -num_qo_heads*head_dim,
                # i.e. it is written FOR this fused layout). So the strided views
                # are free here, and merging recovers the narrow-N tiling loss:
                # the k/v GEMMs (N=1024) run at ~1000 TF/s vs ~1620 TF/s for q
                # (profile: the `nvjet ... 2x1` cluster, 4.30 ms).
                #
                # Microbench (scratch/bench_merged_qkv_gemm.py, M=8192, K=2560):
                # split 3 GEMMs 0.1714 ms vs merged 0.1628 ms => -0.31 ms/prefill
                # at 36 layers. Critically, merged + 3x .contiguous() is 0.2876 ms
                # => +4.2 ms/prefill -- the copy costs 13x what the merge saves,
                # so this lever ONLY exists because every consumer is stride-safe.
                # Downstream SDPA on the strided views: output BIT-IDENTICAL
                # (maxabs 0.0) and 0.0841 vs 0.0867 ms, i.e. no penalty.
                #
                # Numerically identical to split-QKV: qkv_w is the row-cat of
                # q_w/k_w/v_w, so this is the same GEMM decomposition, and the
                # per-row slices carry the same values.
                qkv = linear(x, self.qkv_w[i])
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
                q = q.view(N, self.n_heads, self.head_dim)
                k = k.view(N, self.n_kv, self.head_dim)
                v = v.view(N, self.n_kv, self.head_dim)
            elif self._bp_split_qkv:
                # 3 contiguous GEMMs off the row-cat qkv weight views -> q_norm/
                # k_norm receive CONTIGUOUS (N,H,D) tensors, so fused_rmsnorm's
                # reshape(-1,D) is a free view (no per-head copy). Bit-identical to
                # the fused-qkv split (same weights). Mirrors the B=1 forward_prefill.
                # fp8: q always runs in fp8. k/v can also run in fp8 for the
                # widened-coverage candidate, sharing q's activation quant.
                if fp8:
                    if fp8_dg:
                        a = (
                            a_qkv
                            if a_qkv is not None
                            else fp8_backends.dg_quantize_act(x)
                        )
                        q = fp8_backends.dg_mm_prequant(
                            a, self.q_w_dg[i], self.q_w_dgs[i]
                        ).view(N, self.n_heads, self.head_dim)
                        if self._prefill_fp8_kv:
                            k = fp8_backends.dg_mm_prequant(
                                a, self.k_w_dg[i], self.k_w_dgs[i]
                            ).view(N, self.n_kv, self.head_dim)
                            v = fp8_backends.dg_mm_prequant(
                                a, self.v_w_dg[i], self.v_w_dgs[i]
                            ).view(N, self.n_kv, self.head_dim)
                        else:
                            k = linear(x, self.k_w[i]).view(N, self.n_kv, self.head_dim)
                            v = linear(x, self.v_w[i]).view(N, self.n_kv, self.head_dim)
                    else:
                        xq, xs = fp8_backends.quantize_act(
                            x,
                            backend=self._fp8_act_quant_backend,
                        )
                        q = fp8_backends.mm_prequant(
                            xq, xs, self.q_w_fp8[i], self.q_w_scale[i]
                        ).view(N, self.n_heads, self.head_dim)
                        if self._prefill_fp8_kv:
                            k = fp8_backends.mm_prequant(
                                xq, xs, self.k_w_fp8[i], self.k_w_scale[i]
                            ).view(N, self.n_kv, self.head_dim)
                            v = fp8_backends.mm_prequant(
                                xq, xs, self.v_w_fp8[i], self.v_w_scale[i]
                            ).view(N, self.n_kv, self.head_dim)
                        else:
                            k = linear(x, self.k_w[i]).view(N, self.n_kv, self.head_dim)
                            v = linear(x, self.v_w[i]).view(N, self.n_kv, self.head_dim)
                else:
                    q = linear(x, self.q_w[i]).view(N, self.n_heads, self.head_dim)
                    k = linear(x, self.k_w[i]).view(N, self.n_kv, self.head_dim)
                    v = linear(x, self.v_w[i]).view(N, self.n_kv, self.head_dim)
            else:
                qkv = linear(x, self.qkv_w[i])
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
                q = q.view(N, self.n_heads, self.head_dim)
                k = k.view(N, self.n_kv, self.head_dim)
                v = v.view(N, self.n_kv, self.head_dim)
            # Ablatable SGL prelude pieces, per effective mode (fp8 may downgrade).
            do_sgl_norm = mode in ("full", "qknorm")
            do_sgl_rope = mode in ("full", "rope", "rope_store")
            do_sgl_store = mode in ("full", "store", "rope_store")
            # full uses the fused rope+store kernel; rope_store does too;
            # rope / store run the pieces separately.
            do_sgl_fused_ropestore = mode in ("full", "rope_store")
            # Single-kernel path: fuse qk-norm INTO the rope+store kernel. Only
            # valid when the effective mode does BOTH (mode == "full", i.e. bf16)
            # and the coherent-residual research path is off (that path needs a
            # separate reference qk-norm to match the dual-gate baseline).
            do_sgl_qk_fuse = (
                self._bp_sgl_qk_fuse
                and do_sgl_norm
                and do_sgl_fused_ropestore
                and not use_ref_residual
            )
            if do_sgl_qk_fuse:
                sgl_jit_qk_fuse.apply_qknorm_rope_store(
                    q,
                    k,
                    v,
                    w[p + "self_attn.q_norm.weight"],
                    w[p + "self_attn.k_norm.weight"],
                    k_bufs[i].reshape(-1, self.kv_size),
                    v_bufs[i].reshape(-1, self.kv_size),
                    self._sgl_rope_cache(T),
                    positions.to(torch.int32),
                    sgl_out_loc,
                    self.eps,
                    is_neox=True,
                    rope_dim=self.head_dim,
                )
            elif do_sgl_norm:
                sgl_jit_ops.fused_inplace_qknorm(
                    q,
                    k,
                    w[p + "self_attn.q_norm.weight"],
                    w[p + "self_attn.k_norm.weight"],
                    self.eps,
                    head_dim=self.head_dim,
                )
            else:
                # Under fp8+ref-residual, use reference qk-norm so the dual-gate
                # baseline matches SGL qknorm (bit-exact with ops.rmsnorm.reference).
                qk_norm = rmsnorm if use_ref_residual else self._norm
                q = qk_norm(q, w[p + "self_attn.q_norm.weight"], self.eps)
                k = qk_norm(k, w[p + "self_attn.k_norm.weight"], self.eps)
            if do_sgl_qk_fuse:
                pass  # qk-norm + rope + store already done in one kernel above
            elif do_sgl_fused_ropestore:
                sgl_jit_ops.apply_rope_inplace_with_kvcache(
                    q,
                    k,
                    v,
                    k_bufs[i].reshape(-1, self.kv_size),
                    v_bufs[i].reshape(-1, self.kv_size),
                    self._sgl_rope_cache(T),
                    positions.to(torch.int32),
                    sgl_out_loc,
                    is_neox=True,
                    rope_dim=self.head_dim,
                )
            else:
                if do_sgl_rope:
                    sgl_jit_ops.apply_rope_inplace(
                        q,
                        k,
                        self._sgl_rope_cache(T),
                        positions.to(torch.int32),
                        is_neox=True,
                        rope_dim=self.head_dim,
                    )
                elif rope_backend == "flashinfer":
                    # Same cos/sin cache as SGL → bit-exact with apply_rope_inplace.
                    q, k = self._rope_qk_cos_sin_cache(q, k, positions, T)
                else:
                    q, k = apply_rope(
                        q,
                        cos,
                        sin,
                        k=k,
                        positions=rope_pos,
                        theta=self.rope_theta,
                        backend=rope_backend,
                    )
                if do_sgl_store:
                    # Flat (N, H*D) + scatter indices; mirrors fused rope+store layout.
                    sgl_jit_ops.store_cache(
                        k.reshape(N, self.kv_size).contiguous(),
                        v.reshape(N, self.kv_size).contiguous(),
                        k_bufs[i].reshape(-1, self.kv_size),
                        v_bufs[i].reshape(-1, self.kv_size),
                        sgl_out_loc,
                    )
                else:
                    # Mirror KV into the batched decode buffers: (N, n_kv, d) rows are
                    # row-major, so a (B, T, n_kv, d) view maps directly onto [:, :T].
                    # When overlap is on, issue the (strided) copy on a side stream so it
                    # runs concurrent with this layer's attention + o_proj + MLP GEMMs
                    # (which are compute-bound and leave HBM idle); it has no downstream
                    # dep in the prefill graph, and we JOIN before the next layer's GEMM
                    # reuses the k/v memory (graph-pool-safe).
                    kv_k = k.view(B, T, self.n_kv, self.head_dim)
                    kv_v = v.view(B, T, self.n_kv, self.head_dim)
                    if side is not None:
                        side.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(side):
                            k_bufs[i][:, :T].copy_(kv_k)
                            v_bufs[i][:, :T].copy_(kv_v)
                    else:
                        k_bufs[i][:, :T].copy_(kv_k)
                        v_bufs[i][:, :T].copy_(kv_v)
            if attn is not None:
                o = attn(q, k, v)  # (N, n_heads, d), token-major (no copy)
            else:
                o = self._attn_prefill_batched(q, k, v, B, T)
            o = o.reshape(N, self.n_heads * self.head_dim)
            if fp8:
                if fp8_dg:
                    attn_delta = fp8_backends.dg_linear(
                        o, self.o_w_dg[i], self.o_w_dgs[i]
                    )
                else:
                    attn_delta = fp8_backends.linear_fp8(
                        o,
                        self.o_w_fp8[i],
                        self.o_w_scale[i],
                        act_quant_backend=self._fp8_act_quant_backend,
                    )
            else:
                attn_delta = linear(o, w[p + "self_attn.o_proj.weight"])

            # --- swiglu mlp block ---
            # Fold residual-add + post-attn norm + gate_up-input group quant.
            a_mlp = None
            if fold_nq:
                a_mlp, residual = fused_norm_quant.fused_add_rmsnorm_group_quant(
                    attn_delta,
                    residual,
                    w[p + "post_attention_layernorm.weight"],
                    self.eps,
                )
                x = None
            else:
                x, residual = bp_add_norm(
                    attn_delta,
                    residual,
                    w[p + "post_attention_layernorm.weight"],
                    self.eps,
                )
            if fp8:
                if fp8_dg:
                    if a_mlp is not None:
                        gate_up = fp8_backends.dg_mm_prequant(
                            a_mlp, self.gate_up_w_dg[i], self.gate_up_w_dgs[i]
                        )
                    else:
                        gate_up = fp8_backends.dg_linear(
                            x, self.gate_up_w_dg[i], self.gate_up_w_dgs[i]
                        )
                    # SGL group-128 quant folds silu(gate)*up into the same pass.
                    a_down = fp8_backends.dg_swiglu_quant_act(gate_up)
                    delta = fp8_backends.dg_mm_prequant(
                        a_down, self.down_w_dg[i], self.down_w_dgs[i]
                    )
                elif self._bp_fused_swiglu_quant:
                    gate_up = fp8_backends.linear_fp8(
                        x,
                        self.gate_up_w_fp8[i],
                        self.gate_up_w_scale[i],
                        act_quant_backend=self._fp8_act_quant_backend,
                    )
                    hq, hs = fp8_backends.swiglu_quant_act(
                        gate_up,
                        act_quant_backend=self._fp8_act_quant_backend,
                    )
                    delta = fp8_backends.mm_prequant(
                        hq, hs, self.down_w_fp8[i], self.down_w_scale[i]
                    )
                else:
                    gate_up = fp8_backends.linear_fp8(
                        x,
                        self.gate_up_w_fp8[i],
                        self.gate_up_w_scale[i],
                        act_quant_backend=self._fp8_act_quant_backend,
                    )
                    delta = fp8_backends.linear_fp8(
                        self._batched_swiglu(gate_up),
                        self.down_w_fp8[i],
                        self.down_w_scale[i],
                        act_quant_backend=self._fp8_act_quant_backend,
                    )
            elif src_swiglu:
                # One kernel: the GEMM epilogue applies silu(gate)*up and writes
                # only `intermediate`, so no standalone silu_and_mul runs here.
                h_mlp = dg_swiglu.gate_up_swiglu(
                    x, self.gate_up_w_swiglu[i], self._src_swiglu_buf
                )
                delta = linear(h_mlp, w[p + "mlp.down_proj.weight"])
            else:
                gate_up = linear(x, self.gate_up_w[i])
                delta = linear(
                    self._batched_swiglu(gate_up), w[p + "mlp.down_proj.weight"]
                )
            if side is not None:
                # Join before next iteration frees/reuses this layer's k/v memory.
                torch.cuda.current_stream().wait_stream(side)

        x, residual = bp_add_norm(delta, residual, w["model.norm.weight"], self.eps)
        # Only the last token of each row drives TTFT -> lm_head on B rows.
        xr = x.view(B, T, -1)
        if lengths is None:
            last = xr[:, -1, :].contiguous()  # (B, hidden), uniform T-1
        else:
            # Pad-to-bucket: gather each row's REAL last position (lengths-1).
            if not torch.is_tensor(lengths):
                lengths = torch.as_tensor(lengths, device=self.device, dtype=torch.long)
            idx = (lengths.to(self.device, torch.long) - 1).clamp_min_(0)
            rows = torch.arange(B, device=self.device)
            last = xr[rows, idx, :].contiguous()  # (B, hidden)
        if fp8 and self._prefill_fp8_lm_head:
            return fp8_backends.linear_fp8(
                last,
                self.lm_head_w_fp8,
                self.lm_head_w_scale,
                act_quant_backend=self._fp8_act_quant_backend,
            )
        return linear(last, w["lm_head.weight"])  # (B, vocab)

    def forward_static(self, input_id, idx, k_buf, v_buf, key_pos):
        """Route the selected B=1 implementation through one compatibility seam.

        The independent BF16 subset has an explicit target runtime; FP8 and
        other existing portfolios retain their original candidate bodies.
        VERDICT: code organization only, no new hardware/performance claim.
        """
        from enginetailor.models.qwen3.target_adapter import forward_static
        return forward_static(self, input_id, idx, k_buf, v_buf, key_pos)

    def forward_static_batched(
        self,
        input_ids,
        idx,
        batch_idx,
        k_buf,
        v_buf,
        key_pos,
        exact_len=False,
        uniform_index=False,
        kv_buf=None,
    ):
        """`forward_static` with a batch dimension: decode B sequences in ONE
        step. This is the throughput lever -- decode is launch/memory-bound, so
        B sequences cost barely more than 1, and tokens/sec scales with B.

        Everything is the same as the single-sequence path, just with a leading
        B: per-sequence positions (idx), per-sequence KV buffers of shape
        (B, max_len, n_kv, d), and a per-sequence length mask. KV for each
        sequence is scattered to its own row via advanced indexing. Static
        shapes (B fixed) -> still one CUDA graph.

        `kv_buf` (optional, per-layer (B, max_len, 2, n_kv, d)): when provided and
        the qk-fused decode path is active, k and v are written together in ONE
        index_copy from the contiguous [k|v] tail of the fused qkv, instead of two
        separate writes. `k_buf`/`v_buf` are the index-0/1 views of `kv_buf` used
        for the attention read, so the write and read see the same storage. This
        is a layout-only change (identical values at identical positions).
        """
        w = self.w
        B = input_ids.shape[0]
        rope_backend = self.rope_backend
        if rope_backend == "flashinfer":
            cos, sin, positions = None, None, idx.to(torch.int32)
        else:
            cos, sin, positions = *self._cos_sin(idx), idx
        h = w["model.embed_tokens.weight"][input_ids]  # (B, hidden)
        max_len = k_buf[0].shape[1]
        use_fi = self.attn_backend == "flashinfer"
        fi = self._fi_session(B, max_len) if use_fi else None
        idx0 = idx[:1]
        seq_lens = ((idx0 + 1).expand(B) if uniform_index else (idx + 1)).to(
            torch.int32
        )

        mask = None
        if not use_fi and not exact_len:
            neg = torch.finfo(self.dtype).min
            idx_for_mask = idx0 if uniform_index else idx
            allowed = key_pos.unsqueeze(0) <= idx_for_mask.unsqueeze(1)
            mask = torch.where(
                allowed,
                allowed.new_zeros((), dtype=self.dtype),
                torch.full((), neg, dtype=self.dtype, device=self.device),
            )
            mask = mask.view(1 if uniform_index else B, 1, 1, -1)

        residual = h
        delta = None
        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            if delta is None:
                x = self._norm(residual, w[p + "input_layernorm.weight"], self.eps)
            else:
                x, residual = self._add_norm(
                    delta, residual, w[p + "input_layernorm.weight"], self.eps
                )
            if self.gemm_backend == "torch-out":
                qkv = self._gemm(
                    x,
                    self.qkv_w[i],
                    self._torch_out_buffer("qkv", B, self.q_size + 2 * self.kv_size),
                )
            else:
                qkv = linear(x, self.qkv_w[i])
            if self.qk_backend == "sgl-fused" and self.rope_backend == "flashinfer":
                q, k, v = fused_qk_norm_rope_sgl_batched(
                    qkv,
                    self.q_size,
                    self.kv_size,
                    self.n_heads,
                    self.n_kv,
                    self.head_dim,
                    w[p + "self_attn.q_norm.weight"],
                    w[p + "self_attn.k_norm.weight"],
                    self.eps,
                    self.rope_theta,
                    positions,
                    B,
                )
            else:
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
                q = q.view(B, self.n_heads, self.head_dim)
                k = k.view(B, self.n_kv, self.head_dim)
                v = v.view(B, self.n_kv, self.head_dim)
                q = self._norm(q, w[p + "self_attn.q_norm.weight"], self.eps)
                k = self._norm(k, w[p + "self_attn.k_norm.weight"], self.eps)
                q, k = apply_rope(
                    q,
                    cos,
                    sin,
                    k=k,
                    positions=positions,
                    theta=self.rope_theta,
                    backend=rope_backend,
                )
            fused_kv = (
                kv_buf is not None
                and self.qk_backend == "sgl-fused"
                and self.rope_backend == "flashinfer"
            )
            if fused_kv:
                # k and v are the contiguous [k|v] tail of the fused qkv; write
                # both at once into the combined (B, max_len, 2, n_kv, d) buffer.
                kv_src = qkv[:, self.q_size :].view(B, 2, self.n_kv, self.head_dim)
                if uniform_index:
                    kv_buf[i].index_copy_(1, idx0, kv_src.unsqueeze(1))
                else:
                    kv_buf[i][batch_idx, idx] = kv_src
            elif uniform_index:
                # Fixed batched decode advances every row at the same position.
                # Use a dim-1 indexed write instead of per-row advanced indexing.
                k_buf[i].index_copy_(1, idx0, k.unsqueeze(1))
                v_buf[i].index_copy_(1, idx0, v.unsqueeze(1))
            else:
                k_buf[i][batch_idx, idx] = k  # scatter each seq's k/v to its own row
                v_buf[i][batch_idx, idx] = v
            if use_fi:
                o = fi.run(q, k_buf[i], v_buf[i], seq_lens).reshape(
                    B, self.n_heads * self.head_dim
                )
            else:
                qh = q.unsqueeze(2)  # (B, n_heads, 1, d)
                kh = k_buf[i].transpose(1, 2)  # (B, n_kv, max_len, d)
                vh = v_buf[i].transpose(1, 2)
                o = F.scaled_dot_product_attention(
                    qh, kh, vh, attn_mask=mask, scale=self.scale, enable_gqa=True
                )
                o = o.squeeze(2).reshape(B, self.n_heads * self.head_dim)
            if self.gemm_backend == "torch-out":
                attn_delta = self._gemm(
                    o,
                    w[p + "self_attn.o_proj.weight"],
                    self._torch_out_buffer("o", B, self.hidden_size),
                )
            else:
                attn_delta = linear(o, w[p + "self_attn.o_proj.weight"])

            x, residual = self._add_norm(
                attn_delta, residual, w[p + "post_attention_layernorm.weight"], self.eps
            )
            if self.gemm_backend == "torch-out":
                gate_up = self._gemm(
                    x,
                    self.gate_up_w[i],
                    self._torch_out_buffer("gate_up", B, 2 * self.intermediate_size),
                )
            else:
                gate_up = linear(x, self.gate_up_w[i])
            h_mlp = self._swiglu(gate_up)
            if self.gemm_backend == "torch-out":
                delta = self._gemm(
                    h_mlp,
                    w[p + "mlp.down_proj.weight"],
                    self._torch_out_buffer("down", B, self.hidden_size),
                )
            else:
                delta = linear(h_mlp, w[p + "mlp.down_proj.weight"])

        x, residual = self._add_norm(delta, residual, w["model.norm.weight"], self.eps)
        if self.gemm_backend == "torch-out":
            return self._gemm(
                x,
                w["lm_head.weight"],
                self._torch_out_buffer("lm_head", B, self.vocab_size),
            )  # (B, vocab)
        return linear(x, w["lm_head.weight"])  # (B, vocab)


# Definition-time identities for legacy instrumentation. If a profiler replaces
# these seams later, the adapter runs the original portfolio so measurements
# still reach the patched calls instead of silently bypassing attribution.
_B1_ORIGINAL_SYMBOLS = {
    "linear": linear,
    "apply_rope": apply_rope,
    "fused_qk_norm_rope_sgl": fused_qk_norm_rope_sgl,
    "_cos_sin": Qwen3._cos_sin,
    "_attn": Qwen3._attn,
    "_attn_prefill": Qwen3._attn_prefill,
    "_sgl_rope_cache": Qwen3._sgl_rope_cache,
}
