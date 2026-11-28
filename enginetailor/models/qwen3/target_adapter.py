"""Resolve legacy choices into the independent target or the original portfolio.

No environment is re-read: construction already resolved plan/environment policy.
Unsupported portfolios execute their original implementation, not a BF16 downgrade.
The standalone target never imports this compatibility module or the old model.
"""

from __future__ import annotations

from types import MappingProxyType

import torch

from enginetailor.backends import mlp as mlp_backends

from .sm103_bf16_b1 import Binding, PreparedWeights, Qwen3B1
from .sm103_bf16_b1 import forward as target_forward
from .sm103_bf16_b1.weights import Dimensions


def _mlp_name(fn):
    for name in ("torch", "flashinfer-swiglu", "sgl-swiglu", "native-swiglu"):
        if fn is mlp_backends.get(name):
            return name
    return None


def legacy_reason(model):
    """Inspectable compatibility route; return None only for supported bindings."""
    if model.w["model.embed_tokens.weight"].device.type != "cuda" and (
        model.norm_backend == "flashinfer"
        or model.rope_backend == "flashinfer"
        or model._b1_qk_fuse
        or _mlp_name(model._prefill_swiglu) not in (None, "torch")
        or _mlp_name(model._swiglu) not in (None, "torch")
    ):
        return "legacy CPU optional-backend behavior"
    from . import model as original_module

    originals = original_module._B1_ORIGINAL_SYMBOLS
    for name in ("linear", "apply_rope", "fused_qk_norm_rope_sgl"):
        if getattr(original_module, name) is not originals[name]:
            return f"instrumented module seam: {name}"
    for name in ("_cos_sin", "_attn", "_attn_prefill", "_sgl_rope_cache"):
        current = getattr(model, name, None)
        if getattr(current, "__func__", current) is not originals[name]:
            return f"overridden model seam: {name}"
    if model.dtype != torch.bfloat16:
        return "non-BF16 weights"
    if model._fp8_prefill:
        return "FP8 prefill portfolio"
    if model._pp_src_swiglu:
        return "source-fused prefill SwiGLU portfolio"
    if model.attn_backend != "sdpa":
        return "non-SDPA decode attention"
    if model.gemm_backend != "torch":
        return "alternative decode GEMM"
    if model.norm_backend not in ("reference", "torch_fused", "flashinfer"):
        return "alternative norm"
    if model.rope_backend not in ("reference", "flashinfer"):
        return "alternative RoPE"
    if _mlp_name(model._prefill_swiglu) is None or _mlp_name(model._swiglu) is None:
        return "custom activation callable"
    return None


def _engine(model):
    # A selected SGL QK backend is inactive in the original path when RoPE
    # is reference; preserve that exact selection rule.
    binding = Binding(
        norm=model.norm_backend,
        rope=model.rope_backend,
        qk="sgl-fused"
        if model.qk_backend == "sgl-fused" and model.rope_backend == "flashinfer"
        else "separate",
        prefill_mlp=_mlp_name(model._prefill_swiglu),
        decode_mlp=_mlp_name(model._swiglu),
        prefill_qk_store=bool(model._b1_qk_fuse),
    )
    engine = getattr(model, "_standalone_qwen3_engine", None)
    if engine is None or engine.binding != binding:
        dims = Dimensions(
            model.n_layers,
            model.n_heads,
            model.n_kv,
            model.head_dim,
            model.hidden_size,
            model.intermediate_size,
            model.vocab_size,
            model.eps,
        )
        prepared = PreparedWeights(
            dims,
            MappingProxyType(model.w),
            tuple(model.qkv_w),
            tuple(model.gate_up_w),
            model.inv_freq,
            float(model.rope_theta),
        )
        engine = Qwen3B1(prepared, binding)
        model._standalone_qwen3_engine = engine
    # Legacy tools replace these per-instance seams for profiling/A-B. Preserve
    # those callables without putting a legacy model reference into the target.
    engine._norm = model._norm
    engine._prefill_mlp = model._prefill_swiglu
    engine._decode_mlp = model._swiglu
    add, eps = model._add_norm, model.eps
    engine.add_norm = lambda delta, residual, weight: add(delta, residual, weight, eps)
    return engine


def forward_prefill(model, input_ids, cache):
    reason = legacy_reason(model)
    # Old constructors may resolve fused kernels on CPU when optional packages
    # happen to be importable. Do not re-interpret that existing behavior.
    if reason is not None:
        from .standalone_b1 import forward_prefill as legacy

        return legacy(model, input_ids, cache)
    return target_forward.prefill(_engine(model), input_ids, cache)


def forward_static(model, input_id, idx, k_buf, v_buf, key_pos):
    if legacy_reason(model) is not None:
        from .standalone_b1 import forward_static as legacy

        return legacy(model, input_id, idx, k_buf, v_buf, key_pos)
    return target_forward.static(_engine(model), input_id, idx, k_buf, v_buf, key_pos)
