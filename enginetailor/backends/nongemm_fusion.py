"""Llama served-decode non-GEMM fusion candidates.

This module is intentionally consumed only from
``Llama.forward_static_batched`` through function-local imports.  The master
switch is read while that method is captured into a CUDA graph:

``ENGINETAILOR_LLAMA_DECODE_NONGEMM_FUSION=1``
    Enables the shipped candidate: in-place RoPE with one combined KV scatter,
    plus FlashInfer fused residual-add/RMSNorm.

``ENGINETAILOR_LLAMA_DECODE_NONGEMM_FUSION=0``
    Leaves the caller on its literal current-tip loop.

The master is default-ON after the fresh LS18R L2 win. Per-component flags
exist solely for focused attribution. The standalone SwiGLU candidate is
retained as a separately selectable default-OFF reject; it never follows the
master switch implicitly.

Inside the master-ON branch, ``ENGINETAILOR_NGF_KV`` owns the in-place RoPE choice and
``ENGINETAILOR_NGF_ADDNORM`` owns the fused norm choice; those component selectors
therefore supersede the older out-of-place RoPE/norm backend selectors for this
served path. Set the relevant component to 0, or use the master rollback, to
restore those legacy choices.
"""

from __future__ import annotations

import os


_STATE: dict[str, bool | None] = {"enabled": None}
_CORE_AVAILABLE: bool | None = None
_SWIGLU_AVAILABLE: bool | None = None


def _parse_switch(name: str, value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in ("1", "true", "on", "yes"):
        return True
    if normalized in ("0", "false", "off", "no"):
        return False
    raise ValueError(
        f"{name} must be one of 0|1|false|true|off|on|no|yes, "
        f"got {value!r}"
    )


def _env_enabled() -> bool:
    """VERDICT: WIN and default-ON.

    Fresh current-tip opposite-order VibeSys c16 A/B measured pair gains of
    +7.74% and +6.50%, with pooled throughput 3066.66 -> 3284.88 tok/s
    (+7.12%). Both focused B=16 hard batches passed at 98.32% and 98.58%;
    combined-KV is byte-identical and fused add/norm is <=1 BF16 ULP.
    ``ENGINETAILOR_LLAMA_DECODE_NONGEMM_FUSION=0`` is the byte-identical rollback.
    """
    return _parse_switch(
        "ENGINETAILOR_LLAMA_DECODE_NONGEMM_FUSION",
        os.environ.get("ENGINETAILOR_LLAMA_DECODE_NONGEMM_FUSION", "1"),
    )


def nongemm_fusion_enabled() -> bool:
    """Return the capture-time master selection, caching its first env read."""
    if _STATE["enabled"] is None:
        _STATE["enabled"] = _env_enabled()
    return bool(_STATE["enabled"])


def set_nongemm_fusion(enabled: bool) -> None:
    """Set the capture-time selection for a resident-model focused A/B."""
    _STATE["enabled"] = bool(enabled)


def _component_enabled(
    env_name: str,
    *,
    master: bool,
    default_when_master_on: bool,
) -> bool:
    # Master OFF is the absolute byte-identical rollback, even if a stale
    # component flag leaks into the environment.
    if not master:
        return False
    raw = os.environ.get(env_name)
    if raw is None or raw == "":
        return default_when_master_on
    return _parse_switch(env_name, raw)


def fusion_flags() -> tuple[bool, bool, bool]:
    """Return ``(combined_kv, swiglu_reject, fused_add_norm)`` for capture.

    ``combined_kv`` and ``fused_add_norm`` follow the master by default and may
    be overridden independently for focused timing.  ``swiglu_reject`` is a
    genuinely selectable but default-OFF arm: it requires both master ON and
    explicit ``ENGINETAILOR_NGF_SWIGLU=1``.
    """
    master = nongemm_fusion_enabled()
    combined_kv = _component_enabled(
        "ENGINETAILOR_NGF_KV", master=master, default_when_master_on=True
    )
    swiglu_reject = _component_enabled(
        "ENGINETAILOR_NGF_SWIGLU", master=master, default_when_master_on=False
    )
    fused_add_norm = _component_enabled(
        "ENGINETAILOR_NGF_ADDNORM", master=master, default_when_master_on=True
    )
    return combined_kv, swiglu_reject, fused_add_norm


def nongemm_fusion_available() -> bool:
    """Whether the two shipped FlashInfer primitives are available."""
    global _CORE_AVAILABLE
    if _CORE_AVAILABLE is None:
        try:
            import flashinfer

            _CORE_AVAILABLE = (
                hasattr(
                    flashinfer.rope,
                    "apply_rope_with_cos_sin_cache_inplace",
                )
                and hasattr(flashinfer.norm, "fused_add_rmsnorm")
            )
        except Exception:
            _CORE_AVAILABLE = False
    return _CORE_AVAILABLE


def rejected_swiglu_available() -> bool:
    """Whether the independently selectable rejected SwiGLU primitive exists."""
    global _SWIGLU_AVAILABLE
    if _SWIGLU_AVAILABLE is None:
        try:
            import flashinfer

            _SWIGLU_AVAILABLE = hasattr(flashinfer, "silu_and_mul")
        except Exception:
            _SWIGLU_AVAILABLE = False
    return _SWIGLU_AVAILABLE


def rope_inplace_qkv(
    qkv,
    q_size,
    kv_size,
    n_heads,
    n_kv,
    head_dim,
    cos,
    sin,
):
    """Rotate q/k in-place and expose the adjacent ``[k|v]`` tail.

    The cos/sin cache is built from Llama's own llama3-scaled tables, matching
    the current out-of-place fused RoPE path.  The returned ``kv`` view has
    shape ``(B, 2, n_kv, head_dim)`` and can be scattered into the decoder's
    existing combined KV storage in one operation.
    """
    import flashinfer

    from .rope import _pp_cos_sin_cache, _pp_local_positions

    batch = qkv.shape[0]
    cache = _pp_cos_sin_cache(cos, sin, head_dim)
    positions = _pp_local_positions(batch, qkv.device)
    q_view = qkv[:, :q_size]
    k_view = qkv[:, q_size:q_size + kv_size]
    flashinfer.rope.apply_rope_with_cos_sin_cache_inplace(
        positions,
        q_view,
        k_view,
        head_dim,
        cache,
        is_neox=True,
    )
    q = q_view.view(batch, n_heads, head_dim)
    kv = qkv[:, q_size:].view(batch, 2, n_kv, head_dim)
    return q, kv[:, 0], kv[:, 1], kv


def rejected_silu_and_mul(gate_up):
    """VERDICT: REJECTED and default-OFF.

    This named FlashInfer ``silu_and_mul`` arm replaces the two-operation
    ``F.silu(gate) * up`` activation, but archived focused B=16 teacher forcing
    scored 97.93% top-1 against the eager oracle, below the required 98% floor.
    It is retained for future requalification and is selectable only with
    master ON plus ``ENGINETAILOR_NGF_SWIGLU=1``; LS18R does not re-run it.
    """
    import flashinfer

    if not rejected_swiglu_available():
        raise RuntimeError(
            "ENGINETAILOR_NGF_SWIGLU=1 selected, but flashinfer.silu_and_mul "
            "is unavailable"
        )
    return flashinfer.silu_and_mul(gate_up.contiguous())


def fused_add_norm(delta, residual, weight, eps):
    """Fold BF16 residual addition into the following RMSNorm.

    FlashInfer mutates both inputs: ``residual += delta`` and ``delta`` becomes
    the normalized output.  The residual update retains the exact BF16 bytes;
    the normalization belongs to the accepted faithful (<=1 ULP) class.
    """
    import flashinfer

    flashinfer.norm.fused_add_rmsnorm(delta, residual, weight, eps)
    return delta, residual
