"""External MLX candidate: one Q/K RMSNorm-to-RoPE Metal call per layer.

``CANDIDATE_VARIANT = "metal-qk-norm-rope"`` installs the complete shipping
W8/lm-head/compiled-seam product first, then patches only the 28 Qwen3
Attention instances.  The fixed decode path replaces the accepted Q RMSNorm,
K RMSNorm, Q RoPE, and K RoPE chains with one threadgroup-local Metal kernel.
Every ineligible state calls the captured shipping Attention implementation.

The sole legal geometry is 24 threadgroups (16 Q heads plus 8 K heads), TG256,
and head dimension 128.  Each threadgroup reproduces the accepted FP32
sum-of-squares and weight multiply, explicitly rounds the normalized row to
BF16, then applies the accepted BF16 rotate-half/multiply/add order.  A
threadgroup barrier exposes the normalized row to its rotate-half partner; no
atomic or grid-wide barrier is used.

VERDICT (metal-qk-norm-rope, 2026-07-29): MERGED / DEFAULT-ON.  The fixed
TG256 implementation passed the unchanged gate at 127/128 plus B4 64/64,
split-prefill 2/2 and Paris; the control was convicted 0/128 plus 0/64.  Its
trace was exactly 626 dispatches with 28 decorated custom calls, 169 W8 QMV,
28 SDPA and 56 KV-copy calls, with every old Q/K norm/RoPE grid absent.
Pre-graduation product timing moved 9.198437 -> 7.960359 ms/token (B/A
0.865403, all six blocks negative, CV 1.884%); the default-on confirmation
moved 8.303318 -> 7.173209 (B/A 0.863897, all six negative, CV 1.531%).
TTFT and request-e2e guardrails passed both draws.  The explicit
``ENGINETAILOR_MLX_METAL_QK_NORM_ROPE=0`` kill switch restores the captured accepted
Attention path.
"""

from __future__ import annotations

import os
from typing import Any, Callable


CANDIDATE_VARIANT = "metal-qk-norm-rope"
ACCEPTED_BASE_VARIANT = "w8-lmhead"
KILL_SWITCH_ENV = "ENGINETAILOR_MLX_METAL_QK_NORM_ROPE"
EXPECTED_BATCH = 1
EXPECTED_LENGTH = 1
EXPECTED_Q_HEADS = 16
EXPECTED_K_HEADS = 8
EXPECTED_HEAD_DIM = 128
EXPECTED_THREADGROUP = 256
EXPECTED_THREADGROUPS = EXPECTED_Q_HEADS + EXPECTED_K_HEADS
EXPECTED_EPSILON = 1e-6
READS_PER_THREAD = 4
_KERNEL: Any | None = None


def _enabled(environ: dict[str, str] | None = None) -> bool:
    """Return the explicit candidate kill-switch state.

    Selecting the candidate enables its fixed kernel unless the operator sets
    ``ENGINETAILOR_MLX_METAL_QK_NORM_ROPE=0``.  That value restores the complete
    captured shipping Attention path without changing the selected model or
    any accepted-base state.
    """

    source = os.environ if environ is None else environ
    raw = source.get(KILL_SWITCH_ENV)
    if raw is None:
        return True
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"{KILL_SWITCH_ENV} must be one of 0/1/false/true/off/on, got {raw!r}"
    )


def _kernel_source() -> str:
    """Return the one fixed TG256/head-dim-128 Metal implementation."""

    return f"""
        uint lid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint simd_group = simdgroup_index_in_threadgroup;
        uint simd_groups = simdgroups_per_threadgroup;
        uint head = threadgroup_position_in_grid.x;
        bool is_q = head < {EXPECTED_Q_HEADS}u;
        uint local_head = is_q ? head : head - {EXPECTED_Q_HEADS}u;
        uint row_offset = local_head * {EXPECTED_HEAD_DIM}u;

        threadgroup float partials[32];
        threadgroup T normalized_row[{EXPECTED_HEAD_DIM}];
        float total = 0.0f;

        for (uint column = lid * {READS_PER_THREAD}u;
             column < {EXPECTED_HEAD_DIM}u;
             column += {EXPECTED_THREADGROUP * READS_PER_THREAD}u) {{
            #pragma unroll
            for (uint j = 0; j < {READS_PER_THREAD}u; ++j) {{
                uint c = column + j;
                if (c < {EXPECTED_HEAD_DIM}u) {{
                    T activation = is_q
                        ? q_input[row_offset + c]
                        : k_input[row_offset + c];
                    float value = static_cast<float>(activation);
                    float squared = value * value;
                    total = total + squared;
                }}
            }}
        }}

        total = simd_sum(total);
        if (lane == 0u) {{
            partials[simd_group] = total;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_group == 0u) {{
            float group_value = lane < simd_groups ? partials[lane] : 0.0f;
            group_value = simd_sum(group_value);
            if (lane == 0u) {{
                partials[0] = group_value;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inverse_rms = metal::precise::rsqrt(
            partials[0] * 0.0078125f + 0.000001f);
        if (lid < {EXPECTED_HEAD_DIM}u) {{
            uint column = lid;
            T activation = is_q
                ? q_input[row_offset + column]
                : k_input[row_offset + column];
            float value = static_cast<float>(activation);
            float scaled = value * inverse_rms;
            float weight = is_q ? q_weight[column] : k_weight[column];
            float weighted = scaled * weight;
            normalized_row[column] = static_cast<T>(weighted);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid < {EXPECTED_HEAD_DIM}u) {{
            uint column = lid;
            uint partner = column < 64u ? column + 64u : column - 64u;
            T normalized = normalized_row[column];
            T rotate_half = column < 64u
                ? static_cast<T>(-normalized_row[partner])
                : normalized_row[partner];
            T cos_value = static_cast<T>(cos_row[column]);
            T sin_value = static_cast<T>(sin_row[column]);
            T left = static_cast<T>(normalized * cos_value);
            T right = static_cast<T>(rotate_half * sin_value);
            T rotated = static_cast<T>(left + right);
            if (is_q) {{
                q_output[row_offset + column] = rotated;
            }} else {{
                k_output[row_offset + column] = rotated;
            }}
        }}
    """


def _metal_kernel():
    """Build/cache the fixed lazy Metal kernel without work at module import."""

    global _KERNEL
    if _KERNEL is None:
        import mlx.core as mx

        _KERNEL = mx.fast.metal_kernel(
            name="enginetailor_metal_qk_norm_rope_tg256_hd128",
            input_names=(
                "q_input",
                "k_input",
                "q_weight",
                "k_weight",
                "cos_row",
                "sin_row",
            ),
            output_names=("q_output", "k_output"),
            source=_kernel_source(),
            ensure_row_contiguous=True,
        )
    return _KERNEL


def metal_qk_norm_rope(
    q_input: Any,
    k_input: Any,
    q_weight_fp32: Any,
    k_weight_fp32: Any,
    cos_row_bf16: Any,
    sin_row_bf16: Any,
    *,
    eps: float,
) -> tuple[Any, Any]:
    """Run the sole fixed kernel and return Q/K in attention layout."""

    import mlx.core as mx

    expected_q = (
        EXPECTED_BATCH,
        EXPECTED_LENGTH,
        EXPECTED_Q_HEADS,
        EXPECTED_HEAD_DIM,
    )
    expected_k = (
        EXPECTED_BATCH,
        EXPECTED_LENGTH,
        EXPECTED_K_HEADS,
        EXPECTED_HEAD_DIM,
    )
    if tuple(q_input.shape) != expected_q or q_input.dtype != mx.bfloat16:
        raise TypeError(
            f"metal Q input must be {expected_q}/bfloat16, "
            f"got {tuple(q_input.shape)}/{q_input.dtype}"
        )
    if tuple(k_input.shape) != expected_k or k_input.dtype != mx.bfloat16:
        raise TypeError(
            f"metal K input must be {expected_k}/bfloat16, "
            f"got {tuple(k_input.shape)}/{k_input.dtype}"
        )
    for label, weight in (
        ("q", q_weight_fp32),
        ("k", k_weight_fp32),
    ):
        if (
            tuple(weight.shape) != (EXPECTED_HEAD_DIM,)
            or weight.dtype != mx.float32
        ):
            raise TypeError(
                f"{label}_weight must be (128,)/float32, "
                f"got {tuple(weight.shape)}/{weight.dtype}"
            )
    for label, row in (("cos", cos_row_bf16), ("sin", sin_row_bf16)):
        if int(row.size) != EXPECTED_HEAD_DIM or row.dtype != mx.bfloat16:
            raise TypeError(
                f"{label}_row must contain 128 bfloat16 values, "
                f"got {tuple(row.shape)}/{row.dtype}"
            )
    if float(eps) != EXPECTED_EPSILON:
        raise ValueError(
            f"metal Q/K norm-RoPE is fixed to eps={EXPECTED_EPSILON}, got {eps}"
        )

    q_shape = (
        EXPECTED_BATCH,
        EXPECTED_Q_HEADS,
        EXPECTED_LENGTH,
        EXPECTED_HEAD_DIM,
    )
    k_shape = (
        EXPECTED_BATCH,
        EXPECTED_K_HEADS,
        EXPECTED_LENGTH,
        EXPECTED_HEAD_DIM,
    )
    return tuple(
        _metal_kernel()(
            inputs=(
                q_input,
                k_input,
                q_weight_fp32,
                k_weight_fp32,
                cos_row_bf16,
                sin_row_bf16,
            ),
            template=[("T", mx.bfloat16)],
            grid=(EXPECTED_THREADGROUPS * EXPECTED_THREADGROUP, 1, 1),
            threadgroup=(EXPECTED_THREADGROUP, 1, 1),
            output_shapes=(q_shape, k_shape),
            output_dtypes=(mx.bfloat16, mx.bfloat16),
        )
    )


def _norm_weight_fp32(norm: Any) -> Any | None:
    """Read the accepted compiled seam's memo without creating it."""

    state = getattr(norm, "_enginetailor_norm_weight_fp32", None)
    if state is None:
        compiled = getattr(norm, "_enginetailor_compiled_norm", None)
        if isinstance(compiled, tuple) and compiled:
            state = compiled[0]
    return state


def _accepted_rope_tables(rope: Any, dtype: Any, end: int) -> tuple[Any, ...] | None:
    """Return an already-materialized accepted table that covers ``end``."""

    tables = getattr(rope, "_enginetailor_rope_tables", None)
    if (
        not isinstance(tables, tuple)
        or len(tables) != 4
        or tables[0] != dtype
        or int(tables[1]) < end
    ):
        return None
    return tables


def _routing_state(attention: Any, x: Any, cache: Any) -> dict[str, Any] | None:
    """Return fixed fast-path state, or ``None`` for captured-shipping fallback."""

    import mlx.core as mx

    if not _enabled():
        return None
    if cache is None or tuple(x.shape[:2]) != (EXPECTED_BATCH, EXPECTED_LENGTH):
        return None
    if x.dtype != mx.bfloat16:
        return None
    if (
        int(getattr(attention, "n_heads", -1)) != EXPECTED_Q_HEADS
        or int(getattr(attention, "n_kv_heads", -1)) != EXPECTED_K_HEADS
        or int(attention.q_norm.weight.shape[-1]) != EXPECTED_HEAD_DIM
        or int(attention.k_norm.weight.shape[-1]) != EXPECTED_HEAD_DIM
    ):
        return None
    q_eps = float(getattr(attention.q_norm, "eps", float("nan")))
    k_eps = float(getattr(attention.k_norm, "eps", float("nan")))
    if q_eps != EXPECTED_EPSILON or k_eps != q_eps:
        return None
    q_weight = _norm_weight_fp32(attention.q_norm)
    k_weight = _norm_weight_fp32(attention.k_norm)
    if (
        q_weight is None
        or k_weight is None
        or q_weight.dtype != mx.float32
        or k_weight.dtype != mx.float32
    ):
        return None
    offset = int(cache.offset)
    if offset < 0:
        return None
    tables = _accepted_rope_tables(attention.rope, x.dtype, offset + 1)
    if tables is None:
        return None
    return {
        "offset": offset,
        "q_weight": q_weight,
        "k_weight": k_weight,
        "cos_row": tables[2][:, :, offset : offset + 1, :],
        "sin_row": tables[3][:, :, offset : offset + 1, :],
        "eps": q_eps,
    }


def _candidate_attention(
    attention: Any,
    x: Any,
    mask: Any,
    cache: Any,
    state: dict[str, Any],
) -> Any:
    """Stock Qwen3 Attention with only Q/K norm+RoPE replaced."""

    import mlx_lm.models.qwen3 as qwen3_module

    B, L, _ = x.shape
    queries = attention.q_proj(x)
    keys = attention.k_proj(x)
    values = attention.v_proj(x)
    queries = queries.reshape(B, L, attention.n_heads, EXPECTED_HEAD_DIM)
    keys = keys.reshape(B, L, attention.n_kv_heads, EXPECTED_HEAD_DIM)
    if queries.dtype != x.dtype or keys.dtype != x.dtype:
        raise TypeError("candidate Q/K projections drifted from BF16")
    queries, keys = metal_qk_norm_rope(
        queries,
        keys,
        state["q_weight"],
        state["k_weight"],
        state["cos_row"],
        state["sin_row"],
        eps=state["eps"],
    )
    values = values.reshape(B, L, attention.n_kv_heads, -1).transpose(
        0, 2, 1, 3
    )
    keys, values = cache.update_and_fetch(keys, values)
    output = qwen3_module.scaled_dot_product_attention(
        queries,
        keys,
        values,
        cache=cache,
        scale=attention.scale,
        mask=mask,
    )
    output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
    return attention.o_proj(output)


def _attention_dispatch(shipping_call: Callable[..., Any]) -> Callable[..., Any]:
    """Capture the complete shipping fallback before patching Attention."""

    def dispatch(self, x, mask=None, cache=None):
        state = _routing_state(self, x, cache)
        if state is None:
            return shipping_call(self, x, mask, cache)
        return _candidate_attention(self, x, mask, cache, state)

    dispatch.__name__ = "enginetailor_metal_qk_norm_rope_attention"
    return dispatch


def install(runner: Any) -> Callable[[], None]:
    """Install the accepted W8 product, then patch only 28 Attention objects."""

    from enginetailor.models.mlx import candidate_w8_lmhead as accepted_base

    model = runner.model
    layers = list(getattr(model, "layers", ()))
    if len(layers) != 28:
        raise ValueError(
            f"metal-qk-norm-rope requires exactly 28 Qwen3 layers, got {len(layers)}"
        )

    base_cleanup = accepted_base.install(runner)
    attentions: list[Any] = []
    try:
        for layer in layers:
            attention = layer.self_attn
            shipping_call = type(attention).__call__
            runner.install_private_call(
                attention,
                _attention_dispatch(shipping_call),
                "metal_qk_norm_rope",
            )
            attentions.append(attention)
    except BaseException:
        if base_cleanup is not None:
            base_cleanup()
        raise

    accepted_quantization = dict(
        getattr(runner, "w8_quantization", None) or {}
    )
    runner.w8_quantization = {
        **accepted_quantization,
        "lane": CANDIDATE_VARIANT,
        "accepted_base_lane": accepted_quantization.get("lane"),
    }
    runner.metal_qk_norm_rope = {
        "lane": CANDIDATE_VARIANT,
        "accepted_base": accepted_base.CANDIDATE_VARIANT,
        "layers": len(layers),
        "threadgroups_per_call": EXPECTED_THREADGROUPS,
        "q_heads": EXPECTED_Q_HEADS,
        "k_heads": EXPECTED_K_HEADS,
        "head_dim": EXPECTED_HEAD_DIM,
        "threadgroup": EXPECTED_THREADGROUP,
        "reads_per_thread": READS_PER_THREAD,
        "explicit_bf16_normalized_intermediate": True,
        "global_barrier": False,
        "default_enabled_when_selected": True,
        "kill_switch_env": KILL_SWITCH_ENV,
        "captured_shipping_fallback": True,
    }

    def cleanup() -> None:
        if base_cleanup is not None:
            base_cleanup()

    return cleanup
