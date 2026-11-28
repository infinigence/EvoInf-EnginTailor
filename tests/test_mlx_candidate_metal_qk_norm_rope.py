"""Focused checks for the fixed ``metal-qk-norm-rope`` candidate."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import enginetailor.models.mlx.candidate_metal_qk_norm_rope as candidate
from enginetailor.models.mlx.runner import (
    DEFAULT_MLX_VARIANT,
    EXTERNAL_MLX_CANDIDATE_MODULES,
    MLX_VARIANTS,
)


def _shaped(mx, shape, modulus, shift):
    size = 1
    for dimension in shape:
        size *= dimension
    return (
        (mx.arange(size, dtype=mx.float32) % modulus) / float(modulus) - shift
    ).reshape(shape).astype(mx.bfloat16)


def _reference(mx, x, weight, cos, sin):
    x_fp32 = x.astype(mx.float32)
    normalized = (
        x_fp32
        * mx.rsqrt(
            mx.mean(mx.square(x_fp32), axis=-1, keepdims=True)
            + candidate.EXPECTED_EPSILON
        )
        * weight
    ).astype(mx.bfloat16)
    normalized = normalized.transpose(0, 2, 1, 3)
    half = candidate.EXPECTED_HEAD_DIM // 2
    rotate_half = mx.concatenate(
        (-normalized[..., half:], normalized[..., :half]), axis=-1
    )
    return normalized * cos + rotate_half * sin


def _routing_fixture(mx, *, offset=7, rows=16):
    q_norm = SimpleNamespace(
        weight=mx.zeros((128,), dtype=mx.bfloat16),
        eps=1e-6,
        _enginetailor_norm_weight_fp32=mx.ones((128,), dtype=mx.float32),
    )
    k_norm = SimpleNamespace(
        weight=mx.zeros((128,), dtype=mx.bfloat16),
        eps=1e-6,
        _enginetailor_norm_weight_fp32=mx.ones((128,), dtype=mx.float32),
    )
    cos = _shaped(mx, (1, 1, rows, 128), 43, -0.2)
    sin = _shaped(mx, (1, 1, rows, 128), 37, 0.4)
    rope = SimpleNamespace(
        _enginetailor_rope_tables=(mx.bfloat16, rows, cos, sin)
    )
    attention = SimpleNamespace(
        n_heads=16,
        n_kv_heads=8,
        q_norm=q_norm,
        k_norm=k_norm,
        rope=rope,
    )
    x = mx.zeros((1, 1, 1024), dtype=mx.bfloat16)
    cache = SimpleNamespace(offset=offset)
    return attention, x, cache


def test_registry_and_geometry_are_exact():
    assert candidate.CANDIDATE_VARIANT == "metal-qk-norm-rope"
    assert DEFAULT_MLX_VARIANT == candidate.CANDIDATE_VARIANT
    assert candidate.CANDIDATE_VARIANT not in EXTERNAL_MLX_CANDIDATE_MODULES
    spec = MLX_VARIANTS[candidate.CANDIDATE_VARIANT]()
    assert spec.metal_qk_norm_rope is True
    assert candidate.EXPECTED_THREADGROUPS == 24
    assert candidate.EXPECTED_THREADGROUP == 256
    assert candidate.EXPECTED_HEAD_DIM == 128
    source = candidate._kernel_source()
    assert "threadgroup_barrier" in source
    assert "threadgroup T normalized_row[128]" in source
    assert "atomic" not in source
    assert "simd_sum" in source


def test_fixed_kernel_matches_accepted_bf16_order_bit_for_bit():
    mx = pytest.importorskip("mlx.core")
    q = _shaped(mx, (1, 1, 16, 128), 97, 0.51)
    k = _shaped(mx, (1, 1, 8, 128), 89, 0.47)
    q_weight = _shaped(mx, (128,), 31, -0.5).astype(mx.float32)
    k_weight = _shaped(mx, (128,), 29, -0.6).astype(mx.float32)
    cos = _shaped(mx, (1, 1, 1, 128), 43, -0.2)
    sin = _shaped(mx, (1, 1, 1, 128), 37, 0.4)

    q_reference = _reference(mx, q, q_weight, cos, sin)
    k_reference = _reference(mx, k, k_weight, cos, sin)
    q_output, k_output = candidate.metal_qk_norm_rope(
        q,
        k,
        q_weight,
        k_weight,
        cos,
        sin,
        eps=1e-6,
    )
    mx.eval(q_reference, k_reference, q_output, k_output)
    assert tuple(q_output.shape) == (1, 16, 1, 128)
    assert tuple(k_output.shape) == (1, 8, 1, 128)
    assert q_output.dtype == mx.bfloat16
    assert k_output.dtype == mx.bfloat16
    assert mx.array_equal(
        mx.view(q_reference, mx.uint16), mx.view(q_output, mx.uint16)
    )
    assert mx.array_equal(
        mx.view(k_reference, mx.uint16), mx.view(k_output, mx.uint16)
    )


def test_fixed_kernel_rejects_dtype_shape_and_epsilon_drift():
    mx = pytest.importorskip("mlx.core")
    q = mx.zeros((1, 1, 16, 128), dtype=mx.bfloat16)
    k = mx.zeros((1, 1, 8, 128), dtype=mx.bfloat16)
    weight = mx.ones((128,), dtype=mx.float32)
    row = mx.ones((1, 1, 1, 128), dtype=mx.bfloat16)
    with pytest.raises(TypeError, match="Q input"):
        candidate.metal_qk_norm_rope(
            q.astype(mx.float32), k, weight, weight, row, row, eps=1e-6
        )
    with pytest.raises(TypeError, match="K input"):
        candidate.metal_qk_norm_rope(
            q, k[:, :, :, :64], weight, weight, row, row, eps=1e-6
        )
    with pytest.raises(TypeError, match="cos_row"):
        candidate.metal_qk_norm_rope(
            q, k, weight, weight, row.astype(mx.float32), row, eps=1e-6
        )
    with pytest.raises(ValueError, match="fixed to eps"):
        candidate.metal_qk_norm_rope(
            q, k, weight, weight, row, row, eps=1e-5
        )


def test_routing_consumes_existing_bf16_rows_without_promotion():
    mx = pytest.importorskip("mlx.core")
    attention, x, cache = _routing_fixture(mx)
    state = candidate._routing_state(attention, x, cache)
    assert state is not None
    assert state["cos_row"].dtype == mx.bfloat16
    assert state["sin_row"].dtype == mx.bfloat16
    assert tuple(state["cos_row"].shape) == (1, 1, 1, 128)
    assert mx.array_equal(
        state["cos_row"],
        attention.rope._enginetailor_rope_tables[2][:, :, cache.offset : cache.offset + 1],
    )
    assert vars(attention.rope).keys() == {"_enginetailor_rope_tables"}


@pytest.mark.parametrize(
    "mutation",
    [
        "kill_switch",
        "cache_missing",
        "batch",
        "length",
        "dtype",
        "q_heads",
        "k_heads",
        "head_dim",
        "epsilon",
        "q_memo",
        "k_memo",
        "table_dtype",
        "table_coverage",
    ],
)
def test_every_routing_miss_uses_fallback(monkeypatch, mutation):
    mx = pytest.importorskip("mlx.core")
    attention, x, cache = _routing_fixture(mx)
    if mutation == "kill_switch":
        monkeypatch.setenv(candidate.KILL_SWITCH_ENV, "0")
    elif mutation == "cache_missing":
        cache = None
    elif mutation == "batch":
        x = mx.zeros((2, 1, 1024), dtype=mx.bfloat16)
    elif mutation == "length":
        x = mx.zeros((1, 2, 1024), dtype=mx.bfloat16)
    elif mutation == "dtype":
        x = x.astype(mx.float32)
    elif mutation == "q_heads":
        attention.n_heads = 15
    elif mutation == "k_heads":
        attention.n_kv_heads = 7
    elif mutation == "head_dim":
        attention.k_norm.weight = mx.zeros((64,), dtype=mx.bfloat16)
    elif mutation == "epsilon":
        attention.k_norm.eps = 1e-5
    elif mutation == "q_memo":
        del attention.q_norm._enginetailor_norm_weight_fp32
    elif mutation == "k_memo":
        del attention.k_norm._enginetailor_norm_weight_fp32
    elif mutation == "table_dtype":
        tables = attention.rope._enginetailor_rope_tables
        attention.rope._enginetailor_rope_tables = (mx.float32, *tables[1:])
    elif mutation == "table_coverage":
        cache.offset = attention.rope._enginetailor_rope_tables[1]
    assert candidate._routing_state(attention, x, cache) is None


def test_captured_shipping_fallback_identity(monkeypatch):
    sentinel = object()
    calls = []

    def shipping(self, x, mask=None, cache=None):
        calls.append((self, x, mask, cache))
        return sentinel

    monkeypatch.setattr(candidate, "_routing_state", lambda *_args: None)
    dispatch = candidate._attention_dispatch(shipping)
    attention = object()
    x, mask, cache = object(), object(), object()
    assert dispatch(attention, x, mask, cache) is sentinel
    assert calls == [(attention, x, mask, cache)]


def test_eligible_dispatch_calls_only_candidate_body(monkeypatch):
    shipping_calls = []
    candidate_calls = []
    state = {"ready": True}
    result = object()

    def shipping(*args):
        shipping_calls.append(args)

    def fast(*args):
        candidate_calls.append(args)
        return result

    monkeypatch.setattr(candidate, "_routing_state", lambda *_args: state)
    monkeypatch.setattr(candidate, "_candidate_attention", fast)
    dispatch = candidate._attention_dispatch(shipping)
    attention, x, mask, cache = object(), object(), object(), object()
    assert dispatch(attention, x, mask, cache) is result
    assert shipping_calls == []
    assert candidate_calls == [(attention, x, mask, cache, state)]


def _fake_model(n_layers=28):
    layers = [
        SimpleNamespace(self_attn=SimpleNamespace())
        for _ in range(n_layers)
    ]
    return SimpleNamespace(layers=layers)


class _RecordingRunner:
    def __init__(self, model):
        self.model = model
        self.calls = []
        self.w8_quantization = {"lane": "accepted"}

    def install_private_call(self, instance, call, label):
        self.calls.append((instance, call, label))


def test_install_composes_accepted_base_and_patches_only_attention(monkeypatch):
    from enginetailor.models.mlx import candidate_w8_lmhead as accepted_base

    runner = _RecordingRunner(_fake_model())
    cleaned = []

    def install_base(observed):
        assert observed is runner
        observed.w8_quantization = {"lane": accepted_base.CANDIDATE_VARIANT}
        return lambda: cleaned.append("base")

    monkeypatch.setattr(accepted_base, "install", install_base)
    cleanup = candidate.install(runner)
    assert len(runner.calls) == 28
    assert all(label == "metal_qk_norm_rope" for _, _, label in runner.calls)
    assert {id(instance) for instance, _, _ in runner.calls} == {
        id(layer.self_attn) for layer in runner.model.layers
    }
    assert runner.w8_quantization["lane"] == candidate.CANDIDATE_VARIANT
    assert runner.w8_quantization["accepted_base_lane"] == (
        accepted_base.CANDIDATE_VARIANT
    )
    assert runner.metal_qk_norm_rope["captured_shipping_fallback"] is True
    assert runner.metal_qk_norm_rope["global_barrier"] is False
    cleanup()
    assert cleaned == ["base"]


def test_install_rejects_non_target_layer_count(monkeypatch):
    from enginetailor.models.mlx import candidate_w8_lmhead as accepted_base

    monkeypatch.setattr(accepted_base, "install", lambda _runner: None)
    with pytest.raises(ValueError, match="exactly 28"):
        candidate.install(_RecordingRunner(_fake_model(27)))
