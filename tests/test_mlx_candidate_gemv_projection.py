"""Focused tests for the ``gemv-projection`` external MLX candidate lane.

Two tiers: a weight-free structural test of the install/cleanup contract that
always runs, and an MLX-guarded bit-exactness check that (a) the reused memoized
seams reproduce the accepted-public oracle seams value-for-value across the RoPE
table growth boundary and (b) the fused gate/up projection is bit-identical to
the two-GEMV public MLP -- the claim that makes this lane a *bit-safe*
projection GPU-work reduction rather than a K/V-style parity risk.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import enginetailor.models.mlx.candidate_gemv_projection as gemvproj
from enginetailor.models.mlx.runner import (
    EXTERNAL_MLX_CANDIDATE_MODULES,
    ROPE_TABLE_ROW_GRANULARITY,
    _cached_table_rope,
    _cached_weight_rmsnorm,
    _fused_gate_up_mlp,
)


def _fake_model(n_layers: int = 2):
    """A structural stand-in with the mlx-lm Qwen3 component graph."""

    layers = []
    for i in range(n_layers):
        attn = SimpleNamespace(
            q_norm=SimpleNamespace(_tag=f"q_norm{i}"),
            k_norm=SimpleNamespace(_tag=f"k_norm{i}"),
            rope=SimpleNamespace(_tag=f"rope{i}"),
        )
        layers.append(
            SimpleNamespace(
                input_layernorm=SimpleNamespace(_tag=f"in{i}"),
                post_attention_layernorm=SimpleNamespace(_tag=f"post{i}"),
                self_attn=attn,
                mlp=SimpleNamespace(_tag=f"mlp{i}"),
            )
        )
    return SimpleNamespace(model=SimpleNamespace(norm=SimpleNamespace(_tag="final")), layers=layers)


class _RecordingRunner:
    """Records ``install_private_call`` without mutating any class."""

    def __init__(self, model):
        self.model = model
        self.calls: list[tuple] = []

    def install_private_call(self, instance, call, label):
        self.calls.append((instance, call, label))


def test_candidate_variant_matches_registry():
    assert gemvproj.CANDIDATE_VARIANT == "gemv-projection"
    assert EXTERNAL_MLX_CANDIDATE_MODULES[gemvproj.CANDIDATE_VARIANT] == (
        "enginetailor.models.mlx.candidate_gemv_projection"
    )


def test_install_patches_exact_instance_set_and_returns_cleanup():
    n_layers = 2
    model = _fake_model(n_layers)
    runner = _RecordingRunner(model)

    cleanup = gemvproj.install(runner)
    assert callable(cleanup)

    ropes = gemvproj._rope_instances(model)
    norms = gemvproj._norm_instances(model)
    mlps = gemvproj._mlp_instances(model)
    # final norm + input/post/q/k per layer.
    assert len(norms) == 1 + 4 * n_layers
    assert len(ropes) == n_layers
    assert len(mlps) == n_layers

    rope_calls = [c for c in runner.calls if c[2] == "gemvproj_rope"]
    norm_calls = [c for c in runner.calls if c[2] == "gemvproj_norm"]
    mlp_calls = [c for c in runner.calls if c[2] == "gemvproj_mlp"]
    assert len(runner.calls) == len(ropes) + len(norms) + len(mlps)

    assert {id(c[0]) for c in rope_calls} == {id(r) for r in ropes}
    assert {id(c[0]) for c in norm_calls} == {id(n) for n in norms}
    assert {id(c[0]) for c in mlp_calls} == {id(m) for m in mlps}
    assert all(c[1] is _cached_table_rope for c in rope_calls)
    assert all(c[1] is _cached_weight_rmsnorm for c in norm_calls)
    assert all(c[1] is _fused_gate_up_mlp for c in mlp_calls)


def test_cleanup_drops_only_the_memo_caches():
    model = _fake_model(1)
    runner = _RecordingRunner(model)
    cleanup = gemvproj.install(runner)

    rope = gemvproj._rope_instances(model)[0]
    norm = gemvproj._norm_instances(model)[0]
    mlp = gemvproj._mlp_instances(model)[0]
    rope._enginetailor_rope_tables = ("sentinel",)
    norm._enginetailor_norm_weight_fp32 = "sentinel"
    mlp._enginetailor_gate_up_weight = "sentinel"
    rope.keep = 1
    norm.keep = 1
    mlp.keep = 1

    cleanup()

    assert not hasattr(rope, "_enginetailor_rope_tables")
    assert not hasattr(norm, "_enginetailor_norm_weight_fp32")
    assert not hasattr(mlp, "_enginetailor_gate_up_weight")
    # cleanup restores nothing else; unrelated attributes survive.
    assert rope.keep == 1 and norm.keep == 1 and mlp.keep == 1
    # idempotent: a second cleanup on already-clean instances does not raise.
    cleanup()


def test_install_rejects_a_model_without_layers():
    runner = _RecordingRunner(SimpleNamespace(layers=[]))
    with pytest.raises(ValueError):
        gemvproj.install(runner)


def test_memoized_seams_are_bit_identical_to_the_oracle():
    """The reused cached seams reproduce the oracle seams bit-for-bit.

    Covers offsets that cross the ``ROPE_TABLE_ROW_GRANULARITY`` growth boundary,
    where a naive memoization would diverge.
    """

    mx = pytest.importorskip("mlx.core")
    from enginetailor.models.mlx.runner import _oracle_ordered_rmsnorm, _oracle_ordered_rope

    dims = 128
    oracle_rope = SimpleNamespace(dims=dims, base=1_000_000.0, scale=1.0)
    cached_rope = SimpleNamespace(dims=dims, base=1_000_000.0, scale=1.0)

    boundary = ROPE_TABLE_ROW_GRANULARITY
    cases = [(0, 4), (boundary - 3, 8), (boundary, 4), (2 * boundary - 5, 6)]
    for offset, length in cases:
        base = mx.arange(2 * length * dims, dtype=mx.float32).reshape(1, 2, length, dims)
        x = ((base % 17) / 17.0 - 0.5).astype(mx.bfloat16)
        want = _oracle_ordered_rope(oracle_rope, x, offset=offset)
        got = _cached_table_rope(cached_rope, x, offset=offset)
        mx.eval(want, got)
        assert mx.array_equal(want, got), f"rope mismatch at offset={offset} L={length}"

    weight = ((mx.arange(dims, dtype=mx.float32) % 5) / 5.0 + 0.5).astype(mx.bfloat16)
    oracle_norm = SimpleNamespace(weight=weight, eps=1e-6)
    cached_norm = SimpleNamespace(weight=weight, eps=1e-6)
    for length in (1, 4, 32):
        base = mx.arange(length * dims, dtype=mx.float32).reshape(1, length, dims)
        x = ((base % 13) / 13.0 - 0.5).astype(mx.bfloat16)
        want = _oracle_ordered_rmsnorm(oracle_norm, x)
        got = _cached_weight_rmsnorm(cached_norm, x)
        mx.eval(want, got)
        assert mx.array_equal(want, got), f"rmsnorm mismatch at L={length}"


def test_fused_gate_up_projection_is_bit_identical_to_two_gemvs():
    """The fused gate/up GEMV reproduces the two-GEMV public MLP bit-for-bit.

    This is the bit-safety claim that separates this lane from the convicted
    universal-QKV fusion: concatenating ``gate_proj`` over ``up_proj`` and
    slicing the ``[2*I]`` output must select the same BF16 accumulation schedule
    as two separate ``[I]`` GEMVs.  Verified at the decode (L=1) and prefill
    (L=512) shapes on synthetic BF16 weights shaped like Qwen3-0.6B's MLP.
    """

    mx = pytest.importorskip("mlx.core")
    qwen3_module = pytest.importorskip("mlx_lm.models.qwen3")

    hidden, inter = 1024, 3072

    def _synthetic_weight(rows, cols, seed):
        base = mx.arange(rows * cols, dtype=mx.float32).reshape(rows, cols)
        return (((base + seed) % 19) / 19.0 - 0.5).astype(mx.bfloat16)

    gate_w = _synthetic_weight(inter, hidden, 1)
    up_w = _synthetic_weight(inter, hidden, 7)
    down_w = _synthetic_weight(hidden, inter, 3)

    def _stock_mlp(self, x):
        # The public mlx-lm Qwen3 MLP: two separate projections + swiglu + down.
        return self.down_proj(
            qwen3_module.swiglu(self.gate_proj(x), self.up_proj(x))
        )

    class _Linear:
        def __init__(self, weight):
            self.weight = weight

        def __call__(self, x):
            return x @ self.weight.T

    for length in (1, 4, 512):
        mlp = SimpleNamespace(
            gate_proj=_Linear(gate_w),
            up_proj=_Linear(up_w),
            down_proj=_Linear(down_w),
        )
        base = mx.arange(length * hidden, dtype=mx.float32).reshape(1, length, hidden)
        x = ((base % 23) / 23.0 - 0.5).astype(mx.bfloat16)
        want = _stock_mlp(mlp, x)
        got = _fused_gate_up_mlp(mlp, x)
        mx.eval(want, got)
        assert mx.array_equal(want, got), f"fused MLP mismatch at L={length}"
        # the fused weight is memoized on the instance; drop it between shapes.
        if hasattr(mlp, "_enginetailor_gate_up_weight"):
            delattr(mlp, "_enginetailor_gate_up_weight")
