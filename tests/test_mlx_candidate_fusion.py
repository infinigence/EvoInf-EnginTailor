"""Focused tests for the ``fusion`` external MLX candidate lane.

Two tiers: a structural test of the install/cleanup contract on stand-in
components, and a bit-exactness check that the reused memoized
seams reproduce the accepted-public oracle seams value-for-value across the RoPE
table growth boundary.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import enginetailor.models.mlx.candidate_fusion as fusion
from enginetailor.models.mlx.runner import (
    EXTERNAL_MLX_CANDIDATE_MODULES,
    ROPE_TABLE_ROW_GRANULARITY,
    _cached_table_rope,
    _cached_weight_rmsnorm,
    _compiled_table_rope,
    _compiled_weight_rmsnorm,
)


def _fake_model(n_layers: int = 2):
    """A structural stand-in with the mlx-lm Qwen3 component graph."""

    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")

    def norm(tag):
        return SimpleNamespace(_tag=tag, weight=mx.ones((4,), dtype=mx.bfloat16), eps=1e-6)

    layers = []
    for i in range(n_layers):
        attn = SimpleNamespace(
            q_norm=norm(f"q_norm{i}"),
            k_norm=norm(f"k_norm{i}"),
            rope=SimpleNamespace(_tag=f"rope{i}", dims=4),
            n_heads=2,
            n_kv_heads=1,
            scale=0.5,
        )
        layers.append(
            SimpleNamespace(
                input_layernorm=norm(f"in{i}"),
                post_attention_layernorm=norm(f"post{i}"),
                self_attn=attn,
                hidden_size=8,
            )
        )
    return SimpleNamespace(model=SimpleNamespace(norm=norm("final")), layers=layers)


@pytest.fixture
def skip_parity_probe(monkeypatch):
    import enginetailor.models.mlx.runner as runner

    monkeypatch.setattr(runner, "_assert_order_preserving", lambda norms, ropes: None)


class _RecordingRunner:
    """Records ``install_private_call`` without mutating any class."""

    def __init__(self, model):
        self.model = model
        self.calls: list[tuple] = []

    def install_private_call(self, instance, call, label):
        self.calls.append((instance, call, label))


def test_candidate_variant_matches_registry():
    assert fusion.CANDIDATE_VARIANT == "fusion"
    assert EXTERNAL_MLX_CANDIDATE_MODULES[fusion.CANDIDATE_VARIANT] == (
        "enginetailor.models.mlx.candidate_fusion"
    )


def test_install_patches_exact_instance_set_and_returns_cleanup(skip_parity_probe):
    n_layers = 2
    model = _fake_model(n_layers)
    runner = _RecordingRunner(model)

    cleanup = fusion.install(runner)
    assert callable(cleanup)

    ropes = fusion._rope_instances(model)
    norms = fusion._norm_instances(model)
    # final norm + input/post/q/k per layer.
    assert len(norms) == 1 + 4 * n_layers
    assert len(ropes) == n_layers

    rope_calls = [c for c in runner.calls if c[2] == "fusion_rope"]
    norm_calls = [c for c in runner.calls if c[2] == "fusion_norm"]
    block_calls = [c for c in runner.calls if c[2] == "fusion_decoder_block"]
    assert len(runner.calls) == len(ropes) + len(norms) + n_layers

    assert {id(c[0]) for c in rope_calls} == {id(r) for r in ropes}
    assert {id(c[0]) for c in norm_calls} == {id(n) for n in norms}
    assert {id(c[0]) for c in block_calls} == {id(layer) for layer in model.layers}
    assert all(c[1] is _compiled_table_rope for c in rope_calls)
    assert all(c[1] is _compiled_weight_rmsnorm for c in norm_calls)


def test_cleanup_drops_only_the_memo_caches(skip_parity_probe):
    model = _fake_model(1)
    runner = _RecordingRunner(model)
    cleanup = fusion.install(runner)

    rope = fusion._rope_instances(model)[0]
    norm = fusion._norm_instances(model)[0]
    rope._enginetailor_rope_tables = ("sentinel",)
    norm._enginetailor_norm_weight_fp32 = "sentinel"
    norm._enginetailor_compiled_norm = "sentinel"
    rope.keep = 1
    norm.keep = 1

    cleanup()

    assert not hasattr(rope, "_enginetailor_rope_tables")
    assert not hasattr(norm, "_enginetailor_norm_weight_fp32")
    assert not hasattr(norm, "_enginetailor_compiled_norm")
    # cleanup restores nothing else; unrelated attributes survive.
    assert rope.keep == 1 and norm.keep == 1
    # idempotent: a second cleanup on already-clean instances does not raise.
    cleanup()


def test_install_rejects_a_model_without_layers():
    runner = _RecordingRunner(SimpleNamespace(layers=[]))
    with pytest.raises(ValueError):
        fusion.install(runner)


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
        # Deterministic BF16 activations shaped (B, n_heads, L, dims).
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

