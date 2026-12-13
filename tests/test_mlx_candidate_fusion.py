"""Check fusion installation and cleanup on a stand-in Qwen3 model."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import enginetailor.models.mlx.candidate_fusion as fusion
from enginetailor.models.mlx.runner import (
    EXTERNAL_MLX_CANDIDATE_MODULES,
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
