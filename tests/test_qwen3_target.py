"""Small CPU contracts; no checkpoint or GPU qualification is implied."""

from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path

import pytest
import torch

from enginetailor.kv_cache import KVCache
from enginetailor.models.qwen3 import standalone_b1, target_adapter
from enginetailor.models.qwen3.sm103_bf16_b1 import (
    Binding,
    PreparedWeights,
    Qwen3B1,
    forward,
    generate,
)


def tiny():
    cfg = dict(
        model_type="qwen3",
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=16,
        intermediate_size=32,
        vocab_size=31,
        rms_norm_eps=1e-5,
        rope_theta=1000000,
    )
    rng = torch.Generator().manual_seed(302)

    def rand(*shape):
        return (torch.randn(*shape, generator=rng) * 0.1).to(torch.bfloat16)

    w = {
        "model.embed_tokens.weight": rand(31, 16),
        "model.norm.weight": rand(16),
        "lm_head.weight": rand(31, 16),
    }
    for i in range(2):
        p = f"model.layers.{i}."
        for name, shape in {
            "input_layernorm.weight": (16,),
            "post_attention_layernorm.weight": (16,),
            "self_attn.q_norm.weight": (4,),
            "self_attn.k_norm.weight": (4,),
            "self_attn.q_proj.weight": (16, 16),
            "self_attn.k_proj.weight": (8, 16),
            "self_attn.v_proj.weight": (8, 16),
            "self_attn.o_proj.weight": (16, 16),
            "mlp.gate_proj.weight": (32, 16),
            "mlp.up_proj.weight": (32, 16),
            "mlp.down_proj.weight": (16, 32),
        }.items():
            w[p + name] = rand(*shape)
    return cfg, w


def cache(capacity=12):
    c = KVCache(2, capacity, 2, 4, "cpu", torch.bfloat16)
    for t in (*c.k, *c.v):
        t.zero_()
    return c


def model_and_engine(monkeypatch, norm="reference"):
    for name, value in {
        "ENGINETAILOR_NORM_BACKEND": norm,
        "ENGINETAILOR_ROPE_BACKEND": "reference",
        "ENGINETAILOR_MLP_BACKEND": "torch",
        "ENGINETAILOR_PREFILL_MLP_BACKEND": "torch",
        "ENGINETAILOR_GEMM_BACKEND": "torch",
        "ENGINETAILOR_ATTN_BACKEND": "sdpa",
        "ENGINETAILOR_QK_BACKEND": "separate",
        "ENGINETAILOR_PREFILL_GEMM": "bf16",
    }.items():
        monkeypatch.setenv(name, value)
    from enginetailor.models.qwen3.model import Qwen3

    cfg, w = tiny()
    return Qwen3(cfg, dict(w), "cpu"), Qwen3B1(
        PreparedWeights.prepare(cfg, w), Binding(norm=norm)
    )


@pytest.mark.parametrize("norm", ["reference", "torch_fused"])
def test_prefill_prefix_and_static_match_original_portfolio(monkeypatch, norm):
    model, engine = model_and_engine(monkeypatch, norm)
    a, b = cache(), cache()
    for ids in (torch.tensor([1, 2, 3]), torch.tensor([4, 5])):
        want = standalone_b1.forward_prefill(model, ids, a)
        got = forward.prefill(engine, ids, b)
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        assert a.len == b.len
        for x, y in zip((*a.k, *a.v), (*b.k, *b.v)):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
    for shift in (0, 1):
        idx, keys = torch.tensor([a.len]), torch.arange(12) + shift
        want = standalone_b1.forward_static(model, torch.tensor([6]), idx, a.k, a.v, keys)
        got = forward.static(engine, torch.tensor([6]), idx, b.k, b.v, keys)
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        for x, y in zip((*a.k, *a.v), (*b.k, *b.v)):
            torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_prefill_matches_oracle_last_logits(monkeypatch):
    model, engine = model_and_engine(monkeypatch)
    ids = torch.tensor([1, 2, 3])
    expected = model.forward(ids, cache())[-1:]
    actual = forward.prefill(engine, ids, cache())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_weights_do_not_consume_mapping_and_validate_geometry():
    cfg, raw = tiny()
    keys = set(raw)
    packed = PreparedWeights.prepare(cfg, raw)
    assert set(raw) == keys
    for i, qkv in enumerate(packed.qkv):
        expected = torch.cat(
            [
                raw[f"model.layers.{i}.self_attn.{x}_proj.weight"]
                for x in ("q", "k", "v")
            ]
        )
        torch.testing.assert_close(qkv, expected, rtol=0, atol=0)
    with pytest.raises(TypeError):
        packed.tensors["other"] = raw["model.norm.weight"]
    for option in (
        {"rope_scaling": {"rope_type": "yarn"}},
        {"use_sliding_window": True},
        {"attention_bias": True},
        {"model_type": "qwen3_moe"},
    ):
        with pytest.raises(ValueError):
            PreparedWeights.prepare(dict(cfg, **option), raw)


def test_request_capacity_storage_and_lifecycle(monkeypatch):
    _, engine = model_and_engine(monkeypatch)
    with engine.new_request(4) as state:
        engine.prefill(torch.tensor([1, 2]), state)
        assert state.cache.len == 2
        with pytest.raises(RuntimeError, match="active"):
            engine.new_request(4)
        engine.decode(torch.tensor([3]), state)
        assert state.cache.len == 3
        with pytest.raises(ValueError, match="capacity"):
            engine.extend(torch.tensor([4, 5]), state)
        state.cache.k[0] = state.cache.k[0].clone()
        with pytest.raises(RuntimeError, match="storage"):
            engine.decode(torch.tensor([4]), state)
        assert not state.valid
    with engine.new_request(4) as state:
        assert state.cache.len == 0


def test_generation_commits_consumed_tokens_only(monkeypatch):
    _, engine = model_and_engine(monkeypatch)
    out = generate(engine, torch.tensor([1, 2]), max_new_tokens=3)
    assert len(out.token_ids) == 3
    assert out.pending_token == out.token_ids[-1]
    assert out.committed_tokens == 4
    eos = generate(
        engine, torch.tensor([1, 2]), max_new_tokens=3, eos_token_ids=range(31)
    )
    assert len(eos.token_ids) == 1 and eos.committed_tokens == 2 and eos.stopped_on_eos
    empty = generate(engine, torch.tensor([1, 2]), max_new_tokens=0)
    assert empty.committed_tokens == 0 and empty.pending_token is None


def test_public_candidate_routes_into_target(monkeypatch):
    model, _ = model_and_engine(monkeypatch)
    calls = []

    def prefill(engine, ids, c):
        calls.append("prefill")
        return torch.zeros(1, 31)

    def static(engine, ids, idx, k, v, key_pos):
        calls.append("static")
        return torch.zeros(1, 31)

    monkeypatch.setattr(forward, "prefill", prefill)
    monkeypatch.setattr(forward, "static", static)
    model.forward_prefill(torch.tensor([1]), cache())
    c = cache()
    model.forward_static(
        torch.tensor([1]), torch.tensor([0]), c.k, c.v, torch.arange(12)
    )
    assert calls == ["prefill", "static"]


@pytest.mark.parametrize(
    "attr,value",
    [
        ("_fp8_prefill", True),
        ("_pp_src_swiglu", True),
        ("attn_backend", "flashinfer"),
        ("gemm_backend", "torch-out"),
    ],
)
def test_unsupported_selection_retains_explicit_legacy_route(monkeypatch, attr, value):
    model, _ = model_and_engine(monkeypatch)
    setattr(model, attr, value)
    assert target_adapter.legacy_reason(model)
    marker = object()
    monkeypatch.setattr(standalone_b1, "forward_prefill", lambda *a: marker)
    monkeypatch.setattr(standalone_b1, "forward_static", lambda *a: marker)
    assert target_adapter.forward_prefill(model, torch.tensor([1]), cache()) is marker
    c = cache()
    assert (
        target_adapter.forward_static(
            model, torch.tensor([1]), torch.tensor([0]), c.k, c.v, torch.arange(12)
        )
        is marker
    )


def test_binding_rejects_implicit_cpu_fused_fallback():
    cfg, raw = tiny()
    with pytest.raises(ValueError, match="CUDA"):
        Qwen3B1(PreparedWeights.prepare(cfg, raw), Binding(norm="flashinfer"))
    with pytest.raises(ValueError, match="RoPE"):
        Binding(qk="sgl-fused")


def test_standalone_import_does_not_pull_legacy_model():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import enginetailor.models.qwen3.sm103_bf16_b1; "
            "assert 'enginetailor.models.qwen3.model' not in sys.modules; "
            "assert 'enginetailor.models.llama.model' not in sys.modules; "
            "assert not any('models.llama.sm103' in x for x in sys.modules)",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_original_legacy_bodies_are_unchanged():
    # Immutable dispatch-base digests; strip only the reindented docstring
    # and the new lazy helper import. This covers all retained FP8,
    # source-SwiGLU and alternative-GEMM code,
    # without importing another baseline model or storing a second constructor.
    expected = {
        "forward_prefill": (
            "b33e2d9542a51f18b12b5a7a3113c0e69703ecee0d63a39ac6ce50a1db4456a0"
        ),
        "forward_static": (
            "5849f1b2e52a26d3e79f6fc11f660a6ddd20f002b7d6a8a9225b96721f877734"
        ),
    }
    tree = ast.parse(Path(standalone_b1.__file__).read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in expected:
            body = [
                n
                for n in node.body[1:]
                if not (
                    isinstance(n, ast.ImportFrom)
                    and n.module == "model"
                    and n.level == 1
                )
            ]
            digest = hashlib.sha256(
                ast.dump(
                    ast.Module(body=body, type_ignores=[]), include_attributes=False,
                    # Match the original Python 3.12 serialization on newer
                    # Python versions too; retain the exact frozen digests.
                    **({"show_empty": True} if sys.version_info >= (3, 13) else {}),
                ).encode()
            ).hexdigest()
            assert digest == expected[node.name]


def test_fused_add_norm_retains_in_place_contract(monkeypatch):
    _, engine = model_and_engine(monkeypatch)
    calls = []

    def fused(delta, residual, weight, eps):
        calls.append((delta, residual))
        residual.add_(delta)
        delta.copy_(residual * weight)

    engine._fused_add = fused
    residual, delta, weight = (
        torch.ones(1, 16),
        torch.full((1, 16), 2.0),
        torch.ones(16),
    )
    out, stream = engine.add_norm(delta, residual, weight)
    assert out is delta and stream is residual and len(calls) == 1
    assert torch.equal(residual, torch.full_like(residual, 3))


def test_failures_invalidate_request_after_partial_cache_write(monkeypatch):
    _, engine = model_and_engine(monkeypatch)

    def fail(engine, ids, cache):
        cache.k[0].zero_()
        raise RuntimeError("projection failed")

    monkeypatch.setattr(forward, "prefill", fail)
    with engine.new_request(4) as state:
        with pytest.raises(RuntimeError, match="projection failed"):
            engine.prefill(torch.tensor([1]), state)
        assert not state.valid
        with pytest.raises(RuntimeError, match="invalid"):
            engine.extend(torch.tensor([2]), state)


def test_legacy_profiler_module_hook_is_not_bypassed(monkeypatch):
    from enginetailor.models.qwen3 import model as module

    model, _ = model_and_engine(monkeypatch)
    called = []
    original = module.linear

    def measured(x, weight):
        called.append(tuple(weight.shape))
        return original(x, weight)

    monkeypatch.setattr(module, "linear", measured)
    assert target_adapter.legacy_reason(model) == "instrumented module seam: linear"
    model.forward_prefill(torch.tensor([1, 2]), cache())
    assert called


def test_legacy_fused_qk_hook_routes_the_original_portfolio(monkeypatch):
    from enginetailor.models.qwen3 import model as module

    model, _ = model_and_engine(monkeypatch)
    monkeypatch.setattr(module, "fused_qk_norm_rope_sgl", lambda *args: None)
    assert (
        target_adapter.legacy_reason(model)
        == "instrumented module seam: fused_qk_norm_rope_sgl"
    )
