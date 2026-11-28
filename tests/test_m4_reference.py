"""Seeded CPU parity with the independent, unchanged Qwen3 oracle."""

from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest
import torch

from enginetailor.kv_cache import KVCache
from enginetailor.models.mlx.m4 import reference


def tiny(dtype, *, n_kv=2, head_dim=6):
    cfg = dict(
        num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=n_kv, hidden_size=16, head_dim=head_dim,
        intermediate_size=24, vocab_size=31, rms_norm_eps=1e-6,
        rope_theta=1000000,
    )
    rng = torch.Generator().manual_seed(530)

    def rand(*shape):
        return (torch.randn(*shape, generator=rng) * 0.2).to(dtype)

    weights = {
        "model.embed_tokens.weight": rand(31, 16),
        "model.norm.weight": rand(16),
        "lm_head.weight": rand(31, 16),
    }
    for layer in range(2):
        for name, shape in {
            "input_layernorm.weight": (16,),
            "post_attention_layernorm.weight": (16,),
            "self_attn.q_norm.weight": (head_dim,),
            "self_attn.k_norm.weight": (head_dim,),
            "self_attn.q_proj.weight": (4 * head_dim, 16),
            "self_attn.k_proj.weight": (n_kv * head_dim, 16),
            "self_attn.v_proj.weight": (n_kv * head_dim, 16),
            "self_attn.o_proj.weight": (16, 4 * head_dim),
            "mlp.gate_proj.weight": (24, 16),
            "mlp.up_proj.weight": (24, 16),
            "mlp.down_proj.weight": (16, 24),
        }.items():
            weights[f"model.layers.{layer}.{name}"] = rand(*shape)
    return cfg, weights


@pytest.fixture
def oracle(monkeypatch):
    for key in tuple(os.environ):
        if key.startswith("ENGINETAILOR_"):
            monkeypatch.delenv(key)
    from enginetailor.models.qwen3.model import Qwen3
    return Qwen3


def cache(model):
    c = KVCache(model.n_layers, 24, model.n_kv, model.head_dim, "cpu", model.dtype)
    for tensor in (*c.k, *c.v):
        tensor.zero_()
    return c


def assert_cache_equal(a, b):
    assert a.len == b.len
    for x, y in zip((*a.k, *a.v), (*b.k, *b.v)):
        assert torch.equal(x, y)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n_kv", [1, 2, 4])
@pytest.mark.parametrize("explicit_head_dim", [False, True])
def test_full_logits_and_kv_match_across_prefill_chunks_and_decode(
    oracle, dtype, n_kv, explicit_head_dim
):
    cfg, weights = tiny(dtype, n_kv=n_kv, head_dim=6 if explicit_head_dim else 4)
    if not explicit_head_dim:
        cfg.pop("head_dim")
    old = oracle(cfg, dict(weights), "cpu")
    new = reference.Qwen3(cfg, dict(weights), "cpu")
    a, b = cache(old), cache(new)
    with torch.inference_mode():
        for ids in ([1, 4, 2], [7, 8, 9, 10], [6], [5], [3, 12]):
            tokens = torch.tensor(ids)
            expected = old.forward(tokens, a)
            actual = new.forward(tokens, b)
            assert torch.equal(expected, actual)
            assert_cache_equal(a, b)


def test_constructor_preserves_projection_ownership_and_precomputed_state(oracle):
    cfg, weights = tiny(torch.bfloat16)
    left, right = dict(weights), dict(weights)
    old = oracle(cfg, left, "cpu")
    new = reference.Qwen3(cfg, right, "cpu")
    assert new.w is right
    assert left.keys() == right.keys()
    assert all(left[key] is right[key] for key in left)
    for field in ("inv_freq",):
        assert torch.equal(getattr(old, field), getattr(new, field))
    for field in ("qkv_w", "gate_up_w"):
        for a, b in zip(getattr(old, field), getattr(new, field)):
            assert torch.equal(a, b)
    for field in ("n_layers", "n_heads", "n_kv", "head_dim", "rep", "scale", "eps", "dtype"):
        assert getattr(old, field) == getattr(new, field)


@pytest.mark.parametrize("stop_on_first", [False, True])
def test_greedy_generation_and_eos_using_same_forward(oracle, stop_on_first):
    cfg, weights = tiny(torch.bfloat16)
    old = oracle(cfg, dict(weights), "cpu")
    new = reference.Qwen3(cfg, dict(weights), "cpu")
    a, b = cache(old), cache(new)
    tokens = torch.tensor([2, 5, 7])
    left, right = [], []
    with torch.inference_mode():
        for _ in range(8):
            x, y = old.forward(tokens, a), new.forward(tokens, b)
            assert torch.equal(x, y)
            left.append(int(x[-1].argmax()))
            right.append(int(y[-1].argmax()))
            assert_cache_equal(a, b)
            # The caller owns EOS policy; neither eager forward stops itself.
            eos = left[0] if stop_on_first else -1
            assert (left[-1] == eos) == (right[-1] == eos)
            if left[-1] == eos:
                break
            tokens = torch.tensor([left[-1]])
    assert left == right
    assert len(left) == (1 if stop_on_first else 8)


def tree(function):
    node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    node.name = "same_name"
    return ast.dump(node, include_attributes=False)


def test_eager_math_asts_identical_to_protected_original(oracle):
    from enginetailor.models.qwen3 import model
    from enginetailor.ops.rmsnorm import reference as original_norm
    from enginetailor.ops.rope import reference as original_rope, _rotate_half
    for name in ("forward", "_cos_sin", "_attn"):
        assert tree(getattr(oracle, name)) == tree(getattr(reference.Qwen3, name))
    for original, copied in (
        (model.linear, reference.linear), (original_norm, reference.rmsnorm),
        (original_rope, reference.apply_rope), (_rotate_half, reference._rotate_half),
    ):
        assert tree(original) == tree(copied)


def test_unsupported_execution_fails_before_consuming_weights():
    cfg, weights = tiny(torch.bfloat16)
    before = tuple(weights)
    for device, plan, match in (("cuda", None, "CPU and MPS"), ("cpu", object(), "execution plan")):
        with pytest.raises(ValueError, match=match):
            reference.Qwen3(cfg, weights, device, model_plan=plan)
        assert tuple(weights) == before


def test_fresh_import_does_not_load_research_or_other_backends():
    root = Path(__file__).resolve().parents[1]
    code = """
import sys
from enginetailor.models.mlx.m4.reference import Qwen3
bad = ('enginetailor.backends', 'enginetailor.ops', 'enginetailor.harness',
       'enginetailor.models.qwen3', 'enginetailor.engine_plan', 'enginetailor.runtime')
assert not [name for name in sys.modules if any(name == p or name.startswith(p + '.') for p in bad)]
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
