"""CPU contracts for the dense Qwen3.5 extraction (no checkpoint or GPU)."""
from types import SimpleNamespace

import torch

from enginetailor.models.qwen35 import cache, decode, model, prefill


def _tiny_model(monkeypatch):
    # Exercise both cache kinds without inheriting the developer shell's plans.
    import os
    for key in list(os.environ):
        if key.startswith("ENGINETAILOR_QWEN35_"):
            monkeypatch.delenv(key)
    monkeypatch.setattr(model, "HAVE_FI_NORM", False)
    cfg = dict(
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        hidden_size=8, head_dim=4, intermediate_size=12, vocab_size=17,
        rms_norm_eps=1e-6, layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=1, linear_num_value_heads=2,
        linear_key_head_dim=4, linear_value_head_dim=4, linear_conv_kernel_dim=3,
    )
    gen = torch.Generator().manual_seed(9)
    def rand(*shape):
        return torch.randn(*shape, generator=gen) * 0.1
    weights = {"model.embed_tokens.weight": rand(17, 8),
               "lm_head.weight": rand(17, 8), "model.norm.weight": rand(8)}
    for i in range(2):
        p = f"model.layers.{i}."
        weights.update({p + "input_layernorm.weight": rand(8),
                        p + "post_attention_layernorm.weight": rand(8),
                        p + "mlp.gate_proj.weight": rand(12, 8),
                        p + "mlp.up_proj.weight": rand(12, 8),
                        p + "mlp.down_proj.weight": rand(8, 12)})
    p = "model.layers.0.linear_attn."
    weights.update({p + "in_proj_qkv.weight": rand(16, 8),
                    p + "in_proj_z.weight": rand(8, 8),
                    p + "in_proj_b.weight": rand(2, 8),
                    p + "in_proj_a.weight": rand(2, 8),
                    p + "conv1d.weight": rand(16, 1, 3),
                    p + "A_log": rand(2), p + "dt_bias": rand(2),
                    p + "norm.weight": rand(4), p + "out_proj.weight": rand(8, 8)})
    p = "model.layers.1.self_attn."
    weights.update({p + "q_proj.weight": rand(16, 8),
                    p + "k_proj.weight": rand(4, 8),
                    p + "v_proj.weight": rand(4, 8),
                    p + "q_norm.weight": rand(4), p + "k_norm.weight": rand(4),
                    p + "o_proj.weight": rand(8, 8)})
    return model.Qwen35(cfg, weights, "cpu")


def test_hybrid_cache_alias_and_request_ownership(monkeypatch):
    engine = _tiny_model(monkeypatch)
    assert model.HybridCache is cache.HybridCache
    a, b = cache.HybridCache(engine, 8), cache.HybridCache(engine, 8)
    assert a.k[0] is None and a.conv[1] is None
    assert a.recurrent[0].dtype == torch.float32
    assert a.recurrent[0].data_ptr() != b.recurrent[0].data_ptr()
    k, v = torch.ones(2, 1, 4), torch.full((2, 1, 4), 2.0)
    ak, av = a.append_kv(1, k, v)
    assert a.len == 0  # layer writes do not advance the request twice
    assert ak.data_ptr() == a.k[1].data_ptr()
    torch.testing.assert_close(av, v)
    a.advance(2)
    assert a.len == 2 and b.len == 0


def test_public_prefill_matches_oracle_cache_across_prefix(monkeypatch):
    engine = _tiny_model(monkeypatch)
    oracle_cache = cache.HybridCache(engine, 12)
    candidate_cache = cache.HybridCache(engine, 12)
    # Fresh, prefix/chunked, and one-token recurrent continuation.
    for ids in ([1, 2, 3], [4, 5], [6]):
        tokens = torch.tensor(ids)
        expected = engine.forward(tokens, oracle_cache)[-1:]
        actual = engine.forward_prefill(tokens, candidate_cache)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
        assert candidate_cache.len == oracle_cache.len
        n = candidate_cache.len
        torch.testing.assert_close(candidate_cache.k[1][:n], oracle_cache.k[1][:n])
        torch.testing.assert_close(candidate_cache.v[1][:n], oracle_cache.v[1][:n])
        torch.testing.assert_close(candidate_cache.conv[0], oracle_cache.conv[0])
        torch.testing.assert_close(candidate_cache.recurrent[0], oracle_cache.recurrent[0])


def test_legacy_public_entries_delegate_with_live_module(monkeypatch):
    engine = object.__new__(model.Qwen35)
    calls = []
    marker = object()
    def moved(*args, _runtime):
        calls.append((args, _runtime))
        return marker
    monkeypatch.setattr(prefill, "forward_prefill", moved)
    monkeypatch.setattr(decode, "forward_static", moved)
    assert engine.forward_prefill("tokens", "cache") is marker
    assert engine.forward_static("token", "idx", "cache", "positions") is marker
    assert calls == [((engine, "tokens", "cache"), model),
                     ((engine, "token", "idx", "cache", "positions"), model)]


def test_decode_retains_original_global_overrides(monkeypatch):
    engine = object.__new__(model.Qwen35)
    engine.lm_head_w_fp8 = None
    engine.w = {"lm_head.weight": object()}
    marker = object()
    calls = []
    def linear(h, weight):
        calls.append((h, weight))
        return marker
    monkeypatch.setattr(model, "linear", linear)
    assert engine._lm_head_static("hidden") is marker
    assert calls == [("hidden", engine.w["lm_head.weight"])]


def test_static_orchestration_leaves_host_length_unchanged(monkeypatch):
    engine = object.__new__(model.Qwen35)
    engine.w = {"model.embed_tokens.weight": torch.ones(3, 4),
                "model.norm.weight": torch.zeros(4)}
    engine.layer_types = []
    engine.eps = 1e-6
    engine.lm_head_w_fp8 = None
    engine.w["lm_head.weight"] = torch.ones(3, 4)
    monkeypatch.setattr(model, "HAVE_FI_NORM", False)
    state = SimpleNamespace(len=7)
    actual = engine.forward_static(torch.tensor([1]), torch.tensor([7]), state, torch.arange(8))
    assert actual.shape == (1, 3)
    assert state.len == 7
