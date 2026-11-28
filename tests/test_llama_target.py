"""CPU semantic contracts, including immutable pre-migration candidate parity."""

import gc
import hashlib
import json
import types
import weakref
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import torch

from enginetailor.kv_cache import KVCache
from enginetailor.models.llama.sm103_bf16_b1 import Binding, LlamaB1, PreparedWeights, generate
from enginetailor.models.llama.sm103_bf16_b1.forward import static
from enginetailor.models.llama.sm103_bf16_b1.run import verify_snapshot


def tiny(device="cpu"):
    cfg = dict(
        model_type="llama",
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=16,
        intermediate_size=32,
        vocab_size=31,
        rms_norm_eps=1e-5,
        rope_theta=500000,
        rope_scaling=dict(
            rope_type="llama3",
            factor=8,
            low_freq_factor=1,
            high_freq_factor=4,
            original_max_position_embeddings=8192,
        ),
    )
    gen = torch.Generator().manual_seed(812)

    def rand(*shape):
        return (torch.randn(*shape, generator=gen) * 0.1).to(
            device=device, dtype=torch.bfloat16
        )

    w = {
        "model.embed_tokens.weight": rand(31, 16),
        "model.norm.weight": rand(16),
        "lm_head.weight": rand(31, 16),
    }
    for i in range(2):
        p = f"model.layers.{i}."
        w.update(
            {
                p + "input_layernorm.weight": rand(16),
                p + "post_attention_layernorm.weight": rand(16),
                p + "self_attn.q_proj.weight": rand(16, 16),
                p + "self_attn.k_proj.weight": rand(8, 16),
                p + "self_attn.v_proj.weight": rand(8, 16),
                p + "self_attn.o_proj.weight": rand(16, 16),
                p + "mlp.gate_proj.weight": rand(32, 16),
                p + "mlp.up_proj.weight": rand(32, 16),
                p + "mlp.down_proj.weight": rand(16, 32),
            }
        )
    return cfg, w


def old_candidate(cfg, w, device="cpu"):
    source = (
        Path(__file__).parent / "fixtures" / "llama_target_pre_refactor.py"
    ).read_text()
    mod = types.ModuleType("immutable_llama_baseline")
    exec(compile(source, "immutable_llama_baseline", "exec"), mod.__dict__)
    plan = types.SimpleNamespace(
        kind="llama",
        norm_backend="torch_fused",
        prefill_rope_fused=False,
        prefill_lm_head_slice=True,
        decode_graph=False,
    )
    return mod.Llama(cfg, dict(w), device, model_plan=plan)


def cache(device="cpu", capacity=16):
    return KVCache(2, capacity, 2, 4, device, torch.bfloat16)


def test_pack_preserves_input_and_matches_frozen_constructor():
    cfg, w = tiny()
    before = {k: v.clone() for k, v in w.items()}
    prepared = PreparedWeights.prepare(cfg, w)
    old = old_candidate(cfg, w)
    assert set(w) == set(before)
    for k, v in w.items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)
    for a, b in zip(prepared.qkv, old.qkv_w):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(prepared.gate_up, old.gate_up_w):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(prepared.inv_freq, old.inv_freq, rtol=0, atol=0)
    with pytest.raises(TypeError):
        prepared.tensors["bad"] = w["model.norm.weight"]
    with pytest.raises(FrozenInstanceError):
        prepared.qkv = ()


@pytest.mark.parametrize("shift", [0, 1])
def test_eager_prefill_prefix_and_decode_match_frozen_candidate(shift):
    cfg, w = tiny()
    old = old_candidate(cfg, w)
    engine = LlamaB1(PreparedWeights.prepare(cfg, w))
    old_cache = cache()
    with engine.new_request(16) as state:
        for ids in (torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6])):
            got = engine.extend(ids, state, key_shift=shift)
            want = old.forward_fast_eager(ids, old_cache, key_shift=shift)
            torch.testing.assert_close(got, want, rtol=0, atol=0)
            assert state.cache.len == old_cache.len
            for a, b in zip(state.cache.k, old_cache.k):
                torch.testing.assert_close(
                    a[: old_cache.len], b[: old_cache.len], rtol=0, atol=0
                )


def test_static_math_matches_frozen_candidate_and_does_not_advance():
    cfg, w = tiny()
    old = old_candidate(cfg, w)
    engine = LlamaB1(PreparedWeights.prepare(cfg, w))
    left, right = cache(), cache()
    ids = torch.tensor([1, 2, 3])
    old.forward_fast_eager(ids, left)
    old.forward_fast_eager(ids, right)
    for c in (left, right):
        for k, v in zip(c.k, c.v):
            k[c.len :].zero_()
            v[c.len :].zero_()
    token, idx, pos = torch.tensor([4]), torch.tensor([3]), torch.arange(16)
    got = static(engine, token, idx, left.k, left.v, pos)
    want = old.forward_static(token, idx, right.k, right.v, pos)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert left.len == 3


def test_state_capacity_identity_and_lifetime():
    cfg, w = tiny()
    engine = LlamaB1(PreparedWeights.prepare(cfg, w))
    state = engine.new_request(4)
    with pytest.raises(RuntimeError, match="active"):
        engine.new_request(4)
    engine.prefill(torch.tensor([1, 2, 3]), state)
    with pytest.raises(ValueError, match="capacity"):
        engine.extend(torch.tensor([4, 5]), state)
    assert state.valid and state.cache.len == 3
    engine.decode(torch.tensor([4]), state)
    state.close()
    state.close()
    fresh = engine.new_request(4)
    fresh.cache.k[0] = fresh.cache.k[0].clone()
    with pytest.raises(RuntimeError, match="storage"):
        engine.prefill(torch.tensor([1]), fresh)
    assert not fresh.valid
    fresh.close()


def test_adopted_prefix_multiple_caches_and_no_reference_cycle():
    cfg, w = tiny()
    engine = LlamaB1(PreparedWeights.prepare(cfg, w))
    first, second = cache(), cache()
    a, b = engine.borrow_request(first), engine.borrow_request(second)
    engine.extend(torch.tensor([1, 2]), a)
    for ka, kb, va, vb in zip(first.k, second.k, first.v, second.v):
        kb[:2].copy_(ka[:2])
        vb[:2].copy_(va[:2])
    second.len = 2
    logits_a = engine.extend(torch.tensor([3, 4]), a)
    logits_b = engine.extend(torch.tensor([3, 4]), b)
    torch.testing.assert_close(logits_a, logits_b, rtol=0, atol=0)
    first.holder = a
    ref = weakref.ref(first)
    del first
    gc.collect()
    assert ref() is None
    b.close()


def test_failure_invalidates_partial_state(monkeypatch):
    cfg, w = tiny()
    engine = LlamaB1(PreparedWeights.prepare(cfg, w))
    state = engine.new_request(8)

    def fail(*args):
        raise RuntimeError("partial write")

    monkeypatch.setattr(engine, "mlp", fail)
    with pytest.raises(RuntimeError, match="partial"):
        engine.prefill(torch.tensor([1, 2]), state)
    assert state.cache.len == 0 and not state.valid
    with pytest.raises(RuntimeError, match="invalid"):
        engine.extend(torch.tensor([3]), state)
    state.close()


def test_binding_isolation_and_reference_quality(monkeypatch):
    cfg, w = tiny()
    engine = LlamaB1(PreparedWeights.prepare(cfg, w))
    old = old_candidate(cfg, w)
    ids = torch.tensor([1, 2, 3])
    with engine.new_request(8) as state:
        initial = engine.prefill(ids, state).clone()
    monkeypatch.setenv("ENGINETAILOR_LLAMA_NORM", "reference")
    monkeypatch.setenv("ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE", "0")
    LlamaB1(
        PreparedWeights.prepare(cfg, w), Binding(norm="reference", last_logits=False)
    )
    with engine.new_request(8) as state:
        later = engine.prefill(ids, state)
    torch.testing.assert_close(initial, later, rtol=0, atol=0)
    oracle = old.forward(ids, cache())[-1:]
    torch.testing.assert_close(initial, oracle, rtol=0.1, atol=0.002)
    assert initial.argmax() == oracle.argmax()


def test_greedy_pending_zero_eos_and_capacity():
    cfg, w = tiny()
    engine = LlamaB1(PreparedWeights.prepare(cfg, w))
    prompt = torch.tensor([1, 2, 3])
    zero = generate(engine, prompt, max_new_tokens=0)
    assert (
        zero.token_ids == () and zero.committed_tokens == 0 and engine._active is None
    )
    result = generate(engine, prompt, max_new_tokens=4)
    assert len(result.token_ids) == 4 and result.committed_tokens == 6
    assert result.pending_token == result.token_ids[-1]
    eos = generate(
        engine, prompt, max_new_tokens=4, eos_token_ids=[result.token_ids[0]]
    )
    assert len(eos.token_ids) == 1 and eos.committed_tokens == 3 and eos.stopped_on_eos
    with pytest.raises(ValueError, match="capacity"):
        generate(engine, prompt, max_new_tokens=4, capacity=5)
    with pytest.raises(ValueError, match="vocabulary"):
        generate(engine, torch.tensor([31]), max_new_tokens=1)
    with pytest.raises(ValueError):
        generate(engine, prompt, max_new_tokens=-1)


def test_manifest_rejects_missing_and_modified_weights(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    (tmp_path / "tokenizer.json").write_text("{}")
    manifest = tmp_path / "manifest.json"
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()
    }
    manifest.write_text(json.dumps(hashes))
    assert verify_snapshot(tmp_path, manifest) == tmp_path
    (tmp_path / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_snapshot(tmp_path, manifest)
    del hashes["tokenizer.json"]
    manifest.write_text(json.dumps(hashes))
    with pytest.raises(ValueError, match="cover"):
        verify_snapshot(tmp_path, manifest)


def test_closed_and_foreign_requests_are_rejected():
    cfg, w = tiny()
    a = LlamaB1(PreparedWeights.prepare(cfg, w))
    b = LlamaB1(PreparedWeights.prepare(cfg, w))
    state = a.new_request(8)
    with pytest.raises(RuntimeError, match="another engine"):
        b.extend(torch.tensor([1]), state)
    state.close()
    with pytest.raises(RuntimeError, match="closed"):
        a.prefill(torch.tensor([1]), state)
    with pytest.raises(RuntimeError, match="closed"):
        a.decode(torch.tensor([1]), state)


def test_configuration_and_layout_rejected_before_execution():
    cfg, w = tiny()
    cfg["rope_scaling"]["rope_type"] = "linear"
    with pytest.raises(ValueError, match="RoPE"):
        PreparedWeights.prepare(cfg, w)
    cfg, w = tiny()
    w["model.layers.0.self_attn.k_proj.weight"] = w[
        "model.layers.0.self_attn.k_proj.weight"
    ][:1]
    with pytest.raises(ValueError, match="layout"):
        PreparedWeights.prepare(cfg, w)
    with pytest.raises(ValueError, match="norm"):
        Binding(norm="made-up")


def test_legacy_candidate_bridge_reaches_target_for_interleaved_and_batched_caches():
    from enginetailor.models.llama.model import Llama

    cfg, weights = tiny()
    current = Llama(cfg, dict(weights), "cpu")
    baseline = old_candidate(cfg, weights)
    current_caches, old_caches = [cache(), cache()], [cache(), cache()]
    prompts = [torch.tensor([1, 2, 3]), torch.tensor([5, 6])]
    got = current.forward_fast_batched(prompts, current_caches)
    want = baseline.forward_fast_batched(prompts, old_caches)
    for left, right in zip(got, want):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert all(hasattr(c, "_standalone_llama_state") for c in current_caches)
    assert isinstance(current._standalone_b1_engine, LlamaB1)
    for index, token in [(1, 7), (0, 4), (1, 8), (0, 5)]:
        ids = torch.tensor([token])
        got = current.forward_fast(ids, current_caches[index])
        want = baseline.forward_fast(ids, old_caches[index])
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        assert current_caches[index].len == old_caches[index].len


def test_legacy_bridge_copied_prefix_and_negative_control_use_new_forward():
    from enginetailor.models.llama.model import Llama

    cfg, weights = tiny()
    model = Llama(cfg, dict(weights), "cpu")
    full, warm, reused = cache(), cache(), cache()
    expect = model.forward_fast(torch.tensor([1, 2, 3, 4]), full)
    model.forward_fast(torch.tensor([1, 2]), warm)
    for k1, k2, v1, v2 in zip(warm.k, reused.k, warm.v, reused.v):
        k2[:2].copy_(k1[:2])
        v2[:2].copy_(v1[:2])
    reused.len = 2
    actual = model.forward_fast(torch.tensor([3, 4]), reused)
    torch.testing.assert_close(actual, expect, rtol=0, atol=0)
    bad = cache()
    broken = model.forward_fast(torch.tensor([1, 2, 3, 4]), bad, key_shift=1)
    assert hasattr(bad, "_standalone_llama_state")
    assert not torch.equal(broken, expect)


def test_legacy_bridge_cache_can_be_discarded_without_close():
    from enginetailor.models.llama.model import Llama

    cfg, weights = tiny()
    model = Llama(cfg, dict(weights), "cpu")
    request = cache()
    model.forward_fast(torch.tensor([1, 2]), request)
    ref = weakref.ref(request)
    del request
    gc.collect()
    assert ref() is None


def test_legacy_flags_are_resolved_at_adapter_boundary(monkeypatch):
    from enginetailor.models.llama.model import Llama

    cfg, weights = tiny()
    model = Llama(cfg, dict(weights), "cpu")
    first = cache()
    ids = torch.tensor([1, 2, 3])
    monkeypatch.setenv("ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE", "1")
    assert model.forward_fast(ids, first).shape == (1, 31)
    engine = model._standalone_b1_engine
    monkeypatch.setenv("ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE", "0")
    assert model.forward_fast(ids, cache()).shape == (3, 31)
    assert engine.binding.last_logits is True
    assert model._standalone_b1_engine.binding.last_logits is False


@pytest.mark.parametrize(
    "field", ["prefill_rope", "source_swiglu", "decode_graph", "last_logits"]
)
def test_binding_rejects_truthy_non_booleans(field):
    with pytest.raises(ValueError, match="boolean"):
        Binding(**{field: "false"})
    with pytest.raises(ValueError, match="boolean"):
        Binding(**{field: 1})


def test_close_failure_retains_ownership_and_can_be_retried():
    cfg, w = tiny()
    engine = LlamaB1(PreparedWeights.prepare(cfg, w))
    state = engine.new_request(4)
    original_cache = state.cache

    class Stream:
        fail = True

        def synchronize(self):
            if self.fail:
                raise RuntimeError("sync failed")

    class Graph:
        closed = False

        def close(self):
            self.closed = True

    state.stream = Stream()
    state.graph = graph = Graph()
    with pytest.raises(RuntimeError, match="sync failed"):
        state.close()
    assert not state.valid and not state.closed and not graph.closed
    assert state.cache is original_cache
    with pytest.raises(RuntimeError, match="active"):
        engine.new_request(4)
    state.stream.fail = False
    state.close()
    assert graph.closed and state.closed and state.graph is None
    assert engine._active is None
    state.close()


def test_context_cleanup_does_not_mask_execution_failure():
    cfg, w = tiny()
    engine = LlamaB1(PreparedWeights.prepare(cfg, w))
    state = engine.new_request(4)

    class Graph:
        def close(self):
            raise RuntimeError("graph close failed")

    state.graph = Graph()
    with pytest.raises(ValueError, match="execution failed") as caught:
        with state:
            raise ValueError("execution failed")
    assert "graph close failed" in caught.value.__notes__[0]
    assert not state.valid and not state.closed
    state.graph = None
    state.close()


@pytest.mark.parametrize("direct_decode", [False, True])
def test_legacy_paged_serving_full_forward_is_preserved(direct_decode):
    from enginetailor.models.llama.model import Llama
    from enginetailor.runtime.torch_paged_kv import TorchPagedKVStorage

    cfg, weights = tiny()
    current = Llama(cfg, dict(weights), "cpu")
    baseline = old_candidate(cfg, weights)

    def storage():
        return TorchPagedKVStorage(
            n_layers=2,
            capacity_pages=12,
            page_size=2,
            n_kv_heads=2,
            head_dim=4,
            device="cpu",
            dtype=torch.bfloat16,
            direct_decode=direct_decode,
        )

    a, b = storage(), storage()
    ca, cb = a.new_cache("candidate"), b.new_cache("baseline")
    for ids in (torch.tensor([1, 2, 3]), torch.tensor([4]), torch.tensor([5])):
        got = current.forward_fast_eager(ids, ca)
        want = baseline.forward_fast_eager(ids, cb)
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        assert ca.len == cb.len
    ca.close()
    cb.close()
