"""Portable, complete Llama workload for learning the substrate.

This uses the existing frozen Llama oracle and ordered candidate, not a new
model algorithm. Default weights are seeded, tiny and synthetic. Its check is
structural evidence, never a real-model qualification or performance WIN.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from enginetailor.checkpoint import load_safetensors_checkpoint, verify_snapshot
from enginetailor.kv_cache import KVCache
from enginetailor.models.llama.sm103_bf16_b1 import Binding, LlamaB1, PreparedWeights, generate
from enginetailor.models.llama.model import Llama


def fixture(seed=812):
    """A real two-layer Llama graph with GQA, scaled RoPE and an untied head."""
    cfg = dict(
        model_type="llama", num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, hidden_size=32, intermediate_size=64,
        vocab_size=64, rms_norm_eps=1e-5, rope_theta=500000,
        rope_scaling=dict(rope_type="llama3", factor=8, low_freq_factor=1,
                          high_freq_factor=4, original_max_position_embeddings=8192),
    )
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return (torch.randn(*shape, generator=rng) * 0.1).to(torch.bfloat16)

    w = {"model.embed_tokens.weight": rand(64, 32),
         "model.norm.weight": torch.ones(32, dtype=torch.bfloat16), "lm_head.weight": rand(64, 32)}
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        w.update({
            p + "input_layernorm.weight": torch.ones(32, dtype=torch.bfloat16),
            p + "post_attention_layernorm.weight": torch.ones(32, dtype=torch.bfloat16),
            p + "self_attn.q_proj.weight": rand(32, 32),
            p + "self_attn.k_proj.weight": rand(16, 32),
            p + "self_attn.v_proj.weight": rand(16, 32),
            p + "self_attn.o_proj.weight": rand(32, 32),
            p + "mlp.gate_proj.weight": rand(64, 32),
            p + "mlp.up_proj.weight": rand(64, 32),
            p + "mlp.down_proj.weight": rand(32, 64),
        })
    return cfg, w


def make_engine(cfg, weights):
    # No ambient ENGINETAILOR_* setting controls this portable selection. A real target
    # can replace the binding only through its own registered task and gate.
    return LlamaB1(PreparedWeights.prepare(cfg, weights), Binding(norm="reference"))


@torch.inference_mode()
def check(cfg, weights, prompt, steps=16):
    if type(steps) is not int or steps < 2:
        raise ValueError("steps must be at least two to exercise decode")
    candidate = make_engine(cfg, weights)
    oracle = Llama(cfg, dict(weights), "cpu")
    dims = candidate.weights.dims
    capacity = len(prompt) + steps

    def cache():
        return KVCache(dims.n_layers, capacity, dims.n_kv, dims.head_dim,
                       "cpu", candidate.weights.dtype)

    ref_cache, ref_ids = cache(), []
    current = prompt
    agreements, max_error = 0, 0.0
    with candidate.new_request(capacity) as state:
        for step in range(steps):
            expected = oracle.forward(current, ref_cache)[-1:]
            got = (candidate.prefill(current, state) if step == 0
                   else candidate.decode(current, state))
            max_error = max(max_error, float((got - expected).abs().max()))
            # This fixture check is stronger than a token check: changed mask,
            # position, state writes or dropped layers must alter the logits.
            torch.testing.assert_close(got, expected, rtol=2e-2, atol=5e-3)
            token = int(expected.argmax())
            agreements += int(int(got.argmax()) == token)
            ref_ids.append(token)
            current = torch.tensor([token], dtype=torch.long)
        if state.cache.len != len(prompt) + steps - 1:
            raise AssertionError("decode did not commit exactly one token per step")

    if agreements / steps < 0.98:
        raise AssertionError("teacher-forced fixture agreement is below 98%")
    # Generation scheduling is checked against a plain greedy loop of the SAME
    # candidate. Oracle quality uses teacher forcing above; a rounding flip must
    # not cascade into an invalid free-running token-identity quality bar.
    greedy_ids = []
    with candidate.new_request(capacity) as state:
        logits = candidate.prefill(prompt, state)
        for step in range(steps):
            token = int(logits.argmax())
            greedy_ids.append(token)
            if step + 1 < steps:
                logits = candidate.decode(torch.tensor([token]), state)
    generated = generate(candidate, prompt, max_new_tokens=steps)
    if list(generated.token_ids) != greedy_ids:
        raise AssertionError("generation loop differs from plain candidate greedy")
    if generated.committed_tokens != len(prompt) + steps - 1:
        raise AssertionError("generation committed the pending output token")

    # Appending to a populated prefix must equal a single whole prefill.
    with candidate.new_request(capacity) as state:
        candidate.prefill(prompt[:1], state)
        split = candidate.extend(prompt[1:], state).clone()
    with candidate.new_request(capacity) as state:
        whole = candidate.prefill(prompt, state).clone()
    torch.testing.assert_close(split, whole, rtol=2e-2, atol=5e-3)

    # Independent request lifetimes, not one cache reused across prompts.
    batch = []
    for row in (prompt, prompt.flip(0)):
        expected = oracle.forward(row, cache())[-1:]
        with candidate.new_request(capacity) as state:
            got = candidate.prefill(row, state)
            torch.testing.assert_close(got, expected, rtol=2e-2, atol=5e-3)
        batch.append(int(got.argmax()))

    # A deliberately corrupted prediction is convicted by the same top-1 rule.
    corrupted = [(token + 1) % dims.vocab_size for token in ref_ids]
    control_agree = sum(a == b for a, b in zip(corrupted, ref_ids))
    if control_agree:
        raise AssertionError("negative control was not convicted")
    return {"teacher_forced": {"agree": agreements, "total": steps},
            "max_logit_error": max_error, "split_prefill": "PASS",
            "sequential_requests": batch, "negative_control_agree": control_agree,
            "generation": list(generated.token_ids),
            "committed_tokens": generated.committed_tokens}


@torch.inference_mode()
def measure(cfg, weights, prompt, steps, repeats=5):
    """CPU wall profile and raw samples; no accelerator or paired-gain claims."""
    engine = make_engine(cfg, weights)
    for _ in range(2):
        generate(engine, prompt, max_new_tokens=steps)
    prefill, decode, totals = [], [], []
    for _ in range(repeats):
        with engine.new_request(len(prompt) + steps) as state:
            start = time.perf_counter()
            logits = engine.prefill(prompt, state)
            middle = time.perf_counter()
            for _ in range(steps - 1):
                token = int(logits.argmax())
                logits = engine.decode(torch.tensor([token]), state)
            # Materialize the last output decision inside the boundary too.
            int(logits.argmax())
            end = time.perf_counter()
        prefill.append((middle - start) * 1000)
        decode.append((end - middle) * 1000 / (steps - 1))
        totals.append((end - start) * 1000)
    return {"protocol": "cpu-eager-wall-v1", "warmup": 2, "repeats": repeats,
            "prefill_ms": prefill, "decode_ms_per_token": decode,
            "request_ms": totals, "median_decode_ms_per_token": statistics.median(decode),
            "weight_bytes": sum(t.numel() * t.element_size() for t in weights.values()),
            "profile_scope": "prefill/decode wall time; no kernel counters"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--sha256-manifest", type=Path)
    parser.add_argument("--prompt-ids", default="1,2,3,4")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if bool(args.snapshot) != bool(args.sha256_manifest):
        parser.error("snapshot and sha256-manifest must be supplied together")
    if args.steps < 2:
        parser.error("steps must be at least two")
    try:
        ids = [int(t) for t in args.prompt_ids.split(",")]
    except ValueError:
        parser.error("prompt-ids must be comma-separated integers")
    if len(ids) < 2:
        parser.error("at least two prompt tokens are required for split-prefill checking")
    # CPU is deliberate: this command needs no hardware lease or model service.
    torch.set_num_threads(1)
    if args.snapshot:
        root = verify_snapshot(args.snapshot, args.sha256_manifest)
        cfg, weights = load_safetensors_checkpoint(root, "cpu", torch.bfloat16)
    else:
        cfg, weights = fixture()
    if any(t < 0 or t >= cfg["vocab_size"] for t in ids):
        parser.error("prompt token outside vocabulary")
    prompt = torch.tensor(ids, dtype=torch.long)
    result = {"scope": "CPU structural rehearsal; NOT target qualification",
              "synthetic_weights": args.snapshot is None, "torch": torch.__version__,
              "check": check(cfg, weights, prompt, args.steps),
              "measurement": measure(cfg, weights, prompt, args.steps)}
    payload = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    print(payload)
    print("SUBSTRATE CHECK PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
