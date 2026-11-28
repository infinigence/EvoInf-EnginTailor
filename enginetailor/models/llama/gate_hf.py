"""Bootstrap authority for a new Llama oracle against Hugging Face.

This is deliberately separate from the per-optimization Llama gate.  It loads
the canonical Transformers implementation, records one teacher-forced greedy
trajectory, releases it, and requires both enginetailor's slow oracle and its current
candidate to agree on at least 98% of steps.

    python -m enginetailor.models.llama.gate_hf 128

Run this when introducing or intentionally revising the Llama oracle.  Ordinary
kernel tasks continue to use python -m enginetailor.models.llama.gate.
"""

from __future__ import annotations

import gc
import importlib.metadata
import os
import sys
import time

import torch
from tokenizers import Tokenizer

from enginetailor.models.llama.gate import AGREE_THRESHOLD, DEFAULT_REPO, _new_cache, chat_prompt
from enginetailor.checkpoint import find_model_dir, load_safetensors_checkpoint as load_hf
from enginetailor.models.llama.model import Llama


@torch.inference_mode()
def _hf_trajectory(hf_model, input_ids, n):
    output = hf_model(input_ids=input_ids[None], use_cache=True)
    past = output.past_key_values
    tokens = [int(output.logits[0, -1].argmax())]
    for _ in range(n - 1):
        one = torch.tensor([[tokens[-1]]], device=input_ids.device)
        output = hf_model(input_ids=one, past_key_values=past, use_cache=True)
        past = output.past_key_values
        tokens.append(int(output.logits[0, -1].argmax()))
    return tokens


@torch.inference_mode()
def _enginetailor_teacher_forced(model, input_ids, reference, *, fast):
    cache = _new_cache(model, len(input_ids) + len(reference) + 8)
    forward = model.forward_fast if fast else model.forward
    logits = forward(input_ids, cache)
    predictions = [int(logits[-1].argmax())]
    one = torch.empty(1, dtype=torch.long, device=model.device)
    for token in reference[:-1]:
        one[0] = token
        logits = forward(one, cache)
        predictions.append(int(logits[-1].argmax()))
    agree = sum(int(got == want) for got, want in zip(predictions, reference))
    mismatches = [
        i for i, (got, want) in enumerate(zip(predictions, reference))
        if got != want
    ]
    return agree, len(reference), mismatches


def main():
    positional = [arg for arg in sys.argv[1:] if not arg.startswith("-")]
    n = int(positional[0]) if positional else 128
    if n < 1:
        raise SystemExit("n_tokens must be positive")

    from transformers import AutoModelForCausalLM

    repo = os.environ.get("ENGINETAILOR_MODEL_REPO", DEFAULT_REPO)
    model_dir = find_model_dir(repo)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    prompt = torch.tensor(
        tok.encode(chat_prompt("Explain how a KV cache speeds up LLM decoding.")).ids,
        device="cuda",
    )

    print("=" * 72)
    print(f"enginetailor :: Llama Hugging Face bootstrap gate  (n={n})")
    print(f"  model dir: {model_dir}")
    print(f"  transformers: {importlib.metadata.version('transformers')}")
    print("  attention: sdpa  dtype: bf16")
    print("=" * 72)

    start = time.perf_counter()
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=False,
    ).to("cuda").eval()
    architecture = hf_model.config.architectures or []
    if hf_model.config.model_type != "llama" or "LlamaForCausalLM" not in architecture:
        raise SystemExit(
            "HF BOOTSTRAP FAIL — local model config is not LlamaForCausalLM"
        )
    reference = _hf_trajectory(hf_model, prompt, n)
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    cfg, weights = load_hf(model_dir, device="cuda", dtype=torch.bfloat16)
    model = Llama(cfg, weights, "cuda")
    oracle = _enginetailor_teacher_forced(model, prompt, reference, fast=False)
    candidate = _enginetailor_teacher_forced(model, prompt, reference, fast=True)

    results = []
    for label, (agree, total, mismatches) in (
        ("enginetailor oracle vs HF", oracle),
        ("enginetailor candidate vs HF", candidate),
    ):
        fraction = agree / total
        ok = fraction >= AGREE_THRESHOLD
        results.append(ok)
        print(
            f"  {'PASS' if ok else 'FAIL'}  {label}: {agree}/{total} = "
            f"{fraction:.1%} (bar {AGREE_THRESHOLD:.0%}); "
            f"mismatch steps {mismatches}"
        )

    elapsed = time.perf_counter() - start
    print(f"  elapsed: {elapsed:.1f}s")
    print("=" * 72)
    if all(results):
        print("HF BOOTSTRAP PASS — the Llama oracle is eligible to become infrastructure.")
        raise SystemExit(0)
    print("HF BOOTSTRAP FAIL — do not accept or optimize against this oracle.")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
