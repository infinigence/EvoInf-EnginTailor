"""Acceptance gate for Llama-3.1-8B-Instruct — one command, one model load.

    python -m enginetailor.models.llama.gate [n_tokens] [--negative-control]

The qwen3-4b gate (enginetailor/gate.py) is hardwired to that model's q/k-norm engine
and CUDA-graph decoder; Llama has no q/k norm, llama3 RoPE scaling, and an
untied lm_head, so it needs its own acceptance authority built to the same
contract:

  0. import sweep (free, before the load)
  1. teacher-forced top-1 >= 98% vs the eager oracle `forward` (THE authority):
     both the oracle and the optimized candidate `forward_fast` are driven by
     the same reference trajectory, argmax compared per step, so a faithful
     fused kernel's rare 1-ULP flip is one isolated step, not a cascade.
  2. B=4 distinct-request teacher-forced regression through the batched
     correctness fallback.
  3. prefix-KV reuse: candidate first tokens must match full-prefill tokens.
  4. probe: candidate-greedy "capital of France" must contain "Paris".
  5. timing: candidate eager decode ms/tok, median of N repeats. Measurement.

PASS = stages 1-4 green. Exit 0 iff PASS.

--negative-control: drive the candidate with key_shift=1 so the causal mask
hides each query's own token (an off-by-one bug). The run PASSES iff stage 1
correctly REJECTS the broken kernel — proof the gate can convict.
"""

from __future__ import annotations

import os
import statistics
import sys
import time

import torch
from tokenizers import Tokenizer

from enginetailor.kv_cache import KVCache
from enginetailor.checkpoint import find_model_dir, load_safetensors_checkpoint as load_hf
from enginetailor.models.llama.model import Llama

AGREE_THRESHOLD = 0.98
TIMING_REPEATS = 5
BATCH_SIZE = 4
BATCH_STEPS = 16
PROBE_PROMPT = "What is the capital of France?"
PROBE_EXPECT = "Paris"
EOS_IDS = {128001, 128008, 128009}  # <|end_of_text|>, <|eom_id|>, <|eot_id|>
DEFAULT_REPO = "meta-llama/Llama-3.1-8B-Instruct"


def chat_prompt(user):
    # Llama-3.1 instruct chat format; the tokenizer maps the header/eot markers
    # to their special ids.
    return (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def _manifest(device):
    lines = [f"python {sys.version.split()[0]}  torch {torch.__version__}  cuda {torch.version.cuda}"]
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        lines.append(f"gpu {p.name}  {p.total_memory / 2**30:.0f} GiB  sm_{p.major}{p.minor}")
    return lines


def _new_cache(model, max_len):
    return KVCache(model.n_layers, max_len, model.n_kv, model.head_dim,
                   model.device, model.dtype)


@torch.inference_mode()
def reference_trajectory(model, input_ids, n, max_len):
    """Greedy decode with the trusted eager oracle — the trajectory the
    candidate path is teacher-forced on."""
    cache = _new_cache(model, max_len)
    logits = model.forward(input_ids, cache)
    toks = [int(logits[-1].argmax())]
    one = torch.empty(1, dtype=torch.long, device=model.device)
    for _ in range(n - 1):
        one[0] = toks[-1]
        logits = model.forward(one, cache)
        toks.append(int(logits[-1].argmax()))
    return toks


@torch.inference_mode()
def candidate_teacher_forced(model, input_ids, ref_toks, key_shift=0):
    """Feed the candidate path the REFERENCE token at each step; compare its
    argmax to the reference's. Returns (agreements, steps)."""
    max_len = len(input_ids) + len(ref_toks) + 8
    cache = _new_cache(model, max_len)
    logits = model.forward_fast(input_ids, cache, key_shift=key_shift)
    agree = 1 if int(logits[-1].argmax()) == ref_toks[0] else 0
    total = 1
    one = torch.empty(1, dtype=torch.long, device=model.device)
    for i in range(1, len(ref_toks)):
        one[0] = ref_toks[i - 1]
        logits = model.forward_fast(one, cache, key_shift=key_shift)
        agree += 1 if int(logits[-1].argmax()) == ref_toks[i] else 0
        total += 1
    return agree, total


@torch.inference_mode()
def batched_reference_trajectories(model, prompts, n, max_len):
    """Reference trajectories for distinct requests through the batch contract."""
    caches = [_new_cache(model, max_len) for _ in prompts]
    logits = model.forward_batched(prompts, caches)
    refs = [[int(row[-1].argmax())] for row in logits]
    for _ in range(n - 1):
        rows = [
            torch.tensor([refs[b][-1]], device=model.device)
            for b in range(len(prompts))
        ]
        logits = model.forward_batched(rows, caches)
        for b, row in enumerate(logits):
            refs[b].append(int(row[-1].argmax()))
    return refs


@torch.inference_mode()
def batched_candidate_teacher_forced(
    model, prompts, refs, max_len, key_shift=0
):
    """Teacher-force distinct rows through the candidate batch fallback."""
    caches = [_new_cache(model, max_len) for _ in prompts]
    logits = model.forward_fast_batched(prompts, caches, key_shift=key_shift)
    agree = sum(
        int(int(logits[b][-1].argmax()) == refs[b][0])
        for b in range(len(prompts))
    )
    total = len(prompts)
    for i in range(1, len(refs[0])):
        rows = [
            torch.tensor([refs[b][i - 1]], device=model.device)
            for b in range(len(prompts))
        ]
        logits = model.forward_fast_batched(rows, caches, key_shift=key_shift)
        agree += sum(
            int(int(logits[b][-1].argmax()) == refs[b][i])
            for b in range(len(prompts))
        )
        total += len(prompts)
    return agree, total


def _batch_prompts(tok, device):
    questions = [
        "What is the capital of France?",
        "Explain why the sky appears blue.",
        "What is seventeen plus twenty-five?",
        "Name the author of Hamlet.",
    ]
    return [
        torch.tensor(tok.encode(chat_prompt(q)).ids, device=device)
        for q in questions
    ]


@torch.inference_mode()
def _prefix_identical(model, tok, device):
    """Compare full candidate prefill with copied candidate prefix KV."""
    prefix_text = (
        "Shared reference context for several questions. Be concise and factual. "
        * 8
    )
    prefix_ids = tok.encode(prefix_text).ids
    suffix_ids = [
        tok.encode(chat_prompt(q)).ids
        for q in ("Capital of France?", "What is two plus two?")
    ]
    prompts = [
        torch.tensor(prefix_ids + suffix, device=device) for suffix in suffix_ids
    ]
    max_len = max(len(prompt) for prompt in prompts) + 8

    full = []
    for prompt in prompts:
        logits = model.forward_fast(prompt, _new_cache(model, max_len))
        full.append(int(logits[-1].argmax()))

    prefix = torch.tensor(prefix_ids, device=device)
    warm = _new_cache(model, max_len)
    model.forward_fast(prefix, warm)
    reused = []
    for suffix in suffix_ids:
        cache = _new_cache(model, max_len)
        for layer in range(model.n_layers):
            cache.k[layer][: warm.len].copy_(warm.k[layer][: warm.len])
            cache.v[layer][: warm.len].copy_(warm.v[layer][: warm.len])
        cache.len = warm.len
        suffix_tensor = torch.tensor(suffix, device=device)
        logits = model.forward_fast(suffix_tensor, cache)
        reused.append(int(logits[-1].argmax()))
    return full == reused, len(prefix_ids), full, reused


@torch.inference_mode()
def _probe(model, tok, device, max_new=24):
    ids = torch.tensor(tok.encode(chat_prompt(PROBE_PROMPT)).ids, device=device)
    cache = _new_cache(model, len(ids) + max_new + 8)
    logits = model.forward_fast(ids, cache)
    nxt = int(logits[-1].argmax())
    out = [nxt]
    one = torch.empty(1, dtype=torch.long, device=device)
    for _ in range(max_new - 1):
        if nxt in EOS_IDS:
            break
        one[0] = nxt
        logits = model.forward_fast(one, cache)
        nxt = int(logits[-1].argmax())
        out.append(nxt)
    return tok.decode([t for t in out if t not in EOS_IDS]).strip()


@torch.inference_mode()
def _decode_ms_per_tok(model, input_ids, n):
    cache = _new_cache(model, len(input_ids) + n + 8)
    logits = model.forward_fast(input_ids, cache)
    nxt = int(logits[-1].argmax())
    one = torch.empty(1, dtype=torch.long, device=model.device)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n - 1):
        one[0] = nxt
        logits = model.forward_fast(one, cache)
        nxt = int(logits[-1].argmax())
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (n - 1) * 1e3


def main():
    pos = [a for a in sys.argv[1:] if not a.startswith("-")]
    control = "--negative-control" in sys.argv
    n = int(pos[0]) if pos else 128
    device = "cuda"

    print("=" * 72)
    print(f"enginetailor :: Llama-3.1-8B acceptance gate  (n={n}"
          f"{', NEGATIVE CONTROL' if control else ''})")
    print("=" * 72)

    from enginetailor.smoke import _import_all
    if _import_all():
        print("\nGATE FAIL — dead imports (see above); not loading the model.")
        sys.exit(1)

    for line in _manifest(device):
        print(f"  {line}")

    repo = os.environ.get("ENGINETAILOR_MODEL_REPO", DEFAULT_REPO)
    print(f"\nloading {repo} ...")
    t0 = time.perf_counter()
    model_dir = find_model_dir(repo)
    cfg, weights = load_hf(model_dir, device=device, dtype=torch.bfloat16)
    model = Llama(cfg, weights, device)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    print(f"loaded in {time.perf_counter() - t0:.0f}s  (norm backend: {model.norm_backend})")

    prompt = torch.tensor(
        tok.encode(chat_prompt("Explain how a KV cache speeds up LLM decoding.")).ids,
        device=device,
    )
    max_len = len(prompt) + n + 8
    results = {}

    ref_toks = reference_trajectory(model, prompt, n, max_len)

    batch_prompts = _batch_prompts(tok, device)
    batch_max_len = max(len(row) for row in batch_prompts) + BATCH_STEPS + 8
    batch_refs = batched_reference_trajectories(
        model, batch_prompts, BATCH_STEPS, batch_max_len)

    if control:
        agree, total = candidate_teacher_forced(model, prompt, ref_toks, key_shift=1)
        frac = agree / total
        batch_agree, batch_total = batched_candidate_teacher_forced(
            model, batch_prompts, batch_refs, batch_max_len, key_shift=1)
        batch_frac = batch_agree / batch_total
        ok = frac < AGREE_THRESHOLD and batch_frac < AGREE_THRESHOLD
        print(f"\n  [1] B=1 broken-kernel control: gate said "
              f"{'FAIL — correctly REJECTED' if frac < AGREE_THRESHOLD else 'PASS — FAILED TO CONVICT'}")
        print(f"      (top-1 agreement {agree}/{total} = {frac:.1%}, bar {AGREE_THRESHOLD:.0%})")
        print(f"  [2] B={BATCH_SIZE} broken-kernel control: gate said "
              f"{'FAIL — correctly REJECTED' if batch_frac < AGREE_THRESHOLD else 'PASS — FAILED TO CONVICT'}")
        print(f"      (top-1 agreement {batch_agree}/{batch_total} = "
              f"{batch_frac:.1%}, bar {AGREE_THRESHOLD:.0%})")
        print("=" * 72)
        print("CONTROL PASS — the gate convicts a broken kernel." if ok else
              "CONTROL FAIL — a broken kernel passed the gate; fix the gate first.")
        sys.exit(0 if ok else 1)

    agree, total = candidate_teacher_forced(model, prompt, ref_toks)
    frac = agree / total
    results["top1"] = (frac >= AGREE_THRESHOLD,
                       f"top-1 agreement {agree}/{total} = {frac:.1%} (bar {AGREE_THRESHOLD:.0%})")

    batch_agree, batch_total = batched_candidate_teacher_forced(
        model, batch_prompts, batch_refs, batch_max_len)
    batch_frac = batch_agree / batch_total
    results["batched"] = (
        batch_frac >= AGREE_THRESHOLD,
        f"B={BATCH_SIZE} distinct-request agreement {batch_agree}/{batch_total} "
        f"= {batch_frac:.1%} (bar {AGREE_THRESHOLD:.0%})",
    )

    try:
        prefix_ok, prefix_len, full, reused = _prefix_identical(model, tok, device)
        results["prefix"] = (
            prefix_ok,
            f"prefix KV reuse ({prefix_len} shared tokens): full {full}, reused {reused}",
        )
    except Exception as e:  # noqa: BLE001
        results["prefix"] = (
            False,
            f"prefix KV reuse — CRASHED: {type(e).__name__}: "
            f"{str(e).splitlines()[0][:60]}",
        )

    try:
        results["probe"] = (PROBE_EXPECT in _probe(model, tok, device),
                            f'candidate-greedy "{PROBE_PROMPT}" contains "{PROBE_EXPECT}"')
    except Exception as e:  # noqa: BLE001
        results["probe"] = (False, f'probe — CRASHED: {type(e).__name__}: {str(e).splitlines()[0][:60]}')

    reps = [_decode_ms_per_tok(model, prompt, n) for _ in range(TIMING_REPEATS)]
    med = statistics.median(reps)

    print()
    for i, key in enumerate(["top1", "batched", "prefix", "probe"], 1):
        ok, desc = results[key]
        print(f"  [{i}] {'PASS' if ok else 'FAIL'}  {desc}")
    print(f"\n  eager decode  {med:6.2f} ms/tok  median of {TIMING_REPEATS}"
          f"  (min {min(reps):.2f} / max {max(reps):.2f})   {1000/med:5.1f} tok/s")

    all_ok = all(ok for ok, _ in results.values())
    print("=" * 72)
    print("GATE PASS — eligible for acceptance. Record the numbers in RESULT.md."
          if all_ok else "GATE FAIL — not a win. Debug before claiming anything.")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
