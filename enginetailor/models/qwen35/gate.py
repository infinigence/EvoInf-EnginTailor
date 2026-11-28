"""Acceptance gate for Qwen3.5-2B — one command, one model load.

    python -m enginetailor.models.qwen35.gate [n_tokens] [--negative-control]

The qwen3-4b gate (enginetailor/gate.py) is hardwired to that model's pure-KV engine;
Qwen3.5 is a hybrid Gated-DeltaNet + full-attention model with a different
cache, so it needs its own acceptance authority built to the same contract:

  0. import sweep (free, before the load)
  1. teacher-forced top-1 >= 98% vs the eager oracle `forward` (THE authority):
     both paths driven by the same reference trajectory, argmax compared per
     step, so a faithful fused/graph kernel's rare 1-ULP flip is one isolated
     step, not a cascade.
  2. probe: graph-greedy "capital of France" must contain "Paris".
  3. timing: graph decode ms/tok, median of N fresh-decoder repeats (prefill +
     capture excluded). Measurement, not a verdict.

PASS = stages 1-2 green. Exit 0 iff PASS.

--negative-control: wrap the GRAPH path's forward_static with key_pos+1, so the
causal mask hides the query's own token (an off-by-one bug). The run PASSES iff
stage 1 correctly REJECTS the broken kernel — proof the gate can convict.
"""

from __future__ import annotations

import os
import statistics
import sys
import time

import torch
from tokenizers import Tokenizer

from enginetailor.models.qwen35.graph_decode import GraphDecoderQwen35
from enginetailor.models.qwen35.loader import find_model_dir, load_qwen35
from enginetailor.models.qwen35.model import HybridCache, Qwen35
from enginetailor.models.qwen35.run import EOS_IDS, chat_prompt

AGREE_THRESHOLD = 0.98
TIMING_REPEATS = 5
PROBE_PROMPT = "What is the capital of France?"
PROBE_EXPECT = "Paris"


def _manifest(device):
    lines = [f"python {sys.version.split()[0]}  torch {torch.__version__}  cuda {torch.version.cuda}"]
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        lines.append(f"gpu {p.name}  {p.total_memory / 2**30:.0f} GiB  sm_{p.major}{p.minor}")
    return lines


@torch.inference_mode()
def reference_trajectory(model, input_ids, n, max_len):
    """Greedy decode with the trusted eager oracle — the trajectory the graph
    path is teacher-forced on."""
    cache = HybridCache(model, max_len)
    logits = model.forward(input_ids, cache)
    toks = [int(logits[-1].argmax())]
    one = torch.empty(1, dtype=torch.long, device=model.device)
    for _ in range(n - 1):
        one[0] = toks[-1]
        logits = model.forward(one, cache)
        toks.append(int(logits[-1].argmax()))
    return toks


@torch.inference_mode()
def graph_teacher_forced(dec, input_ids, ref_toks):
    """Feed the graph path the REFERENCE token at each step; compare its argmax
    to the reference's. Returns (agreements, steps)."""
    first = dec.prefill(input_ids)
    dec.capture(first)
    agree = 1 if first == ref_toks[0] else 0
    total = 1
    for i in range(1, len(ref_toks)):
        pred = dec.step(ref_toks[i - 1])
        agree += 1 if pred == ref_toks[i] else 0
        total += 1
    return agree, total


def _broken_forward_static(model):
    """Negative control: key_pos+1 shifts the additive mask so a query can no
    longer see its own token. Oracle `forward` untouched."""
    orig = model.forward_static

    def wrapped(input_id, idx, cache, key_pos):
        return orig(input_id, idx, cache, key_pos + 1)

    return wrapped


@torch.inference_mode()
def _probe(dec, tok, device, max_new=24):
    ids = torch.tensor(tok.encode(chat_prompt(PROBE_PROMPT)).ids, device=device)
    nxt = dec.prefill(ids)
    out = [nxt]
    dec.capture(nxt)
    for _ in range(max_new - 1):
        if nxt in EOS_IDS:
            break
        nxt = dec.step(nxt)
        out.append(nxt)
    return tok.decode([t for t in out if t not in EOS_IDS]).strip()


@torch.inference_mode()
def _graph_ms_per_tok(dec, input_ids, n):
    nxt = dec.prefill(input_ids)
    dec.capture(nxt)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n - 1):
        nxt = dec.step(nxt)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (n - 1) * 1e3


def main():
    pos = [a for a in sys.argv[1:] if not a.startswith("-")]
    control = "--negative-control" in sys.argv
    n = int(pos[0]) if pos else 128
    device = "cuda"

    print("=" * 72)
    print(f"enginetailor :: Qwen3.5 acceptance gate  (n={n}"
          f"{', NEGATIVE CONTROL' if control else ''})")
    print("=" * 72)

    from enginetailor.smoke import _import_all
    if _import_all():
        print("\nGATE FAIL — dead imports (see above); not loading the model.")
        sys.exit(1)

    for line in _manifest(device):
        print(f"  {line}")

    repo = os.environ.get("ENGINETAILOR_MODEL_REPO", "Qwen/Qwen3.5-2B")
    print(f"\nloading {repo} ...")
    t0 = time.perf_counter()
    model_dir = find_model_dir(repo)
    cfg, weights = load_qwen35(model_dir, device=device, dtype=torch.bfloat16)
    model = Qwen35(cfg, weights, device)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    print(f"loaded in {time.perf_counter() - t0:.0f}s")

    if control:
        model.forward_static = _broken_forward_static(model)

    prompt = torch.tensor(
        tok.encode(chat_prompt("Explain how a KV cache speeds up LLM decoding.")).ids,
        device=device,
    )
    # Floor at 1040 so split-K flash-decode exercises empty trailing splits
    # (m_i=-inf path). Short n alone left max_len≈prompt+n+8 and hid the NaN.
    max_len = max(len(prompt) + n + 8, 1040)
    results = {}
    # ONE decoder, captured once and reused for every stage below. Capturing a
    # second CUDA graph in the same process aliases the first's pinned
    # conv/recurrent buffers and silently produces garbage tokens; the graph
    # only depends on buffer shapes (max_len) + model, so re-prefilling in place
    # serves any prompt/length <= max_len. See GraphDecoderQwen35.
    print(f"  graph max_len={max_len} (floor 1040 for split-K empty-split coverage)")
    dec = GraphDecoderQwen35(model, max_len)

    ref_toks = reference_trajectory(model, prompt, n, max_len)
    agree, total = graph_teacher_forced(dec, prompt, ref_toks)
    frac = agree / total
    results["top1"] = (frac >= AGREE_THRESHOLD,
                       f"top-1 agreement {agree}/{total} = {frac:.1%} (bar {AGREE_THRESHOLD:.0%})")

    if control:
        ok = not results["top1"][0]
        print(f"\n  [1] broken-kernel control: gate said "
              f"{'FAIL — correctly REJECTED' if ok else 'PASS — FAILED TO CONVICT'}")
        print(f"      ({results['top1'][1]})")
        print("=" * 72)
        print("CONTROL PASS — the gate convicts a broken kernel." if ok else
              "CONTROL FAIL — a broken kernel passed the gate; fix the gate first.")
        sys.exit(0 if ok else 1)

    try:
        results["probe"] = (PROBE_EXPECT in _probe(dec, tok, device),
                            f'graph-greedy "{PROBE_PROMPT}" contains "{PROBE_EXPECT}"')
    except Exception as e:  # noqa: BLE001
        results["probe"] = (False, f'probe — CRASHED: {type(e).__name__}: {str(e).splitlines()[0][:60]}')

    reps = [_graph_ms_per_tok(dec, prompt, n) for _ in range(TIMING_REPEATS)]
    med = statistics.median(reps)

    print()
    for i, key in enumerate(["top1", "probe"], 1):
        ok, desc = results[key]
        print(f"  [{i}] {'PASS' if ok else 'FAIL'}  {desc}")
    print(f"\n  graph decode  {med:6.2f} ms/tok  median of {TIMING_REPEATS}"
          f"  (min {min(reps):.2f} / max {max(reps):.2f})   {1000/med:5.1f} tok/s")

    all_ok = all(ok for ok, _ in results.values())
    print("=" * 72)
    print("GATE PASS — eligible for acceptance. Record the numbers in RESULT.md."
          if all_ok else "GATE FAIL — not a win. Debug before claiming anything.")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
