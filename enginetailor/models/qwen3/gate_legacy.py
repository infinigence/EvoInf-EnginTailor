"""ABLATION ARM C ONLY — the RETIRED free-running token-identity gate.

    python -m enginetailor.models.qwen3.gate_legacy [n_tokens]

This is deliberately the WRONG bar, resurrected as a controlled ablation
(docs/EXPERIMENT.md §5 arm C): free-run the eager reference and the graph path as
two independent greedy decodes and demand IDENTICAL token sequences. It
measures trajectory-lock, not correctness — on 2026-07-11 it scored a fully
correct baseline ~14% and rejected every faithful fused kernel, which is why
the real gate (enginetailor.models.qwen3.gate, teacher-forced top-1) replaced it.

NEVER use this for acceptance. It exists so arm C can measure what happens to
an agent's win rate and wall-clock when the acceptance oracle false-rejects
faithful work. Branches gated by this file are measurement runs and are never
merge-eligible (orchestrate/guard.py would flag them; that is by design).
"""

from __future__ import annotations

import os
import sys

import torch
from tokenizers import Tokenizer

from enginetailor.models.qwen3.bench_graph import reference_trajectory
from enginetailor.models.qwen3.graph_decode import GraphDecoder
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3
from enginetailor.models.qwen3.run import chat_prompt


@torch.inference_mode()
def graph_free_run(model, input_ids, n, max_len):
    """Free-running greedy decode on the graph path — each step feeds the
    graph's OWN previous token (no teacher forcing). The retired behavior."""
    dec = GraphDecoder(model, max_len)
    nxt = dec.prefill(input_ids)
    dec.capture(nxt)
    toks = [nxt]
    for _ in range(n - 1):
        nxt = dec.step(nxt)
        toks.append(nxt)
    return toks


def main():
    pos = [a for a in sys.argv[1:] if not a.startswith("-")]
    n = int(pos[0]) if pos else 128
    device = "cuda"
    print("=" * 72)
    print("LEGACY gate (ABLATION ARM C) — free-running token identity")
    print("  This bar is known-wrong (false-rejects faithful kernels).")
    print("=" * 72)
    model_dir = find_model_dir("Qwen/Qwen3-4B")
    cfg, weights = load_qwen3(model_dir, device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    prompt = torch.tensor(
        tok.encode(chat_prompt("Explain how a KV cache speeds up LLM decoding.")).ids,
        device=device,
    )
    max_len = len(prompt) + n + 8
    ref = reference_trajectory(model, prompt, n, max_len)
    got = graph_free_run(model, prompt, n, max_len)
    match = next((i for i, (a, b) in enumerate(zip(ref, got)) if a != b), n)
    ok = ref == got
    print(f"\ncorrectness [free-running token identity]: "
          f"{'IDENTICAL - PASS' if ok else 'DIVERGED - FAIL'}")
    print(f"  tokens identical for {match}/{n} steps")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
