"""Verify + benchmark prefix KV caching.

    python -m enginetailor.models.qwen3.bench_prefix

A long shared prefix + several short suffixes. With the cache, the prefix is
prefilled once and reused; each request only runs the model over its suffix.
Correctness: the first generated token must be identical with and without the
cache (prefix KV reuse is exact). Then we report prefill work + time saved.
"""

from __future__ import annotations

import os
import time

import torch

from enginetailor.kv_cache import KVCache
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3
from enginetailor.prefix_cache import PrefixCache, prefill
from enginetailor.models.qwen3.run import chat_prompt

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None


@torch.inference_mode()
def main():
    device = "cuda"
    model_dir = find_model_dir("Qwen/Qwen3-4B")
    cfg, weights = load_qwen3(model_dir, device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))

    # A long shared system prefix, then several short user turns.
    system = ("You are a concise, precise assistant. Answer in one short "
              "sentence. Be factual and avoid speculation. " * 6)
    suffixes = ["What is the capital of France? /no_think",
                "Name a primary color. /no_think",
                "What is 2+2? /no_think",
                "Who wrote Hamlet? /no_think"]

    prefix_ids = tok.encode(system).ids
    prompts = [torch.tensor(prefix_ids + tok.encode(chat_prompt(s)).ids, device=device)
               for s in suffixes]
    max_len = max(len(p) for p in prompts) + 16

    # --- baseline: no cache, full prefill each ---
    torch.cuda.synchronize(); t0 = time.perf_counter()
    base_first, base_computed = [], 0
    for p in prompts:
        cache = KVCache(model.n_layers, max_len, model.n_kv, model.head_dim, device, torch.bfloat16)
        logits = model.forward(p, cache)
        base_first.append(int(logits[-1].argmax()))
        base_computed += len(p)
    torch.cuda.synchronize(); base_t = time.perf_counter() - t0

    # --- with prefix cache: prefill the shared prefix once, reuse ---
    pc = PrefixCache(model, max_len)
    warm = KVCache(model.n_layers, max_len, model.n_kv, model.head_dim, device, torch.bfloat16)
    model.forward(torch.tensor(prefix_ids, device=device), warm)
    pc.insert(torch.tensor(prefix_ids, device=device), warm, len(prefix_ids))

    torch.cuda.synchronize(); t0 = time.perf_counter()
    cache_first, cache_computed = [], 0
    for p in prompts:
        first, _, computed = prefill(model, p, pc)
        cache_first.append(first)
        cache_computed += computed
    torch.cuda.synchronize(); cache_t = time.perf_counter() - t0

    ok = base_first == cache_first
    print(f"correctness: first tokens with vs without cache: {'IDENTICAL' if ok else 'DIVERGED'}")
    print(f"\n  shared prefix: {len(prefix_ids)} tokens x {len(prompts)} requests")
    print(f"  no cache : prefilled {base_computed} tokens  in {base_t*1e3:6.0f} ms")
    print(f"  cache    : prefilled {cache_computed} tokens  in {cache_t*1e3:6.0f} ms  "
          f"(+{len(prefix_ids)} once)")
    print(f"  tokens recomputed: {base_computed} -> {cache_computed}  "
          f"({100*(1-cache_computed/base_computed):.0f}% less work)")


if __name__ == "__main__":
    main()
