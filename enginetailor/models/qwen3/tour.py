"""A guided tour of enginetailor -- the whole story in one command.

    python -m enginetailor.models.qwen3.tour

Loads Qwen3-4B once, then walks the arc that answers the question this repo was
built for: what does it feel like when an inference engine is optimized through
a fast, verifiable loop instead of a 590k-line codebase and a GPU cluster?

  1. an op, checked and benchmarked in seconds
  2. the model generating real text
  3. profile: the decode bottleneck names itself
  4. fix it (CUDA graph), verify teacher-forced top-1 agreement, measure the win
  5. scale it (batched decode) -- throughput
  6. reuse it (prefix cache) -- SGLang's RadixAttention, exact
"""

from __future__ import annotations

import os
import time

import torch

from enginetailor.models.qwen3.bench_batch import batched
from enginetailor.models.qwen3.bench_graph import (
    eager_decode,
    graph_decode_timed,
    graph_teacher_forced,
    reference_trajectory,
)
from enginetailor.kv_cache import KVCache
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3
from enginetailor.ops.rmsnorm import rmsnorm
from enginetailor.prefix_cache import PrefixCache, prefill
from enginetailor.models.qwen3.run import EOS_IDS, chat_prompt
from enginetailor.models.qwen3.graph_decode import GraphDecoder

from tokenizers import Tokenizer


def h(title):
    print("\n" + "=" * 68 + f"\n {title}\n" + "=" * 68)


@torch.inference_mode()
def main():
    device = "cuda"
    model_dir = find_model_dir("Qwen/Qwen3-4B")
    print("Loading Qwen3-4B (once) ...")
    t0 = time.perf_counter()
    cfg, weights = load_qwen3(model_dir, device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    print(f"loaded in {time.perf_counter()-t0:.1f}s")

    # 1. the primitive
    h("1. An op: reference + variant, checked and benchmarked in seconds")
    print("   Every op ships a correct-but-slow reference, a faster variant, and")
    print("   check()/bench(). This is the whole optimize-a-kernel loop, shrunk:\n")
    rmsnorm.report({"n_tokens": 8192, "dim": 8192, "device": device})

    # 2. the model
    h("2. The model generates real text (same rmsnorm/rope ops, wired up)")
    ids = torch.tensor(tok.encode(chat_prompt("What is the capital of France? /no_think")).ids, device=device)
    dec = GraphDecoder(model, len(ids) + 40)
    nxt = dec.prefill(ids); dec.capture(nxt); out = [nxt]
    for _ in range(30):
        if nxt in EOS_IDS: break
        nxt = dec.step(nxt); out.append(nxt)
    print("   Q: What is the capital of France?")
    print("   A:", tok.decode([t for t in out if t not in EOS_IDS]).strip().replace("\n", " "))

    # 3. profile
    h("3. Profile: where does decode time go?")
    prompt = torch.arange(10, 40, device=device)
    cache = KVCache(model.n_layers, 120, model.n_kv, model.head_dim, device, torch.bfloat16)
    logits = model.forward(prompt, cache); nx = int(logits[-1].argmax())
    one = torch.empty(1, dtype=torch.long, device=device)
    for _ in range(3):  # warmup
        one[0] = nx; logits = model.forward(one, cache); nx = int(logits[-1].argmax())
    from torch.profiler import ProfilerActivity, profile as tprofile
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(10):
        one[0] = nx; logits = model.forward(one, cache); nx = int(logits[-1].argmax())
    torch.cuda.synchronize(); wall = (time.perf_counter() - t0) / 10 * 1e3
    with tprofile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            one[0] = nx; logits = model.forward(one, cache); nx = int(logits[-1].argmax())
    gpu = sum(getattr(e, "self_device_time_total", 0) or getattr(e, "self_cuda_time_total", 0)
              for e in prof.key_averages()) / 1e3 / 5
    print(f"   wall {wall:.0f} ms/token, GPU busy {gpu:.1f} ms  ->  {100*(1-gpu/wall):.0f}% idle")
    print("   => LAUNCH-BOUND: the CPU can't launch kernels fast enough. Fix: CUDA graph.")

    # 4. fix + verify + measure
    h("4. CUDA-graph decode: verify teacher-forced top-1, then measure")
    gp = torch.arange(10, 40, device=device); n = 24; ml = len(gp) + n + 8
    ref = reference_trajectory(model, gp, n, ml)
    agree, total = graph_teacher_forced(model, gp, ref, ml)
    e_ms = eager_decode(model, gp, n, ml)
    g_ms = graph_decode_timed(model, gp, n, ml)
    print(f"   graph top-1 agreement vs eager reference: {agree}/{total} = {agree/total:.1%}"
          f"  ({'PASS' if agree/total >= 0.98 else 'FAIL'} >= 98%)")
    print(f"   eager {1000/e_ms:5.1f} tok/s  ->  graph {1000/g_ms:5.1f} tok/s   ({e_ms/g_ms:.0f}x)")

    # 5. scale (throughput)
    h("5. Batched decode: throughput scales with batch size")
    base = None
    for B in [1, 16, 64]:
        ms = batched(model, gp, B, 16, ml, measure=True)
        agg = B / ms
        base = base or agg
        print(f"   B={B:<3} {agg:7.0f} tok/s aggregate  ({agg/base:.0f}x vs B=1)")

    # 6. reuse (prefix cache)
    h("6. Prefix caching (RadixAttention-lite): reuse shared-prefix KV, exact")
    system = "You are a concise assistant. Answer in one short sentence. " * 6
    pre = tok.encode(system).ids
    reqs = [torch.tensor(pre + tok.encode(chat_prompt(s)).ids, device=device)
            for s in ["Capital of France? /no_think", "2+2? /no_think", "Author of Hamlet? /no_think"]]
    ml2 = max(len(r) for r in reqs) + 8
    base_first = [int(model.forward(r, KVCache(model.n_layers, ml2, model.n_kv, model.head_dim, device, torch.bfloat16))[-1].argmax()) for r in reqs]
    pc = PrefixCache(model, ml2)
    warm = KVCache(model.n_layers, ml2, model.n_kv, model.head_dim, device, torch.bfloat16)
    model.forward(torch.tensor(pre, device=device), warm); pc.insert(torch.tensor(pre, device=device), warm, len(pre))
    computed = 0; cache_first = []
    for r in reqs:
        f, _, c = prefill(model, r, pc); cache_first.append(f); computed += c
    full = sum(len(r) for r in reqs)
    print(f"   first tokens with vs without cache: {'IDENTICAL' if base_first == cache_first else 'DIVERGED'}")
    print(f"   prefill work: {full} -> {computed} tokens ({100*(1-computed/full):.0f}% less) on a {len(pre)}-token shared prefix")

    h("That's the loop: comprehend -> change -> verify -> measure, on a real 4B")
    print(" model, in seconds, on one GPU. No 590k-line codebase, no cluster.\n")


if __name__ == "__main__":
    main()
