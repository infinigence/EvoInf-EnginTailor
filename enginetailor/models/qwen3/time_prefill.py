"""Prefill/TTFT timing harness for the OPTIMIZED graph prefill path.

    python -m enginetailor.models.qwen3.time_prefill [prompt_lens...]

Times `GraphDecoder.prefill(prompt)` — the path this task optimizes — at the
task's prompt lengths (default 64/128/256), median of 5, wall-clock, sync'd.
This is deliberately NOT `bench_prefill` (which times the bf16 ORACLE
`model.forward` and stays as the reference number); this times the path the
graph engine actually uses to produce the first token (TTFT).

Set `ENGINETAILOR_PREFILL_ORACLE=1` to route `GraphDecoder.prefill` back through the
oracle `model.forward` for an A/B baseline through the *same* harness — the
optimized fused path (`model.forward_prefill`) is the default.
"""

from __future__ import annotations

import os
import statistics
import sys
import time

import torch

from enginetailor.models.qwen3.graph_decode import GraphDecoder
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3


@torch.inference_mode()
def prefill_ms(model, n_tokens, repeats=5, warmup=3):
    """Median wall ms for one `GraphDecoder.prefill` of `n_tokens` ids.

    One decoder per length (its KV buffers are reused; prefill overwrites cache
    state each call, so repeats are independent). Warmups pay the first-call
    cuBLAS / allocator costs and, for the graph-prefill path, capture the fixed
    prompt-length CUDA graph before the timed samples. Reported medians are
    replay-only for graph prefill."""
    device = model.device
    ids = torch.arange(n_tokens, device=device) % 32000
    dec = GraphDecoder(model, n_tokens + 8)
    for _ in range(warmup):
        dec.prefill(ids)
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dec.prefill(ids)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3)
    samples.sort()
    return samples[len(samples) // 2], min(samples), max(samples)


def main():
    lens = [int(a) for a in sys.argv[1:]] or [64, 128, 256]
    device = "cuda"
    if os.environ.get("ENGINETAILOR_PREFILL_ORACLE"):
        path = "ORACLE (model.forward)"
    elif os.environ.get("ENGINETAILOR_PREFILL_EAGER"):
        path = "OPTIMIZED-EAGER (model.forward_prefill)"
    else:
        path = "OPTIMIZED-GRAPH (model.forward_prefill replay)"
    cfg, weights = load_qwen3(find_model_dir("Qwen/Qwen3-4B"), device=device,
                              dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    print(f"=== GraphDecoder.prefill  path={path}  median of 5 ===")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"  gpu {p.name}  sm_{p.major}{p.minor}  "
              f"norm={model.norm_backend} rope={model.rope_backend} attn={model.attn_backend}")
    print(f"  {'prompt':>8}  {'ms':>8}  {'tok/s':>10}  (min/max ms)")
    for n in lens:
        med, lo, hi = prefill_ms(model, n)
        print(f"  {n:8d}  {med:8.3f}  {1000 * n / med:10.1f}  ({lo:.3f}/{hi:.3f})")


if __name__ == "__main__":
    main()
