"""Prefill latency / throughput bench for mixed-workload calibration.

    python -m enginetailor.models.qwen3.bench_prefill [prompt_lens...]

Measures wall time for a cold eager prefill at several prompt lengths. Decode
is covered by gate/bench_graph; this fills the missing prefill side of the
SM103 mixed SLA (TTFT ≈ prefill of the prompt).
"""

from __future__ import annotations

import sys
import time

import torch

from enginetailor.kv_cache import KVCache
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3


@torch.inference_mode()
def prefill_ms(model, n_tokens, repeats=5, warmup=2):
    """Median wall ms for an eager prefill of `n_tokens` random ids."""
    device = model.device
    ids = torch.arange(n_tokens, device=device) % 32000
    # warmup
    for _ in range(warmup):
        cache = KVCache(model.n_layers, n_tokens + 8, model.n_kv, model.head_dim,
                        device, model.dtype)
        model.forward(ids, cache)
    samples = []
    for _ in range(repeats):
        cache = KVCache(model.n_layers, n_tokens + 8, model.n_kv, model.head_dim,
                        device, model.dtype)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.forward(ids, cache)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3)
    samples.sort()
    return samples[len(samples) // 2], min(samples), max(samples)


def main():
    lens = [int(a) for a in sys.argv[1:]] or [64, 256, 1024, 2048, 4096]
    device = "cuda"
    cfg, weights = load_qwen3(find_model_dir("Qwen/Qwen3-4B"), device=device,
                              dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    print("=== prefill (eager) median of 5 ===")
    print(f"  {'prompt':>8}  {'ms':>8}  {'tok/s':>8}  (min/max ms)")
    for n in lens:
        med, lo, hi = prefill_ms(model, n)
        print(f"  {n:8d}  {med:8.1f}  {1000*n/med:8.1f}  ({lo:.1f}/{hi:.1f})")


if __name__ == "__main__":
    main()
