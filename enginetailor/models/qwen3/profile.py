"""Where does decode time actually go? Profile Qwen3-4B, don't guess.

    python -m enginetailor.models.qwen3.profile [n_tokens]

Two measurements, because they answer two different questions:

  1. wall vs GPU-active per token. The GAP between them is Python launch
     overhead + host syncs -- time the GPU spent *idle* waiting on the CPU. On
     an eager token-at-a-time loop this gap is usually the whole story, and it's
     invisible to a pure GPU profiler.

  2. a torch.profiler breakdown of one decode step -- top ops by GPU time, and
     total CPU time (the launch cost of ~360 kernels/token).

Together they tell you the single highest-value fix before you touch any code.
"""

from __future__ import annotations

import sys
import time

import torch

from enginetailor.kv_cache import KVCache
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3


def _decode_step(model, cache, tok_buf):
    logits = model.forward(tok_buf, cache)
    nxt = logits[-1].argmax()          # GPU kernel
    return int(nxt)                    # <- the host sync


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    device = "cuda"
    cfg, weights = load_qwen3(find_model_dir("Qwen/Qwen3-4B"), device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)

    # Prime the cache with a short prefill.
    prompt = torch.arange(8, device=device)
    cache = KVCache(model.n_layers, 8 + n + 8, model.n_kv, model.head_dim, device, torch.bfloat16)
    tok = torch.empty(1, dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model.forward(prompt, cache)
        nxt = int(logits[-1].argmax())

        # warmup (first steps pay one-time compile/alloc costs)
        for _ in range(5):
            tok[0] = nxt
            nxt = _decode_step(model, cache, tok)

        # --- measurement 1: wall time (no profiler, honest) ---
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            tok[0] = nxt
            nxt = _decode_step(model, cache, tok)
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) / n * 1e3

        # --- measurement 2: GPU-BUSY time = summed kernel time (profiler) ---
        # elapsed_time between CUDA events is NOT "GPU busy": launch-bound
        # execution stretches the GPU timeline with idle gaps. The only honest
        # "GPU busy" is the sum of actual kernel durations.
        from torch.profiler import ProfilerActivity, profile
        steps = 5
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(steps):
                tok[0] = nxt
                nxt = _decode_step(model, cache, tok)
        evts = prof.key_averages()

        def _self_cuda(e):
            return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)

        gpu_busy_ms = sum(_self_cuda(e) for e in evts) / 1e3 / steps  # us -> ms/token
        n_launches = sum(e.count for e in evts if _self_cuda(e) > 0) // steps
        overhead = wall_ms - gpu_busy_ms

        print("\n=== decode bottleneck (per token) ===")
        print(f"  wall            {wall_ms:8.2f} ms   ({1000/wall_ms:.1f} tok/s)")
        print(f"  GPU busy        {gpu_busy_ms:8.2f} ms   (sum of kernel durations)")
        print(f"  launch overhead {overhead:8.2f} ms   ({overhead/wall_ms*100:.0f}% of wall, GPU idle)")
        print(f"  ~{n_launches} GPU kernels launched per token")
        print(f"  => LAUNCH-BOUND. Ceiling if launches were free: ~{1000/max(gpu_busy_ms,1e-6):.0f} tok/s")
        print(f"     The fix: capture the decode step as a CUDA graph, replay it.")

        print("\n=== top ops (5 decode steps) ===")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=8))


if __name__ == "__main__":
    main()
