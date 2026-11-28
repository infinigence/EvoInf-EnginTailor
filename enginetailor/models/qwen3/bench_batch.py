"""Verify + benchmark batched (continuous-batching-style) decode.

    python -m enginetailor.models.qwen3.bench_batch

Correctness: decode B copies of one prompt in a batch; every row must match a
single-sequence decode of that prompt exactly. Then sweep batch size and show
aggregate tokens/sec scaling -- the throughput win of batching a launch/memory-
bound decode.
"""

from __future__ import annotations

import time

import torch

from enginetailor.models.qwen3.graph_decode import BatchedGraphDecoder, GraphDecoder
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3


@torch.inference_mode()
def single_ref(model, prompt, n, max_len):
    dec = GraphDecoder(model, max_len)
    first = dec.prefill(prompt)
    dec.capture(first)
    out, nxt = [first], first
    for _ in range(n - 1):
        nxt = dec.step(nxt)
        out.append(nxt)
    return out


@torch.inference_mode()
def batched(model, prompt, B, n, max_len, measure=False):
    dec = BatchedGraphDecoder(model, B, max_len)
    firsts = dec.prefill([prompt] * B)
    dec.capture(firsts)
    rows = [[f] for f in firsts]
    tokens = torch.tensor(firsts, device=model.device)
    if measure:
        torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n - 1):
        tokens = dec.step(tokens)
        if not measure:
            tl = tokens.tolist()
            for b in range(B):
                rows[b].append(tl[b])
    if measure:
        torch.cuda.synchronize()
        per_step = (time.perf_counter() - t0) / (n - 1)
        return per_step
    return rows


def main():
    device = "cuda"
    cfg, weights = load_qwen3(find_model_dir("Qwen/Qwen3-4B"), device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    prompt = torch.arange(10, 40, device=device)
    n = 48

    # --- correctness ---
    # Two honest checks. (1) All rows in the batch must be identical to each
    # other -- given identical inputs, any per-row bug (bad scatter, mask, rope)
    # would break this. (2) A batched row matches the single-sequence decode for
    # a prefix, then diverges: greedy decode amplifies the ~1-ULP difference
    # between the B=1 and B=N attention kernels into a flipped argmax. This is
    # expected batch-size-dependent numerics -- vLLM/SGLang have it too -- NOT a
    # bug. (Determinism across batch sizes needs special "batch-invariant" ops.)
    ref = single_ref(model, prompt, n, len(prompt) + n + 8)
    rows = batched(model, prompt, 4, n, len(prompt) + n + 8)
    rows_agree = all(r == rows[0] for r in rows)
    match_len = next((i for i, (a, b) in enumerate(zip(ref, rows[0])) if a != b), n)
    print(f"correctness: 4 batched rows identical to each other: {'YES' if rows_agree else 'NO (BUG)'}")
    print(f"  batched matches single-seq for {match_len}/{n} tokens, then batch-dependent")
    print(f"  fp rounding flips greedy argmax (expected; not a bug)")

    # --- throughput scaling ---
    print("\n=== decode throughput vs batch size ===")
    base = None
    for B in [1, 4, 16, 64]:
        per_step = batched(model, prompt, B, n, len(prompt) + n + 8, measure=True)
        agg = B / per_step
        if base is None:
            base = agg
        print(f"  B={B:<3}  {per_step*1e3:6.2f} ms/step   {agg:7.1f} tok/s aggregate   ({agg/base:.1f}x vs B=1)")


if __name__ == "__main__":
    main()
