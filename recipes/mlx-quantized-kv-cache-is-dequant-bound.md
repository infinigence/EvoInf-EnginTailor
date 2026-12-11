---
id: mlx-quantized-kv-cache-is-dequant-bound
op: kv-cache
technique: kv-quantization
bottleneck: dispatch-fallback
hardware: applegpu_g13s (Apple M1 Pro), MLX 0.31.2 / mlx-lm 0.31.3
regime: Qwen3-0.6B B1 decode and prefill at 1K/4K/16K, BF16 weights with merged int8_g64 MLP lane
verdict: ANTI
effect: 8-bit KV cuts the KV payload 44 %; registered TTFT 1.35x / 2.03x / 1.91x at 1K/4K/16K (18.14 -> 34.63 s at 16K); TPOT tpot_gain 0.0803 at p 0.25 with 2/14 valid blocks; 16K decode wins only when the BF16 arm is in its slow bandwidth-starved mode
evidence: registered bench_context BENCH REJECT; gate_questions_precision 191/193 at KV group 32 (187/193 below the bar at group 64); worker RESULT (runs/m1pro-kv-fp8-or-int8 archive is the execution-inconclusive retry; the substantive draw is task branch 4104f211)
source: task/m1pro-kv-fp8-or-int8 b330ec86, 4104f211 (campaign qwen3-m1pro-decode-bw-20261027-glmh)
date: 2026-10-27
model-scope: GQA decoders on MLX using mlx_lm.models.cache.QuantizedKVCache
preconditions: the pinned MLX has no fused quantized attention; attention dispatch takes the quantized branch on hasattr(cache, "bits")
failure-modes: reading a same-process screen that sampled one host state as a win (the BF16 16K arm was bimodal 19.65 vs 23.08 ms while the int8 arm stayed flat); quantizing KV at group 64 without re-pricing the gate; checking TPOT but not prefill
transfer: Reopen trigger - a fused quantized attention in mx.fast, or a candidate-owned Metal kernel that dequantizes K/V in registers inside the softmax loop
---

# MLX's quantized KV cache trades bytes for a dequantize decomposition

`QuantizedKVCache(bits=8)` is a drop-in cache. `scaled_dot_product_attention`
takes the quantized branch whenever the cache has `bits`. On MLX 0.31.2 that
branch is a Python-level decomposition, not a fused kernel. It dequantizes K and
V and then runs ordinary attention.

**Result on M1 Pro.** Halving the KV payload bought no admitted wall time. Prefill
doubled at 4K and 16K, because every chunk now pays the dequantize. The decode
gain appeared only at 16K, and only in runs where the BF16 arm fell into its
bandwidth-starved mode:

| tier | baseline TTFT | int8 KV TTFT | ratio |
|---|---:|---:|---:|
| 1K | 400.96 ms | 539.97 ms | 1.35x |
| 4K | 2086.73 ms | 4229.28 ms | 2.03x |
| 16K | 18141.56 ms | 34632.94 ms | 1.91x |

The int8 arm is compute-bound and does not track host state. The BF16 arm is
bandwidth-bound and does. A screen that happens to sample one host state can
therefore show an int8 "win" that the registered bench, which voids
contaminated blocks, does not reproduce.

**Numerics.** Group 64 failed the precision gate (187/193, below the 97 % bar).
Group 32 passed (191/193). Price the group size against the gate before timing.

**Before proposing KV quantization on MLX.** Check whether the pinned stack has a
fused quantized SDPA. If it does not, the byte saving is not reachable without a
candidate-owned kernel that dequantizes in registers inside the softmax loop. Also
time prefill, not just decode.
