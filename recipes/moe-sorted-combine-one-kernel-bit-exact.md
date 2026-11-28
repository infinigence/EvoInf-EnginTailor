---
id: moe-sorted-combine-one-kernel-bit-exact
op: moe.combine
technique: op-fusion
bottleneck: memory-bandwidth
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: prefill, B = 1, 2048-token chunks, 128 experts top-8, hidden 2304, NVFP4 / MXFP8 experts on the sorted route (tokens sorted by expert for gather_qmm, un-sorted before the weighted sum)
verdict: WIN
effect: Local: the un-sort gather + FP32 weighted top-k sum + cast went from five kernels (63-69 ms per chunk) to one (4.4-5.1 ms); expert path 208.6 / 210.4 -> 163.4 / 163.2 ms per chunk (-21.7% / -22.5%) at S = 10k / 98k; paired e100k TTFT 31.268 -> 29.357 s (+6.12%, 5/5), e10k +7.42%, e1k +5.15%, decode TPOT flat. Independent: native judge trial 30 ADMITTED 488.55 -> 482.44 s (-1.25%), every cell TTFT -4.6..-7.2%, no cell TPOT worse
evidence: runs/native-prefill-moe-a/RESULT.md (R0 roofline and option pricing; array_equal on 96/96 real visits, rel RMSE vs an FP32 reference of the dequantized expert product equal to stock at every checked visit; token identity; paired AB BA AB BA AB; trial 30); local drafts runs/native-prefill-moe-a/evidence/r1/recipes/moe-sorted-combine-one-kernel-bit-exact.md and runs/native-prefill-moe-a/evidence/r0/recipes/moe-prefill-combine-glue-before-gemm.md (local run archive, untracked)
source: runs/native-prefill-moe-a (candidate 84c53d58, lane integration f00c5f65 on campaign/inkling2-native-m5ultra-stage2)
date: 2026-11-24
model-scope: moe (any MoE that sorts token-expert pairs by expert and un-sorts before the weighted top-k sum, e.g. an mlx-lm SwitchGLU-style gather_sort / scatter_unsort route)
preconditions: the sorted route runs at prefill M (here rows x top_k >= 64 and rows > 16, not verify); stock combine is gather -> astype(f32) -> multiply by routing weight -> sum over the top-k axis -> cast; the stock sum over the small top-k axis accumulates left to right from 0; the expert GEMMs are already near the measured dense peak, so the glue is the recoverable cost
failure-modes: FP contraction turns product + add into one FMA and changes rounding (use contract(off)); a different sum order in the kernel (tree or vectorized over k) is not array_equal; rewriting the quantized gather GEMM first: stock was at about 80% of a measured dense BF16 peak, and dequantize + gather_mm was about 2x slower than stock; decode and the MTP verify do not sort, so this kernel never reaches them
---

## Mechanism

On a sorted MoE route the expert GEMMs write rows in expert order. Before the
weighted top-k sum, stock MLX code un-sorts them with a gather, widens to FP32,
multiplies by the routing weight, sums over the top-k axis and casts back. That
is five kernels and about 0.7 GB of traffic per visit at T = 2048, top-8,
H = 2304. It is pure bandwidth: it scales with T x K x H.

One kernel can do it in one pass. Each thread owns one token and 4 hidden
elements. It loops k = 0..K-1, reads row `inv[t*K + k]` directly, and computes
`prod = float(z) * (w * s2); acc = acc + prod` (routing weight times the
expert post-scale) under `#pragma clang fp contract(off)`,
then casts once. The stock sum over a size-8 strided axis accumulates left to
right from 0, so this loop reproduces it bit for bit.

The same body was reused for the unsorted decode/verify route
(`moe_combine_rows`, pairs in row order), where it removed launches instead of
bytes (see `exact-row-local-producer-consumer-fusion`).

## What to do

1. Price the expert path in parts on real routed tensors with one eval over all
   visits of a chunk: sort, w13, activation, w2, combine, router.
2. Compare the GEMMs with a measured dense peak at the same total M before
   writing a GEMM. Here the combine was 20-27% of the expert path; the GEMMs
   were at about 80% of the measured dense peak.
3. Write the fused combine with contraction off and the stock k order.
4. Check array_equal per visit against stock and the error against an FP32
   reference; then tokens; then paired TTFT.
5. Gate on the sorted route only; keep the stock ops as fallback.

## Where it does not hold

- A route that never un-sorts (decode with rows x K < 64 here) has no combine
  gather; the lever there is launch count, not bytes.
- If the GEMMs are far from peak, a GEMM change may be worth more than the glue.
- Another MLX version may change the sum order; re-test it.

## Evidence

- R0 at S ~ 98k, ms per chunk: sort 8.5, w13 93.7, act 12.9, w2 47.3,
  combine 51.3 (42-61 across probes), router 3.1.
- Stock grouped GEMMs 88.8 TFLOP/s vs a measured 110.9 TFLOP/s dense BF16
  matmul: a perfect GEMM saves at most about 28 ms of 141 ms per chunk.
- Dequantize to BF16 + `gather_mm`: w13 4.3-4.8 ms vs 2.1-2.4 ms stock. Rejected.
- Fused combine: 96/96 visits array_equal; tokens identical on p1024/p4096/p16384
  x128, e10k x64, e100k x32; MTP on == off at e1k/o1024.

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/kernels.py moe_combine_sorted, moe_combine_supported (campaign lane; add code: after promotion to main).
