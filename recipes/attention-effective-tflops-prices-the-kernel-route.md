---
id: attention-effective-tflops-prices-the-kernel-route
op: attention.prefill
technique: roofline-measurement
bottleneck: compute-bound
hardware: applegpu_g16g (Apple M4)
regime: prefill-like long sequence, batch 1, Tq 1024-2304, D=128, BF16
verdict: ANTI
effect: 512x512: stock 5.759 ms/call (3.144 effective TFLOP/s) vs 3.609 TFLOP/s attainable BF16 GEMM peak = 87.1% of peak; max same-math kernel reduction 12.88% of the attention's 7.37 s = 0.95 s = 0.47% of the 204.26 s process. 1024x576: stock 27.420 ms/call (3.248 TFLOP/s) = 90.0% of peak; max reduction 10.00% of 35.10 s = 3.51 s = 0.74% of the 472.81 s process. Both bounds assume softmax is free, which is impossible; no custom kernel was written.
evidence: STOP, gate=NOT_RUN; 8 bit-exact same-math invocation variants x 2 real shapes x 2 independent locked runs, none faster beyond a measured no-op control band of -1.5..+0.8% op-level (force-fused -0.75% on 512 is inside the provably-no-op contig control -0.74% and vanishes on 1024x576 at +0.01%); measured attainable BF16 GEMM peak 3.607/3.610 TFLOP/s; demonstrated paired-protocol repeatability 1.6-2.7 pp from rounds 6/7. runs/qwen-image21-round8-sdpa-m4-20261106/RESULT.md; probe receipts local (gitignored).
source: runs/qwen-image21-round8-sdpa-m4-20261106
date: 2026-11-06
preconditions: long-sequence BF16 attention whose cost is the QK/PV matmuls; stock effective TFLOP/s is within roughly 15% of the box's attainable BF16 GEMM peak; invocation-only variants are bit-exact but not faster; the e2e protocol's demonstrated repeatability is larger than the composable bound
model-scope: dense-transformer
transfer: decode-attention-at-floor-plus-math holds as METHOD (run floors first) but its decode verdict does NOT transfer — the binding roof for long-sequence attention is the compute ceiling, not the KV-byte floor; attention-tile-quantization-not-bandwidth holds on the invocation layer (same binary, so no tile/register change) but its custom-kernel precondition (FLOPs far below capability) FAILS here; single-launch-bytes-set-the-bandwidth-roofline holds (measured denominator, not datasheet); applegpu_g17d/Inkling-2-Mini 2026-11-24 HELD (unmasked NAX SDPA floor 25.5 ms at 98k keys predicted the 27.8 ms in-kernel-bias route vs stock 138.3 ms); applegpu_g17d/Inkling-2-Mini 2026-11-26 HELD with refinement (exact re-tiles of an ~18.6 TFLOP/s simdgroup-MMA sliding kernel peaked at 1.073x; under a bit-exact bar the roof is the exact instruction path, not the NAX peak; see simdgroup-flash-retile-is-mma-bound)
failure-modes: using a datasheet peak instead of a measured attainable one; charging the GEMM peak against a stock call that is already near it and forgetting the softmax fraction is inside the gap; converting an op-level gap to e2e without multiplying by the op's wall share; quoting a bound as "expected" when it is an absolute ceiling that assumes softmax is free
---

# Attention: price the custom-kernel route from effective TFLOP/s before writing a kernel

## MECHANISM

For long-sequence (prefill-like) BF16 attention the binding roof is the
machine's **compute** peak, not its byte roof: the QK^T and PV matmuls
dominate, and softmax rides on top of them. Three numbers are enough to price
the whole route without a profiler:

1. **Stock effective throughput** = `4 * Tq * Tkv * D * H / stock_ms` —
   FLOPs of the two matmuls over the measured call time. This counts matmul
   FLOPs only, so everything the kernel spends on softmax, exp, tiling
   inefficiency and memory is folded into the denominator.
2. **Attainable BF16 GEMM peak** = the best measured `x @ w.T` rate on the
   box at M matched to the workload (measured, never datasheet).
3. **Op wall share** = `stock_ms * calls / process_wall`.

The ratio `stock_effective / peak` is the incumbent's occupancy of the
**entire** recoverable budget: any same-math kernel's speedup over stock is
bounded by `1 - stock_effective / peak`, because that gap *is* the combined
softmax + inefficiency cost, and a kernel cannot run its matmul faster than
the box's best GEMM nor make softmax free. Convert through the wall share and
the bound becomes an e2e number directly comparable to the protocol's
repeatability.

When the converted bound is below the protocol's demonstrated repeatability,
the direction is closed by arithmetic: even a mathematically perfect kernel
could not be admitted. No source, no gate, no timeline pair is required — and
writing the kernel anyway only produces a result the acceptance rule cannot
distinguish from noise.

This is the long-sequence counterpart of `decode-attention-at-floor-plus-math`
(which prices decode attention against its KV-byte floor). The byte floor is
still worth measuring as a sanity check — here it sat 10.7x below stock — but
it is diagnostic: a large byte-floor gap does not mean the gap is bytes.

## STEPS

1. Pin the exact call site and its shapes (B, H, Tq, Tkv, D, dtype, mask).
   Verify the incumbent is on its happy-path kernel (no silent fallback) and
   that inputs are what the stride parameters say they are.
2. Time the incumbent with a stock/variant/stock bracket; ref = mean of the
   two stocks. Keep the bracket drift as the op-level noise floor.
3. Price the route: sweep `x @ w.T` at M in the workload's range with
   K = N = 4096; take the max. Measure at the same time of day/state as the
   attention, or the denominator drifts.
4. Convert: `max_e2e_pct = (1 - stock_eff/peak) * op_wall_share`.
5. Compare to the protocol's **demonstrated** repeatability (pair-to-pair
   spread on an identical candidate), not to an aspirational one. Rounds 6
   and 7 of the same campaign showed 1.6-2.7 pp on a 5% signal.
6. If the bound is below that repeatability: STOP, archive, and record the
   arithmetic as the falsifier. If it is above: only then is a custom kernel
   worth attempting, and the invocation-layer menu should have been exhausted
   first (it is the cheaper half of the same binary).

## GOTCHAS

* The bound is a **ceiling**, not an expected gain. It assumes softmax
  becomes free; the achievable gain from "perfect matmul, unchanged softmax"
  is `(1 - ratio) - softmax_fraction_of_stock`, and the softmax fraction is
  unknown without kernel counters. Quote the ceiling honestly.
* The GEMM peak must be the best over a *matched* M sweep. An M=4096-only
  number can understate (or overstate, if clocks differ) the denominator for
  an M=1024 workload.
* Digits matter: here the measured peak (3.609 TFLOP/s) was 9.5% *above* the
  3.2949664 TFLOP/s a prior report quoted for the same box. Expired or
  mismatched denominators change the verdict — see
  `ceiling-estimates-expire-when-the-tip-moves`.
* Bit-exactness is the right gate for invocation-only variants (same
  expression), but it does not make a variant faster. A variant that is
  bit-exact and slower is still a reject.
* Input transformations that exist to please the kernel (padding K/V to a
  tile multiple, then masking the pad with `-inf`) are bit-exact *and* can be
  charged honestly two ways: padding inside the timed call is the integrated
  price; padding outside is an upper bound on the kernel-side effect. Always
  report both or the cheaper one will be mistaken for the candidate.
* If the bound is below repeatability, do not "just run e2e to confirm the
  null": an under-resolved protocol cannot confirm a null either. The bound
  is the receipt.
