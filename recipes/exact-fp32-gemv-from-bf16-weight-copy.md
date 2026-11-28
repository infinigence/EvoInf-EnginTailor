---
id: exact-fp32-gemv-from-bf16-weight-copy
op: gemm.projection
technique: weight-preparation
bottleneck: memory-bandwidth
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: 1-row decode and exact MTP verify (L = 3), batch 1; small FP32 GEMVs whose weights hold BF16 values: loop-mix controllers (K 2304, N 64; and 64 -> 4608) and the MoE router
verdict: WIN
effect: Local: loop-mix gemv_t one-command-buffer e1k verify 19.06 -> 17.80 ms, decode step 15.30 -> 14.13 ms, paired TPOT e1k +5.93%, e100k +5.05% (5/5); router gemv 8.10 -> 5.72 us per call, paired e1k TPOT +1.078% (5/5). Rejected: all rows of a matrix in one threadgroup, +1.70 ms per verify. Independent: judge full trial 43 ADMITTED 427.02 -> 398.11 s (-6.77%, with the one-pass in_proj); router in trial 66 ADMITTED 310.83 -> 305.91 s (-1.58%)
evidence: runs/native-verify-loop-mix-exact-a/RESULT.md (trial 43 ADMITTED full tier, GATE PASS, WIN bar met); runs/native-verify-small-kernel-latency-b/RESULT.md and runs/native-verify-small-kernel-latency-confirm/RESULT.md (trial 66 ADMITTED, accepted by the pre-registered same-host reference trial 67); local run archive, untracked: runs/native-verify-loop-mix-exact-a/evidence/r0/price.json, evidence/r0/gpu1cb-r1.json, evidence/r1/paired-ab.json, runs/native-verify-small-kernel-latency-b/evidence/r1/paired-ab-R3.json
source: runs/native-verify-loop-mix-exact-a (R1 564bd912 in candidate 2726561c; integrated e90c4137 on campaign/inkling2-native-m5ultra-stage3); router rung R3 in runs/native-verify-small-kernel-latency-b (50ddec91; integrated 6ae0af7a on campaign/inkling2-native-m5ultra-stage4)
date: 2026-11-25
model-scope: any model whose checkpoint stores small weights in BF16 that the loader widens to FP32 (controllers, routers, gates)
preconditions: array_equal(w.astype(bf16).astype(f32), w) per tensor at preparation, with fallback; the copy keeps every parameter that enters the vendor's per-output order (MLX gemv_t BM 1: SM and TM) and changes only the others; no leftover branch (K % (SM*TM) == 0, N % (4*TN) == 0); one threadgroup row per (batch, row) so enough loads are in flight
failure-modes: putting all rows that share a matrix into one threadgroup leaves ~6 threadgroups per call and is slower; TN 4 with prefetch U 8 spills registers; MLX picks another template for large shapes (in_vector_len >= 8192 and out_vector_len >= 2048 selects SM 4); weights that are not exactly representable
---

# An FP32 GEMV whose weights hold exact BF16 values can read a BF16 copy and stay bit-exact

## Mechanism

Checkpoints often store small weights in BF16, and the loader widens them to FP32. The FP32
tensor then holds exact BF16 values. Reading a BF16 copy and widening it in registers gives the
identical FP32 operand, so the weight bytes halve and the arithmetic does not change.

To stay bit-exact, the copy must also keep the vendor's per-output accumulation order. In MLX
0.32.4, `gemv_t` with BM = 1 (`GEMVTKernel::run` in `gemv.h`) fixes each output column's order by
SM and TM only. Lane thrM accumulates K rows `thrM*TM + i*SM*TM + tm` (i outer, tm inner) as
`result += v * w`, then reduces with `simd_shuffle_down` by SN*4, SN*2, SN*1. TN, the prefetch
depth and the per-iteration `threadgroup_barrier` do not enter the arithmetic. A copy may change
them freely.

Loop-mix instance: all 96 controller tensors were BF16-exact. The products were `[2n,1,H] @
[2n,H,64]` (K 2304, N 64) and `[n,1,64] @ [n,64,4608]`. The copy reads BF16, keeps MLX's
per-column order, drops the per-iteration barrier, prefetches U = 8 iterations, uses TN = 1, and
covers every (batch, row) of a call in one dispatch. The 1-row decode and each verify row use the
same kernel body, so the verify equals the decode. In the verify this also replaced per-row calls
plus Contiguous and Concatenate (census 3108 -> 2964 primitives).

Router instance: the exact verify's FP32 router GEMV reads its BF16 copy with TM 1: 8.10 -> 5.72 us
per call, -0.114 ms per verify cycle.

## What to do

1. Check representability per tensor at preparation. Keep the copy only when it is exact; fall
   back otherwise.
2. Find the template the shape selects and list which parameters enter the per-output order.
   Copy those exactly; tune only the rest.
3. Keep the grid wide: one threadgroup row per (batch, row). Re-reads of the weight hit cache.
4. Check `array_equal` per call on real tensors, then logits and state per verify cycle.

## Where it does not hold

- Weights that are not exactly representable in BF16 (trained or post-processed in FP32).
- One weight pass for all rows was slower here. With K 2304 and N 64, putting every row of a
  matrix in one threadgroup left about 6 threadgroups per call. Cold weight loads could not
  overlap: +1.70 ms per verify cycle. On an 80-core, two-die GPU a handful of threadgroups
  uses a tiny part of the machine; check that the grid still fills the device.
- TN 4 with U 8 spills registers (+4.3 ms).
- MLX's template choice depends on shape (SM 4 for in_vector_len >= 8192 and out_vector_len >=
  2048). Re-check `array_equal` when shapes or the MLX version change.
- Cost: one extra static copy per prepared tensor.

## Evidence

- Local (worker): loop-mix per call e1k 720/720 and e100k 624/624 `array_equal`; verify cycles
  and 36 decode steps bit-equal. Paired AB BA AB BA AB TPOT e1k/256 13.24 -> 12.46 ms, e100k/128
  14.88 -> 14.13 ms (5/5). Router: 1008/1008 audited calls `array_equal`; paired e1k TPOT/256
  +1.078% on top of two other rungs (5/5).
- Independent: judge full trial 43 ADMITTED 398.11 s vs R = trial 41, 427.02 s (-6.77%), every
  cell TPOT -6.4..-8.4%. That candidate also carries `exact-gemv-wide-multivector-one-pass`; the
  paired split was +5.93% for this rung and +2.66% for that one at e1k. The router rung is part of
  trial 66 (305.91 s vs 310.83 s), see `exact-latency-fixes-for-tiny-gemv-kernels`.
- At the tip dd4cfdf3, the router BF16 copy accounts for -28.31 MB per e1k verify cycle in the
  byte model (attainable.md).

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/kernels.py loopmix_gemv_t, multirow_gemv_router16, switches model_impl.RUNTIME_V_MIX_BF16 and RUNTIME_V_ROUTER_W16 (campaign lane; add code: after promotion to main).
