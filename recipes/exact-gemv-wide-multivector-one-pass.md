---
id: exact-gemv-wide-multivector-one-pass
op: gemm.projection
technique: kernel-substitution
bottleneck: repeated-memory-read
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: exact MTP verify (L = 3) and 1-row decode, batch 1; small-M BF16 GEMV x @ W.T with W [8600, 2304] (39.6 MB), 3 vectors per row (looped-pass in_proj), 20 calls per verify
verdict: WIN
effect: Local: kernel probe per-row L = 3 trio 98 us -> one V = 9 call 39-42 us; one-command-buffer verify e1k 17.86 -> 17.33 ms, e10k 18.22 -> 17.69 ms; decode neutral; paired TPOT e1k +2.66%, e100k +2.32% (5/5 each). Independent: judge full trial 43 ADMITTED 427.02 -> 398.11 s (-6.77%), shared with exact-fp32-gemv-from-bf16-weight-copy
evidence: runs/native-verify-loop-mix-exact-a/RESULT.md (trial 43 ADMITTED full tier, GATE PASS, WIN bar met); local run archive, untracked: runs/native-verify-loop-mix-exact-a/evidence/r2/kprobe.json, evidence/r2/check.json, evidence/r2/gpu1cb.json, evidence/r2/paired-ab.json
source: runs/native-verify-loop-mix-exact-a (R2 2726561c); integrated e90c4137 on campaign/inkling2-native-m5ultra-stage3
date: 2026-11-25
model-scope: any exact multi-row verify (or small batch) whose per-row result must equal a small-M vendor GEMV the decode runs
preconditions: the vendor folds L rows into a larger M with a kernel that is not bit-equal, so the exact path issues one call per row; in the decode's kernel a vector's arithmetic sequence does not depend on how many vectors share a threadgroup; the copy uses the decode call's k_lanes; the merged grid stays wide (one simdgroup per output row); JIT compile options match the shipped metallib
failure-modes: assuming the vendor's folded M = 3L call is bit-equal (it is not at L >= 2 here); packing several output rows per simdgroup (RPS 4 spills, ~275 us); another shape selecting a different k_lanes or kernel; expecting a gain on the single-row decode (neutral)
---

# A small-M GEMV whose per-vector order ignores vectors-per-threadgroup can run all verify rows in one weight pass

## Mechanism

An exact speculative verify must reproduce the decode's arithmetic for every row. The vendor
usually folds L rows into a bigger M and picks a different kernel. If that kernel is not
bit-equal, the exact path falls back to one call per row: the weight is read L times, plus copies
and a concatenate.

Here the looped-pass in_proj (W BF16 [8600, 2304]) runs in decode as one M = 3 call:
`gemv_wide_bfloat16_nv3_kl32` (`GemvWide::run` in MLX 0.32.4 `gemv.h`). MLX's own folded
M = 3L call is not equal at L >= 2, so the stock exact verify issued 3 per-row calls, 3
Contiguous and a Concatenate.

In `GemvWide` with k_lanes 32, one simdgroup owns one output row. Lane k accumulates each block of
256 float4 as `acc = sum_{i=0..7} dot(float4(w4[base+32i+k]), float4(x4[...]))`, then
`result += acc`, then the tail, then `simd_shuffle_down` 16..1 and one cast to T. A vector's
sequence does not depend on `vecs_per_tg`. So a copy of that body can run all 3L vectors in one
dispatch. The weight is read once instead of L times, and every vector is `array_equal` to the
decode's. In a probe over 8 rotating 39.6 MB weights, the per-row L = 3 trio took 98 us and one
V = 9 call 39-42 us.

## What to do

1. Name the kernel the decode really runs for the shape (shader timeline), and read its
   per-vector sequence. List what enters it and what does not.
2. Check that the vendor's folded call is not equal. If it is, just use it.
3. Write the multi-vector copy with the decode's k_lanes. Keep one simdgroup per output row so the
   grid stays as wide as the decode's.
4. Check `array_equal` per call on real tensors and per verify cycle (logits, KV, state).

## Where it does not hold

- The single-row decode gains nothing (V = 3: 35-39 us vs MLX M = 3 38-40 us).
- MLX picks k_lanes and vecs_per_tg from M, K and N. Another shape can select another kernel.
  Re-check per shape.
- Packing 4 rows per simdgroup spilled (~275 us).
- JIT compile options must match the shipped metallib; that held here (84/84 random, 560/560 real
  calls), but verify it on each MLX version.
- Contrast with `exact-fp32-gemv-from-bf16-weight-copy` and
  `tile-major-dispatch-dedups-repeated-expert-reads`: there, merging rows shrank the grid to a
  few threadgroups and lost. Here the grid stays 8600 output rows wide, so merging only removes
  repeated reads. Check the merged grid still fills the device (80 cores on two dies here).

## Evidence

- Local (worker): kernel probe 84/84 `array_equal` (4 seeds, L 1-3, 7 launch shapes); 560/560 real
  decode/verify calls; 26 verify cycles and 36 decode steps bit-equal; census 2964 -> 2844
  primitives. Paired AB BA AB BA AB against the BF16-transport rung: TPOT e1k/256 12.32 -> 12.00 ms,
  e100k/128 14.13 -> 13.82 ms (5/5 each).
- Independent: judge full trial 43 ADMITTED 398.11 s vs 427.02 s (-6.77%), shared with the
  BF16-transport rung in the same candidate.
- At the tip dd4cfdf3 the wide in_proj measures 1.005 ms per e1k cycle against 0.873 ms
  attainable (1.15x, attainable.md).

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/kernels.py wide_gemv, wide_gemv_supported, switch model_impl.RUNTIME_V_INPROJ_WIDE (campaign lane; add code: after promotion to main).
