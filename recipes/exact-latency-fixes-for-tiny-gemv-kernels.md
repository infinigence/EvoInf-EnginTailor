---
id: exact-latency-fixes-for-tiny-gemv-kernels
op: gemm.projection
technique: layout-change
bottleneck: memory-latency
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: 1-row decode and exact MTP verify (L = 3), batch 1; few-microsecond kernels with few threadgroups: transposed GEMV x @ W with W [K 2304, N 64] BF16, and a per-row depth-mixing reduction (attn_res), context-independent
verdict: WIN
effect: Local: permuted weight copy 11.72 -> 5.49 us per verify call (11.01 -> 5.33 us per decode call); register prefetch 6.32 -> 5.24 us per verify call; paired e1k TPOT +1.801% and +1.462% (5/5 each, stacked). Independent: judge full trial 66 ADMITTED 310.83 -> 305.91 s (-1.58%, with the router BF16 rung), all six TPOT -1.74..-3.11%; integrated after the pre-registered same-host reference trial 67
evidence: runs/native-verify-small-kernel-latency-b/RESULT.md (trial 66 ADMITTED full tier, GATE PASS, CONTROL PASS) and runs/native-verify-small-kernel-latency-confirm/RESULT.md (trial 66 vs R' trial 67: TTFT sums 1.0115 / 1.0137 / 1.0178, all TPOT below R'); local run archive, untracked: runs/native-verify-small-kernel-latency-b/evidence/r0/price.json, evidence/r1/paired-ab-R1.json, evidence/r1/paired-ab-R2.json; provenance runs/native-verify-small-kernel-latency-a (archived, worker killed by SIGTERM)
source: runs/native-verify-small-kernel-latency-b (candidate 50ddec91); integrated 6ae0af7a on campaign/inkling2-native-m5ultra-stage4 via native-verify-small-kernel-latency-confirm
date: 2026-11-26
model-scope: any decode path with many tiny GEMV or row-reduction kernels over static weights
preconditions: diagnostic copies (constant loads, no reduction, no vector loads) name the cost first; the weight is static so a once-prepared copy is legal; each output keeps its arithmetic sequence textually; relayout: TN 1 and K a multiple of 64 * U; prefetch: few rows (gated to rows <= 8) and H % 256 == 0
failure-modes: restructuring before diagnosing (more threadgroups, deeper unroll, TN 2, threadgroup staging were neutral or slower); U 9 or U 12 instead of U 6 (register pressure); expecting the gain to grow with context (it is per call, so at e100k it shrinks); expecting more once kernels near the dependent-dispatch cost
---

# Exact latency fixes for tiny decode kernels: move the bytes, keep the arithmetic

## Mechanism

Decode and verify run many small kernels: a few microseconds each, a few threadgroups, and the
same cost at every context length. Here five families took about 2.0 ms of a ~22 ms e1k verify
cycle, against a byte floor of about 0.1 ms. They are latency-bound, but not all on the same thing.

Diagnose with copies before restructuring. Time real recorded calls in GPU-ahead dependent chains:
an ~8 ms spin plus a 512 MB cache-evicting write as the head, so the host has encoded the chain
while the GPU is busy and weights are cold, as in production.

- Loop-mix down `gemv_t` (N 64 BF16, 128 bytes per row): about 46 GB/s, 11.7 us per call.
  Constant weights: 11.3 -> 5.1 us. No shuffle tree: 11.2 us. No x loads: 10.9 us. The cost is
  each lane's 2-byte weight loads at a 128-byte stride.
- attn_res (one threadgroup per row): no loads 4.2 us vs 6.4 us base; no reduction 5.9 us. The
  cost is H / TG sequential load rounds.

Fix 1, relayout. Re-lay the static BF16 weight once so each lane's own K sequence is 16-byte
chunks and the 32 lanes of a chunk read 512 contiguous bytes:
`P[b, g, j, t*4 + cn, v] = W[b, (2j + v/4)*32 + t*4 + v%4, g*4 + cn]`, v = 0..7. Widen with
`as_type<float>(w << 16)` and `& 0xFFFF0000`, the exact BF16 widening. The accumulate line, its
order, the shuffle tree and the epilogue stay textually the same. 11.72 -> 5.49 us per verify call.

Fix 2, register prefetch. Issue every phase-1 load into registers before the first accumulate, so
H / TG load rounds become one, and reuse those registers in phase 2. The partition, `simd_sum`,
in-order reduction, softmax and mix are unchanged. 6.32 -> 5.24 us per verify call.

## What to do

1. Price each family with the dependent-chain method above; check `array_equal` before timing.
2. Run the constant-load, no-reduction and no-vector-load copies. Fix only what they name.
3. Change addresses or load timing, never the arithmetic sequence. Gate the variant by shape.

## Where it does not hold

- More threadgroups (4x), deeper unroll (U 12 or 24 for the GEMV; U 9 or 12 for the copy, U 6
  best), TN 2, x staged in threadgroup memory and all rows per threadgroup were neutral or slower.
- route_topk had no faster exact variant. An 8-simdgroup loop-mix gates kernel saved only
  0.049 ms per cycle, inside the paired resolution, and was not run.
- Gains are per call. At e100k attention dominates, so each rung moved TPOT only -1.25 / -0.09 %.
- Each prepared weight costs one extra static copy.
- After these fixes the kernels run near 5 us, close to this GPU's 2.81 us minimum dependent
  dispatch (attainable.md). Further gains need fewer dispatches
  (`dependent-dispatch-boundary-grows-with-grid`), not faster kernels.
- The router fix of the same task is `exact-fp32-gemv-from-bf16-weight-copy`.

## Evidence

- Local (worker, -b, pre-registered AB BA AB BA AB from scratch): per-call `array_equal` 1776/1776
  (relayout) and 4680/4680 (prefetch); 12 verify cycles bit-equal to sequential decode; six
  full-length judge cells token-identical. R0 priced the top three families at -0.543 ms per
  cycle; trial 66's e1k TPOT implies about -0.46 ms per cycle.
- Independent: trial 66 ADMITTED 305.91 s, but -b stopped on an e100k TTFT sum of 1.0214 x R on an
  untouched prefill path (same-session A/B: base 25.132 s, head 25.118 s). The pre-registered
  same-host reference trial 67 (312.22 s) then gave ratios <= 1.0178, and -confirm integrated it.

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/kernels.py loopmix_perm_weight, loopmix_down_pair_perm, _attn_res_kernel (regs=True), switches model_impl.RUNTIME_V_LM_PERM and RUNTIME_V_ATTNRES_REGS (campaign lane; add code: after promotion to main).
