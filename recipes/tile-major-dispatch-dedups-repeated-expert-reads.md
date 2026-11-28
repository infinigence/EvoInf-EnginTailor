---
id: tile-major-dispatch-dedups-repeated-expert-reads
op: moe.grouped-gemm
technique: scheduling
bottleneck: repeated-memory-read
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: decode-side exact MTP verify, batch 1, L = 3 rows (depth 2), top-8 of 128 experts, NVFP4 (layers 0-19) and MXFP8 (20-23) expert weights, hidden 2304; one M = 1 expert GEMV per (row, expert) pair
verdict: WIN
effect: Local: 48 expert blocks per verify 6.36 -> 5.28 ms (-a) and 6.37 -> 5.27 ms (-b re-run on b3b0d1d8), against a 5.20 ms unique-pair floor; paired TPOT e1k +4.29%, e100k +2.78% (5/5 pairs each). Rejected "owner" variant (read each expert once for all rows) 6.36 -> 9.21-12.0 ms. Independent: judge full trial 28 ADMITTED 503.12 -> 488.55 s (-2.90%), every cell TPOT -2.47..-4.11%, every TTFT within +0.61%
evidence: runs/native-mtp-verify-bytes-b/RESULT.md (judge trial 28 ADMITTED full tier, GATE PASS, CONTROL PASS, 9/9 cells token-identical to MTP-off); local run archive, untracked: runs/native-mtp-verify-bytes-b/evidence/r1/exact-dedup-final.json, runs/native-mtp-verify-bytes-a/evidence/r1/paired-ab.json; tip attribution campaigns/inkling2-native-m5ultra/evidence/attainable-roofline-20261126/attainable.md
source: runs/native-mtp-verify-bytes-b (candidate b3b0d1d8, R1 written in runs/native-mtp-verify-bytes-a); integrated 08f95cab on campaign/inkling2-native-m5ultra-stage2
date: 2026-11-24
model-scope: moe (top-k routed experts evaluated for several rows at once: speculative verify, small-batch decode)
preconditions: the vendor runs one M = 1 expert GEMV per (row, expert) pair in pair-major order; a measured share of pairs repeats an expert another row picked; the copied kernel keeps the vendor's per-pair body and launch shape and only remaps the threadgroup id; a weight tile stays in cache across the reuse window; per-pair array_equal against the vendor op on real visits
failure-modes: merging all rows of an expert into one threadgroup (fewer, longer threadgroups) loses memory-level parallelism and is slower; a reuse window larger than the cache; few repeated pairs (L = 1, diverse routing); expecting the gain to hold at long context, where attention grows and experts shrink as a share; treating the copy as exact without per-pair array_equal
---

# Cut repeated expert reads by reordering threadgroups, not by merging rows

## Mechanism

A verify (or a small decode batch) sends L rows through top-k routed experts. MLX 0.32.4 runs an
unsorted `gather_qmm` as one M = 1 `fp_gather_qmv` per (row, expert) pair, dispatched pair-major.
When two rows pick the same expert, its weights stream from DRAM twice, about one full expert pass
apart. By then the cache has evicted them.

Here, at MTP depth 2 (L = 3), 30-32% of pairs repeat an expert that another row already picked
(unique fraction 0.698 at e1k, 0.676 at e100k). Expert time was linear in the number of pairs
read: 3.46 / 5.20 / 6.37 ms for 8 / 16.7 / 24 pairs per visit, over 48 visits.

The kept fix leaves MLX's per-pair kernel body unchanged. Only the threadgroup id is remapped
tile-major, so all pairs that touch one 8-row output tile run back to back. A repeated tile is
then re-read from cache within a window of about 24 threadgroups. Each output comes from the same
code on the same data, so it is bit-equal by construction.

The obvious alternative is also bit-equal but slower. In the "owner" copy, the first occurrence
of an expert reads each weight pack once and accumulates every row that picked it. The 48 expert
blocks went 6.36 -> 9.21 ms (dynamic row loop) and 11.7 ms (unrolled rows). Fewer, longer
threadgroups carrying 2-3x the per-thread state lost more memory-level parallelism than the ~30%
of bytes saved.

## What to do

1. Measure the repeat fraction of (row, expert) pairs on real routing. Measure the cost slope too:
   replay real inputs with L rows, then with only the unique pairs. The gap is your ceiling.
2. Keep the vendor's per-thread body and launch shape. Change only the order in which
   threadgroups visit (pair, tile), so repeats are adjacent in time.
3. Check `array_equal` per pair against the vendor op on real visits, then logits and state per
   verify cycle against sequential decode.
4. Try "one pass per unique expert" only if you have measured occupancy headroom.

## Where it does not hold

- Few repeats (L = 1, or routing that rarely overlaps across rows): nothing to dedupe.
- A cache that cannot hold the reuse window (smaller cache, larger tile, more pairs between
  repeats). The cost then stops tracking the unique-pair floor. Rerun the cost replay.
- This GPU has two dies presented as one device. Whether adjacent threadgroups share a die's
  cache was not measured. Reuse clearly happened here (about 95% of the byte-cut ceiling), but the
  window may differ on single-die parts or under another dispatch policy.
- Long context: attention grows with the KV offset, so the gain shrinks (judge TPOT e1k -4.1%,
  e100k -2.5%).
- Sorted prefill routes (many rows per expert) use a different kernel. This lesson is for the
  per-pair M = 1 path.

## Evidence

- Local (worker, in-process, paired AB BA AB BA AB): TPOT e1k/256 14.35 -> 13.73 ms, e100k/128
  18.50 -> 17.98 ms, 5/5 pairs positive each. The -b re-run on b3b0d1d8 was `array_equal` on 864
  real visits (NVFP4 and MXFP8, w13 and w2) and bit-equal to sequential decode on 18 verify cycles.
- Independent: judge full trial 28 ADMITTED 488.55 s vs trial 26 503.12 s (-2.90%). MTP-on stayed
  token-identical to MTP-off on all six judge cells, and acceptance histograms were unchanged.
- At the campaign tip dd4cfdf3, after later expert work, the routed-expert kernels sit at
  0.97-1.00x of their parallelism-limited attainable bound (5.009 vs 5.082 ms per e1k cycle,
  attainable.md). The remaining expert headroom is not in repeated bytes.
- The same "co-locate, don't merge" result appeared for attention:
  `multirow-split-k-decode-attention-rows-share-one-threadgroup`.

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/kernels.py gather_qmv_dedup (variant "tile"; "owner" kept and marked REJECTED), switch model_impl.RUNTIME_V_DEDUP_EXPERTS (campaign lane; add code: after promotion to main).
