---
id: simdgroup-flash-retile-is-mma-bound
op: attention.prefill
technique: tile-shape-tuning
bottleneck: compute-bound
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4 custom Metal kernel
regime: prefill, batch 1, 2048-query chunks, sliding window 1024, D 128, BF16; simdgroup_half8x8 flash attention with 32 queries per threadgroup and 16-key blocks; bit-exact acceptance bar
verdict: ANTI
effect: Local only: 18 exact re-tiles (BQ 32/64/128 x staging BKS 16/32/64 x plain / register prefetch / double buffer), all array_equal on 11 real visits; best BQ 64 / BKS 32 = 1.073x (1291 vs 1388 us) against a pre-registered 1.5x bar; BQ 128 and BKS 64 slower (0.64-0.97x). Incumbent ~18.6 TFLOP/s useful; the faithful tensor-unit route reached 2.39x
evidence: runs/native-prefill-sliding-attention-a/RESULT.md (rung A falsified, not committed); local run archive, untracked: runs/native-prefill-sliding-attention-a/evidence/r1/sweep.json, evidence/r1/retile_variant.py (VERDICT REJECTED), evidence/r0/price.json
source: runs/native-prefill-sliding-attention-a (rung A, never committed)
date: 2026-11-26
model-scope: any simdgroup-MMA flash-attention kernel near its MMA rate on an M5-class GPU, when the acceptance bar is bit-exact
preconditions: the kernel issues dense 8x8 simdgroup MMAs between barriers (here 64 per simdgroup per 16-key block); useful TFLOP/s is already near the simdgroup-MMA rate; exactness pins the instruction path because the tensor units round differently
failure-modes: pre-registering 1.5-2.5x from staging or barrier amortization on an MMA-bound kernel; pricing the exact route against the machine's best GEMM (tensor-unit) peak instead of the rate of the instruction path the bar allows; BQ 128 or BKS 64 tiles (slower); double buffering BKS 32 (needs 37.9 KB, over the 32 KB threadgroup limit)
---

# An exact re-tile of a simdgroup-MMA flash kernel cannot beat its MMA rate

## Mechanism

The sliding-window prefill kernel (`flash_banded`) runs `simdgroup_half8x8` MMAs: 32 queries x
D 128 per threadgroup, 16-key blocks. At production shapes it ran at about 18.6 TFLOP/s useful.

An exact re-tile keeps every simdgroup replaying the base kernel's per-row sequence over exactly
the key blocks of its own 32-row tile. Only three mappings change: rows to threadgroups (BQ),
16-key sub-steps to staging rounds (BKS), and the staging schedule (plain, register prefetch,
double buffer). That keeps the bits. It cannot change the 64 8x8 MMAs per simdgroup per 16-key
block, and those MMAs set the cost. Sharing staged K/V across 8-16 simdgroups, double buffering
and register prefetch moved it by at most 7%.

The only large lever was the tensor units: the NAX route ran 2.39x
(`nax-banded-sliding-window-prefill-attention`). The tensor units group and round products
differently from simdgroup MMAs, so that route is faithful, not bit-exact.

## What to do

1. Before re-tiling for exactness, compute the incumbent's useful TFLOP/s. Compare it with the
   rate of the instruction path the bar allows (here simdgroup MMA), not with the machine's best
   GEMM. Under a bit-exact bar, the exact-preserving path is the roof.
2. If the kernel is near that rate, expect about 1.1x at most from tiling and staging. Do not
   pre-register 1.5x or more.
3. If you need more, the acceptance class must change (faithful). That is an owner decision,
   not a tuning step.

## Where it does not hold

- Kernels where staging or barriers really are the cost: low MMA density per barrier, small head
  dim, or memory-bound shapes. Measure useful TFLOP/s first.
- Threadgroup memory limits the sweep. Double buffering only fit at BKS 16 (two BKS 32 buffers
  need 37.9 KB, over the 32 KB limit); BKS 64 is exactly 32 KB.
- If an exact tensor-unit route is ever found, this ceiling no longer binds. None is known.
- The bound is per core; nothing here depends on the two-die layout.

## Evidence

- Local (worker): `flash_banded` priced on 11 real visits (median 1384.9 us at production
  shapes). All 18 variants were `array_equal` to production on all 11 dumps before any timing.
- The full variant table (per-shape timings and speedups) is in RESULT.md section 2.
- No judge trial: the rung missed its pre-registered standalone bar and was not committed.
- This refines `attention-effective-tflops-prices-the-kernel-route`: the "attainable peak" must be
  the peak of the path the acceptance bar permits.

Implementation: none on the campaign lane (rejected before commit); variants in runs/native-prefill-sliding-attention-a/evidence/r1/retile_variant.py (local run archive, untracked).
