---
id: vendor-gemm-reshape-problem-not-substitute-kernel
op: gemm.projection
technique: gemm-fusion
bottleneck: launch-bound
hardware: sm_100 (SM100)
regime: many sibling projections over a SHARED input at tiny M under CUDA graph replay (33 adaLN heads, 1024 -> 6144, M=1)
verdict: WIN
effect: 33 per-site nvjet GEMM launches -> 1 N-concatenated nvjet launch, bit-identical (torch.equal at all 33 sites x all 32 window lengths), achieved DRAM bandwidth 1.35 -> 6.05 TB/s (16.9% -> 75.6% of peak), e2e ms_per_frame_saturated 29.688 -> 28.689 (+3.37%) at an unchanged 200-frame gate.
evidence: runs/oasis-adaln-batched-gemm-pinned-reduction/evidence/{shipshape-exactness.json,ncu-gemm-instruction-mix.txt,paired-ab.json}; enginetailor.models.oasis.gate 200f GATE PASS rel-L2 0.000e+00
source: task/oasis-adaln-batched-gemm-pinned-reduction
date: 2026-08-01
model-scope: any block-structured model with several linear heads reading one shared conditioning vector (adaLN/adaRMS modulation, MoE routers, multi-task heads)
preconditions: N sibling nn.Linear sites consume the SAME input tensor; small M (the win comes from weight-read efficiency, not arithmetic); a same-shape reference path retained for a per-shape torch.equal check
failure-modes: batching along the BATCH axis instead of concatenating along N is NOT bit-exact (measured within 3.906e-03 -- inside a typical gate tolerance, and still wrong on a feedback rollout); the concatenated weight table costs one extra copy of the weights in VRAM (388 MiB here) because instance-attribute shadows keep the originals referenced for exact reversal. **CORRECTED 2026-08-01 -- do not apply the v1 decision rule.** Its step "if the incumbent is on the good path AND far from roofline, the headroom is real" was refuted at M=144 on this same target: judged against a DATASHEET 8 TB/s the four block projections read as 10-29% of peak, and against a measured single-launch memcpy of their own traffic they are at 1.15x-1.97x, i.e. essentially optimal. Only the mechanism below survives.
supersedes:
transfer: refines walloss-sm100-m32-gemm-portfolio -- that ANTI forbids substituting a WEAKER instruction path, not reshaping the PROBLEM on the same vendor path. But it is itself bounded by single-launch-bytes-set-the-bandwidth-roofline, which supplies the yardstick this recipe originally got wrong: the operative variable is BYTES PER LAUNCH, not CTA count; Qwen3-0.6B/Apple M4/BF16/B1 P512 O128 synchronized decode (2026-10-02) DID_NOT_HOLD — three installed-MLX sibling projection trials retained 220/222 but median paired gains -1.162237%, -1.103601%, -0.371341%, positive blocks 1/5,1/5,0/5; runs/m4-projection-fusion/RESULT.md; MiniCPM5-2B official BF16 DSpark / Apple M4 (2026-10-06) HELD for consumed padded M1 shared-weight vector batching: worker/independent median source gains68.303315/67.845717percent, unchanged430/433 EN262 ZH168 and full1280-output review; runs/minicpm-dspark-batched-m1-projections. Scope and earlier failures retained; see mlx-padded-batch-retains-m1-projection-reduction.
---

`walloss-sm100-m32-gemm-portfolio` is a correct and useful ANTI: at tiny M, a
hand-written Triton GEMM loses to the vendor kernel, and the tell is in the
SASS — the incumbent emits UTCHMMA/UTMA, the candidate emits HMMA.16816/LDGSTS.
Its practical advice is *inspect the instruction mix before sweeping tiles*.

On oasis-sm100 that recipe was read as **"the incumbent is already on the tuned
vendor path, so the GEMM bucket is closed."** That reading cost 1.0 ms/frame,
and it is the mistake this recipe exists to prevent.

## Being on the good instruction path is not the same as being efficient

Measured with ncu on the Oasis-500M adaLN projections (`1024 → 6144`, 33 sites,
all reading the same `silu(c)`):

| arm | kernel | grid | UTCMMA `matrix_a` wavefronts | TMA active cycles | DRAM read | duration | achieved |
|---|---|---|---:|---:|---:|---:|---:|
| incumbent `M=1` | `nvjet_..._64x8_64x16_4x1_v_bz_bias_TNT` | (96,1,1) | 98,304 | 52,909 | 12.61 MB | 9.34 µs | **1.35 TB/s (16.9%)** |
| **batched `M=1`** | `nvjet_..._192x8_64x8_2x1_v_bz_bias_TNT` | (1036,1,1) | 3,182,592 | 1,676,192 | 407.27 MB | 67.30 µs | **6.05 TB/s (75.6%)** |
| incumbent `M=32` | `nvjet_..._128x16_64x11_4x2_h_bz_bias_TNT` | (96,1,1) | 196,608 | 116,833 | 12.68 MB | 8.90 µs | 1.42 TB/s (17.8%) |
| **batched `M=32`** | `nvjet_..._192x32_64x8_2x1_2cta_v_bz_bias_TNT` | (1036,1,1) | 3,182,592 | 2,146,080 | 407.38 MB | 72.13 µs | 5.65 TB/s (70.6%) |

The ANTI's precondition **holds** — the incumbent runs non-zero UTCMMA
wavefronts and non-zero TMA cycles even at `M=1`, so it is not a degenerate GEMV
tile, and a source-written Triton kernel would indeed have lost. And the
incumbent still reaches only **16.9% of the part's bandwidth**, because a
96-CTA grid at `M=1` gives it nothing to do.

Both facts are true at once. The recipe protects the *instruction path*; it does
not protect the *problem shape*. Concatenating the 33 weight matrices along N
and issuing **one** vendor GEMM keeps the vendor kernel (a different nvjet tile —
cuBLAS re-selects) and hands it a 1036-CTA grid.

## Bit-exactness: N-concatenation does not perturb the K reduction

This was the objection that had blocked the fuse — a wider N lets cuBLAS pick a
different tile and split-K, and nothing contractually preserves the reduction
order. The measurement settles it:

- **Concatenation along N: exact.** `torch.equal` for all 33 sites at all 32
  window lengths the rollout produces, *despite* cuBLAS selecting a different
  kernel. Each output column's dot product is over the same K in the same order;
  widening N adds columns, it does not re-associate the existing ones.
- **Batching along the batch axis: not exact.** Four instances measured within
  3.906e-03 — comfortably inside a typical acceptance tolerance — and all were
  rejected. On a feedback rollout that is not "close enough":
  `autoregressive-rollout-compounds-fusion-drift` records this target taking a
  200-frame gate to rel-L2 1.637e-01 from a 9.537e-07 perturbation.

Do not assume either result; the two differ, and the cheap check
(`torch.equal` per site, per shape, cached, with the fused path permanently
disabled on any failure) is what makes the fuse admissible.

## The decision rule (v2 — v1's step 2 was refuted, see below)

1. Inspect the incumbent's instruction mix — `walloss-sm100-m32-gemm-portfolio`
   is right that this comes first.
2. **Measure the roofline; do not quote it.** Time a cold-L2 single-launch
   `copy_` at *this kernel's* bytes-per-launch and compare against that, per
   `single-launch-bytes-set-the-bandwidth-roofline`. A datasheet peak is not
   reachable at a few MiB per launch, and "% of 8 TB/s" will manufacture
   headroom that does not exist.
3. **Ask whether the reshape raises bytes-per-launch.** That is the mechanism.
   Look for sibling sites sharing one input; concatenate along **N**, never
   along the batch axis. If the sites consume *different* inputs there is
   nothing to concatenate and the lever is unavailable — not merely unhelpful.
4. Verify `torch.equal` per site and per shape before believing it.

### v1 said "on the good path and far from roofline ⟹ real headroom." That is wrong.

Applied at `M=144` on this same model, the v1 rule predicted real headroom in
the four per-block projections (10–29% of 8 TB/s) and a follow-up task refuted
it: measured against a single-launch memcpy of their own ncu-measured traffic
they run at **1.15×–1.97×**, and the *unattainable* limit of making all four as
fast as a pure memcpy is 1.584 ms/frame — barely at a 1.434 ms bar. A 2,792-point
cuBLASLt enumeration found one exact improvement worth 0.248 ms/frame.

**What actually made the adaLN case win was bytes per launch, not grid size.**
Concatenating 33 sites that shared one input multiplied bytes/launch by 32×
(12.6 MB → 407 MB), and on the measured curve 407 MB is worth ~6.4 TB/s while
12.6 MB caps near 4.2. The batched kernel hit 6.05 TB/s ≈ **95% of what the
memory system gives at that size**; the incumbent was at ~32% of what it gives
at *its* size. The grid going 96 → 1036 CTAs is a consequence, not the cause.

## What it does not fix

The remaining cost is the weight read itself — here 388 MiB, read once per
denoise step. Reading it *fewer times* (stacking the schedule's steps into one
`M=9` GEMM) is a separate, also-bit-exact lever worth another 516 µs/frame.
Reading *fewer bytes* requires a **lossless** fp16 re-encoding; fp8/int8 is a
per-op rounding difference and is closed on any feedback rollout.

## Transfer: installed MLX GEMMs on M4 BF16 (2026-10-02)

Shared-input gate/up and decode QKV consolidation, including a compiled
gate/up/SwiGLU/down consumer, failed the prospective stable paired rule on
Qwen3-0.6B/M4. All numerical gates passed; all three median paired gains were
negative. The projection-weight-fusion transfer records the complete-consumer
and extra-weight costs. This does not transfer CUDA bandwidth attribution to
Metal or prove all sibling consolidation impossible. Retain the measured
consumer/E2E test before selecting a reshape. Supervisor-verified evidence:
runs/m4-projection-fusion/RESULT.md.

## Transfer: retain M1 reduction inside a real vector batch (2026-10-06)

MiniCPM5-2B official BF16 DSpark on M4 independently HELD the broader method of
reshaping the consumed vendor problem. This trial did not concatenate sibling
weights along N. Owned K+1 vector rows prevented installed MLX batch folding,
so a shared-weight vector batch retained the same M1 GEMV pipelines/reductions.
At actual compiled width8, projection calls2360->295 and86 consumer arrays were
exact; both full source draws passed with medians68.303315/67.845717percent.
The originating CUDA batch-axis rejection remains historical and scoped to
its tested lowering. The new conditional recipe
[mlx-padded-batch-retains-m1-projection-reduction](mlx-padded-batch-retains-m1-projection-reduction.md)
binds the different native geometry and complete gates/reviews. No CUDA
bandwidth attribution transfers to Metal; default OFF and final qualification
requirements remain. Evidence: runs/minicpm-dspark-batched-m1-projections and
campaigns/minicpm5-m4-dspark-24h/measurement-review/BATCHED-M1-INDEPENDENT-RECEIPT-REVIEW-20261006.json.
