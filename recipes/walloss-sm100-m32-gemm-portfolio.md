---
id:          walloss-sm100-m32-gemm-portfolio
op:          gemm.projection
technique:   kernel-substitution
bottleneck:  dispatch-fallback
hardware:    sm_100 (SM100)
regime:      decode-like fixed M=32 BF16 NT projections under CUDA Graph replay
verdict:     ANTI
effect:      correct Triton exact-shape kernels reached only 0.5008x-0.7503x the nvjet incumbent; weighted exact-role busy projects 7.328009 -> 12.490545 ms, a 5.162536 ms regression
evidence:    accepted-path GATE PASS; runs/walloss05-sm100-m32-gemm-epilogue-p4/evidence/bench-triton-portfolio.json and archived NCU/SASS evidence
source:      task/walloss05-sm100-m32-gemm-epilogue-p4
date:        2026-07-29
model-scope: dense and MoE transformers with fixed small-M BF16 projections
preconditions: sm_100, native BF16, M=32, contiguous NT weights, vendor incumbent already emits UTCHMMA/UTMA, Triton tl.dot lowers to HMMA+LDGSTS
failure-modes: may not hold after a tracked Triton TCGen/TMA lowering lands or when a source kernel exposes TCGen/TMA with real-weight graph timing that beats the vendor path
---

## Mechanism

Tiny-M grid underfill alone does not imply that smaller source-controlled
Triton tiles will beat the vendor GEMM. On WallOSS/SM100, the incumbent exact
M=32 kernels used Blackwell `UTCHMMA` plus UTMA instructions. Triton 3.6.0
lowered the bounded `tl.dot` portfolio to legacy `HMMA.16816` plus `LDGSTS`.
The Triton kernels used fewer registers and less shared memory, but their best
correct real-weight CUDA-graph times were still slower:

| role | incumbent | Triton | speedup |
|---|---:|---:|---:|
| qkv `(32x1024)x(1024x2560)` | `6.158 us` | `8.208 us` | `0.7503x` |
| o/down `(32x2048)x(2048x1024)` | `6.166 us` | `12.313 us` | `0.5008x` |
| gate-up `(32x1024)x(1024x4096)` | `6.158 us` | `8.213 us` | `0.7498x` |

NCU confirmed that lower resource use did not recover the instruction-family
gap: candidate durations were `13.15-27.33 us` under replay collection versus
`7.584-8.832 us` for nvjet, and long-scoreboard sampling remained dominant.

## Recipe

1. Capture real activations and weights and time both arms under CUDA Graph
   replay; subtracting an empty graph is only a control, not the result.
2. Inspect incumbent and candidate SASS before widening the tile sweep.
3. If the vendor already emits TCGen/UTMA but the candidate emits HMMA/LDGSTS,
   treat block-size tuning as an ANTI unless a measured configuration is already
   competitive. More CTAs cannot compensate for a weaker instruction path by
   assumption.
4. Project the best correct per-role times through exact current call counts.
   Stop before model integration when the weighted saving misses the e2e bar.
5. Preserve any incorrect tile by name but fail it closed. This run's
   `M16xN16xK64` configuration returned incomplete output (rel-L2 `1.0`) and is
   retained in `REJECTED_CONFIGS`.

## Reopen condition

Re-test when a tracked SM100 source surface demonstrably emits TCGen/TMA for
these BF16 NT shapes. Require a real-weight graph-captured weighted saving of
at least the then-current five-percent e2e bar before product integration.
