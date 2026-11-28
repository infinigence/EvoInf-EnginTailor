---
id:          small-m-cta-downshape-can-remove-latency-hiding
op:          gemm.projection
technique:   tile-shape-tuning
bottleneck:  low-occupancy
hardware:    sm_89 (RTX 4090)
regime:      prefill M=64, W4A16 BF16/G32, N64/K32 MMA pipeline, original-layout direct dequant
verdict:     ANTI
effect:      correct M128/four-warp complete MLP 1038.696 us -> shape-exact M64/two-warp 1200.986 us (+15.624%); both 0/9 paired wins, M64 43.543% above the frozen bar
evidence:    3 warmups and 9 alternating AB/BA pairs per arm, M64 CV 0.494%, identical correctness metrics; external manifest runs/apxinf-qwen38-27b-rtx4090-original-w4a16-m64/evidence/EXTERNAL-ARTIFACTS.json
source:      runs/apxinf-qwen38-27b-rtx4090-original-w4a16-m64/evidence/EXTERNAL-ARTIFACTS.json
date:        2026-08-21
model-scope: weight-only transformer projections
preconditions: real M is half the CTA-M tile, downshaping CTA-M also halves active warps, K/N pipeline and original-layout dequantization remain unchanged
failure-modes: treating inactive row warps as the dominant cost without measuring; fewer warps can remove memory/dequant/MMA overlap and increase wall time
---

**Observed mechanism boundary.** The M128 seed used four warps and guarded rows
64--127. A shape-exact M64 pass used two warps while preserving the N64/K32
pipeline and original-layout W4 dequantization. If inactive row work dominated,
the M64 arm should have improved. It instead regressed 15.624% with low variance.
This rules out row underfill as the dominant lever for that candidate.

The exact lower-level stall mix is **unknown** because this bounded screen did
not run instruction-level profiling. The defensible inference is narrower:
removing two warps removed more useful latency hiding/overlap than the guarded
rows cost, while the unchanged dequantization and staging work remained.

## Procedure

1. Establish one numerically correct parent before changing CTA shape.
2. Change only CTA-M/warp ownership; keep packing, K/N tiles, and timing boundary
   fixed.
3. Measure the complete projection chain with paired AB/BA order, not a launch
   count or inactive-thread estimate.
4. If the shape-exact arm loses stably, stop tile shrinking. Reopen only when a
   profile identifies inactive row execution as the active limiter or another
   pipeline change alters the overlap tradeoff.

This is an ANTI for blind downshaping, not a claim that M64 tiles are globally
bad.
