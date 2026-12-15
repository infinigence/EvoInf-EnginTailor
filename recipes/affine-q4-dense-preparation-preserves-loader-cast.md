---
id: affine-q4-dense-preparation-preserves-loader-cast
op: gemm.projection
technique: precision-alignment
bottleneck: numerics-acceptance
hardware: Apple M4 16GiB, MLX 0.32.3, mflux f0bf9cf
regime: Dense BF16 projection prepared from affine Q4
verdict: CONDITIONAL
effect: Preserve the original affine decode and cast order.
evidence: Archived 2026-10-13 observation; recheck on the target as described below.
source: EngineTailor recipe archive, affine-q4-dense-preparation-preserves-loader-cast
date: 2026-10-13
---

# Dense BF16 projection prepared from affine Q4

Preserve the original affine decode and cast order.

Compare converted weights and projections on live inputs before changing the dispatch. Budget for the resident dense copy. The original comparison changed more than preparation, so it cannot isolate a preparation gain.
