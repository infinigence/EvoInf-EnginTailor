---
id: d3-gdn-fused-operand-preparation
op: gdn.recurrent
technique: op-fusion
bottleneck: numerics-acceptance
hardware: Apple M2, MLX BF16
regime: Gated DeltaNet prefill with contiguous BF16 projections
verdict: CONDITIONAL
effect: Fuse operand preparation only if the original rounding points survive.
evidence: Archived 2026-10-31 observation; recheck on the target as described below.
source: EngineTailor recipe archive, d3-gdn-fused-operand-preparation
date: 2026-10-31
---

# Gated DeltaNet prefill with contiguous BF16 projections

Fuse operand preparation only if the original rounding points survive.

Check Q, K and V order and the depthwise weight layout before dispatch. Compare every prepared operand and the resulting recurrent state with the unfused chain, including the first and last rows.
