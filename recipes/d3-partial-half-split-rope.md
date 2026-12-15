---
id: d3-partial-half-split-rope
op: rope
technique: kernel-substitution
bottleneck: numerics-acceptance
hardware: Apple M2, MLX BF16
regime: Partial rotary embeddings with split halves
verdict: CONDITIONAL
effect: Rotate only the active pairs and copy the untouched suffix once.
evidence: Archived 2026-10-31 observation; recheck on the target as described below.
source: EngineTailor recipe archive, d3-partial-half-split-rope
date: 2026-10-31
---

# Partial rotary embeddings with split halves

Rotate only the active pairs and copy the untouched suffix once.

For each token and head, assign one work item per pair in the rotary prefix and one per suffix element. Compare both halves and the unchanged suffix with the reference at several positions.
