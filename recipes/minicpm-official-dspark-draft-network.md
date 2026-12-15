---
id: minicpm-official-dspark-draft-network
op: e2e.pipeline
technique: speculative-offload
bottleneck: acceptance-rate
hardware: Apple M4, MLX BF16
regime: Block speculation with a hidden-state-conditioned drafter
verdict: CONDITIONAL
effect: Use the drafter’s trained attention mask and target features.
evidence: Archived 2026-10-31 observation; recheck on the target as described below.
source: EngineTailor recipe archive, minicpm-official-dspark-draft-network
date: 2026-10-31
---

# Block speculation with a hidden-state-conditioned drafter

Use the drafter’s trained attention mask and target features.

Verify the tapped layers, embedding and output-head sharing, and proposal slots against the draft checkpoint. Do not impose a causal mask on a block trained without one. Measure accepted tokens and total verification cost.
