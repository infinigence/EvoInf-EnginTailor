---
id: minicpm-tapped-causal-block-and-prefix-rollback
op: e2e.pipeline
technique: speculative-rollback
bottleneck: acceptance-rate
hardware: Apple M4, MLX BF16
regime: Speculative verification with hidden-state taps
verdict: CONDITIONAL
effect: Commit exactly the accepted prefix in every KV layer and hidden-state tap.
evidence: Archived 2026-10-06 observation; recheck on the target as described below.
source: EngineTailor recipe archive, minicpm-tapped-causal-block-and-prefix-rollback
date: 2026-10-06
---

# Speculative verification with hidden-state taps

Commit exactly the accepted prefix in every KV layer and hidden-state tap.

Force rejection at the first, middle and last proposed positions. Compare the next-step logits and cache lengths with serial decoding. Correct rollback did not by itself make the original speculative path faster.
