---
id: prompt-lookup-speculation-acceptance-floor
op: e2e.pipeline
technique: speculative-decoding
bottleneck: acceptance-rate
hardware: applegpu_g13s (Apple M1 Pro); M4 prior reproduced
regime: Single-request greedy document continuation
verdict: ANTI
effect: Repeating text does not guarantee enough accepted tokens to amortize verification.
evidence: Archived 2026-10-27 observation; recheck on the target as described below.
source: EngineTailor recipe archive, prompt-lookup-speculation-acceptance-floor
date: 2026-10-27
---

# Single-request greedy document continuation

Repeating text does not guarantee enough accepted tokens to amortize verification.

Measure effective tokens per target forward across context lengths. Compare the cost per accepted token with ordinary decode, including lookup and rollback. The original 1K, 4K and 16K cases yielded only 1.085, 1.103 and 1.280 effective tokens per forward.
