---
id: speculative-acceptance-beats-the-bandwidth-wall
op: decode.speculative-verification
technique: speculative-decoding
bottleneck: memory-bandwidth
hardware: applegpu_g16p (Apple M4, 16 GiB unified, MLX 0.31.2, Metal)
regime: Batch-one greedy decode with a short proposal block
verdict: CONDITIONAL
effect: Use accepted tokens per weight read to choose a verification width.
evidence: Archived 2026-11-09 observation; recheck on the target as described below.
source: EngineTailor recipe archive, speculative-acceptance-beats-the-bandwidth-wall
date: 2026-11-09
---

# Batch-one greedy decode with a short proposal block

Use accepted tokens per weight read to choose a verification width.

Measure drafting, verification and rollback together. Compare time per accepted token and full request latency. The recorded three-proposal case reduced decode from 52.52 to 33.01 ms per token; do not extrapolate to a different acceptance distribution.
