---
id: minicpm-prefill-last-position-head
op: gemm.projection
technique: scheduling
bottleneck: compute-bound
hardware: applegpu_g16g (Apple M4), 16 GiB unified memory
regime: Greedy prefill consuming only the last logit row
verdict: CONDITIONAL
effect: Project the last position only after completing every decoder and cache update.
evidence: Archived 2026-10-05 observation; recheck on the target as described below.
source: EngineTailor recipe archive, minicpm-prefill-last-position-head
date: 2026-10-05
---

# Greedy prefill consuming only the last logit row

Project the last position only after completing every decoder and cache update.

Compare the last logits and the first decode step on short and long prompts. Do not apply this to prompt scoring, teacher forcing or verification that consumes multiple rows.
