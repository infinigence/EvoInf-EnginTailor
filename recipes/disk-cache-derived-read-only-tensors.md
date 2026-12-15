---
id: disk-cache-derived-read-only-tensors
op: e2e.pipeline
technique: caching
bottleneck: redundant-recompute
hardware: applegpu_g16g (M4 16 GB, MLX 0.32.3, macOS 27.0.1)
regime: Repeated prompts with read-only text K/V tensors
verdict: WIN
effect: Cache derived tensors only when their full input identity is stable.
evidence: Archived 2026-11-10 observation; recheck on the target as described below.
source: EngineTailor recipe archive, disk-cache-derived-read-only-tensors
date: 2026-11-10
---

# Repeated prompts with read-only text K/V tensors

Cache derived tensors only when their full input identity is stable.

Key the entry by the effective token sequence, encoder revision and downstream projection weights. Compare cold misses, warm hits and invalidation after a weight change. In the original paired runs, hits reduced request time by 6.35% and 8.21%; the result does not cover misses.
