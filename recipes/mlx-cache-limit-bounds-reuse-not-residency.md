---
id: mlx-cache-limit-bounds-reuse-not-residency
op: e2e.pipeline
technique: allocator-policy
bottleneck: memory-capacity
hardware: Apple M1 Pro / M4
regime: both, engine load and steady-state
verdict: CONDITIONAL
effect: Sets MLX cache limit to 1 GiB at engine load; controls allocator reusable-buffer caching, not total process or CoreML residency; the Clef 9B request metric failed its first gate draw and reached ENABLE only after an independent reassessment with the same 1 GiB setting
evidence: runs/clef-mlx-cache-1g-v2/RESULT.md, runs/clef-cache-1g-reassessment-v3/RESULT.md, enginetailor/models/clef_flash/engine.py
source: metal-library catalog migration + clef-allocator-cache-limit-policy
date: 2026-10-31
preconditions: Host-specific policy; must not be generalized across hosts or workloads; CoreML/ANE memory sits outside MLX accounting and must be counted separately
code: enginetailor/models/clef_flash/engine.py:load
---

An MLX engine can set mx.set_cache_limit (1 GiB here) at load to bound the allocator's reusable-buffer cache. That bound governs cached reuse, not live tensor, process, or CoreML/ANE residency, so it is not a peak-memory guarantee and must not be generalized across hosts or workloads: the Clef 9B request metric failed on its first gate draw and reached ENABLE only after an independent reassessment, with the same 1 GiB setting. Treat it as a measured per-host policy and account CoreML memory outside MLX separately.

Historical first task FAIL remains FAIL; later independent reassessment recorded ENABLE. Do not generalize one cache setting or the later label to other hardware/workloads.
