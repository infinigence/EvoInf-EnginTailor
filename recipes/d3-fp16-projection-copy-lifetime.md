---
id: d3-fp16-projection-copy-lifetime
op: gemm.projection
technique: weight-fusion
bottleneck: memory-capacity
hardware: Apple M2, MLX BF16
regime: Repeated FP16 projections from BF16 weights
verdict: CONDITIONAL
effect: Share one evaluated FP16 weight copy per model instance.
evidence: Archived 2026-10-31 observation; recheck on the target as described below.
source: EngineTailor recipe archive, d3-fp16-projection-copy-lifetime
date: 2026-10-31
---

# Repeated FP16 projections from BF16 weights

Share one evaluated FP16 weight copy per model instance.

Count conversions and non-finite values before measuring. Compare peak residency and steady-state latency with the original projection. Do not attribute a bundled kernel and compilation change to weight conversion alone.
