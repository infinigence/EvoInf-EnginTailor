---
id: minicpm-packed-residual-ownership
op: rmsnorm
technique: layout-change
bottleneck: capture-incompatibility
hardware: applegpu_g16g (Apple M4), MLX 0.31.2
regime: Compiled BF16 single-request decode
verdict: CONDITIONAL
effect: Co-locate residual and normalized outputs only when their consumers can use fixed views.
evidence: Archived 2026-10-05 observation; recheck on the target as described below.
source: EngineTailor recipe archive, minicpm-packed-residual-ownership
date: 2026-10-05
---

# Compiled BF16 single-request decode

Co-locate residual and normalized outputs only when their consumers can use fixed views.

Keep the original cast before the normalization weight multiply. Check shape, dtype, aliasing and both consumers after graph capture. Measure whole requests rather than inferring a gain from fewer allocations.
