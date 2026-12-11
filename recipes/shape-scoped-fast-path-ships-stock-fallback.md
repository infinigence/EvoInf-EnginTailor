---
id: shape-scoped-fast-path-ships-stock-fallback
op: e2e.pipeline
technique: dispatch-predicate-set
bottleneck: dispatch-fallback
hardware: Apple M1 Pro / M4, MLX BF16
regime: both, shape-scoped fast path with stock fallback
verdict: CONDITIONAL
effect: Enumerate every predicate the fast kernel's correctness depends on (no mask, no cache, eval mode, B1 BF16, 2<=L<=4096, default GPU device) and route every other call to the stock implementation; fallback predicates define the supported set; no measured effect recorded in catalog
evidence: enginetailor/models/clef_flash/README.md, enginetailor/models/clef_flash/a04.py, enginetailor/models/clef_flash/m4a012.py, enginetailor/models/clef_flash/protocol_contract.py, enginetailor/models/clef_flash/qualify.py
source: metal-library catalog migration + clef-prefill-specialization-with-stock-fallback
date: 2026-10-31
preconditions: Fast GDN only for no mask/no cache, eval, B1 BF16, 2<=L<=4096, default GPU; other calls use stock mixer; install frontier chosen by chip; weights/parameter-array identity checked
code: enginetailor/models/clef_flash/engine.py:prefill_or_stock_gdn_type,load
transfer: applegpu_g17d/Inkling-2-Mini 2026-11-24/25 HELD (NAX full-attention prefill route scoped to window 0, bf16, D 128, no left padding, >= 32 queries, trial 13 ADMITTED; prefill MoE combine and glue kernels behind enumerated predicates with stock fallback, decode/verify graphs byte-identical, trials 30 and 34 ADMITTED)
---

A shape-scoped fast path ships its stock fallback as part of the design, not as an afterthought. Enumerate every predicate the fast kernel's correctness depends on (here: no mask, no cache, eval mode, B1 BF16, 2<=L<=4096, default GPU device) and route every other call to the stock implementation; choose the installed frontier by chip and verify weight/parameter-array identity at install. The fallback predicates define the supported set, and matching only a final tensor shape is not permission to reuse a kernel.

These fallback predicates define support. They are reusable dispatch discipline, not permission to make a new model use the Clef kernel by matching only its final tensor shape.
