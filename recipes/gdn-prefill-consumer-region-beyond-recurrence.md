---
id: gdn-prefill-consumer-region-beyond-recurrence
op: gdn.prefill
technique: op-fusion
bottleneck: numerics-acceptance
hardware: Apple M1 Pro / M4, MLX BF16
regime: prefill, no-cache GDN consumer region
verdict: CONDITIONAL
effect: Specializing GDN prefill must cover the whole consumer region: causal convolution (hardcoded 8192-channel indexing for no-cache prefill path) and gated normalization belong to the same fused consumer, with FP32 zero state; no measured effect recorded in catalog
evidence: enginetailor/models/clef_flash/README.md, enginetailor/models/clef_flash/a04.py, enginetailor/models/clef_flash/m4a012.py, enginetailor/models/clef_flash/protocol_contract.py, enginetailor/models/clef_flash/qualify.py
source: metal-library catalog migration + clef-prefill-gdn-conv-and-gated-norm
date: 2026-10-31
preconditions: No-cache prefill, hardcoded 8192-channel conv indexing; stock GDN normalization and _compute_g_beta ordering retained; FP32 zero state and original gated norm
code: enginetailor/models/clef_flash/a04.py:create_gdn_core,_CAUSAL_CONV_SOURCE; enginetailor/models/clef_flash/m4a012.py:create_gdn_core,_CAUSAL_CONV_SOURCE
---

Specializing GDN prefill must cover the whole consumer region, not just the recurrence: the causal convolution (hardcoded 8192-channel indexing for the no-cache prefill path) and the gated normalization belong to the same fused consumer, with an FP32 zero state. Keep the pinned upstream _compute_g_beta ordering; a similarly named formula is not equivalent, because the gate/beta derivation is part of the numerics contract rather than an interchangeable helper.

A complete GDN consumer region, not only recurrence. _compute_g_beta comes from pinned mlx-vlm and cannot be replaced solely by a similarly named formula.
