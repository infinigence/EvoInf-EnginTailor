---
id: mlx-row-pruning-shape-fidelity
op: gemm.projection
technique: shape-specialization
bottleneck: numerics-acceptance
hardware: Apple M4, MLX 0.32.3
regime: Qwen Image conditioning M2 to M1, 40-step 512x512 generation
verdict: CONDITIONAL
effect: Full image completed in 203.199541208s but exact RGB failed; 111340 changed pixels, maximum uint8 channel delta25; no accepted speed gain
evidence: campaigns/qwen-image21-m4-ralph-15h-20261012-s03/archive/r22-screen/RESULT.md
source: candidate0965ad2a3effc2a179a7f422ccf29861fb286414, design basebf176da6334e889f02175f0a586107b269fcac04
date: 2026-10-12
preconditions: Unused rows appear algebraically independent, backend dispatch depends on matrix shape, target requires original production numerical protocol
failure-modes: Assuming row independence proves bit equivalence, accepting semantic similarity over a failed gate, attributing divergence to an unobserved kernel
---

Removing an unused row can change backend lowering and reduction arithmetic even
when the source operation is row independent. R22 replaced the two-row
`time_text_embed` input (sampled timestep plus zero) with the sampled row alone,
on the R01 design base. The complete small image failed the frozen decoded-RGB
gate after successful save and process exit. Wide was not run.

The changed shape is established; the actual selected kernel and first internal
divergence are unknown. QMV rounding is a hypothesis, not the measured cause.
This result does not reject every conditioning optimization or establish a
speed regression.

Before adopting row pruning, preserve casts and consumer semantics and verify
the complete production output against the original source-bound corpus.
Stop on a failed registered gate. Reopen this implementation only with a new
causal source change or separately authorized internal evidence; do not reroll
the same source or relax the bar because the images look similar.

Independent source, resource and image review (`../campaigns/qwen-image21-m4-ralph-15h-20261012-s03/archive/r22-screen/RESULT.md`, not distributed).
