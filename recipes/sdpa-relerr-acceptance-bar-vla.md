---
id: sdpa-relerr-acceptance-bar-vla
op: attention.prefill
technique: backend-substitution
bottleneck: numerics-acceptance
hardware: sm_87 (Jetson Orin)
regime: continuous-output VLA (flow-matching), bf16, no graph
verdict: WIN
effect: After owner raised AGREE_RELERR_BAR 1e-3→5e-3, SDPA mem-efficient default-ON clears the gate (relerr 4.395e-3) and wins −30–43 ms e2e (~3–5%)
evidence: runs/pi05-enginetailor-orin-attn-sdpa (matrix_run1, gate_sdpa_accept, bench_candidate_sdpa); tip 870.3→840.3 ms
source: runs/pi05-enginetailor-orin-attn-sdpa/RESULT.md
date: 2026-07-23
model-scope: VLA / continuous-output models judged by an absolute relerr bar (not token top-1)
preconditions: acceptance gate is an absolute rel-err bar on a continuous output; head_dim>128 so flash/cuDNN SDPA are unavailable and only bf16 mem-efficient is fast
failure-modes: a 1e-3 bar rejects every faithful fast attn on this box; without owner recalibration the lever STOPs even though the kernel is legitimate
---

Before swapping eager attention for SDPA on a continuous-output model (VLA /
diffusion / flow-matching), **check the acceptance gate's rel-err bar against the
bf16 mem-efficient reordering class FIRST** — a fast backend that dispatches
cleanly can still be rejected on numerics.

**Mechanism.** For a token model the gate is teacher-forced top-1 (≥98%): a
faithful kernel's 1-ULP argmax flip is one isolated step, so bf16 fast attention
passes. For a continuous-output model the gate is an *absolute* rel-err bar
(here `enginetailor.models.pi05.gate`) on the final vector. bf16 mem-efficient SDPA is a
legitimate faithful reordering, but its ~2e-3 per-call drift **amplifies through
the pipeline** (an 18-layer prefix feeding 10 flow-matching steps × 18 expert
layers) to ~4-6e-3 e2e. A tight 1e-3 bar rejects the whole lever; a bar at the
measured faithful class (~5e-3 here) accepts it.

**Why no escape on this box.** head_dim=256 → FLASH and cuDNN SDPA report "No
available kernel" on sm_87; MATH is slower than eager; only bf16 mem-efficient
is fast.

**Resolution (landed).** Owner recalibrated `AGREE_RELERR_BAR` to 5e-3 and set
`ENGINETAILOR_PI05_ATTN` default to `sdpa` (kill-switch: `eager`). Gate PASS at
4.395e-3; tip 840.3 ms. Same move class as bit-exact→top-1 for token models
(EXPERIENCE 2026-07-11).

Generalizes to any continuous-output model with an absolute-error gate and
head_dim>128 (no fused SDPA kernel). Op-level speed microbenches are green and
misleading until the full-pipeline gate is checked against the right bar.
