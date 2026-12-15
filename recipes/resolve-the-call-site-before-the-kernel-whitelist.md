---
id: resolve-the-call-site-before-the-kernel-whitelist
op: e2e.pipeline
technique: measurement-discipline
bottleneck: dispatch-fallback
hardware: applegpu_g16g (Apple M4) + Apple M1 Pro; MLX 0.31.2 / 0.32.3 / 0.32.4
regime: Vendor dispatch across prefill and decode
verdict: ANTI
effect: A configuration value alone cannot establish a missing kernel path.
evidence: Archived 2026-11-17 observation; recheck on the target as described below.
source: EngineTailor recipe archive, resolve-the-call-site-before-the-kernel-whitelist
date: 2026-11-17
---

# Vendor dispatch across prefill and decode

A configuration value alone cannot establish a missing kernel path.

Trace the actual call site, phase, shape, stride and dtype before checking the vendor dispatch table. Confirm the selected implementation on the device. None of the three suspected gaps in the recorded review survived that check.
