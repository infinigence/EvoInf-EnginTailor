---
id: tap-conditioned-draft-verify-is-a-dependency-chain
op: decode.speculative-schedule
technique: speculative-decoding / accelerator-offload
bottleneck: dependency-chain
hardware: applegpu_g16p (Apple M4, 16 GiB unified, MLX 0.32.3, coremltools 9.0)
regime: Alternating draft and verification rounds
verdict: ANTI
effect: A drafter that consumes the prior correction and hidden states cannot overlap that verification.
evidence: Archived 2026-11-09 observation; recheck on the target as described below.
source: EngineTailor recipe archive, tap-conditioned-draft-verify-is-a-dependency-chain
date: 2026-11-09
---

# Alternating draft and verification rounds

A drafter that consumes the prior correction and hidden states cannot overlap that verification.

Trace the producer of each draft input. Account for the correction token, taps and synchronization before scheduling accelerator work. Only overlap operations that can start without the prior verification result.
