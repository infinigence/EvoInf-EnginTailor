---
id: teacher-forced-tokens-do-not-freeze-stage-conditioning
op: e2e.pipeline
technique: matched-input-diagnosis
bottleneck: numerics-acceptance
hardware: applegpu_g13s (Apple M1 Pro), MPS reference and MLX 0.32.3
regime: BF16 B1 hierarchical autoregression, fixed discrete trajectory with upstream floating conditioning
verdict: CONDITIONAL
effect: one English predictor frame had 1828/2048 unequal hidden values; replacing only conditioning changed top1 agreement from 11/15 to 13/15, leaving two errors; no full-model qualification or speedup
evidence: scope19 complete-request and replay controls PASS; scope20 compiled/eager/hooked controls PASS; campaigns/qwen3-tts-m1pro-mlx-msl-astra-12h-20261009/bootstrap
source: main 40eb18ac612fff6337e2e9fe703816bb69093ed0, 1ee2b1e84b18a6446515084b0e4be79eabb4c119, f9df3abe4fec84289857c1c1b0ae52a5496d8a91
date: 2026-10-09
model-scope: a downstream model stage consumes floating state from an upstream stage as well as forced tokens
preconditions: upstream numerical behavior can differ, complete conditioning and state can be recorded, exact execution-context continuity can be checked
failure-modes: treating token equality as full-input equality; substituting original-conditioned eager evidence for native-conditioned compiled execution; attributing observer-induced changes; treating one-frame improvement as a model repair
code: enginetailor/models/jev/engine.py
---

## Mechanism

Teacher forcing fixes a discrete trajectory. It does not make two backends'
floating hidden states equal. A downstream predictor can receive identical
codec IDs and weights while its complete conditioning input differs. That
upstream difference can change which later comparisons represent equal inputs.

In the audited English frame, each conditioning array contains 4096
BF16-representable values. All 1828 differences are in the 2048-value hidden row.
The first-token embedding row and all forced codes are exact. Replacing only
the hidden row changes agreement from 11/15 to 13/15, but groups 3 and 4 remain
wrong and every group retains raw logit differences. Conditioning matters in
this frame; it is not the complete explanation or a repair.

## Establish the actual consumer boundary

1. Record the actual callback inputs without extra pre-compute materialization.
   In this test, the callback retains array references and exports them only
   after normal request completion.
2. Require complete request outputs to reproduce the prior uninstrumented run.
   Re-evaluate the same compiled function on the retained inputs and require
   complete frame-output identity.
3. Replace only the declared conditioning input. Keep the original embedding,
   forced codes and parameters fixed. Preserve the actual state values and
   ownership as well as the state contract. Save all output rows, including
   failures.
4. Before using eager hooks to explain a compiled result, prove untapped eager
   equality to compiled, then hooked equality to untapped eager. A failed
   continuity control blocks attribution.

A fresh cache is appropriate only if it is the actual consumer contract. This
TTS predictor owns a fresh cache per frame; the rule does not authorize resets
in a consumer with persistent state. Retaining references is a tested observer
strategy here, not a general guarantee of zero perturbation.

## Evidence and limits

The [scope19 audit](../campaigns/qwen3-tts-m1pro-mlx-msl-astra-12h-20261009/bootstrap/native-conditioning/INDEPENDENT-AUDIT.md)
verifies complete request continuity, exact actual-input replay and both fixed
conditioning replays. The [scope20 audit](../campaigns/qwen3-tts-m1pro-mlx-msl-astra-12h-20261009/bootstrap/native-internals/INDEPENDENT-AUDIT.md)
then verifies compiled/eager/hooked equality before interpreting internal
boundaries. The earlier [bilingual audit](../campaigns/qwen3-tts-m1pro-mlx-msl-astra-12h-20261009/bootstrap/BILINGUAL-REPLAY-AUDIT.md)
also shows that changing conditioning can remove some disagreements and
introduce others.

The mechanism applies when an upstream stage supplies floating hidden or
latent state that the forcing policy does not freeze. It does not imply that
conditioning always differs or that replacing it improves every case. This is
one-frame diagnostic evidence, not an all-eight result, qualified target,
accepted speedup or complete causal attribution.

Injected reference conditioning remains a diagnostic control. The registered
end-to-end gate must run the candidate's actual upstream state.

Exactness above checks observer and replay continuity. It does not replace the
target's teacher-forced top1 gate with free-running token identity or relax its
thresholds. The related [feedback-drift recipe](autoregressive-rollout-compounds-fusion-drift.md)
uses a different workload and metric; its acceptance policy does not transfer.
This recipe postdates, and does not alter, the campaign's original 101-recipe
snapshot.
