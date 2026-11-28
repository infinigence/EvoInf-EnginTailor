---
id: metal-shader-registration-history
op: e2e.pipeline
technique: profiling
bottleneck: missing-attribution
hardware: Apple M4, Xcode 27.0, MLX 0.32.3
regime: image-generation startup and small MLX compute
verdict: CONDITIONAL
effect: 0 mapped shader intervals with a 3s circular window -> 1017 with launch history; model capture subsequently yielded 5523 target rows; no engine gain claimed
evidence: diagnostic only, no target gate; campaigns/qwen-image21-m4-12h-20261011-s01/hmz-evaluations/msl-attribution-exp09-launch-v8/REPORT.md
source: campaigns/qwen-image21-m4-12h-20261011-s01/hmz/diagnostic-plumbing-v7/PLAN.json
date: 2026-10-11
preconditions: Shader Timeline enabled, current GPU selected, raw samples present but shader names absent, bounded capture fits resource budget
failure-modes: late attachment, circular window metadata loss, stale template device, save-time memory growth
---

Sampled program counters need pipeline registration history to resolve to shader
names. A rolling window can retain execution samples while discarding that
history. The same controlled MLX probe with the same corrected template changed
from zero named intervals to 1,017 when the rolling window was removed. A
subsequent 35-second model launch capture yielded 5,523 target shader rows.

Use a task-local template, verify the actual GPU and recording metadata, and
retain a bounded launch interval before considering another long model capture.
The saved template's GPU ID was stale in this run; its independent causal effect
was not isolated. Do not hardcode archive offsets or this host's device ID.

Launch capture can end its child at the recording limit. Record a partial run
as partial and preserve failed resource receipts. Filter target PID and separate
sample-work ranking from interval coverage and end-to-end latency. No statement
about shader ALU or memory limits follows from a name or duration alone.

This recipe improves attribution. It does not qualify an optimized engine.

The Qwen Image M4 s02 audit also demonstrates why resolved samples do not
establish an end-to-end ceiling. In a 340.276ms block interval, the union of
recorded shader intervals was193.819461ms and uncovered time146.456623ms.
Uncovered sampled time is not proven GPU idle. GEMM sample-work155.615792ms
cannot be replaced by its larger enclosing span or treated as the full-image
GEMM share. Source-bound correction (`../campaigns/qwen-image21-m4-flame-12h-20261011-s02/archive/native-fc05-fc06/ROOT-REVIEW.md`, not distributed).

The s03 host-only diagnostic supplies a separate boundary: stream eval calls
accounted for430.665161997s of430.989285582s observed stream host time; wrapped
construction outside eval totaled0.324123585s. Eval combines scheduling, JIT,
device work and waiting. This limits a justification aimed solely at those
wrapped Python calls, not all graph, layout or lifetime optimization. The model
completed but the outer diagnostic failed CPU postvalidation; preserve both
statuses. Independent diagnostic recovery (`../campaigns/qwen-image21-m4-ralph-15h-20261012-s03/archive/r14-diagnostic/RESULT.md`, not distributed).
