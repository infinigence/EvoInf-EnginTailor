---
id: minicpm-prefill-runtime-normalizer
op: rmsnorm
technique: graph-compile-fusion
bottleneck: numerics-acceptance
hardware: applegpu_g16g (Apple M4, MLX/Metal 0.31.2)
regime: prefill, BF16 B1, complete42-block fresh prompts within4096
verdict: CONDITIONAL
effect: Old whole-prefill norm intervention429/433->432/433,ZH167/171->170/171; production whole-factor1532.589480ms->1540.073443ms ratio1.004883214311 upper95%1.009328993737 STOP; shared-block factor1585.884801ms->1577.373760ms ratio0.994633254391 upper95%1.005395409723 STOP
evidence: Once-only old-source full433 gate and aux diff in runs/minicpm-prefill-runtime-normalizer/evidence/aux-gate-once-measurement.json and aux-normalizer.patch; ROOT campaigns/minicpm5-m4-agent-18h/measurement-review/NORMALIZER-MANAGER-REVIEW.md and BLOCK-FACTOR-MANAGER-REVIEW.md; complete worker40 rules fail; fresh DSpark norm/runtime cuts and both failed source draws in runs/minicpm-dspark-tapped-prefill-graph and campaigns/minicpm5-m4-dspark-24h/measurement-review/TAPPED-PREFILL-GRAPH-INDEPENDENT-ARCHIVE-REVIEW-20261006.json; no source admission
source: runs/minicpm-prefill-runtime-normalizer; f4af4b46a9221f16737881e56ec4d982143f16cf; old8d23d636907d31f96b8b4007aa826e0e243b9f26; runs/minicpm-prefill-block-runtime-factor; runs/minicpm-dspark-tapped-prefill-graph; 1f47c2d31c297ac4167ae925b70418ceac2401a5
date: 2026-10-05
model-scope: dense-transformer, gqa
preconditions: Actual pinned compiler exposes static inverse-count serialization drift and same-input ordered-norm diagnostics; actual array argument can preserve trusted FP32/BF16 cast order and ordinary ownership; transfer must re-establish these conditions
failure-modes: Python float or captured array can reintroduce constant lowering; diagnostic graph cuts/roots can change fusion; restored quality does not establish shader identity or speed; factor/compiler closures must release through ordinary close
transfer: MiniCPM5-2B official BF16 DSpark / Apple M4 (2026-10-06) NOT_APPLICABLE to this repair: actual same-input ordered/original/per-row norm arrays equal, explicit factor challenges consume outputs but norm-lowering divergence prerequisite absent. No normalizer intervention or old timing gain adopted. Exact95f6019, runs/minicpm-dspark-block-parity. Separately HELD for fresh tapped whole-prefill numerical diagnostics on a84f8e94/1f47c2d3: static27/85 norms differ437 elements, explicit-factor differences0; complete composition STOP because worker pair3 is negative and independent tool-en-read ratio1.032813>1.03. No latency admission.
---

Curated by Codex sole manager /root on2026-10-06 from the complete immutable
normalizer and block-factor archives and independent ROOT reviews. This is
advisory mechanism evidence; both tested production implementations remain
rejected and their runtime source is not admitted. This lesson was published to
the shared recipe index after qualified source promotion and base recovery;
the immutable reviewed campaign draft preserves its preparation history.

An explicitly ordered norm can drift when a larger shape-specific graph
recompiles its reduction. In the inspected pinned old MLX source, static mean
forms an inverse-element-count scalar and the scalar printer uses seven
significant digits. For width2048, exact FP32 `0x3a000000` (0.00048828125)
can print as0.0004882812 (`0x39fffffe`). Same-input diagnostic norms reproduced
drift. This is a pinned-source precondition, not a universal MLX/version defect;
a graph cut alone does not prove production causality.

One uncut intervention on unchanged old8d23 source replaced its norm mechanism
and explicit factor input/lifetime plumbing. It prepared a four-byte FP32
array containing exact1/2048 outside request timing, passed that array as an
actual compiled-function argument, and computed FP32 square/sum times factor,
rsqrt(variance+epsilon), then BF16 normalized values followed by BF16 norm-weight
multiply. All block/final norms used the same cast order. Full causal attention,
native KV publication, output head, decode, Session, judges and teacher
trajectories were retained. The sole full gate changed429->432/433 and
ZH167->170/171 with EN262/262. Original numerical-red bytes/logs remain preserved.
This supports the bounded norm intervention for that source/suite; it does not
uniquely isolate scalar printing from every other compiler-lowering consequence.

The new production whole-prefill composition passed430/433 and every language
threshold, corrupt control, all16 complete frozen-answer meanings, all1344 full
KV comparisons and ordinary A/B/B release8active/0cached. A same-trace runtime
factor challenge changed22776 K elements and130429 logits, demonstrating input
consumption; it is not shader/performance identity. Its complete worker40
candidate/baseline ratio1.004883214311 with upper95%1.009328993737 fails the fixed
positive-gain rule. No manager redraw or runtime adoption occurred.

A distinct shared fresh multi-row decoder-block plus factor composition also
passed430/433, all16 meanings, all1344 fullKV comparisons and ordinary release.
Its complete worker40 ratio0.994633254391 has upper95%1.005395409723, so the
positive point estimate is insufficient. It also remains archive-only. Neither
timing reject establishes a general prefill ceiling or a reason to redraw.

For transfer, inspect the actual backend/version's scalar lowering and bind
same-input diagnostics before intervention. Keep an uninstrumented full-source
counterfactual; verify the running compiled graph consumes the explicit input.
A DOT, trace counter or first-token match is insufficient. Fresh source needs
the complete registered numerical/control gates, all original-answer meaning
reviews, full state/resource checks and both independently complete paired
admission sets. Ordinary close must release the factor and all compiler-owned
references. Never move casts, crop context, change synchronization or replace
the oracle to accommodate compilation. Quality restoration is useful diagnostic
knowledge and does not make the tested failed compositions accepted code.

A separate DSpark fresh tapped whole-prefill trial on2026-10-06 re-established
the diagnostic precondition that was absent from the earlier block-parity
repair. Its norm cut used one actual342-token tool-zh-search prompt on admitted
a84f8e94. The85 input/post/final norms shared the native decoder's actual
inputs: static compiled mean differed at27 norms/437 elements, while an actual
FP32 factor argument matched the trusted ordered norm everywhere. Computing
with the printed inverse also matched the static result on that cut. This
supports the pinned scalar-lowering hypothesis; it does not uniquely identify
the cause inside every fused production graph.

The full candidate1f47c2d3 separately passed actual untappedOFF, tappedT1 and
block teacher forcing at430/433 (EN262/262, ZH168/171), all22 state edges and
worker corrupt control0/433. Its diagnostic producer compared all84 retained
KV arrays for20 complete consumers, including moving inputs and4095/4096
boundaries, plus complete hidden taps/logits and handoff/rollback. All1680
reported KV comparisons and tap/logit checks match. A same-trace live-factor
challenge changes K, logits and taps; ordinary close releases all three tested
owners. These are source-bound recorded diagnostics, not a new model rerun by
the curator or proof of a uniquely isolated compiler mechanism.

Both complete fixed source draws still reject this composition. Worker median
gain is0.149420percent, but pair3 is-1.953298percent. Independent median gain is
1.637554percent and all five pairs are positive, but tool-en-read median ratio
1.032813422815 exceeds the fixed1.03 guard. Independent separate corrupt
invocation was not reached after this rejection; worker control remains worker
evidence. Complete1280 output occurrences were reviewed and bound to full
answer meanings. Keep the archived implementation as a numerical/lifetime
lesson, preserve both draws, and do not infer a prefill ceiling or latency win.
