---
id: speculative-attention-arithmetic-changes-cycle-count
op: attention.decode
technique: kernel-substitution
bottleneck: numerics-acceptance
hardware: applegpu_g16g (Apple M4), MLX 0.31.2
regime: BF16 B1 hidden-tap-conditioned speculation, seven proposals/eight verification rows
verdict: CONDITIONAL
effect: Worker aggregate1097.655630->1055.994450ms, but Chinese code-review case1015.835792->1176.447333ms exceeds1.03 guard. Independent aggregate1099.637804->1059.500972ms also fails the same case guard. Both fixed draws STOP; default OFF retained.
evidence: runs/minicpm-dspark-native-attention/RESULT.md; runs/minicpm-dspark-native-attention/evidence/source-pair.json; runs/minicpm-dspark-native-attention/evidence/evidence/source-cost.json; campaigns/minicpm5-m4-dspark-24h/measurement-review/NATIVE-ATTENTION-TERMINAL-FULL-REVIEW-20261006.v2.json and NATIVE-ATTENTION-INDEPENDENT-ARCHIVE-REVIEW-20261006.json; independent receipt4265a8c1; all1280 output occurrences reviewed
source: rejected01d96687840e288a443bfa2878385d682b2709aa from admitteda84f8e94aa2bf44733c1806be13b4b55ca7c8dd5; runs/minicpm-dspark-native-attention
date: 2026-10-06
model-scope: speculative transformer whose official draft consumes target hidden taps
preconditions: attention substitution changes reduction/BF16 arithmetic; draft proposal probabilities consume changed target taps; actual acceptance/verification schedule and guarded request costs are measured
failure-modes: numerical/semantic/state PASS does not prove stable request gain; natural-EOS length changes can hide a case regression; native dispatch counts and inclusive call averages are not isolated GPU timing; comparing free-running tokens bit-exactly is not the language quality gate
transfer: MiniCPM5-2B official BF16 DSpark / Apple M4 agent-v1 (2026-10-06) observed on both complete fixed five-pair draws; actual OFF/tapped T1/block430/433 EN262/262 ZH168/171 and22 state edges passed; worker separate corrupt0/433 passed, independent separate control was not reached after source-gain FAIL
---

An attention change can satisfy the registered teacher-forced language gate
while changing hidden taps consumed by an official speculative drafter. Its
proposal and acceptance trajectory may then require more complete verification
cycles. Measure the whole request and its counters after every such change.
Do not infer a speedup from a faster isolated attention operation.

The actual compiled width8 consumer replaced84 attention GEMMs with84 native
vector SDPA dispatches, preserving295 projection GEMVs. Twenty real-weight
geometry screens retained the live-position masks and cache ownership. Widths
1..4 kept all86 arrays exact; widths5..8 changed84 arrays, including taps and
logits. The unchanged numerical scorer passed all three language paths and
the independent state checks. Those checks nominated a faithful candidate;
the separately registered stable source-gain protocol rejected it.

For Chinese code review, each of the five measured incumbent arms generated
21 tokens, accepted11 proposals and used9 verification calls. Each candidate
arm generated20 tokens, accepted8 proposals and used11 calls. Inclusive median
verification wall increased638.778959->758.820250ms, while its derived average
fell70.975440->68.983659ms/call. Draft work also increased. This documents
coincident arithmetic, schedule and cost changes; it does not isolate their
physical causal contributions or measure attention-only GPU time.

Natural-EOS changes also affected the aggregate: a Chinese retrieval-table
answer shrank18->7 tokens and5->2 verification calls. The shorter answer equals
the immutable experiment original, including its missing owners; the admitted
ON source's fuller answer remains preserved. Original answers are regression
references, not factual gold or progressively replaced accepted answers.
This output-length difference is not a fixed-output kernel gain.

Before transfer, prove actual selected native dispatch and retain complete
logits, taps, KV prefixes and pending state. Run unchanged bilingual numerical,
semantic, state, corrupt-control and resource gates. Keep full counterbalanced
source draws and every guarded case's proposal/acceptance/cycle/output counts.
Use the registered independent stable-gain rule without an effect-size floor.
Fixed-output diagnostics can help explain cost, but cannot replace real-request
acceptance. A new candidate may reopen the mechanism; never redraw this rejected
source, weaken its case guard or claim broad attention impossibility.
