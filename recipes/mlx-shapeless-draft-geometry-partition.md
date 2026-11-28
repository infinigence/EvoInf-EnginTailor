---
id: mlx-shapeless-draft-geometry-partition
op: e2e.pipeline
technique: graph-capture
bottleneck: capture-incompatibility
hardware: applegpu_g16g (Apple M4), MLX 0.31.2
regime: BF16 B1 official seven-slot drafter, fresh real prompts and growing retained prefix, context rows1..8
verdict: CONDITIONAL
effect: Geometry-partitioned diagnostic102/102 proposal calls and all ten retained KV arrays eager-identical,23 traces/79 evaluated reuse calls; complete worker1102.463257->1106.039520ms and independent1104.244223->1105.018786ms both fail every-pair-positive gain. No source adoption.
evidence: Registered actual OFF/tapped T1/block430/433 EN262/ZH168 and22 state edges pass; worker separate corrupt0/433 passes; independent source draw STOP prevents its separate corrupt invocation. runs/minicpm-dspark-official-draft-graph and campaigns/minicpm5-m4-dspark-24h/measurement-review/OFFICIAL-DRAFT-GRAPH-INDEPENDENT-ARCHIVE-REVIEW-20261006.json retain full outcomes.
source: runs/minicpm-dspark-official-draft-graph, candidate54c03097fcda119cb2669dc8aa102010b12c838d from a84f8e94aa2bf44733c1806be13b4b55ca7c8dd5
date: 2026-10-06
preconditions: complete consumed proposal body, immutable BF16 weights, explicit current positions and ten valid-prefix arrays, fresh versus retained geometry separation, fixed context row count per function, native state publication and scratch trim outside pure graph
model-scope: dense-transformer, gqa, trained block drafter
failure-modes: successful callable trace can still change logits/proposals; shape metadata and empty/nonempty state are not automatically live; Python tracing counters do not measure replay or physical launches; fidelity alone does not establish paired latency gain
transfer: MiniCPM5-2B official BF16 DSpark / Apple M4 (2026-10-08) ADAPTED to fixed-seven-row stateless FFN closures: all624 restored complete proposal calls preserve logits/proposals/full KV; five traces without warmed retrace. Complete20-arm census screen ratio0.999063560/upper95 1.000457480 fails nomination. No runtime edit, model gate, source admission or general graph closure. Evidence runs/minicpm-astra-drafter-ffn-graph and independent ffn-screen-review/REVIEW.md.
---

The useful boundary is live state and geometry, not whether the compiler returns
a callable. In this installed MLX experiment, shapeless `Slice` could not infer
output shapes. Replacing that selection with `Take` made the complete official
proposal callable, but one function spanning empty/nonempty prefixes or changing
context row counts still changed real logits and proposals. The retained raw
logs have false equality fields and differences up to19 despite their
`FEASIBILITY PASS` callability marker. Do not turn that marker into fidelity.
The precise compiler simplification responsible was not independently isolated.

The corrected experimental body included context projection/norm, shared target
embedding, all five bidirectional GQA layers, all seven head rows and the complete
Markov chain. It accepted explicit valid-prefix KV arrays and a live int32 RoPE
offset, returned ten context-plus-scratch updates, and left native cache
publication, allocation/growth, evaluation/readback and trim(7) outside the pure
body. Its graph key separated fresh from retained prefixes and included context
row count. Fresh graphs were shape-specialized; retained graphs varied only the
nonempty valid-prefix length.

On102 sampled real-suite calls this composition matched all seven eager
proposals and every one of ten retained KV arrays exactly. All16 questions
participated; retained context lengths1..8 were covered. It used23 Python traces
and79 evaluated compiled calls without retracing. Those counters establish
public compiled-function usage, not physical shader launches or device time.
The diagnostic MLX peak7189752564bytes included two drafters sharing a target;
it is not a whole-system memory measurement.

This is a construction hypothesis to test on a new exact source. Preserve
failures and first divergences; check real weights, fresh and nonempty prefixes,
changing context rows, growth/rollback/EOS/budget tails and request isolation.
Compare the actual returned and retained arrays rather than candidate-reported
offsets alone. Algebraic proposal/state identity is diagnostic evidence, while
language acceptance retains the trusted teacher-forced numerical and full-answer
semantic protocol. A new source needs its own complete quality and source-bound
reviews.

The latency composition did not earn integration. Worker five-pair gains include
-1.625153% and-3.140627%; the separate independent five-pair draw includes
-4.491679% and-0.862738%. Neither meets the prospectively fixed directional
rule. No unfavorable pair was dropped and neither source was redrawn. All1280
fresh worker/comparison/independent output occurrences were reviewed and bound,
but preserved answers cannot override a failed latency anchor. This result
rejects this complete proposal composition on this tip; it does not establish
general graph impossibility or close fresh target-prefill compilation.

Evidence: exact source diff (`../runs/minicpm-dspark-official-draft-graph/diff.patch`, not distributed),
failed callable probe (`../runs/minicpm-dspark-official-draft-graph/evidence/evidence/feasibility-no-slice.log`, not distributed),
retained-geometry probe (`../runs/minicpm-dspark-official-draft-graph/evidence/evidence/feasibility-retained.log`, not distributed),
102-call diagnostic (`../runs/minicpm-dspark-official-draft-graph/evidence/evidence/draft-parity.log`, not distributed),
immutable result (`../runs/minicpm-dspark-official-draft-graph/RESULT.md`, not distributed),
and the independent archive review named above. The rejected implementation
remains reconstructible from this archive and is absent from the admitted tip.

A separate fixed-row FFN screen (`../runs/minicpm-astra-drafter-ffn-graph/RESULT.md`, not distributed)
on 2026-10-08 kept geometry and state outside five stateless closures. All 624
complete proposals matched restored native logits, proposals and full KV state;
five closures traced once. The actual complete-consumer ratio was
0.999063560068 with upper95 1.000457480097, so nomination failed despite the
positive point estimate. The independent CPU review (`../campaigns/minicpm5-m4-astra-renewal-20261008/preparation/ffn-screen-review/REVIEW.md`, not distributed)
recomputed all twenty arms. This supports the boundary and measurement cautions,
without isolating a new cause of flat timing or ruling out other graph scopes.
