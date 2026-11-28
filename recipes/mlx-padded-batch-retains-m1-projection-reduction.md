---
id: mlx-padded-batch-retains-m1-projection-reduction
op: gemm.projection
technique: layout-change
bottleneck: launch-bound
hardware: applegpu_g16g (Apple M4), MLX 0.31.2
regime: BF16 B1 compiled MiniCPM5 target verification, one to eight causal rows
verdict: CONDITIONAL
effect: Worker five-pair manual-ON median gain68.303315percent (3599.824016 ->1142.561839ms); independent median67.845717percent (3532.720564 ->1139.500639ms), every pair positive and case ratio<=1.03. Actual width8 projection GEMV dispatches2360 ->295 with all86 consumer arrays exact. Default OFF retained.
evidence: runs/minicpm-dspark-batched-m1-projections/RESULT.md; archived source-pair.json/source-pair-review.json/comparison-reviews.json; campaigns/minicpm5-m4-dspark-24h/measurement-review/BATCHED-M1-INDEPENDENT-RECEIPT-REVIEW-20261006.json and BATCHED-M1-INTEGRATION-ARCHIVE-AUDIT-20261006.json; receipt ba11c5d2 and committed full1280-output ledger; actual untappedOFF/tappedT1/block430/433 EN262/262 ZH168/171, separate corrupt0/433,22 state edges PASS
source: b98f0229406b21f90cec12744521d81010e29ae7; admitted runtime-equivalent campaign a84f8e94aa2bf44733c1806be13b4b55ca7c8dd5; runs/minicpm-dspark-batched-m1-projections
date: 2026-10-06
model-scope: dense-transformer with shared projection weights and independent row reductions
preconditions: exact installed backend preserves GEMV for matrix M1; consumed noncontiguous batch stride prevents M folding; owned padded buffer covers every read; complete timed consumer includes pad/copy/view costs; numerical/state/semantic/resource gates and independent paired gain remain authoritative
failure-modes: contiguous reshape can fold rows into M8 GEMM and change BF16 reductions; a fake singleton stride can trigger a copy; another wheel/compiler/shape can change dispatch; narrow array equality is not model acceptance; native observer counts establish neither device timing nor physical traffic; source-pair gains do not admit default ON
transfer: MiniCPM5-2B official BF16 DSpark / Apple M4 agent-v1 (2026-10-06) independently HELD under two complete five-pair source draws and all1280 reviewed occurrences; exact verified source integrated; later final source qualification and public hardware qualification completed at target df20140e26ea1ef0951747fa192a3891afa24845 on2026-10-07, with defaultOFF and incomplete source search retained (campaigns/minicpm5-m4-dspark-24h/FINAL-DELIVERY-REPORT.md); Qwen3-0.6B/M4 realQA 2026-10-09 design-constraint transfer only, native N-1/M1 retained in async-prefix candidate8d4fdb20 with identical answers/state and independent214.813089438->213.283102580ms; integrated84ab19d7, archive7e43c913; final source and exact public targetf09c886f4fc9e208b05ccc639ea389e0f349cbe9 hardware-qualified on2026-10-09 (reports/metal-optimization-20261009/QWEN-STAGE01.md). No padded batching or transfer of its dispatch mechanism.
---

The incumbent preserved each row's BF16 reduction by issuing a separate M1
vendor GEMV. A plain `[rows,1,K]` reshape with shared weights is insufficient:
the installed MLX backend folds contiguous vector batches into matrix M and
can select a different reduction. API shape alone does not prove native shape.

Pad every vector into an owned K+1-element row, then use the public strided view
`shape=(rows,1,K), strides=(K+1,K,1)`. Elements and the singleton matrix row stay
contiguous while the vector batch fails the installed folding predicate.
Use the transposed weight as a shared batch view with batch stride zero.
The last read `(rows-1)*(K+1)+(K-1)` is below the owned `rows*(K+1)` allocation.
No model token, answer or acceptance content selects the geometry.

Real weights and nonzero inputs passed64 projection screens across widths1..8
and all eight roles. Sixteen full42-layer screens compared logits,84 KV arrays
and retained taps exactly. In a transparent diagnostic of the actual compiled
width8 consumer, the same two vendor GEMV pipeline variants used grid z8 and
vector strides2049/6145 rather than eight separate launches. Projection calls
fell2360 to295; all84 attention GEMMs remained. The observer was absent from
trusted measurements. Failed diagnostic captures remain labelled failed.

These screens nominated the candidate. Admission required the unchanged
language/state/control gates, genuine official seven-slot drafting, complete
named semantic reviews, memory guard and both preserved five-pair source draws.
The independent raw receipt and320-occurrence ledger are distinct from worker
evidence. All640 normal-EOS/fixed64 warmup and measured outputs were also read;
post-EOS fixed64 tails are diagnostics. Frozen original errors remain baseline
observations. Retain single-row and untapped rollback and default OFF.

This transfers the method of reshaping a consumed vendor problem while keeping
its arithmetic, beyond the originating CUDA sibling-weight recipe. It does not
transfer that recipe's measured bandwidth explanation. No device-busy share,
memory-traffic saving, roofline, broader graph completion or default-ON claim
follows from the native counts. Recheck installed lowering, real state/weights,
all supported widths, preparation cost and full model acceptance on each target.

The later exact public qualification (`../campaigns/minicpm5-m4-dspark-24h/FINAL-DELIVERY-REPORT.md`, not distributed)
completed at `df20140e26ea1ef0951747fa192a3891afa24845` on 2026-10-07.
This closes the historical pending-delivery note for that source and environment.
It does not admit default ON: two real cases remained slower, and the campaign
explicitly retained eighteen unresolved methods.

Qwen3 realQA supplies a limited design-constraint transfer. Its async-prefix
candidate retained native N-1/M1 arithmetic and all16 complete answers/state,
with independent complete-answer gain0.712241% and TPOT+1.8101% inside its3% cap.
The earlier whole-prompt candidate changed one answer length and failed a case
guard; the fully-lazy native-shape form also failed its exploratory case cap.
See the exact archive audit (`../campaigns/qwen3-m4-extreme-20261009-s01/preparation/LAZY-PREFILL-TERMINAL-AUDIT.json`, not distributed).
This supports checking consumed arithmetic while changing scheduling. It does
not apply padded batching, isolate geometry as the sole rejection cause, prove
physical overlap, or make every native-shape schedule beneficial.

The Qwen final public delivery completed all40 arms and1,920 reviewed output
joins at targetf09c886f on2026-10-09. Its repaired delivery-server retirement
changes no model runtime or arithmetic. This closes that exact delivery only;
the same-source public metric is not another speed transfer and source search
remains incomplete. The prior target356799 cleanup failure remains archived.
