# Continuous Metal optimization — owner direction, 2026-10-09

## Latest authority: eight-hour engine-design stage 02

The owner subsequently requested “请继续启动一个engine 优化任务吧，执行8h”.
The new stage is qwen3-m4-engine-8h-20261009-s02 (`../campaigns/qwen3-m4-engine-8h-20261009-s02/OBJECTIVE.md`, not distributed):
2026-10-09T15:16:22Z–23:16:22Z, source cutoff21:16:22Z, at most three workers
on one serialized Metal device, maximum16 total dispatch attempts. All work
counts within eight hours, with two hours reserved for final qualification and
delivery. Use Astra/xhigh and the new engine-design/planning-feedback skills.
Stage01 remains stopped_incomplete and all its clocks/counters remain unchanged.
The twelve-hour wording below describes that previous stage. No automatic renewal
of either stage is authorized. Exact stage02 scope and acceptance are in OBJECTIVE.

The owner requested continued optimization, priority for models still behind
SGLang, an evidence-based completion standard, and complete recipe management.
The owner explicitly restricted this program to **local Metal**. Remote CUDA
campaigns are outside it. The subsequent explicit budget amendment fixes the
current run at12hours and allows up to three concurrent task workers. Continue
legal work throughout that window; a further stage after its hard end needs
renewed owner authority. No historical TASK or campaign deadline is extended.

## Priority and comparisons

Use the framework comparison (`FRAMEWORK-COMPARISON.md`, not distributed), with exact model,
weights, precision, hardware, input tokens, generation, timing boundary and
software versions. Compare complete answers as well as speed. Do not equate
shorter or uncertain answers with a better implementation. A peer's faster
point estimate nominates a target; it is not a statistically established defeat.

On October 9 the latest recorded local comparison nominates Qwen3-0.6B first:
completion 220.41 ms versus SGLang 208.40 ms (+5.76%), TTFT 49.33 versus45.85,
TPOT15.91 versus15.29. These October7 observations have different MLX versions,
two uncertain peer answers and no preregistered superiority test. Refresh a
bounded, paired comparison under the current OS before claiming a new lead.
MiniCPM5 BF16 completion1569.00 versus1585.58 ms is already slightly ahead by
point estimate, while TPOT54.30 versus53.36 remains behind. Its October5 peer
data are historical. DSpark internal timings are a separate workload boundary.

Priority is: validated end-to-end gap; then an exposed phase gap with measured
recoverable time; then another incomplete common mechanism. After each
qualified improvement or exhausted direction, update this ranking. Do not
switch models merely because a small kernel microbenchmark looks promising.

## What “optimized to the limit” means here

Use **evidence-closed for this exact target and environment**, never an
unqualified claim of global optimality. All of these conditions are required:

1. **Correctness and delivery:** exact-tip independent registered numerical
   gate, corrupt-output control, complete frozen-original answer review,
   source/evidence binding and public hardware qualification are green.
2. **Valid measurements:** the current environment has valid independent A/A
   calibration; candidate/base paired gains satisfy the prospectively fixed
   stability protocol in both worker and independent draws. Keep every sample.
   No fixed 1% or5% minimum gain; any stable positive gain is eligible.
3. **Complete mechanism coverage:** separately assess local subgraph,
   decoder-block and full-step compilation; host scheduling/synchronization;
   weight preparation/layout; state/KV ownership; attention; GEMM/GEMV/head;
   fusion and workload-appropriate algorithms. Every unenabled item has exact
   measured rejection or a concrete incompatibility mechanism and reopen trigger.
   Follow the [common optimization floor](OPTIMIZATION-FLOOR-checklist.md).
4. **Bounded remaining headroom:** for every residual hotspot, record its
   measured end-to-end share, uncertainty and justified recoverable-time bound.
   Avoid adding overlapping shares. Peak bandwidth and API wall time alone are
   not a roofline proof. No eligible direction with distinguishable positive
   gain may remain. An unmeasured ceiling, broken implementation, blocked
   profiler or inconclusive noisy result means incomplete, not saturation.
   If a better feasible measurement can resolve the expected gain, do that
   bounded measurement before declaring the direction unresolvable.
5. **Peer evidence:** retain a current same-contract SGLang comparison and
   full-answer quality dispositions. A remaining peer gap must have a concrete
   cause and a tested or proven incompatible improvement direction; “we tried
   three times” cannot close it. Beating SGLang is a milestone, not completion.
6. **Knowledge custody:** every terminal task has a verified archive; every
   generalizable lesson has a curated recipe or a documented merge/rejection
   into existing knowledge. INDEX and evidence references validate. Routine
   outcomes remain in RESULT/EXPERIENCE without artificially creating recipes.

For stages created under this dated direction, three STOPs require an
evidence-backed replan, and three cycles without a5% WIN do **not** establish
saturation. This prospectively tightens EXPERIMENT §3; immutable older contracts
and their historical verdicts remain unchanged. Budget exhaustion is
`stopped_incomplete`. A proposed scientific cell closure still requires the
owner's confirmation under AGENTS; ordinary next-task decisions do not.

## Continuous operation without blind retries

The owner-confirmed current budget is12hours total, at most12 tasks and three
concurrent workers. Keep the original08:43:22–20:43:22 China-time window on
October9; do not restart its clock. Reserve
the final two hours for exact-tip qualification, archives and delivery. Before
dispatch, account for the worker, independent verification and semantic review;
do not start a chain that cannot fit. Preserve each stage's clock and failures.

At every terminal result, the manager updates the plan and dispatches the next
legal direction. At the hard end, the coordinator closes out this stage and
records the next hypothesis, target ranking, remaining-headroom evidence and
a source seed allowed by TARGET-LIFECYCLE for a future authorized stage.
It must not automatically renew the twelve-hour budget.
No discarded experiment is retried without changed preconditions or a distinct
mechanism. Do not reset STOP history through renaming a campaign. Preserve
cumulative context and write the mandatory replan before a fourth direction.

Run managers and workers in tracked Goal mode through `campaign start`;
preserve the selected Astra/xhigh launch settings. A coordinator heartbeat
checks actual Goal state, task/measurement PID, new artifacts and compact
events. A tmux session alone does not prove progress. A healthy long measurement
must not be interrupted merely for being quiet. On a dead manager, reconcile
active workers first and restart only the missing component. Preserve and
report persistent authentication failures; do not create a competing manager.
Stop workloads and report the concrete blocker if no legal progress exists.

Up to three task agents may prepare and implement concurrently. All model loads,
services, correctness/profile/benchmark jobs and heavy builds use the common
Metal lock; measurements and resident models remain serialized on one M4.
See the owner concurrency amendment (`../campaigns/qwen3-m4-extreme-20261009-s01/OWNER-PARALLEL-20261009.md`, not distributed).
No overlapping Metal campaign, package upgrade, new checkpoint download, weakened oracle or
acceptance threshold, unrelated app termination, or experiment on main.
Necessary trusted-infrastructure repairs require bounded author/reviewer work
and regression checks. External publication follows existing authorization.

## Durable records

- October9 audit (`../reports/metal-optimization-20261009/STATUS.md`, not distributed): priorities,
  stale-state reconciliation and the active stage.
- Recipe audit (`../reports/metal-optimization-20261009/RECIPE-AUDIT.md`, not distributed): scope,
  inventory, curation dispositions and remaining limits.
- `campaigns/<stage>/OBJECTIVE.md`, `PLAN.md`, coverage and direction manifests:
  exact clock, pinned contracts, attempted and remaining mechanisms.
- `runs/<slug>/`: immutable results, verification and raw evidence; `recipes/`:
  reusable mechanisms; `runs/INDEX.md`: generated result index.

At every stage closeout, refresh the audit and recipe browser check. The
coordinator reports meaningful gains, completion, blockers or required owner
decisions; unchanged healthy status needs no repetitive notification.
