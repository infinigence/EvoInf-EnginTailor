---
name: enginetailor-measurement-design
description: >-
  Design or review how a target, operator, layer or kernel optimization task measures
  candidates: which shapes/cells to time, in which execution mode, what
  correctness oracle and error budget to use, and whether the admission rule can
  actually admit a real gain. Use before writing a TASK.md, judge, evaluator or
  service for an optimization campaign, before launching a long native/Ralph/Goal
  run, and whenever a campaign keeps finding "no gain". Backend-neutral rules plus
  a Metal/MLX reference and runnable checks. Chinese asks: "设计优化任务",
  "测试标准对不对", "为什么一直没有收益", "准入规则", "评测器", "校准", "A/A".
---

# Measure so that real gains can be admitted

A campaign can only find what its judge can see. Each pattern below burned a
10–12 hour run (`references/cases.md`). Check all four parts before spending a
candidate. For new tasks, read `docs/WORKLOAD-COVERAGE.md` from the repository root. Declare
policy-1 coverage before choosing cells and compile with
`--strict --require-workload-coverage`. Text targets review 1024, 2048, 4096,
8192, 16384 and 32768 tokenized inputs within the declared support envelope.
Non-text targets use their real axes. Preserve historical task contracts.

Full-target admission is still decided by the registered gate
(`enginetailor-acceptance`); this skill governs the operator/layer evidence that
nominates candidates.

| Symptom in a stalled campaign | Usual cause | Part |
|---|---|---|
| Every accepted candidate is bitwise equal to the baseline | Gate tighter than the baseline's own error vs exact math (bit-exactness in disguise) | 2 |
| Only scheduling/compile tweaks are ever proposed | Same: numerics changes cannot pass | 2 |
| Medians favour the candidate but "not stable" | Minimum-type rule (every pair/cell/run must win) without power | 3 |
| One shape always fails while others pass | Cell the workload never runs, or a noisy cell with equal weight and a veto | 1, 3 |
| Local win vanishes end to end | Timed unit or execution mode differs from production (eager vs compiled, per-op sync) | 1 |
| Probe says the lever wins, the installed lever loses | Probe baseline is not the rollback path, so the arms differ in more than the lever | 1 |
| Every block voided, verdict reads `environment_unusable` | The candidate's own peak memory pages the host; an arm-blind invalidation rule cannot attribute it | 1, 3 |
| A pre-registered PASS/FAIL line is finer than the design's own A/A noise | The margin is below the design's resolution, so the run cannot answer its own question | 3 |

## 1. Derive cells and the timed unit from production

- Take shapes, lengths, call counts and state from the real request corpus or the
  generation schedule (cite path and hash). Pick representatives (for example the
  request nearest each request-count quartile mean, or each schedule step type)
  and weight each by the share of production calls it represents.
- The primary metric is `sum(weight × cell latency)`. Report every cell's absolute
  latency and CV next to it.
- A shape production never runs is not a scored cell. Keep the longest supported
  case as a weight-0 guard. Review exclusions against the model, hardware and
  intended workload, and cite evidence. Allocated cache capacity does not prove
  that the corresponding input length was tested.
- Pin input/output lengths, batch, concurrency and cache state per case. Measure
  prefill, TTFT, TPOT, full-request wall time and peak memory, or state why a
  metric does not apply. Keep the registered numerical gate and frozen real-input
  semantic comparisons at relevant lengths. Repeated padding alone cannot
  establish long-context semantics.
- Screening can use an `archive_only` subset. Source admission retains its
  declared guards, and final qualification covers every supported case on the
  exact candidate. Record missing cases explicitly. If the evaluator cannot
  measure the declared matrix, resolve that preparation gap before claiming
  performance across the range.
- Reproduce production state (zero state, cache present or absent) and side inputs
  (for example the real text length behind a cached K/V, not a round number).
- Time in the production execution mode: same synchronization granularity (one
  eval per layer stack, step or frame, never per operator) and same compile scope
  (if production compiles the whole step, wrap both arms in an equivalent compile).
- Inputs: real activations captured at the production call site for every cell.
  Synthetic inputs are for robustness checks only.
- A screening probe's baseline arm must be the rollback path itself, and the two
  arms must differ only in the lever. Name in the receipt which function each arm
  calls and how the installed rollback reaches it. A baseline that is merely
  *similar* hides whatever else the installed lever changes, and that difference
  surfaces as a regression only after integration.
- Measure peak device memory per case in the same probe as latency, both arms.
  Report it beside the time. A candidate that inflates peak memory pages the host,
  and an arm-blind block-invalidation rule reads its paging as `environment_unusable`
  rather than as the candidate's own regression — so the defect never reaches a verdict.

## 2. Judge correctness with a higher-precision oracle

- Oracle: the same math on the same stored weights and inputs in FP32 or float64,
  without the candidate path's roundings. Freeze it once with corpus and input hashes.
- First measure the baseline's own error against the oracle. A gate tighter than
  that error admits only bitwise-equivalent candidates.
- Budget per case: candidate error vs oracle ≤ (1 + δ) × max(incumbent error,
  stock/upstream error), δ ≈ 5% fixed in advance. Bound an aggregate norm and the
  worst row/token/step.
- Not by default: bitwise equality, an absolute tolerance below one output ULP
  (BF16 `1e-3` is bit-exact for |y| ≥ 0.25), or a relative tolerance against one
  BF16 implementation. Use them only when production requires determinism, and
  say so.
- Known answers: incumbent and stock must pass. A realistic degraded output (2×
  the incumbent's error, or a 1–2% output scaling) and a gross corruption must
  fail; otherwise the budget is vacuous or unanchored.
- Anti-caching: mutate caller inputs in place after preparation, destroy earlier
  outputs, check retained outputs survive, recheck on fresh inputs inside timing.

## 3. Prove the admission rule has power before dispatch

- Run a baseline-vs-baseline (A/A) calibration and keep the raw blocks.
- `python3 scripts/admission_power.py AA_RECEIPT.json --blocks N --effects 0,0.01,0.02`
  resamples A/A blocks and reports admission probability per true gain; the 0 row
  is the false-admission rate. Below about 80% at the target effect: add blocks,
  change the timed unit or statistic before spending candidates. `--rule all-pairs`
  shows what a minimum-type rule would do on the same data.
- Default rule (`scripts/rank_stats.py`): exact one-sided Wilcoxon signed-rank test
  on per-block log(baseline/candidate) of weighted workload time, p ≤ 0.05,
  positive Hodges-Lehmann gain; per-cell guard rejects a cell significantly slower
  (p ≤ 0.05 / cells) by more than a stated margin.
- Check the calibration rule the same way: `admission_power.py` also reports how
  often a healthy A/A run is called usable. A ±3% point band on a few blocks, or an
  arm-mean statistic with outliers, fails healthy apparatus most of the time.
- Block count by cost: if a block takes seconds, use 20–60 blocks.
- Run both arms in one process when the change is code-only (share weights, toggle
  the code path per call). Fresh processes per arm add between-process variance that
  can exceed the effect by an order of magnitude.
- Invalidate a block only by an arm-blind condition observed during it (paging past
  the `rank_stats` bounds, thermal pressure). Keep it raw, replace it up to a cap; too few valid blocks is
  `environment_unusable`, rerunnable, not a verdict.
- Baseline = current frontier (last admitted source), not a fixed old anchor. A
  new frontier needs one identical-source confirmation against the same frontier.
  Final verdicts are not redrawn; harness errors and timeouts are not verdicts.

### Compute the design's resolution before fixing the pass line

A pass line is only meaningful if the design can see the distance from it. This
is the step #525 skipped: S3 used 2 cold processes per arm, so the ratio's 95%
CI half-width was about 6.6–6.9% relative (±0.05 absolute at 0.79), while
the line was `≤ 0.80` and the measured values were 0.786/0.794 — a margin of
0.6–1.4% (0.006–0.014 absolute). The CI was 4–9× the margin, so the result was
neither a PASS nor a FAIL. Execution was not at fault; the design was. Fix this
before dispatch, not after the run.

- `c` is the per-arm process-level CV: the SD of an arm's process metric divided
  by its mean, measured from same-source A/A processes (or same-arm repeats) on
  the same host, lane and protocol. `k` is independent processes per arm.
- For a ratio of arm means, `R95 = 1.96 · sqrt(c_A²/k_A + c_B²/k_B)` is its
  95% CI half-width, in relative units; with one `c` and `k` per arm this is
  `1.96 · c · sqrt(2/k)`. A single run whose observed margin is `δ` can
  place the line outside its CI only when `δ > R95`; equivalently
  `k ≥ 2 · (1.96 · c/δ)²`. At a ratio near 0.79, 1% relative is about 0.008
  absolute. `r ≥ L` mirrors this with the lower CI bound.
- `R95` is a resolution floor, not 80% power: at `δ = R95` a true effect is
  certified about half the time. Use `admission_power.py` for the power at the
  effect the task targets, and treat `R95` as the width below which no single
  run can decide.
- `δ` is the smallest distance from the line the task must be able to certify,
  not the effect the task hopes to measure. A prediction far from the line does
  not help when the answer may land near it. If the smallest certifiable pass is
  not named in the pre-registration, the design has no resolution target.

Measured process-level CV from same-source repeats (path and run in each row):

| Design | `c` |
|---|---|
| #525 dlite 4B/M4, bf16 A/A twin, 2 cold processes, ctx512 / ctx4096 (`runs/dlite-target-w8-screen-20261118/RESULT.md` §12) | 3.5% / 3.7% |
| ASR 1.7B/M2 shared, 40 fresh processes, 10 quartets (`runs/asr-m2-aa-calibration`, aggregated in `runs/asr-noise-audit-20261117` §1.6) | 4.6% (per-quartet log SD) |
| Qwen3-0.6B/M4 text agent, 6 A/A pairs = 12 fresh processes (`runs/text-agent-s04-baseline-calibration-v2`) | 0.65% |
| MiniCPM5/M4, 4 fresh processes A/B/B/A, same-arm duplicates (`runs/minicpm-ane-prefill-mlp` stage D) | 0.78% / 0.81% |
| MiniCPM5/M4, 4 fresh processes A/B/B/A, short / long cases (`runs/minicpm-attention-live-key-view`) | 0.94–2.39% |

#525's 5.1% is the relative spread between its two bf16 processes (92.876 vs
97.605 ms), not the per-process CV; with two draws the CV is about 3.5%. Across
these 10 values the median is about 1.2% and the range 0.65–4.6%. The
cold/quantization screen (#525) and the 40-process ASR A/A are 3.5–4.6%, which
is a 6.9–9.0% 2-process resolution; #525's 6.6% is near its low end. A quiet-lane
same-process block design is a different regime: #508/#510 measured worst block/cell
0.29–0.42%; #510's 10-block 6-cell design reaches 80% power at 0.265/0.410%,
and #508's Qwen3 twin workload HL is +0.02–0.06%
(`runs/round110-m1pro-usable-audit-20261117`,
`runs/round110b-minicpm-calibration-recheck-20261117`). That is the right `c`
for same-process ABBA blocks, not for a 2-process/arm screen; mixing them
understates process variance by about an order of magnitude.

| `k` / arm | `c`=1% | `c`=2% | `c`=3.5% | `c`=5% |
|---:|---:|---:|---:|---:|
| 2 | 2.0% | 3.9% | 6.9% | 9.8% |
| 3 | 1.6% | 3.2% | 5.6% | 8.0% |
| 4 | 1.4% | 2.8% | 4.9% | 6.9% |
| 8 | 1.0% | 2.0% | 3.4% | 4.9% |

| `δ` | `c`=1% | `c`=2% | `c`=3.5% | `c`=5% |
|---:|---:|---:|---:|---:|
| 0.5% | 31 | 123 | 377 | 769 |
| 1% | 8 | 31 | 95 | 193 |
| 2% | 2 | 8 | 24 | 49 |
| 5% | 1 | 2 | 4 | 8 |
| 10% | 1 | 1 | 1 | 2 |

- If `c` is estimated from the same `k` processes rather than a prior
  calibration, replace 1.96 with `t(0.975, 2(k−1))`; at `k`=2 that is 4.30, so
  the table is optimistic.
- Correct handling when `δ ≤ R95`: add processes per arm (second table); move
  to a quieter host with no competing lane and no desktop CPU above the preflight
  bound; lower the estimator's variance without changing the workload or
  thresholds (paired same-process ABBA/BAAB blocks, fwd/rev quartets, more timed
  reps per process, a median-based metric). If none is feasible, write the limit
  into the pre-registration: "this design resolves δ ≥ X; a result within X of
  the line is not decided". Do not lower the line, widen a guard, drop cases, or
  explain the gap after the run.
- Not a relaxation. This changes no threshold, guard, α, oracle, workload or
  case set, and cannot turn a FAIL into a PASS. It adds a precondition for
  claiming PASS/FAIL: a result whose margin to the line is at or below `R95`
  is "not decided", never a pass. Registered historical verdicts are not redrawn;
  the rule applies to new pre-registrations.
- What already covers this: §3's "run both arms in one process" is qualitative
  and has no numbers. `admission_power.py` reports power and false admission
  from an A/A receipt and a chosen block count, but it does not derive the
  minimum detectable effect from process CV, check a pass-line margin, or choose
  `k`; if its blocks are within-process while the decision crosses processes, it
  reports the wrong variance. `rank_stats` `usable` tests directional bias, not
  resolution — a usable A/A can still have `c`=5%. `docs/OPERATOR-TASK-DESIGN.md`
  §6 asks for per-block noise and power, not line resolution, and delegates the
  operational form to this skill.

## 4. Run device work through one owner, and keep the loop alive

- One owner process runs every model load, check, timing and capture under the
  host's shared device locks, waiting a bounded time instead of failing, so
  concurrent agents queue. Pin harness files by hash; agents edit candidates and
  notes only. Owner probes hold the lock and must stay short; never run a slow
  CPU fallback while holding it.
- Agents pause heavy CPU work while their own job is timed.
- Every receipt records commit, branch, dirty files, runtime versions, source and
  baseline hashes. Recalibrate after each reboot; refuse candidates until a
  calibration from the current boot is usable.
- Prefer a single native loop (one agent, bounded turns, durable handoffs) to
  multi-author relays: author/backend lifecycle failures are budget, not progress.
  Launch with an explicit PATH (`/opt/homebrew/bin` first) on remote macOS hosts.

## Before dispatch

- [ ] Policy-1 matrix, exclusions and metric protocols are declared. Cells,
      weights, state, side inputs, sync unit and compile scope trace to production evidence.
- [ ] Aggregate gain and per-case regression limits are calibrated in advance.
      Every case need not accelerate, and no universal positive-gain floor applies.
- [ ] The evaluator can collect exact-candidate matrix evidence. Final reporting
      includes absolute before/after values, samples, uncertainty and all quality
      and resource verdicts, with unmeasured cases blocking applicable claims.
- [ ] Oracle frozen; baseline error vs oracle measured; budget anchored to incumbent
      and stock; known-answer and realistic negative controls behave as expected.
- [ ] Admission probability at the target effect and A/A false-admission rate recorded.
- [ ] Design resolution computed from the calibration matching its own arms (process
      CV for separate processes, block CV for same-process blocks); every
      pre-registered margin `δ` is at least `R95`, or the task states which
      differences it cannot decide.
- [ ] Each screening probe names the function its baseline arm calls, and that
      function is the installed rollback path. Both arms report peak device memory.
- [ ] One owner, bounded lock wait, pinned harness, reboot recalibration, host
      facts from `scripts/host_check.py` saved with the task.
- [ ] Every worker workspace pins this skill (and the backend reference) in its skill set.

## Files

- `references/metal.md`: Apple silicon/MLX application, host differences
  (M1 Pro, M2 Air fanless, M4), Shader Timeline binding, thermal and paging signals.
- `references/cases.md`: the incidents behind each rule, with numbers.
- `scripts/rank_stats.py`: decision rules to copy into a judge (stdlib only);
  `scripts/test_rank_stats.py` its tests.
- `scripts/admission_power.py`: power and false-admission rate from A/A receipts.
- `scripts/host_check.py`: CPU-only host facts; run first on every host and after reboot.
- Long-form rationale and the task template: `docs/OPERATOR-TASK-DESIGN.md`,
  `tasks/TEMPLATE.md` §1e.
