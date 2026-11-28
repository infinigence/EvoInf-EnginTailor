---
name: enginetailor-measurement-design
description: >-
  Design or review how an operator, layer or kernel optimization task measures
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
candidate. Full-target admission is still decided by the registered gate
(`enginetailor-acceptance`); this skill governs the operator/layer evidence that
nominates candidates.

| Symptom in a stalled campaign | Usual cause | Part |
|---|---|---|
| Every accepted candidate is bitwise equal to the baseline | Gate tighter than the baseline's own error vs exact math (bit-exactness in disguise) | 2 |
| Only scheduling/compile tweaks are ever proposed | Same: numerics changes cannot pass | 2 |
| Medians favour the candidate but "not stable" | Minimum-type rule (every pair/cell/run must win) without power | 3 |
| One shape always fails while others pass | Cell the workload never runs, or a noisy cell with equal weight and a veto | 1, 3 |
| Local win vanishes end to end | Timed unit or execution mode differs from production (eager vs compiled, per-op sync) | 1 |

## 1. Derive cells and the timed unit from production

- Take shapes, lengths, call counts and state from the real request corpus or the
  generation schedule (cite path and hash). Pick representatives (for example the
  request nearest each request-count quartile mean, or each schedule step type)
  and weight each by the share of production calls it represents.
- The primary metric is `sum(weight × cell latency)`. Report every cell's absolute
  latency and CV next to it.
- A shape production never runs is not a scored cell. Keep the longest supported
  case as a weight-0 guard.
- Reproduce production state (zero state, cache present or absent) and side inputs
  (for example the real text length behind a cached K/V, not a round number).
- Time in the production execution mode: same synchronization granularity (one
  eval per layer stack, step or frame, never per operator) and same compile scope
  (if production compiles the whole step, wrap both arms in an equivalent compile).
- Inputs: real activations captured at the production call site for every cell.
  Synthetic inputs are for robustness checks only.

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
- Invalidate a block only by an arm-blind condition observed during it (swap-outs,
  thermal pressure). Keep it raw, replace it up to a cap; too few valid blocks is
  `environment_unusable`, rerunnable, not a verdict.
- Baseline = current frontier (last admitted source), not a fixed old anchor. A
  new frontier needs one identical-source confirmation against the same frontier.
  Final verdicts are not redrawn; harness errors and timeouts are not verdicts.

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

- [ ] Cells, weights, state, side inputs, sync unit and compile scope trace to production evidence.
- [ ] Oracle frozen; baseline error vs oracle measured; budget anchored to incumbent
      and stock; known-answer and realistic negative controls behave as expected.
- [ ] Admission probability at the target effect and A/A false-admission rate recorded.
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
