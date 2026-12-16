# Design a bounded operator or layer optimization task

Start with one measured bottleneck, then qualify its effect on the complete
target. Attention is a possible starting point, not a presumed dominant cost.
This guide adapts the KDA task-design method to EngineTailor's existing
campaign, compiled task and independent verification authorities.

Use [tasks/TEMPLATE.md](../tasks/TEMPLATE.md), especially sections 1d and 1e.
Agents get the operational form of sections 1, 3, 6 and 8 from the
[`enginetailor-measurement-design` skill](../skills/enginetailor-measurement-design/SKILL.md),
including runnable host, statistics and admission-power checks; this document is
the rationale and review record.
This is a preparation and review standard, **not a new task schema, service API
or automatic enforcement implementation**. No command called `profile`,
`canary` or `confirm` becomes available merely because it appears below.
Map each stage to an existing reviewed command; a missing adapter is a separate
infrastructure prerequisite. Do not retrofit frozen tasks or their results.

## 1. Fix the target and the observation boundary

Pin model/weight revision, hardware/topology, backend and dependency versions,
precision, batch/concurrency, shapes, input assets, generation/rollout settings,
selected runtime path, immutable dispatch commit and original output corpus.
Bind the campaign target, intake, direction and floor item through the existing
[task contract](TASK-CONTRACT.md). Use real representative inputs for model
correctness; synthetic operator cases supplement them, never replace them.

Choose and name one boundary:

| Boundary | Required evidence | What it can establish |
|---|---|---|
| Operator, e.g. SDPA after RoPE and before output projection | Actual call site, shapes/layouts, numerical oracle, complete callable timing | Local correctness and a screening gain |
| Layer/module | Producers, consumers, state changes, preparation and materialization costs | A candidate integration boundary |
| Complete target workload | Registered gate, frozen real-output comparison, primary metric and guardrails | Eligibility for independent source admission |

Record the native complete-request profile before prioritizing a local change.
Separate dispatch work, overlapping GPU spans, host gaps and request wall time.
A sampled kernel share is not automatically recoverable critical-path time.
If attribution is missing, prepare a bounded diagnostic instead of inventing
headroom. Include model loading and diagnosis in the campaign resource budget,
even when the declared steady-state timing boundary excludes them.

### Derive the measured cells from the production workload

Take shapes, lengths, call counts and state from the target's real request
corpus or generation schedule, not from a generic sweep. Cite the corpus and its
hash, and show how each cell was chosen.

- Cover where the workload spends its calls. Use representatives of request-count
  quantiles or of the generation schedule, each weighted by the share of
  production calls it stands for. Keep the longest supported case as a weight-0
  guard rather than a scored cell.
- Do not score shapes the production path never runs, such as a one-token decode
  cell for a prefill-only classifier. If one is kept, it is a weight-0 guard.
- Reproduce production state. When production starts every call from zero or
  absent state, so does the cell; synthetic nonzero state tests another contract.
- Time at the production synchronization granularity. When production evaluates
  a layer stack, a step or a frame per synchronization, the timed unit does the
  same. Synchronizing after every operator adds host and completion latency that
  production amortizes; it inflates host-side wins and hides device-side ones.
- The primary metric is the weighted sum of per-cell latency, which is the
  workload's own time. Report every cell's absolute latency beside it.

## 2. Make the production ABI reproducible

Describe each input/output/state object: shape and supported range, dtype,
device, element/byte stride units, alignment, storage/export offset, aliasing,
mutation rights, owner, preparation, reset, reuse condition and last use.
Record scalar parameters, masks, cache lengths, stream/completion semantics,
graph mode and any output lifetime beyond the next call.

Capture this evidence at the actual selected call site. Saving/loading tensors
can normalize their layout. Either retain the real live tensors or prove that
reconstruction preserves the required layout and storage semantics; matching
values and shapes alone is insufficient. A zero-copy export must fail rather
than silently copy when unsupported. Distinguish an exported byte offset from
an original allocation offset; label unavailable metadata unknown and explain
whether that blocks the proposed change.

Declare unsupported shapes/masks/state modes explicitly. Exercise applicable
tail lengths, mask types, strided inputs, changing values, input immutability,
retained outputs and numerical extremes within the declared envelope. Check a
known corrupt output is rejected. Do not broaden the implementation contract
to every attention variant just to fill a checklist.

Pin preparation/JIT/cache lifetime. Any conversion, packing, copy, allocation
or reset required on the production call must be included at its true frequency.
Candidate source can span the contract's exact allowed paths; EngineTailor does
not impose the CLEF prototype's single-file submission restriction.

## 3. Define correctness with an oracle, not one implementation's rounding

The oracle evaluates the same mathematical operation on the same weights and
inputs (quantized or BF16 values exactly as stored) at higher precision, FP32 or
float64, without the candidate path's intermediate roundings. Compute it on CPU
or cross-check it against a second device. Freeze it once with its corpus and
input hashes; never regenerate it to suit a candidate.

The error budget is relative to implementations that are already accepted. Per
case, a candidate's error against the oracle may be at most (1 + δ) times the
larger error of the incumbent and of the upstream/stock implementation. δ = 5% is
a reasonable default; record the choice before seeing candidates. Bound both an
aggregate norm and the worst single token, step or row, because an aggregate
alone averages local drift away.

- Bitwise equality with the incumbent, or an absolute tolerance below one output
  ULP, is not a default gate. In BF16 an absolute 1e-3 is already bit-exactness
  for |y| ≥ 0.25. Such a gate admits only scheduling changes and rejects every
  change of reduction order, weight packing, tiling or fusion, which are usually
  where the headroom is. Require bit-exactness only when the production contract
  needs determinism (batch invariance, replay equality), and state that reason.
- Known-answer checks: the incumbent and the stock implementation must pass.
  At least one realistic degraded output, such as twice the incumbent's error or
  a 1–2% output scaling, and one gross corruption must fail. A passing realistic
  negative means the budget is vacuous; a failing stock implementation means the
  budget is not anchored to accepted numerics.
- Cases: real inputs captured at the production call site for every cell, plus
  fresh randomized synthetic inputs (zero, tiny, large, random) on every request
  for robustness and anti-caching. Mutate the caller's input in place after
  preparation, destroy earlier outputs, and check that retained outputs survive.
- An operator budget nominates a candidate; the registered full-target gate
  still decides admission.

## 4. Prove skill and tool readiness in the worker checkout

Use the repository's canonical skills and their committed discovery projections:

| Need | Source or requirement |
|---|---|
| Boundary, ownership and hypothesis | `skills/enginetailor-engine-design/SKILL.md` |
| Evidence altitude and available target tools | `skills/enginetailor-profiling/SKILL.md` |
| Iteration and confirmation reserve | `skills/enginetailor-hillclimb/SKILL.md` |
| Registered acceptance authority | `skills/enginetailor-acceptance/SKILL.md` |
| CUDA timeline/kernel diagnostics | Applicable repository Nsight skills, actual installed tools and broker lease |
| Metal diagnostics | A pinned installed `metal-profile-report` skill or reviewed equivalent collector; explicitly record missing availability |
| Mechanism and failed-transfer retrieval | `recipes/INDEX.md`; optionally pinned Metal KernelWiki / engine-optimization-recipes installations |

Run `bash scripts/sync-skills.sh --check` in the actual dispatch checkout.
Authored skills live under `skills/`; update projections through the sync script,
not by editing their copies. Host-global installations are not proof that a
remote worker, sandbox, generated `base` or native executor can access them.
External skills need resolved paths, versions/source hashes, dependency closure,
access verification and a CPU-only command smoke receipt in that environment.
Do not commit a maintainer's absolute home-directory symlink as a portable skill.

Record three separate facts: installed, discoverable/readable by this worker,
and read/used for this decision. Startup smoke proves the first two only.
Cite consulted recipe IDs, ANTI/CONDITIONAL preconditions and corrections in
the hypothesis. Skill text and historical wins grant neither device authority
nor a new threshold. Missing optional retrieval is explicit; missing a tool
required for the declared diagnostic blocks that stage.

## 5. Put profiling under the existing owner

Before collection, fill the stage table with the exact registered command or
request schema, collector source/version, candidate commit/digest, case/input
hash, diagnostic question, owner, device lease, queue/run deadline, attempts,
memory/trace-size cap and cleanup policy. Capture **and replay** serialize with
timing on the same physical accelerator; worker slots are not device capacity.
On broker-managed CUDA hosts use `gpu-run`; on Metal use the campaign's existing
trusted executor and shared Metal lock. A missing API is not permission to
launch a profiler beside the worker or add a second scheduler.

For Metal, CPU-only doctor/help checks establish CLI availability. A supported
MLX capture can bracket a representative warmed full request or a selected
operator; label which. Preserve lazy evaluation and compilation boundaries:
adding an `mx.eval` after every operation changes the workload. `gpudebug` may
replay a `.gputrace`, so apparently read-only inspection still needs the lease.
NCU counters and IKET's CUDA instrumentation are not portable Metal APIs.

Keep raw trace/export, exact argv/environment/version/exit status, source and
input bindings, export schema/units/clock/row scope, normalized events and the
interpretation together. Report `tool_starts`, `capture_valid`, `export_parsed`
and `bottleneck_attributed` separately. Missing names, empty tables or absent
counters are unknown/failed evidence, never zero GPU cost. Preserve failed
captures. After uncertain timeout cleanup, stop device reuse until the owner
checks that job's processes/replayer; do not kill unrelated jobs.

Profiled latency cannot establish an optimization win. Re-run the original
unprofiled measurement and registered correctness protocol for acceptance.

## 6. Calibrate the apparatus and prove the rule can admit gains

Freeze native/native controls on the same inputs, state, graph and device.
Predeclare warmup, sample count, balanced/randomized pairing, aggregation,
dispersion reporting, drift rejection, directional statistic and stopping rule.
Keep raw absolute native/candidate times, pair order, medians, spread/CV and
paired outcomes per workload case. Reject invalid apparatus rather than turning
noisy data into a win or a negative mechanism result.

Bracket candidate measurement with native controls and check both control-pair
noise and shifts in native latency. Keep thermal/resource/runtime conditions
comparable. Reserve a feasible independent paired confirmation at the exact
candidate, baseline, workload and protocol before spending the search budget.
Do not add repeats until a result happens to pass; any sequential sampling must
be prospectively defined. Recalibration requires an explicit new protocol version
and fresh comparable evidence, not silent replacement of the old control.

**No universal effect-size floor.** EngineTailor permits a stable positive
`ENABLE`, including sub-1% gains, under its prospective paired rule and guardrails.
An apparatus drift tolerance is not a minimum required speedup. Do not import
CLEF's 1% floor, 5% CV cap, five pairs, or KDA's task-specific tolerances as
defaults. An optional major `WIN` bar remains distinct from source admission.

### Prove the admission rule can admit the gains you are looking for

Before dispatch, estimate per-block noise from a native/native run, or from the
nearest comparable receipts, and compute the rule's admission probability for a
true gain at the smallest effect the task targets. Use an exact calculation or
resample the A/A residuals. Record that number next to the A/A false-admission
rate. If the probability at the target effect is below about 80%, change the
sample count, timed unit or statistic before spending any candidate on the rule.

- Use one directional rank or permutation statistic on the weighted workload
  aggregate, for example an exact one-sided Wilcoxon signed-rank test on per-block
  log(baseline/candidate) with the Hodges-Lehmann effect. Do not default to
  minimum-type rules: "every pair faster", "every cell significant"
  (intersection-union across cells) and "all blocks positive in two runs" have
  very low power at realistic noise, and one noisy cell or block vetoes every
  real gain.
- Guard cells separately. Reject a candidate that makes any cell significantly
  slower by more than a stated margin, at the significance level divided by the
  number of cells. A guard does not require every cell to improve.
- Size by cost. When a block takes seconds, run tens of blocks. A small sample
  count is a budget choice and must appear in the power estimate.
- Invalidate a block only by an arm-blind condition observed during that block,
  such as memory paging or thermal throttling. Keep it in the raw record and
  replace it up to a stated cap. Too few valid blocks is `environment_unusable`,
  not a verdict, and may be rerun.
- Compare each candidate with the current frontier (the last admitted source),
  not a fixed historical anchor. Keep the correctness oracle independent of the
  frontier. One-sided α ≈ 0.05 per run plus an identical-source confirmation
  against the same frontier keeps cumulative false frontier moves low.
- Final verdicts are not redrawn for the same source against the same frontier.
  Harness errors, timeouts and unusable environments are not verdicts.

On a shared host where several agents work at once, one owner runs all device
jobs and waits a bounded time for the shared device lock instead of failing.
Agents pause heavy CPU work while their own job runs; this is noise that
memory-based invalidation cannot see. Record runtime versions, commit, branch and
dirty files in every receipt.

## 7. Keep iteration inside the campaign lifecycle

The manager owns direction selection and repeated task dispatch. A worker runs
its bounded contract; the supervisor independently verifies and integrates.
A task may permit several local candidates within its cap, but cannot spawn
the next task or renew the campaign. Native/Humanize packages use their pinned
external service contract; this guide does not convert them into compiled tasks
or imply that either executor implements the other's endpoints.

For each trial retain: stable request ID, hypothesis/falsifier, exact parent and
candidate commit, input/oracle/protocol hashes, stage, raw artifact paths,
terminal status, consumed attempts and remaining budget. Preserve failures and
aborts. Bind confirmation to the successful exact-source screening receipt;
changing source or cases invalidates that chain. Reconcile authoritative receipts
on resume, reuse completed work and investigate incomplete attempts before retry.
Changing agent/model/session cannot reset counters, source cutoff or hard end.

The manager's evidence table distinguishes invalid, incorrect, inconclusive,
locally promising, independently qualified, dominated and conditional candidates.
A per-case Pareto set can guide selection, but is an advisory record, not a new
compiler verdict or an automatic runtime switch. Preserve the qualified incumbent
and required rollback; local winners remain pending full-target acceptance.
Compare the proposed result against the incumbent while retaining the immutable
original correctness corpus and dispatch-time comparison contract.

Use the registered complete-workload gate and real-output semantic review before
independent integration. Final target qualification and publication follow the
[target lifecycle](TARGET-LIFECYCLE.md). Archive rejected diffs/evidence and
transferable recipe lessons; do not accumulate every trial as maintained runtime
source. Exhausted budget means incomplete/STOP, not scientific saturation.

## 8. Metal and MLX application

This section applies sections 1–6 to Apple silicon. Lazy evaluation and
allocator counters are covered in the [MLX/Metal runbook](https://github.com/infinigence/EvoInf-EnginTailor/blob/main/docs/MLX-METAL.md), and
trace collection in [`metal-profile-report`](https://github.com/infinigence/EvoInf-EnginTailor/blob/main/skills/metal-profile-report/SKILL.md).

- **Device owner.** Model loads, timing, breakdowns and captures all run through
  the task's owner, serialized on the one GPU. The owner acquires every Metal
  lock that other campaigns on the host use, in a fixed order and waiting with a
  bound: the common `~/.cache/enginetailor/metal-measure.lock`, plus
  `/tmp/enginetailor-metal.lock`. `orchestrate/lock_run.py` holds a
  set of locks in a consistent order.
- **Timed unit.** Use one `mx.eval` per production unit, such as a forward
  through the layer stack, a decode step or a frame. Never evaluate per operation
  inside the unit. Warm every timed shape and compiled signature first; tracing,
  compilation and pipeline creation belong to warm-up.
- **Inputs.** Capture real inputs at the MLX call site with dtype and layout
  intact; storing BF16 as raw `uint16` bits keeps values exact through NumPy and
  safetensors. Between calls replace values in place (`x[:] = new`), so a prepared
  callable that captured the array must read the current values.
- **Oracle.** Upcast BF16 exactly to float64 in NumPy, or use MLX CPU FP32 checked
  against GPU FP32 on the same inputs. Convert weights once per evaluator process.
- **Unified memory and paging.** Read `vm_stat` swap-outs and `vm.swapusage` used
  before and after every block, and invalidate a block with any swap-out or swap
  growth. Do not count swap-ins: idle desktop processes, including the agent
  itself, page back in continuously. Keep a looser runaway guard that stops a job
  separate from block invalidation; loading a model can push other apps' pages to
  swap by more than 1 GiB.
- **Memory guard.** After `gc.collect()`, measure `mx.get_active_memory()` growth
  from preparing and warming the baseline, then the candidate, and compare the two
  so first-use allocations are not charged to the candidate. When the
  representation forbids persistent decoded weights, this guard enforces it.
- **Attribution without counters.** Time each stage of the real path alone,
  synchronized, at each cell, and require the composed stages to reproduce the
  block output bitwise. Report TFLOP/s for matrix stages and GB/s for
  weight-streaming stages against measured device peaks. Stage times exclude
  overlap, so they locate cost rather than prove what overlap could recover. For
  weight-streaming decode operators, weight bytes divided by measured DRAM
  bandwidth bounds device time and exposes the host/synchronization share.
- **Shader Timeline.** Bind a task-local template to the current GPU before each
  capture: `shaderprofiler` on and `counterdeviceinternal` set to the
  AGXAccelerator registry ID read with `ioreg` at that moment (it changes across
  boots). Launch the probe fresh so pipeline registration is recorded. On M4 with
  macOS 27.0.1 and Xcode 27.0 this yields thousands of named rows. On an M1 Pro
  with the same versions the counter service returned no shader rows, raw samples
  or counter info even when correctly enabled; treat that as unavailable and use
  the stage breakdown instead of recapturing. See the
  [shader timeline reference](https://github.com/infinigence/EvoInf-EnginTailor/blob/main/skills/metal-profile-report/references/shader-timeline.md).
- **Numerics.** Dequantize-then-dense versus native quantized matmul, and native
  SiLU versus FP32 SiLU, differ by a few ULP. Both fit a budget anchored to
  accepted implementations; neither passes a bit-exact gate.

The skill's `scripts/` hold the reusable pieces (rank statistics, admission
power, host facts). Full reference harnesses (owner, evaluator, breakdown, trace
template and report) are under `control/` on branch
`task/clef-prefill-harness-20261014`. Reuse their structure; re-derive cells,
weights and oracle for each target.

## 9. Review before dispatch

- [ ] Boundary, actual call site, original corpus and recoverable-cost evidence pinned.
- [ ] Cells, weights and state derived from the production corpus or schedule; the
      timed unit matches production synchronization; unused shapes are weight-0 guards.
- [ ] Live layout/state/lifetime evidence and correctness/negative controls specified.
- [ ] Higher-precision oracle frozen; budget relative to incumbent and stock with an
      aggregate and a worst-row bound; stock passes and a realistic degraded output fails.
- [ ] Admission probability at the target effect computed from A/A noise (about 80% or
      more), with the A/A false-admission rate; no minimum-type default rule.
- [ ] Required skills visible in the worker; tool smoke and limitations recorded.
- [ ] Every diagnostic stage maps to a real authorized API, lease, cap and cleanup rule.
- [ ] Native/native calibration, drift rule and feasible independent confirmation fixed.
- [ ] Trial IDs, failure accounting, incumbent/rollback and resume behavior explicit.
- [ ] Full-target numerical/semantic/performance authority remains unchanged.
- [ ] Strict task compilation passes; no new prose field is claimed to be enforced.

KDA source: task design guide at e99a6ce1 (private KDA repository, not distributed).
The transferable parts are production ABI, evidence stages, noise controls and
source-bound iteration. EngineTailor's E2E authority, stable-gain policy, campaign
roles and backend-specific execution remain authoritative.

Sections 1, 3 and 6 record two 2026-10-14 reviews. In the Clef Flash9B block0
task on M1 Pro, a max_abs ≤ 1e-3 gate against a frozen BF16 output (bit-exact
in practice), T=1/128 cells for a prefill-only classifier and an every-cell rule
left only scheduling variants: six candidates in 12 hours, none admitted. In the
replacement harness the stock Q4 MLP served as the known-answer check: it passed,
bitwise equal to the per-call path, and measured 13.5% slower. In the
Qwen3-TTS Code Predictor MLP task on M4, a BF16-exact gate plus "all 7 blocks
faster for both shapes, twice" admitted a true 5% gain with about 6% probability
at measured noise, weighted M=1 and M=2 equally against a 14:1 schedule, and
synchronized each call. Under the replacement protocol a candidate that rule had
rejected was admitted at +0.8% (p = 0.03) while the A/A run gave p = 0.49.
