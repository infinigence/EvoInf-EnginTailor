---
name: enginetailor-hillclimb
description: >-
  Plan and review sustained EngineTailor optimization using prospective experiment
  forecasts, attributed performance feedback and reusable failure evidence. Use
  when selecting the next experiment, replanning a plateau, or assessing whether
  an optimization campaign is learning. Does not start or renew a campaign.
---

# Learn from each bounded experiment

Read the campaign OBJECTIVE, compact events and `status --manager-json`, then
`docs/AGENT-OPTIMIZATION.md`. Use the existing manager/worker/supervisor lifecycle.
The user authorizes a target and budget; this skill supplies no new authorization.

## Choose the next question

Use the fixed workload, quality requirements and acceptance rule. Distinguish
runtime progress (a verified faster engine) from learning progress (a mechanism
resolved) and process activity (tasks started). Keep all three visible.

Consult recipes with matching preconditions, then current profile evidence. For
each serious option, identify the actual consumer, work that can disappear, the
expected absolute saving and its uncertainty. A large API envelope is not a
recoverable-time estimate. If causality is unknown, select a bounded diagnostic
whose possible results change the next decision. Do not assign an invented
percentage to diagnostic information value.

State the result-dependent next action before spending the next trial: what
would be retained, changed, investigated or parked after success, a flat result,
a resource failure or an implementation failure? Apply only the branches relevant
to this question. Repeatedly producing another timing number without resolving a
decision is a reason to revise the experiment, not to sweep more parameters.

Compare useful expected gain and information against worker, accelerator and
independent verification cost. Explain the choice and rejected alternatives;
there is no universal numeric ranking function. Prefer an experiment that
distinguishes competing mechanisms over another unchanged trial. For changes to
ownership, schedule or whole-path structure, use `enginetailor-engine-design`.

## Freeze the prediction before dispatch

Write the plan document described in `docs/AGENT-OPTIMIZATION.md`, then:

```bash
python -m enginetailor campaign record-experiment-plan --name <campaign> --path <plan.json>
```

The record binds the proposed task slug, exact integration base and direction
snapshot. Include the measurement boundary, state protocol, falsifier, evidence,
gain interval and separate worker/verification cost estimates. A diagnostic may
have `expected_gain_percent: null`; absence of an estimate is not zero headroom.
The plan is advice. The existing TASK contract and registered gate still govern
dispatch and acceptance. If the base changes, do not claim the old prediction
covered the new experiment. Preserve it and record a distinct prospective task.

Before using measurements for acceptance or effect-based direction closure,
establish sensitivity under the target's calibration and noise protocol. An
explicitly exploratory screen may precede calibration, but remains exploratory;
neither a favorable sample nor a historical spread defines a noise threshold.
Try one causal change per trial; if changes must be coupled, name the dependency.
Use cheap canaries and affected-cell measurements as filters, then complete the
registered end-to-end protocol and independent verification. A faster isolated
kernel, a correct candidate and an accepted engine are separate outcomes.

## Read outcomes and revise the model

After the terminal event:

```bash
python -m enginetailor campaign experiment-feedback --name <campaign>
python -m enginetailor campaign record-experiment-review --name <campaign> --path <review.json>
```

Read the cited full artifacts when compact evidence cannot explain the result.
Keep `worker_metric_claim`, controller-recorded verification/merge, and
`manager_interpretation` separate. Use independent numeric fields only from a
supported adapter with complete evidence binding. Unsupported or incomplete
adapters leave those fields null; read the registered protocol's artifacts for
their actual scope. A manager's recorded number never fills that authority field
or changes source admission.

Classify the mechanism as supported, falsified, inconclusive or not tested.
Compare any measured interpretation with the original forecast and explain the
miss. Compare elapsed costs with estimates too; elapsed queue time is not device
occupancy, and concurrent task times cannot be added as wall time. Record what
to test next and why the evidence changes the choice.

Keep a candidate-by-workload coverage table with exact source and protocol
identity, selection, quality/resource status, raw performance evidence, pairing
and admission state. Separate the best observed candidate from the accepted
candidate. A shared implementation or unchanged shape branch does not transfer
another commit's measurement or qualification. Unknown cells stay visible; collect
only the cases and repeats authorized by the task.

Update an existing recipe's applicability or transfer record when appropriate.
Create a recipe only when the mechanism predicts another target or workload;
ordinary outcomes remain in the run archive. A failure becomes useful when it
changes a precondition, expected effect, or next experiment. Recipe count and
closed-direction count are not performance scores.

## Handle plateaus and budgets

Use the existing three-STOP replan rule. Revisit architecture, measurement
sensitivity, state protocol and prior near-misses; do not relax the oracle or
rerun unchanged bytes until noise happens to favor them. Multiple isolated wins
do not establish a compatible combined win; test the combined path separately.

Before dispatch, account for source work, independent verification and final
delivery reserve. Track calibration, diagnosis, source trials, qualification and
recovery separately, while honoring the campaign's actual total task/wall caps.
Check that the remaining confirmation design can satisfy its declared rule within
that reserve. For an exact statistical test, check its attainable resolution as
well as sample cost; feasibility is not a guarantee of power or success. A
screening-only task may deliberately end with a candidate and unresolved stability.
Declare that outcome up front, with confirmation deferred until authorized; do not
describe a final single observation as qualification or silently extend the task.
Changing these caps requires a prospective authorized contract; never reset
counters or extend a stopped stage through this skill.

Use the applicable campaign's documented closure criteria. Unresolved
measurement or a broken prototype is incomplete, not saturation. Report best
accepted code, every losing attempt, remaining uncertainty and reopening
evidence when budget expires.

## Sources adapted

Original EngineTailor instructions, informed by pstack-claude's
[hillclimb](https://github.com/michael-denyer/pstack-claude/blob/bb5501ba40068aadcf3062b70376d576ef660e3f/plugins/pstack/skills/poteto-mode/playbooks/hillclimb.md)
and [performance workflow](https://github.com/michael-denyer/pstack-claude/blob/bb5501ba40068aadcf3062b70376d576ef660e3f/plugins/pstack/skills/poteto-mode/playbooks/perf-issue.md),
and KDA-Internal's
[task design guide](https://github.com/qhy991/KDA-Internal/blob/e99a6ce1f0ea69101bb03904b00d39ade988e708/docs/kda-task-design-guide.md)
and [attributed feedback](https://github.com/qhy991/KDA-Internal/blob/e99a6ce1f0ea69101bb03904b00d39ade988e708/src/kda/judge/feedback.py).
These references do not install upstream workflows or replace local contracts.
