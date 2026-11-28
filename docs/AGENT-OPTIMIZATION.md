# Engine design: decisions, experiments and feedback

EngineTailor separates manager planning, bounded workers and deterministic
acceptance. This layer makes predictions inspectable and connects them to outcomes.
It is neither a scheduler nor an acceptance authority. An `OptimizationPlan` is
a research decision. An `ExecutionPlan` is a qualified runtime selection.

```text
target + production protocol + profile + recipe applicability
                         |
             manager compares hypotheses
                         |
          prospective experiment plan
                         |
      existing TASK -> worker -> independent verification -> integration/archive
                         |                  |
                   worker claim     controller-recorded outcome
                         \                  /
                     attributed feedback
                             |
            manager interpretation + recipe disposition
                             |
             revised hypothesis / bounded next experiment
```

## Instruction ownership

Use this division for new tasks and reviewed future template revisions. Frozen
TASKs, compiled contracts, launch manifests and historical results remain intact.

| Location | Owns | Does not own |
|---|---|---|
| `skills/enginetailor-engine-design/` | Execution/state analysis, evidence reasoning, alternative designs and deciding experiments | Device permissions, a universal kernel language, sample counts or acceptance thresholds |
| `skills/enginetailor-hillclimb/` | Experiment selection, learning from outcomes and confirmation-budget feasibility | New authorization or a second scheduler |
| `TASK.md` and compiled contract | Exact target, immutable baseline, commands, protocol, allowed stages, budgets, guardrails and intended outcome | Live PID/progress or changing best-candidate summaries |
| Repository `AGENTS.md` and role templates | Authority, role responsibilities, reading/verification and handoff behavior | Repeated task parameters or performance facts |
| Package `AGENTS.md`, optional `agent.md` | Entry pointers, applicable skills, role-specific actions and where to read current evidence | Another contract or a copy of the entire campaign history |
| Trusted status/receipts plus manager review | Current execution facts, candidate coverage, interpretation and next decision | Permission to change the frozen contract |

The task's implementation method stays open unless the user or a concrete target
constraint restricts it. Record such restrictions in that task. Do not make an
experimental MSL/CUDA/MLX preference a universal design requirement.

The following records are review conventions using existing plan fields and
`evidence_paths`. They are not additional JSON schema keys, automatic causal
validators, new evaluator actions or substitutes for the compiled contract.
The manager checks them before dispatch and interpretation. Put detailed records
in a cited evidence file only when needed; keep routine local edits small.

## Decision evidence

For claims that change the experiment choice, acceptance interpretation or
direction disposition, keep a compact table in the plan or its cited evidence:

| Claim | Kind | Source and scope | Decision and missing evidence |
|---|---|---|---|
| The concrete statement being used | `observed`, `inferred`, `conditional` or `unknown` | Artifact, exact source/case/protocol, timing boundary and observed quantity; assumptions for an inference or forecast | What it permits deciding, what it cannot establish, and the next observation that would change the choice |

`observed` means observed at the cited boundary, not independently accepted.
Mark the producer of a claim separately from its verifier. Preserve unknowns
instead of inventing a gain estimate or labeling them zero cost. Source inspection
can establish a type or ownership rule; execution, residency, traffic and timing
need evidence at their respective boundaries.

For a lifetime change, record the affected object, owner, creation, last use,
release, reuse condition, logical size and observed simultaneous residency.
Differentiate unknown last-use timing from a source-level release rule. For a
new API selection, bind the actual installed source/version and the relevant
types, geometry, precision and synchronization rules before choosing a canary.

Map plausible results to next actions in `falsifier`, `selection_reason` and
`alternatives`, or in their evidence file. A combined tile/coverage change may be
useful, but needs a separating measurement before attributing gain to either
factor. A compile failure tests reachability at that boundary; a resource abort
rejects that implementation under the guard; neither measures completed-workload
latency. Unpaired results cannot establish a calibrated noise floor, and achieved
throughput cannot by itself close a direction as hardware-limited.

When a review rejects a claim, preserve the original and cite the correction in
the next plan that uses it. Correcting a sentence is insufficient if the next
experiment still relies on the rejected threshold or causal explanation.

## Evidence stages and confirmation reserve

At task preparation, identify the intended outcome: exploratory screening,
mechanism diagnosis, acceptance confirmation or final qualification. Use the
existing `purpose` and task integration policy, with an explicit scope description.
A screening-only contract can be useful and finish without stable acceptance.
State what remains unqualified and whether confirmation is authorized separately.
This does not remove the compiled TASK's required gate/command fields. Use a
supported adapter, or identify the dispatch gap. Caller-authored native packages
use their own already-authorized pinned service contract; borrowing a table from
this guide does not make that service a registered generic gate.

Fill the stage table in `tasks/TEMPLATE.md` with the actual authorized interfaces.
CPU/source checks, device compile/correctness canaries, screening, paired
confirmation and final qualification answer different questions. An unavailable
stage is `not available`; a deliberately omitted stage has a reason and resulting
uncertainty. Do not invent a service action or bypass its owner/lock to fill a row.
Device compilation and canaries consume the task's declared budget even if they
do not produce a model output. Specify how the service accounts for them before
dispatch; a skill cannot change an active service's counter semantics.

Before implementation, check necessary source/API/recipe access and the existing
toolchain through the permitted preparation path. Record unavailable capabilities
and their effect on the plan. Do not install, widen permissions or launch device
probes merely to satisfy a checklist.

Reserve time and attempts for the declared confirmation and final protocol, not
just a request named `final`. Check the planned sample count can meet the selected
decision rule; where relevant, compute the exact test's attainable resolution.
This does not guarantee statistical power. Pin order, completion/reset boundaries,
warmup/cache policy, failure handling and optional stopping before collection.
Retesting is legal only within that declared protocol or new authorization.

Record the host-load observations available for this target, their sampling cost
and the policy for contamination. RSS/swap guards alone do not establish an idle
accelerator or stable clocks. Shared-owner exclusion does not exclude unrelated
applications. Unknown temperature, frequency or competing load stays unknown;
do not infer reboot causality from historical timing changes. Broad hashing,
builds and review work should respect the task's measurement-isolation policy.

## Current state and handoff

Use existing compact campaign/service status and terminal events first. The
manager's handoff is a concise index to authoritative artifacts, not another
ledger. Include only current decision inputs:

- Effective contract and dated amendment references, including hashes/version.
- Exact request, candidate/source identity, case and protocol identity.
- Trusted running/terminal state and artifact paths, with observation time;
  partial output and absent receipts remain explicit.
- Spent budget, remaining reserve and consumed one-time permissions, taken from
  their existing authorities. A new request name does not renew permission.
- Best observed and accepted candidates, missing coverage, unresolved claims and
  one next decision with its authorized scope.
- Decision-critical inputs the current role has read or still lacks. Cite own
  prior reading of unchanged versions where allowed; another role's ACK is not
  a substitute. Changed API/contract inputs require review of the relevant change.

Track coverage with one row per exact candidate and workload case:

| Candidate/source + protocol | Case/shape and selected path | Completion, quality, resources | Performance evidence and pairing | Admission and missing evidence |
|---|---|---|---|---|
| Exact identities | Exact input/settings identity, actual selection or unknown | Separate statuses and raw receipt references | Raw draws, named timing boundary, paired/unpaired; no number for an incomplete draw | Observed candidate vs independently accepted version; unmeasured cells stay unknown |

Do not combine the best small-case result from one commit with a wide-case result
from another as a single version's performance. Preserve the reproduction entry
and commands from initial baseline preparation, then bind results to the version
actually run. Source equivalence does not silently inherit qualification.

At a new turn, reconcile the handoff against current trusted status before acting.
If a narrative says `running` but a matching terminal receipt exists, use the
terminal receipt. If evidence binding conflicts, resolve it before another request.
Keep history in append-only events/reviews rather than copying it into each prompt.
The existing backend supplies status/receipts; this convention adds no automatic
handoff generator and does not imply every backend implements the same status API.

For a caller-authored package, use a short entry such as the following in its
`AGENTS.md`, substituting actual existing paths before freezing the package:

```markdown
Read TASK.md, its compiled contract if present, and the registered effective
amendment references. Use the named trusted status/receipt interface for current
execution facts; read the manager's current handoff for interpretation and the
next decision. Reconcile conflicts before acting. Follow the TASK's allowed
commands, ownership, isolation, counters and cutoffs.

Read the applicable design/measurement skills and relevant recipes/source for
this decision. Record the input versions and any access gap. End the bounded
action with candidate-by-case results and a concise evidence-linked handoff.
Do not treat this entry, a proposal, an ACK or a prior run as new authorization.
```

A lowercase `agent.md` is only useful when the runtime or `AGENTS.md` explicitly
points to it. It is not assumed to be automatically discovered. Native package
authors must apply these conventions during new preparation; editing a generic
repository template does not update an already frozen Humanize workspace.

## Why a sidecar

Direction contracts already bind hypothesis, falsifier, headroom and dependencies
to a task. Adding mutable forecasts there could invalidate active task hashes.
`orchestrate/campaign/experiment_planning.py` instead owns three commands:

- `record-experiment-plan`: a prediction before dispatch.
- `record-experiment-review`: an attributed interpretation after task termination.
- `experiment-feedback`: all task outcomes, forecasts, costs and interpretations.

Records live in `campaigns/<name>/planning/{plans,reviews}/<task-slug>.json`.
The CLI creates each record atomically and refuses replacement. Each record
carries a content digest. This rule prevents CLI overwrite, not deliberate edits
by a file owner. A digest is not a signature or an external history anchor.

Evidence consists of repository-relative regular files. Records store paths and
SHA256 digests, not copies of their bytes. Preserve the referenced files with
durable campaign evidence. Full feedback checks their existence and content.
It reports missing, changed, or symbolic-link evidence as invalid.

The CLI uses the campaign lock. It does not save campaign state, change budgets,
edit direction contracts, or run model commands. Keep decision artifacts on main,
outside target deliveries. The shared substrate contains the method, not experiment records.

A plan requires a running, unexpired campaign, an unused task slug, an active
direction and the current integration commit. Recording advice does not make a
task dispatchable. Existing floor, dependency, lease and task-budget checks apply.
A moved base or direction is reported as stale. Preserve the old plan and use a
new proposed task slug for a revised plan. Never backfill historical forecasts.

## Plan schema

Use actual values below. `base_commit` comes from `status --json`. Register the
direction with the existing `set-direction` command first.

```json
{
  "schema_version": 2,
  "task_path": "campaigns/example/tasks/decode-state-layout-a.md",
  "task_slug": "decode-state-layout-a",
  "direction_id": "decode-state-ownership",
  "base_commit": "EXACT_CURRENT_INTEGRATION_COMMIT",
  "purpose": "optimization",
  "hypothesis": "Retaining request-owned state removes the measured per-step copy.",
  "measurement_boundary": "HTTP client request start through terminal SSE/[DONE]/response closure",
  "state_protocol": "greedy/no_think; fresh KV; checkpoint EOS or160tokens; context2048; BF16/fusion",
  "metric_name": "equal_category_geomean_complete_answer_e2e_ms",
  "expected_gain_percent": [0.2, 1.1],
  "cost_minutes": {"worker": 30, "verification": 25},
  "falsifier": "The copy remains on the critical path, or fixed paired timing finds no stable gain.",
  "selection_reason": "Evidence isolates this copy. Graph redesign needs another diagnostic.",
  "alternatives": [{"option": "Whole-step compilation", "reason_not_selected": "State aliasing is not yet understood."}],
  "evidence_paths": ["campaigns/example/preparation/state-profile.json"]
}
```

Purposes: `optimization`, `diagnostic`, `calibration`, `qualification`, `recovery`.
These are accounting categories, not budget exemptions. A non-optimization plan
may use `expected_gain_percent: null`. A forecast is signed percent improvement
at the named boundary, not a merge threshold. Its interval may cross zero.
The illustrative values above are not measured claims.

Schema 2 adds `task_path`. The command validates and compiles that TASK without
dispatching it. The record retains its content digest and compiled contract.
Feedback compares this contract with the dispatch snapshots. Source paths can
differ, but TASK bytes and executable fields must match.

The compiled TASK supplies the metric, direction, commands, environment, workload,
and gate selection. It does not define structured timing boundaries or state
protocols. The RealQA and text-agent adapters supply those fields from their
registered protocols. For RealQA, use the exact strings shown above. For the
text-agent gate, read `agent_text_protocol.PROTOCOL` and `METRIC`; its native
response timing is different from RealQA HTTP timing.
Other gates report `unsupported` for protocol checks. They can still bind the
TASK and its metric. Schema 1 remains readable and reports `unbound_legacy`.

Costs separate worker time and the interval after worker completion. The
`verification` forecast includes queue time and verification overhead. Actual
accelerator occupancy requires separate evidence. Reserve final qualification
and recovery time. Existing caps remain enforced.

```bash
python -m enginetailor campaign record-experiment-plan --name <campaign> --path <plan.json>
# Dispatch the separately compiled TASK using the existing lifecycle.
python -m enginetailor campaign experiment-feedback --name <campaign>
```

## Phase and fusion decisions

For new experiments, apply the phase-specialization and selective-fusion rules
in [engine design](../skills/enginetailor-engine-design/SKILL.md). Use the existing
plan fields; this adds no JSON schema keys or retrospective contract changes:

| Existing field | Decision evidence to include when applicable |
|---|---|
| `hypothesis` | Affected phase and shape range; exact producer/consumer or scheduling boundary |
| `measurement_boundary` | Phase diagnostics, handoff costs and the registered end-to-end metric; distinguish TTFT/TPOT from device-only time |
| `state_protocol` | KV/layout ownership, readiness, casts and lifetimes preserved across phases or fused operations |
| `expected_gain_percent` | Net gain forecast at the named boundary after added costs, supported by cited evidence; no inference from launch count alone |
| `alternatives`, `selection_reason`, `falsifier` | Why specialization or the chosen fusion scope should beat the selected path; applicable library/graph/smaller-fusion options and evidence that would disprove it |
| `evidence_paths` | Phase profiles, removable-work estimates, resource/synchronization costs and any unknown attribution |

The terminal review compares phase and whole-workload results with that forecast.
Explain whether handoff or fusion costs consumed the expected saving. Distinguish
measurement uncertainty, an invalid implementation and a falsified mechanism;
none permits weakening a guardrail or redrawing until a favorable result appears.
Capture transferable phase/shape/boundary conditions using
[the recipe schema](../recipes/SCHEMA.md), not a new recipe for every outcome.

## Feedback and review

| Field | Meaning |
|---|---|
| `plan_binding` | Base commit and direction binding only, unchanged from schema 1 |
| `evidence_binding` | Separate plan and review file checks: `intact`, `invalid`, `absent`, or `not_checked` |
| `protocol_binding` | TASK and supported protocol checks, separate from `plan_binding` |
| `worker_metric_claim` | Worker `task_done` metric, not an independent draw |
| `verification.controller_recorded_green` | Existing controller verification outcome |
| `verification.receipt_binding` | Historical receipt hash and task/base/candidate binding, not a new test |
| `verification.metric_binding` | Supported adapter status, with a reason when numbers are unavailable |
| `verification.independent_metric` | Controller-bound RealQA or text-agent values, or null without a supported complete draw |
| `controller_recorded_merge` | Existing integration/archive disposition |
| `manager_interpretation` | Cited mechanism conclusion, optional interpreted gain, next action and recipe disposition |
| `forecast_comparison` | Comparison against that interpretation only, never performance certification |
| `independent_forecast_comparison` | Bound schema 2 forecast compared with the independent source-gain draw |
| `observed_cost` | Separate worker, post-worker, and receipt intervals with execution and measurement status |
| `cost_comparison` | Worker overrun and conditional verification overrun, in elapsed minutes |

Feedback schema 2 preserves manager interpretations when evidence becomes invalid.
It suppresses comparisons that require that evidence. `plan_binding: current`
does not imply valid evidence or a matched protocol. Compact status reports
`not_checked` internally and reads no referenced evidence, TASK snapshots, or receipts.

A mismatched schema 2 TASK suppresses forecast and cost comparisons.
An unsupported protocol can compare manager interpretations when the TASK matches.
That comparison states its TASK-only scope. Schema 1 interpretations retain their
explicit `unbound_legacy` status and cannot supply independent forecast comparisons.

Numeric adapters select the registered `enginetailor.models.mlx.gate_realqa`
or `enginetailor.models.mlx.gate_agent_text` authority and its explicit output
schema. They check the receipt, dispatch snapshots, raw stream digests and
historical tool bindings. They select one faithful record from the gate bytes
recorded by the controller and check source pairing, mode, metric and protocol.
RealQA aggregates ten quartet summaries with forty scores. Text-agent aggregates
six pair summaries with twelve scores. These readers recompute aggregates, but
do not repeat the gate's full row, answer, quality or acceptance checks.

The adapter can report a complete draw from a failed verification. A measured
gain does not turn that outcome green. Qualification and calibration use the
same candidate for both sources and have no source-gain percentage. Other gates
remain unsupported.
Worker claims and manager numbers never supply independent values.

Historical receipt binding does not require a retained worker worktree or
unchanged current tools. Numeric extraction additionally requires preserved
dispatch snapshots and raw streams. A missing stream invalidates numeric binding,
not the intact historical receipt. Protocol changes invalidate incompatible
numeric reads. No binding proves the truth of a causal interpretation.

`worker_elapsed` ends when the worker stops or collection finishes.
`post_worker_elapsed` ends at the controller verification timestamp.
`verification_elapsed` uses receipt start and end times, including lock waits.
These intervals are not accelerator occupancy. Missing timestamps remain null.

`verification_execution` distinguishes explicit pre-verification exits from a
finished process. Unknown execution remains unknown. `measurement_completion`
separately reports `complete`, `not_reached`, or `unknown`. Receipt completion
alone does not establish measurement completion. Verification cost comparison
requires a complete supported draw. An early exit is not a cheap full experiment.

Use the plan's returned `record_sha256` and the terminal task's exact candidate:

```json
{
  "schema_version": 1,
  "task_slug": "decode-state-layout-a",
  "plan_sha256": "DIGEST_RETURNED_BY_RECORD_PLAN",
  "candidate_commit": "EXACT_TERMINAL_CANDIDATE_COMMIT",
  "conclusion": "inconclusive",
  "reason": "Affected-cell timing improved, but the full request guard failed.",
  "next_action": "Measure whether reset work moved outside the affected-cell timing boundary.",
  "recipe_disposition": "Archive the outcome. No transferable mechanism was established.",
  "observed_gain_percent": null,
  "evidence_paths": ["runs/decode-state-layout-a/RESULT.md"]
}
```

Conclusions: `supported`, `falsified`, `inconclusive`, `not_tested`. A launch failure
does not falsify a performance hypothesis. Use null gain for untested mechanisms,
and null candidate only when the terminal task has no candidate. The review is
append-only through the CLI. Record later corrections in dated evidence amendments.
Do not rewrite the original prediction or interpretation.

```bash
python -m enginetailor campaign record-experiment-review --name <campaign> --path <review.json>
```

`status --manager-json` adds a bounded advisory summary: counts, stale plans and
terminal tasks awaiting interpretation. It does not rank candidates or change
`required_actions`. Corrupt advice cannot block status or revive a terminal
campaign. Old tasks without forecasts remain `unclassified_legacy`.

## Using the evidence

Use [engine design](../skills/enginetailor-engine-design/SKILL.md) for structural
alternatives and state protocols. Use [hillclimb](../skills/enginetailor-hillclimb/SKILL.md)
for sustained iteration. Both use the existing skill distribution mechanism.

Select useful expected gain or discriminating information relative to worker,
accelerator and verification cost. Explain the choice and alternatives.
Do not convert unknown headroom into an invented ranking score. Assess the optimizer
separately from the engine: accepted outcomes, all failed/invalid attempts,
prediction misses, elapsed costs and recipe transfers. Best-so-far alone hides
failures. Do not compose unpaired speedups, mix workloads or sum concurrent times.
Transfer requires a separately identified workload experiment.

Budget exhaustion remains `stopped_incomplete`. Scientific closure still requires
measured coverage/headroom and final delivery. A plan or review cannot satisfy
those requirements. Historical stages provide evidence, never authorization to
restart them.

## Adapted sources

- [pstack hillclimb](https://github.com/michael-denyer/pstack-claude/blob/bb5501ba40068aadcf3062b70376d576ef660e3f/plugins/pstack/skills/poteto-mode/playbooks/hillclimb.md): prospective hypotheses, measured keep/revert and plateau handling.
- [pstack architect](https://github.com/michael-denyer/pstack-claude/blob/bb5501ba40068aadcf3062b70376d576ef660e3f/plugins/pstack/skills/architect/SKILL.md): compare structurally different designs while keeping small changes lightweight.
- KDA task design guide (private KDA repository, not distributed): production data/protocol ABI, distinct measurement levels and complete outcome history.
- KDA ownership (private KDA repository, not distributed): judge/planner separation. Its flows live in Humanize2. This work does not evaluate that planner.

These are original adaptations, not a vendored plugin. No upstream model defaults,
external posting permissions, CUDA thresholds or judge behavior are imported.
