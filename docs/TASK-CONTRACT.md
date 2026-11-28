# Agent task contract

`TASK.md` serves two readers:

- Front matter is the exact, machine-readable execution contract.
- Markdown explains the evidence, candidate menu, and engineering context.

This separation prevents a worker from silently benchmarking a default workload
that differs from the workload named in prose.

## Validate before dispatch

```bash
python -m orchestrate.task_contract tasks/<slug>.md --strict
```

New tasks are validated in strict mode before dispatch. `orchestrate/spawn.sh`
also compiles the contract before creating a worktree or tmux session, while
retaining an explicit compatibility path for historical prose tasks. It writes
the compiled contract to `.task-contract.json` in the worker worktree. The
worker must read that file before `TASK.md`; archives retain both.
`orchestrate/verify.sh` recomputes the brief and checks its source hash before
running the oracle guard, catching task drift or stale generated JSON.
`RESULT.md` may report the gate fields but cannot override the dispatch-time
gate module, precision, FP8 baseline attribute, environment, or argv.

## Version 2

Start new tasks from `tasks/TEMPLATE.md`. For operator/layer work, also use the
[preparation standard](OPERATOR-TASK-DESIGN.md) and template section 1e. Those
review records do not add compiler fields, service actions or acceptance authority.
These fields are required:

| Field | Meaning |
|---|---|
| `task_contract_version` | Must be `2`. Unknown versions fail closed. |
| `change_class` | `candidate`, `measurement`, or `protected_infrastructure`. |
| `source_change_paths` | Exact repository-relative paths the task intends to change. |
| `integration_policy` | `automated`, `archive_only`, or `owner_review`, consistent with the change class. |
| `model`, `hardware`, `workload` | The fixed optimization target. |
| `accelerator_count` | Positive physical-accelerator count. Defaults to `1` for compatibility; multi-accelerator tasks must declare it explicitly. |
| `primary_metric` | The one headline metric used for the verdict. |
| `metric_direction` | `lower` for latency/cost; `higher` for throughput. |
| `benchmark_command` | The complete L1 command, including every workload-defining argument. |
| `benchmark_repeats` | Positive integer; aggregation semantics belong to the command. |
| `win_bar` | Explicit acceptance rule: a stable paired positive-gain anchor for engineering `ENABLE`, or a numeric/external SLA for major `WIN`; `>=5%` is optional, not an integration minimum. |
| `headroom_citation` | Calibrated evidence that the task has recoverable share. |
| `budget_limit` | Wall-clock/candidate cap; the worker may not self-extend. |
| `gate_module` | Registered `enginetailor.models.qwen3.gate*` acceptance module. |
| `gate_command` | Complete acceptance command, including shape arguments and FP8 environment/attribute. |
| `precision` | `bf16` or `fp8`. |

FP8 also requires `fp8_baseline_attr`. Recommended fields are
`guardrail_command`, `noise_budget`, `cell`, and `metric_level`.

Version 2 adds mutation intent to the original execution contract. Candidate
tasks name at least one non-protected source path. Measurement tasks declare no
source paths and use `archive_only`. Protected-infrastructure work uses
`owner_review`. These declarations make ownership visible; the oracle guard
remains authoritative and cannot be bypassed by declaring a path. Worker
handoff and pre-integration checks compare the final committed diff with this
exact path list. An undeclared changed path is rejected; a measurement task
must have no committed source diff and may keep HEAD at its dispatch base.

Campaign dispatch adds lifecycle/direction/coverage fields and, for ecosystem
policy v1, one runtime-neutral discovery binding:

| Field | Campaign meaning |
|---|---|
| `lifecycle_policy_version` | Must equal `1` for a target-lifecycle campaign. |
| `target_id` | Must exactly equal the campaign's stable target identity. |
| `floor_item` | One exact checklist id from the current phase (`0.2`, `1.3`, `4.1`, …). Earlier phases must already have `record-floor` evidence. |
| `recipe_ids` | Comma-separated ids that exist both as `recipes/<id>.md` and in `recipes/INDEX.md`. |
| `direction_id` | A `set-direction` record in `todo` or `in_progress`; parked/abandoned/done directions cannot dispatch. |
| `direction_policy_version` | Must equal the campaign's direction policy. |
| `ecosystem_policy_version` | Must equal `1` for new campaigns. |
| `optimization_intake_path` | Exact repository-relative canonical intake JSON registered on the campaign. |
| `optimization_intake_sha256` | Exact lowercase SHA-256 registered on the campaign. |
| `ecosystem_candidate_ids` | Comma-separated candidates admitted by that intake and selected for this task, or explicit `none`. |

The compiled contract carries direction/ecosystem fields under `policy` and
the target binding under `lifecycle`. Its `target.accelerator_count` is also
the authoritative atomic lease width: dispatch must reserve that many physical
accelerators, export the complete ordered `CUDA_VISIBLE_DEVICES` set, and
independent verification must reacquire the same set. Campaign dispatch compares both the
human front matter and compiled lifecycle object with campaign state before it
pins a worker base. Campaign RESULT handoff must classify the exact recipe set
in `recipe_outcomes` as `HELD`, `DID_NOT_HOLD`, or `NOT_APPLICABLE`.
Task compilation revalidates every snapshot/review artifact nested in the
intake and embeds admitted candidate metadata. Dispatch then compares the task
path/hash with campaign state. This applies equally to SGLang, native CUDA,
MLX/Metal, and other adapters; see
[ECOSYSTEM-INTAKE.md](ECOSYSTEM-INTAKE.md).

Lifecycle-v1 dispatch additionally resolves the campaign integration ref once
and records its full commit as the task `base_commit`. `spawn.sh` creates the
task ref at that exact commit and refuses to reuse a worktree whose
`.task-base` differs. The symbolic campaign ref is provenance, not permission
to absorb later sibling merges. See [TARGET-LIFECYCLE.md](TARGET-LIFECYCLE.md).

Commands are stored as single quoted front-matter values. The compiler emits
the original shell command, leading environment assignments, and executable
`argv` separately for agents and future process runners. It does not execute
the benchmark. The gate must be a direct `python -m <gate_module> ...`
invocation. Independent verification executes that compiled argv and
environment without a shell (substituting only the provider interpreter pinned
into `verify_env` at dispatch), so shape and workload arguments are not lost; the negative
control is derived only by appending `--negative-control`. Gate modules and
their accepted flags/precisions are owner-registered in
`orchestrate/gate_registry.py`; bootstrap and retired ablation gates are not
eligible. A zero exit is insufficient: the faithful run must emit exactly one
`GATE PASS` verdict and the derived control exactly one `CONTROL PASS` verdict.
Ambient `ENGINETAILOR_*` candidate knobs are removed unless the dispatch or contract
pins them, and each gate process has a bounded timeout.

## Compatibility

Historical prose-only tasks are compiled in `legacy` mode. Dispatch remains
allowed, but `.task-contract.json` records warnings for information that could
not be inferred, such as metric direction or the exact benchmark command.

Use strict mode when authoring or reviewing new work:

```bash
python -m orchestrate.task_contract tasks/<slug>.md --strict --print-json
```

Unfilled `{{placeholders}}`, ambiguous gate modules, malformed explicit
precision, and broken versioned contracts always fail before dispatch.

## Contract invariant

For a v2 task, workload-defining benchmark arguments live in
`benchmark_command`, not only in prose. If the command and prose disagree, the
front matter and compiled `.task-contract.json` are authoritative; fix the task
before spending GPU budget.

Version 1 remains readable for archived experiments. It contains the target,
benchmark, budget, and gate fields above but not the three mutation-intent
fields introduced by version 2. Do not use v1 for new work.
