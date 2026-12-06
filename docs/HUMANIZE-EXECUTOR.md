# Native Humanize task packages

Issue: #99

The optional executor runs one pinned Humanize flow in a prepared workspace.
EngineTailor provides the mechanism, not the workflow: the manager picks or writes
the flow for each task and binds its roles to members of the agent pool.

- `--flow` takes a builtin flow at the pin (`ralph_loop`, `continue_loop`,
  `stateful_ralph`, `goal`, `flame_chase`, `rlar`) or a workspace-relative `.py`
  package flow the manager wrote for this task.
- `--agents role=member[,role=member]` binds each flow role to a pool member.
  Without it, a builtin role binds to the profile role of the same name, and
  otherwise to the profile `worker`.
- One host, `orchestrate.campaign.hmz_host`, runs every flow with the same
  deadline, closure marker, role health, protected-input and cleanup rules.

The executor supports standalone packages and explicit governed dispatch.
Do not start a standalone executor beside a governed worker on the same target.

A package contains `AGENTS.md`, `TASK.md`, `tests/`, candidate source and references
to trusted EngineTailor evaluation services. Task instructions define the model,
hardware, benchmark protocol, per-round request cap and submission interface.
The agent edits candidate code; the trusted service owns correctness, performance
acceptance, counters, immutable baseline and publication. A returned Humanize run
is never a gate PASS or a source promotion.

When authoring a new package, use the
[instruction ownership and handoff conventions](AGENT-OPTIMIZATION.md#instruction-ownership).
Keep target-specific commands, allowed evidence stages, counters and confirmation
reserve in `TASK.md`; keep `AGENTS.md` short and point it to the effective contract,
applicable skills and trusted current status. An optional lowercase `agent.md`
must be explicitly referenced; it is not an automatic instruction entry.
Provide decision-critical pinned source/API inputs through the existing allowed
access path before implementation. Do not encode current PIDs, progress or copies
of old handoffs into frozen instructions.

`hmz_executor` consumes caller-authored instructions; it does not regenerate them
from `tasks/TEMPLATE.md`. Likewise, the native flame runtime appends its turn
contract to the supplied task. Repository template improvements apply to future
packages, not to the hashes, permissions or clocks of existing packages. These
documentation conventions add no GPU action or automatic confirmation run.

Use Python 3.12 and install the reviewed upstream revision in an isolated environment:

```sh
uv venv --python 3.12 /path/to/hmz-env
uv pip install --python /path/to/hmz-env/bin/python \
  'hmz @ git+https://github.com/humanfia/humanize@e70fdb1242ffc4ed6bf049644456e5b6712287c9'
python -m orchestrate.campaign.hmz_executor prepare \
  --workspace /path/to/package --python /path/to/hmz-env/bin/python \
  --hours 12 --flow ralph_loop --agents agent=kimi
python -m orchestrate.campaign.hmz_executor start --workspace /path/to/package
```

Without a profile, bind explicit specs instead (`--agents agent=codex/gpt-6-astra:xhigh`,
or `--agent` for a single-role builtin flow).

Preparation hashes instructions, tests and any package flow, and fingerprints the
installed Humanize source. It also asks the pinned SDK to construct the run without
starting it, so an unknown flow or an undeclared role is refused before any budget
starts. Without a campaign clock, preparation does not start the budget and the
first start fixes an absolute deadline.
The host runs detached and saves logs, execution receipts and its exact Humanize
epic under `.enginetailor-hmz/`. An execution lock prevents concurrent hosts.

The shared driver supports Codex and Claude with explicit `workspace-write`
permissions and service tier `default`. Codex also uses approval policy `never`.
The pinned SDK otherwise settles writable flow roles to `bypass`. The local
`bounded_agent()` driver binds these settings at each session's construction,
preserving the SDK's filesystem fence. An approval hook declines unexpected command,
file-change and permission-expansion requests. Unsupported backends fail;
automatic account/model fallback is disabled because it would discard that
hook. No installed SDK or user configuration is changed. If the host cannot
enforce the fence, the run fails instead of relaxing permissions.

```sh
python -m orchestrate.campaign.hmz_executor status --workspace /path/to/package
python -m orchestrate.campaign.hmz_executor stop --workspace /path/to/package
python -m orchestrate.campaign.hmz_executor resume --workspace /path/to/package
```

Resume checks the original package and environment, uses the exact prior epic,
and retains the original deadline. Humanize resumes flow state in a fresh agent
conversation; it does not recover the old conversation. Existing request ledgers
belong to the evaluation service and must not be reset. Authentication failures
remain visible in receipts and are not retried indefinitely.

Health requires a live host and observed agent activity for some bound role. It
does not prove useful progress or correct experimental results. A flow that returns
on its own, or whose cost cap ends it, is recorded as `returned`, never as a pass.
The builtin `goal` flow needs a harness with its own goal command and is not
resumable. EngineTailor's earlier custom resumable Codex Goal flow was retired. Scripted SDK tests prove flow wiring
and exact resume only; authenticated lifecycle and target runs remain separate
validation evidence. A task with no executor field retains native spawn.

## The agent pool

`ENGINETAILOR_AGENT_PROFILE` names a private schema-1 JSON file. Its `agents` are a
pool. Each member has a backend, a model and an effort, plus optional `env_file`,
`config_dir` and `subagents`. Models may carry one gateway namespace, as in
`provider-a/model-a`. `roles` must name `manager` and `worker`, and may name any
other default role.

```json
{
  "schema_version": 1,
  "agents": {
    "opus":  {"backend": "claude", "model": "gateway-a/claude-opus-5-5", "effort": "xhigh",
              "env_file": "/abs/gateway.env"},
    "kimi":  {"backend": "claude", "model": "provider-a/model-a", "effort": "xhigh",
              "env_file": "/abs/gateway.env", "subagents": {"haiku": "helper", "sonnet": "flash"}},
    "flash": {"backend": "claude", "model": "provider-a/fast-model", "effort": "xhigh",
              "env_file": "/abs/gateway.env"},
    "helper": {"backend": "claude", "model": "provider-b/helper-flash", "effort": "",
               "env_file": "/abs/gateway.env"}
  },
  "roles": {"manager": "opus", "worker": "kimi"}
}
```

- **Subagents.** A Claude worker may start subagents inside its own turn.
  - `subagents` maps the CLI's model aliases (`opus`, `sonnet`, `haiku`, `small_fast`) to other pool members, by setting `ANTHROPIC_DEFAULT_*_MODEL` in that member's environment. A worker that asks for a `haiku` subagent therefore gets `helper`.
  - A subagent runs inside its parent's CLI, sandbox and fence. Its target must therefore be a Claude member with the same `env_file` (the same gateway).
  - The model the worker picks for each subagent is the worker's own decision.
- **Credentials.** Every bound role carries only its own member's environment. With a profile, a role can be bound only to a pool member, never to a bare spec, so no worker inherits the manager's credentials.
- **Receipts.** Receipts and manifests record backend, model, effort, subagent models and environment-key names; never values or paths of environment files.
- **Pinning.** Start and resume reject a member whose identity changed after preparation.

### agy through a gateway settings file

An `agy` member can address models that exist only in a local gateway catalog.
Those models are declared in an agy settings file, and agy refuses to start
without it: with no settings file it runs the eligibility check first and exits
when the account is not eligible in its location. Export
`ENGINETAILOR_AGY_SETTINGS` with the absolute path of that file before starting
the campaign. The manager and the worker launch then append
`--settings <path>` to every `agy` command, and the path is forwarded through
the campaign loop and the manager session.

An environment-file-only route exists in agy (`AGY_LLM_GATEWAY_*`), but a model
reached that way is sent OpenAI-style tool declarations. A catalog model in the
settings file is sent native tool declarations instead, so the settings file is
the route that survives tool-heavy turns.

## Manager-built flows

The manager decides per task how work is organized: which flow, how many roles,
and which pool model takes each. A package flow is an ordinary Humanize flow file
that declares its roles (optional ones with `NotRequired`); hmz refuses any role it
does not declare.

```python
from typing import NotRequired
from hmz.flows import Agent, AgentCollection, EnvCollection, FlowContext, FlowParams, LocalEnv, flow

class Agents(AgentCollection):
    profiler: Agent
    builder: Agent
    reviewer: NotRequired[Agent]

class Envs(EnvCollection):
    workspace: LocalEnv

@flow(agents=Agents, envs=Envs, params=FlowParams, resumable=True)
async def profile_then_build(task: str, *, agents: Agents, envs: Envs, params: FlowParams, ctx: FlowContext) -> None:
    ...
```

```sh
python -m orchestrate.campaign.hmz_executor prepare --workspace /path/to/package \
  --python /path/to/hmz-env/bin/python --hours 8 \
  --flow flows/profile_then_build.py --agents profiler=flash,builder=kimi,reviewer=helper \
  --protect /abs/trusted/e2e_bench.py --protect /abs/trusted/e2e-baseline.json --max-cost 40
```

These boundaries are fixed whatever flow is chosen:

- **Frozen flow.** The flow file is hashed with the other package inputs. It runs inside the trusted host process, so only the manager writes it, and it must not be a writable source path.
- **Protected trusted inputs.** `--protect` takes absolute files the run must leave byte-identical, such as the trusted evaluator and the stored baseline. Keep them outside the worker-writable scope.
  - Start refuses changed files.
  - The host re-hashes them, with the package inputs and its own plan, every second, and stops a run that changes one.
  - The controller, not an agent, runs the registered gate and the E2E acceptance bench.
- **Cost cap.** `--max-cost` becomes Humanize `budget.cost` for the whole run, next to the absolute deadline.
- **Device time.** `ENGINETAILOR_ACCELERATOR_LOCK` is recorded at preparation and written into the turn contract. Every timed command runs as `python orchestrate/lock_run.py --lock <lock> -- <command>`, so parallel roles and subagents serialize on the one GPU. Governed dispatch additionally holds the target's session lease, or uses the measurement queue.
- **Turn contract.** The host appends it to every task.
  - Each turn does one bounded action and records its evidence and handoff.
  - Subagents must finish inside the turn.
  - No background agent or process may outlive the turn.

## Governed workers

A new v2 or v3 TASK can select `worker_executor: hmz`, with the manager's choices
as front matter:

```yaml
worker_executor: hmz
hmz_flow: tasks/flows/profile_then_build.py   # or a builtin name, e.g. rlar
hmz_agents: "profiler=flash, builder=kimi, reviewer=helper"
hmz_max_cost: 40
hmz_protect: "/abs/trusted/e2e_bench.py,/abs/trusted/e2e-baseline.json"
```

The compiler rejects `hmz_*` fields under any other executor. It also rejects a
package flow inside `source_change_paths`, and a package flow without `hmz_agents`.
The fixed `worker_executor: hmz_ralph_loop` and `hmz_flame_chase` remain for
existing tasks. The field is optional and defaults to `spawn`; v3 still requires
its complete quantization contract. Declare `worker_wall_minutes`
to pin the task's wall budget. Without it, the host uses the existing worker
timeout, capped by the campaign end and candidate source cutoff.

Dispatch uses the same `spawn.sh` worktree preparation, physical lease, locks and
`enginetailor-<slug>` tmux session. Set `ENGINETAILOR_HMZ_PYTHON` to the already
prepared Python 3.12 SDK interpreter when it differs from `ENGINETAILOR_PYTHON`,
which remains the target verification interpreter. No package is installed at
dispatch. The host receives the shared worker directive and reads the compiled
contract before TASK.md. Recipes, direction coverage and independent verification
follow the existing campaign path.

Role bindings come from the contract, or from the default rule above. Two
consecutive sessions with zero tool calls from any bound role stop that execution
with `role_unhealthy:<role>`, even when other roles use tools.

The controller owns the host until its descendants have stopped. Evidence lives
under `runs/<slug>/humanize/`. At exit, the finalizer preserves a valid worker
draft and its commits, or writes a truthful inconclusive STOP with gate `n/a`.
It runs `worker_handoff` and emits `TASK-DONE` only after a valid handoff.
An inconclusive STOP can finish only with unchanged, clean source and completed
cleanup. It leaves recipes unassessed and parks the direction for a new bounded
task. Changed source without a valid conclusion remains blocked. This approved
archive-only exception cannot promote source or close the scientific frontier.
The supervisor still runs the registered gate independently.

For a target that explicitly selects queue-mediated device access, the Humanize
author holds no session device lock. Its model/device commands use the same
[measurement queue](MEASUREMENT-QUEUE.md) as native workers. This changes device
ownership, while executor deadlines, role health and deterministic handoff stay
the same.

## Independent image review

Run an image reviewer as a separate bounded `chat` run. The native `hmz exec -a`
syntax only selects a harness, model and effort at this pin; it does not carry
these permission settings. Use the trusted adapter rather than a bare `hmz exec`:

```sh
/path/to/hmz-env/bin/python -m orchestrate.hmz_image_review \
  --evidence /absolute/path/to/candidate-evidence \
  --worktree /absolute/path/to/candidate-worktree \
  --deadline 1791722594 --python /path/to/hmz-env/bin/python
```

The deadline is the existing campaign's Unix hard end, not a new review budget.
The adapter prepares the review workspace and prompt, then uses this SDK entry:

```python
from datetime import timedelta
import time
from hmz.sdk import Hmz
from orchestrate.campaign.hmz_runtime import bounded_agent

remaining = deadline - time.time()
if remaining <= 0:
    raise ValueError("campaign deadline expired")
run = Hmz(review_workspace).run(
    "chat", review_prompt,
    agents={"assistant": bounded_agent("codex/gpt-6-astra:xhigh")},
    budget={"duration": timedelta(seconds=remaining), "graceful": False},
)
```

The host starts and supervises this run under the same absolute deadline.
The reviewer must inspect the complete original/candidate image pairs and
produce candidate-bound image review evidence. A text probability judge or a
returned chat run cannot replace that review or the registered image gate.

## Adopt an existing campaign clock

For an owner-authorized migration from a legacy campaign, prepare a new isolated
package with the existing clock. Stop the old reconciliation loop and manager,
and account for every existing worker and preparation job before starting the
new executor. The package execution lock does not exclude a legacy dispatcher.
Clock adoption does not stop any process or change campaign state.

```sh
python -m orchestrate.campaign.hmz_executor prepare \
  --workspace /path/to/package --python /path/to/hmz-env/bin/python \
  --agents agent=codex/gpt-6-astra:xhigh --hours 12 --flow ralph_loop \
  --campaign-clock /absolute/path/to/campaign/CLOCK.json
python -m orchestrate.campaign.hmz_executor start --workspace /path/to/package
```

The clock must be a regular file at its canonical absolute path, without a
symlink. Its schema is:

```json
{
  "schema_version": 1,
  "campaign": "existing-campaign",
  "budget_hours": 12,
  "start_utc": "2026-10-11T00:43:14Z",
  "source_search_cutoff_utc": "2026-10-11T09:13:14Z",
  "hard_end_utc": "2026-10-11T12:43:14Z"
}
```

An optional `authority` field contains nonempty explanatory text. Timestamps
must include an explicit UTC timezone. The start must have passed, the hard end
must remain in the future, and the source cutoff must fall strictly between
them. Both `budget_hours` and the complete original duration must equal
`--hours`; elapsed preparation time is not added back.

Preparation binds the clock's canonical path, exact bytes, campaign identity and
timestamps. The first start uses the original start and hard end. Every start,
resume and flow switch validates the clock again and rejects changed bytes or
an expired window. Resume and switching retain those timestamps and the source
cutoff. Do not edit a manifest to adopt or extend a clock.

The task instructions and trusted evaluator must enforce the source cutoff,
remaining request allowances and target-specific GPU lock. Adoption does not
create an image evaluator, reset spent requests, or make a returned agent run
an accepted optimization. Keep the previous Goal and campaign evidence as
history; do not mark an unfinished campaign complete merely to change executors.

## Explicit flow migration

For an existing package, stop and archive its old execution through the controlled
switch command, then resume:

```sh
python -m orchestrate.campaign.hmz_executor switch-flow --workspace /path/to/package \
  --flow flame_chase --agents first_chaser=flash,second_chaser=opus
python -m orchestrate.campaign.hmz_executor resume --workspace /path/to/package
```

Switching preserves the original start time, absolute deadline, frozen inputs and
request ledgers. It archives prior control records and starts a new epic of the
new flow; it cannot resume the old epic as a different flow. Subsequent resumes
use that exact new epic. A flow migration neither adds optimization time nor resets
model-call allowances. Do not manually edit fingerprints or ledgers to migrate.

## Recipe retention and publication

Both flow choices retain execution state. Neither automatically curates or
publishes recipes.

Every completed round must retain its candidate diff, source hash, evaluation
receipts and RESULT.md under `runs/<round>/`. When a result explains a transferable
mechanism, write a draft under `runs/<round>/recipes/` using `recipes/SCHEMA.md`.
Include the evidence paths, target, workload, measured outcome and conditions
under which the mechanism should transfer. Keep mechanistic failures as well as
wins; do not manufacture a recipe for every attempt.

The owner reviews drafts before moving them to `recipes/` and updating its index.
Recipe publication never admits candidate runtime code or replaces target
qualification. Preserve these files before cleaning a workspace. This retention
policy belongs in each prepared package's instructions; updating this document
does not mutate an already frozen, running package.

The Clef adapter is optional and target-specific. It requires separately supplied
trusted source and baseline paths, frozen inputs, and a persistent request ledger.
Its inclusion does not publish or qualify a Clef engine. CPU tests use isolated
fixtures; authenticated smoke proves the agent connection only, not Metal
correctness, performance or final target qualification.

## Local isolation on Apple Silicon

Run candidates in a dedicated worktree with a pinned Python environment and keep
the evaluator and immutable baseline outside the candidate allowlist. This is
process and filesystem organization, not a Docker container or an adversarial
security sandbox. The local worker can use Metal; a GPU-less Linux container from
a CUDA workflow cannot provide the same Apple Metal execution path. Do not treat
source hashes or file allowlists as an operating-system permission boundary.

## Evidence-driven iteration

Use [the recursive improvement contract](EVIDENCE-DRIVEN-EVOLUTION.md) for
verified-best inheritance, structured handoffs, repeated-blocker detection and
recipe curation. A live Ralph process is not evidence of useful progress.
