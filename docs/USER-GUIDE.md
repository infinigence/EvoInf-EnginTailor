# Installation, operation and experiments

Run commands from the repository root. For a weight-free Mac/CPU starting
point, use [the complete minimal substrate](SUBSTRATE.md). For real models, use the
[model source map](../enginetailor/models/README.md) to choose the actual workload;
the Qwen examples below are not universal commands for every model.
[docs/ARCHITECTURE.md](ARCHITECTURE.md) owns the current organization policy;
[AGENTS.md](../AGENTS.md) and the [target lifecycle](TARGET-LIFECYCLE.md) own
experiment execution and acceptance. Previous measurements are preserved under
the [archive policy](ARCHIVE.md); this guide describes current startup paths.

## GPU allocation

On a single-user machine, run the commands below directly. On a shared host
with a GPU lease broker, run every CUDA command, benchmark, profiler and model
service inside a lease instead, as described in
[AGENTS.md](../AGENTS.md#shared-gpu-leases); the commands below show the
payload, and a direct launch is not an alternative to that host's broker. Use an
exclusive lease for timing and stop services before releasing it. CPU-only
structural checks do not need a GPU lease.

## Getting started

### Prerequisites

| Requirement | Notes |
|---|---|
| Python ≥ 3.11, git, tmux | tmux is required for agent dispatch (workers run in tmux sessions) |
| A supported accelerator | NVIDIA CUDA GPU (SM100/SM103/RTX/Jetson paths) or Apple silicon (MLX path) |
| Model weights | downloaded locally, e.g. `hf download Qwen/Qwen3-4B` (~8 GB) |
| For agent workers | [Codex CLI](https://github.com/openai/codex) (`codex`, Goal mode), installed and signed in. `scripts/optimize.sh` launches only Codex. Only the manual `orchestrate/spawn.sh` path below can also run [Claude Code](https://claude.com/claude-code) |
| For external anchors | a second env with SGLang/vLLM (installed by `scripts/install_anchors.sh`) |

Core Python dependencies are deliberately minimal: `torch`, `safetensors`,
`tokenizers` (no `transformers` in the model path). See `requirements.txt` and
the per-target environment files.

### Install

**CUDA datacenter box (SM100 / SM103):**

```bash
# auto-detects SM100/SM103; put conda/pip caches on a large mount with --prefix
scripts/install_substrate.sh --target sm100 --prefix /path/to/big/mount
# or manually: conda env create -f environments/environment-sm100.yml   (env name: enginetailor)
conda activate enginetailor        # torch + triton + flashinfer + deepgemm + sgl-kernel
```

**External-anchor env** (SGLang / vLLM live in a *separate* env so the
substrate stack stays clean):

```bash
scripts/install_anchors.sh            # auto-picks targets/sm100.env or sm103.env
conda activate enginetailor-anchors            # sglang==0.5.15 (environments/requirements-anchors.txt)
```

**Apple silicon (MLX path):** create a venv with `mlx` + `mlx-lm` (pinned
versions and the full runbook: [docs/MLX-METAL.md](../docs/MLX-METAL.md)).
**Jetson (Orin / Thor):** [docs/ENV-orin-pi05.md](../docs/ENV-orin-pi05.md).
**RTX 5070 / sm_120:** [docs/ENV-rtx5070-flashinfer-gdn.md](../docs/ENV-rtx5070-flashinfer-gdn.md).

**Pin the vendor environment once per box** (Phase 0 of any optimization work —
workers are forbidden from `pip install`, so the env must be probed and frozen
up front):

```bash
python scripts/probe_vendor_env.py --require --out runs/<name>/vendor-env.md
```

### Get weights and point EngineTailor at them

```bash
hf download Qwen/Qwen3-4B
export ENGINETAILOR_MODEL_DIR=/path/to/models/Qwen3-4B   # every tool honors this
```

### Sanity checks (in order, cheapest first)

```bash
python -m enginetailor.smoke      # CPU-only structural floor: imports + op shapes, ~seconds
python -m enginetailor.models.qwen3.demo       # op harness: auto cuda, else cpu (no model needed)
python -m enginetailor.models.qwen3.tour       # ★ the whole story, one command (loads the model once)
python -m enginetailor.models.qwen3.gate       # THE acceptance gate: all judges, one model load
```

If `enginetailor.models.qwen3.gate` prints **GATE PASS**, your box reproduces the trusted baseline
and you are ready to optimize.

---

## Running the engine

`python -m enginetailor run "PROMPT"` answers on whichever engine this machine
supports: Qwen3-0.6B through MLX on Apple silicon, Qwen3-4B on CUDA. The
commands below are the CUDA engine's own entry points.

```bash
python -m enginetailor.models.qwen3.run "What is the capital of France? /no_think"
# assistant> The capital of France is Paris.

python -m enginetailor.models.qwen3.run "..." 200 graph     # optimized CUDA-graph path (~50 tok/s)
python -m enginetailor.models.qwen3.run "..." 200 eager     # de-optimized reference (~3 tok/s)

python -m enginetailor.models.qwen3.profile                        # where is the time?
python -m enginetailor.models.qwen3.bench_pp_tg --depths 4096,8192 # llama-bench-style PP/TG matrix
python -m enginetailor.models.qwen3.bench_serving_metrics          # TTFT / TPOT / gen TPS on a fixed prompt
```

Model-specific gates exist per target (`enginetailor.models.qwen3.gate`, `enginetailor.models.qwen35.gate`,
`enginetailor.models.llama.gate`, `enginetailor.models.pi05.gate`, `enginetailor.models.walloss.gate`, `enginetailor.models.mlx.gate`).
After any latency change on an anchored target, record it next to the
production engines:

```bash
scripts/bench_progress.sh                 # enginetailor configs + SGLang + vLLM
scripts/bench_progress.sh --enginetailor-only     # fast loop after a kernel tweak
```

Results append to `docs/PROGRESS.md` and `docs/progress.jsonl`, which the
script creates on first use. A qualified target can be exported as a minimal,
hash-inventoried single-model runtime with an OpenAI-compatible server — see
[docs/ENGINE-EXPORT.md](../docs/ENGINE-EXPORT.md).

---

## The optimization workflow

EngineTailor has **two tiers of automation** sharing one worker mechanism. Campaign
mode is the required entry for new target development; single-task mode remains
for bounded diagnostics and legacy/manual operation.

```
 TIER 1 — single task                     TIER 2 — campaign (autonomous)
 human writes tasks/<slug>.md             human writes OBJECTIVE.md + budget
 human dispatches: spawn.sh               manager agent authors + dispatches tasks
 worker agent optimizes autonomously      worker agents optimize autonomously
 human verifies:  verify.sh               supervisor verifies + integrates lane
 human records / archives                 supervisor records + archives on main
 stops after one task                     runs until objective met or budget spent
```

Both tiers rest on the same guarantees: workers act only in isolated worktrees,
the protected oracle/gate inherited from the pinned substrate judges every
claim, and independent verification re-runs **guard → smoke → gate** with its
own eyes before source integration (the guard runs *first* because a branch
that edited the judges makes every number meaningless — an edited oracle
passes its own gate self-consistently).

### Single-task mode (manual orchestration)

**1. Write the task contract.** Copy [`tasks/TEMPLATE.md`](../tasks/TEMPLATE.md).
The YAML front matter is a machine-readable, versioned contract — the target
triple, exact benchmark command, metric + direction, repeats, the acceptance
gate command, and three pre-registered discipline fields:

- `win_bar` — the pre-registered acceptance rule: a stable paired positive-gain
  anchor for ENABLE, or a numeric/external SLA for a major WIN (≥5% is the
  default major-WIN label, not the minimum integration gain). No open-ended
  "improve"; see [AGENTS.md](../AGENTS.md).
- `budget_limit` — wall-clock / candidate cap. Bar missed within budget →
  worker records STOP and finishes; it does not self-extend.
- `headroom_citation` — the *measured* recoverable share this task attacks,
  from a calibrated profile. No measurement → no dispatch.

**2. Validate before spending GPU time:**

```bash
python -m orchestrate.task_contract tasks/<slug>.md --strict
```

**3. Dispatch a worker agent** (creates worktree `../enginetailor-<slug>` on branch
`task/<slug>`, compiles the contract to `.task-contract.json`, launches the
agent in tmux session `enginetailor-<slug>`):

```bash
orchestrate/spawn.sh <slug> tasks/<slug>.md
# knobs: ENGINETAILOR_WORKER=codex|claude (spawn.sh only)  ENGINETAILOR_MODEL=...  ENGINETAILOR_EFFORT=...
#        ENGINETAILOR_MODEL_DIR=...  ENGINETAILOR_VENV=... | ENGINETAILOR_CONDA_ENV=...
#        ENGINETAILOR_GPU_LOCK=/tmp/lock (unmanaged hosts only; see GPU allocation above)
```

The worker runs the whole loop autonomously — memory → evidence → hypothesis →
try → judge — and finishes by committing its branch, writing `RESULT.md`
(wins *and* rejects, with numbers), and printing `TASK-DONE <slug>`.

**4. Watch, verify, record, and archive** — the orchestrator's half:

```bash
orchestrate/watch.sh <slug>      # RESULT.md + live tmux pane
orchestrate/verify.sh <slug>     # contract → guard → smoke → gate (final authority)
orchestrate/archive.sh <slug>    # copy TASK/RESULT/diff into runs/<slug>/ on main
```

Each outcome lives in `runs/<slug>/RESULT.md`. After staging a manual archive,
run `python scripts/build_run_index.py` and include `runs/INDEX.md` in the same
commit. Campaigns do this automatically. Generalizable lessons become
`recipes/*.md`; leftover levers go to `BACKLOG.md` with their measured ceiling.
Details: [AGENTS.md](../AGENTS.md), [docs/TASK-CONTRACT.md](../docs/TASK-CONTRACT.md).

Direct task-to-`main` source merge is compatibility-only for legacy one-shot
work. New target development must use campaign mode: qualifying source first
integrates into `campaign/<name>`, and only the final qualified target delta is
promoted to `main`. Single tasks do **not** self-continue; after one task ends,
a human decides what's next. Removing that per-task human loop is exactly what
campaign mode is for.

### Campaign mode — autonomous optimization

The [Qwen3-0.6B Metal reproduction](reproduction/README.md) packages the
reviewed target, environment preflight and the same campaign loop behind one
command. The manual steps below remain the general path for a new target.

#### Motivation

One dispatched task is self-driving, but *a target is never one task*. Reaching
"beats SGLang on this cell" takes dozens of tasks: profile, attack the top
bottleneck, verify, merge, re-profile, pick the next lever, park dead ends,
re-plan when stuck. Doing that by hand makes the human the scheduler — every
verify, merge decision, bookkeeping entry, and "what next?" passes through
them, serially, with full context reload each time.

Campaign mode adds the missing **outer loop**: a long-lived planner that turns
one human-written objective into a stream of bounded, budgeted tasks, plus a
deterministic control plane that verifies and integrates results with no LLM in
the trust path. The human states *what winning means* and *how much to spend*,
then reads the summary.

#### Architecture

The Git lifecycle is independent of the process topology below:

```text
main --project--> base@commit --> campaign/<name> --> task/<slug>
                                      ^                 |
                                      `--- verified ----'

campaign tip --final qualification--> main target delta
                                      + target/<target-id> publication
```

```
Human (owner)
  └─ OBJECTIVE.md  +  optimization-floor checklist  +  budget
        │   cli init  →  loop_start.sh
        ▼
Campaign loop daemon (tmux: enginetailor-loop-<name>)          durable, restart-safe
  keeps the two roles below alive until the campaign reaches a terminal state
        │
        ├───────────────────────────────┬─────────────────────────────────────┐
        ▼                               ▼                                     │
  MANAGER — plans (LLM)           SUPERVISOR — verifies (no LLM)              │
  tmux: enginetailor-mgr-<name>            tmux: enginetailor-sup-<name>, deterministic         │
  · writes PLAN.md                · polls for TASK-DONE                       │
  · drafts one task per trial     · rejects malformed handoffs early          │
  · registers directions          · compacts RESULT.md → events/*.json        │
  · dispatch / dispatch-many      · independent verify.sh:                    │
  · reads compact events only       guard → smoke → gate (+ negative control) │
  · replans after repeated STOPs  · lane-integrate / archive / escalate       │
        │                         · post-merge smoke, revert on failure       │
        ▼                         · one-line notify → manager                 │
  orchestrate/spawn.sh  ────────────────────────────────────────────────────► │
        │                                                                     │
        ▼                                                                     │
  WORKERS (1..N in parallel, GPU-leased)                                      │
  tmux: enginetailor-<slug> · git worktree ../enginetailor-<slug> · branch task/<slug>          │
  reuse → measure → optimize → gate → RESULT.md → TASK-DONE  ─────────────────┘
```

Separation of powers is the design center:

| Role | Decides | Never does |
|---|---|---|
| **Human (owner)** | objective, budget, rare escalations, opening/closing target cells | routine verify/merge/next-task choices |
| **Manager** (LLM) | *what to try next*: plans, authors task contracts, dispatches, replans | verification, merging, touching worker transcripts |
| **Supervisor** (deterministic scripts) | *what is true*: independent verify, merge policy, archives, GPU leases | planning, dispatching, editing anything a worker wrote |
| **Worker** (LLM, budgeted) | *how* to hit one task's metric within its contract | self-extending, dispatching follow-ups, editing the oracle/judges |

The manager is fed **compact events only** — one line per terminal task
(verdict, gate result, before→after metric) — never worker transcripts. That
keeps its planning context small over a campaign of dozens of tasks, while the
full evidence stays on disk for audit.

#### Launching a campaign, step by step

```bash
cd EngineTailor

# 0) after reviewed main changes, refresh the generated minimal substrate.
# Any unclassified path fails closed; update the manifests deliberately.
bash scripts/make_base.sh

# 1) one-time per box: pin + probe the vendor environment (Phase 0)
python scripts/probe_vendor_env.py --require --out runs/<name>/vendor-env.md

# 2) write the objective; pin one exact model/hardware/workload tuple
mkdir -p targets/<target-id>
cp -n campaigns/templates/OBJECTIVE.example.md targets/<target-id>/OBJECTIVE.md
$EDITOR targets/<target-id>/OBJECTIVE.md

# 3) initialize from one immutable base commit
python -m enginetailor campaign init \
  --name <name> \
  --target-id <target-id> \
  --objective targets/<target-id>/OBJECTIVE.md \
  --floor docs/OPTIMIZATION-FLOOR-checklist.md \
  --substrate-ref base \
  --max-tasks 20 --max-wall-hours 48 --max-parallel-workers 2

# 4) before dispatch, create and review the generic ecosystem snapshot/intake
# described in docs/ECOSYSTEM-INTAKE.md, then bind its exact digest
python -m enginetailor campaign register-intake \
  --name <name> \
  --path targets/<target-id>/ecosystem/intake.json \
  --sha256 <intake-sha256>

# 5) choose the agent backends, then start the ONE durable control loop
export ENGINETAILOR_MANAGER=codex          ENGINETAILOR_MANAGER_MODEL=<model>  ENGINETAILOR_MANAGER_EFFORT=<effort>
export ENGINETAILOR_CAMPAIGN_WORKER=codex  ENGINETAILOR_CAMPAIGN_WORKER_MODEL=<model>
export ENGINETAILOR_MODEL_DIR=/path/to/weights
python -m enginetailor campaign start <name>

# 6) observe — read-only status anytime, or attach to the manager
python -m enginetailor campaign status --name <name>
tmux attach -t enginetailor-mgr-<name>          # the one human ↔ campaign channel
python -m enginetailor campaign notify --name <name> --message '...'   # nudge it
```

From here the campaign is self-driving: the manager reads the objective, the
registered ecosystem intake, the floor checklist, and the repo's memory
(`recipes/`, `runs/INDEX.md`, `BACKLOG.md`), registers search directions,
authors task contracts, and dispatches workers (parallel fan-out via
`dispatch-many`). Dispatch fails closed until the generic intake is registered.
The search has multiple rounds: establish the baseline and profile; test each
applicable recipe against the current target; re-profile accepted changes;
then propose new, falsifiable directions from the remaining bottlenecks and
repeat. Recipes that lack a matching precondition or measurable headroom are
closed with evidence instead of consuming a Worker task. Each round ends in
the Supervisor's independent verdict, which the Manager uses to plan the
next round. A single Worker handles one bounded task, not the whole campaign.
The supervisor verifies each result independently, integrates eligible source
into the campaign lane, and archives every outcome on `main`; the loop daemon
restarts either role if it dies. **Do not** keep a second long-lived agent that
also dispatches or merges — one campaign, one manager.

On a single-accelerator machine (e.g. a Mac), export a shared measurement lock
so workers implement in parallel but *measure* serially:
`ENGINETAILOR_ACCELERATOR_LOCK=/tmp/enginetailor-metal.lock` (the supervisor honors it for its
own gates), or set `max_parallel_workers: 1`.

#### Defining the objective

`OBJECTIVE.md` is the only free-form input a human writes. The annotated
template ([campaigns/templates/OBJECTIVE.example.md](../campaigns/templates/OBJECTIVE.example.md))
asks for exactly what the manager needs:

| Section | What it pins |
|---|---|
| **Target** | model + weights path, hardware, env, external anchor engine |
| **Goal** | one sentence, e.g. *"close the B=1 BF16 PP@4k/8k gap vs SGLang without regressing TG or gate"* |
| **Success metrics** | measurable bars: primary metric + guardrails (e.g. *enginetailor ≤ SGLang × 1.01 same-session; TG not worse than tip −1%; gate ≥98%*) |
| **Budget** | the knob table below |
| **Merge surface** | what may auto-merge (WIN / ENABLE policy), vendor-patching rights |
| **Out of scope** | e.g. editing judges, re-litigating CLOSED recipes, quality claims without the eval pack |
| **Escalate when** | the short list of situations worth a human's attention |

#### Budgets and constraints

Campaign-level knobs live in `campaign_state.json` (set at `init`, mechanically
enforced — dispatch refuses beyond caps, timeouts fail tasks, exhaustion stops
the campaign):

| Knob | Default | Effect |
|---|---|---|
| `max_parallel_workers` | 2 | concurrent workers; dispatch refuses beyond this |
| `max_tasks` | 20 | hard cap on dispatches for the campaign |
| `max_wall_hours` | 48 | campaign wall-clock; exhaustion → `stopped_incomplete`, never silent |
| `min_e2e_gain` | 0.05 | the WIN bar the manager plans against (5% e2e) |
| `max_consecutive_stops` | 3 | N consecutive STOP/FAIL → `replan_required`: the manager must write an evidence-backed replan, not blindly dispatch a 4th |
| `worker_timeout_hours` | 8 | worker with no `RESULT.md` past this → task failed |
| `auto_merge` | true | `--no-auto-merge` holds green tasks in `verified` before explicit campaign-lane integration |

Per-task discipline is enforced again at dispatch (fail-closed preflight): a
task is dispatchable only with a declared `win_bar` (the explicit acceptance
rule above), a filled `budget_limit`, a *measured* `headroom_citation`, a
registered search `direction_id`, an OPEN target cell, and an ELIGIBLE backlog
item. On broker-managed hosts, all worker GPU activity must run inside a
bounded `gpu-run` lease as specified in [AGENTS.md](../AGENTS.md#shared-gpu-leases).
Legacy local file locks are an unmanaged-host mechanism; they do not replace
the broker or establish isolation from jobs outside that locking scheme.

#### What the supervisor integrates automatically

`merge.py` runs only after independent verification is **all green**
(guard → smoke → gate → negative control), then applies a deterministic policy
to the worker's structured verdict:

| Worker RESULT | Action |
|---|---|
| **WIN** — default-on, numeric bar re-computed, no guardrail regression | archive on `main` → source-squash to `campaign/<name>` → destination smoke |
| **ENABLE** — gate-safe scaffolding, no tip regression, durable next step | integrate into the campaign lane even at Δ≈0 ms (fusion seams, vendor hooks, kill-switched paths) |
| **STOP** — bar missed within budget | archive evidence; tip defaults unchanged |
| **FAIL** / verify red / guard violation | no merge; archive; guard violations auto-reject regardless of numbers |
| WIN claimed but evidence incomplete | downgraded to STOP; archived, not merged |
| WIN with a guardrail regression | **escalate** to the human |

Integration mechanics keep both the campaign lane and `main` trustworthy under
parallel workers: a global merge lock, SHA-pinned task/contract snapshots from
dispatch time (a worker cannot swap its own contract), destination smoke with
an exact revert, and the branch archive captured before refs move so diffs
cannot collapse. Worker source does not flow directly into lifecycle-v1
`main`; only archive/provenance does.

#### Termination and escalation

A campaign ends itself in a legible state: `complete` /
`complete_with_skips` (a **coverage gate**: every registered direction and
memory item assessed — closing the frontier is refused while anything is
unassessed), `replan_required`, `stopped_incomplete` (budget exhausted), or
`escalated`. The human is interrupted only for: merge conflicts, post-merge
smoke reverts, guard-violation storms, or GPU lock deadlock. Everything else —
including a routine campaign stop — is automatic.

A completed campaign is not automatically deployable. Its current tip must be
measured by one read-only final qualification task at that exact commit. Only a
green, archived qualification permits `promote-target` to apply the bounded
post-base delta to `main`; `publish-target` then creates the manifest-bound,
parentless `target/<target-id>` closure. Hardware qualification must be rerun
from that exact published commit before deployment.

Two things deliberately stay human: **which target/cell to pursue** (opening or
closing a cell in `CAMPAIGNS.md` is an owner decision, made once, not
re-litigated per session) and changes to **protected infrastructure** (the
oracle/gate/harness), which require owner review by policy.

#### Why campaign mode beats manually running tasks

| | Manual single tasks | Campaign mode |
|---|---|---|
| Continuity | stops after every task; human restarts | runs until objective met / budget spent / frontier closed |
| Verification & integration | human runs `verify.sh`, decides | deterministic supervisor; independent re-verification, campaign-lane integration, revert-on-fail |
| Next-lever choice | human re-derives context each time | manager plans from compact events + repo memory (`recipes/`, `runs/INDEX.md`) |
| Budget discipline | informal | machine-enforced caps, timeouts, stop rules, replan triggers |
| Parallelism | human juggles GPUs and sessions | GPU leasing + atomic parallel fan-out (`dispatch-many`) |
| Bookkeeping | human archives results and updates the index | supervisor archives + records provenance on every terminal path |
| Context hygiene | one chat accumulates everything | worker noise isolated per worktree; manager sees one line per result |
| Failure semantics | ad-hoc | typed terminal states; escalation only on 4 named conditions |

The experiment history shows the difference: multi-week targets (Qwen3-4B/SM100,
Llama-3.1-8B/SM100, π₀.₅/Orin, Wall-OSS/SM100+Thor, Qwen3-0.6B/M1 Pro) each ran as
campaigns of 10–30+ dispatched tasks with the human touching only objectives,
escalations, and cell open/close decisions. The campaign records themselves
are not distributed; [PAPER.md](../PAPER.md) states the evidence boundary.

---

## Evidence and reproduction

Record new measurements against the exact source and target under test.
Previous experiment tables and machine-specific launch configurations are
preserved separately under the [archive policy](ARCHIVE.md).
Use [the substrate guide](SUBSTRATE.md) for a Mac/CPU rehearsal and the
[model source map](../enginetailor/models/README.md) to select a real-model gate.
