# AGENTS.md — operating rules for agents in this repo

Read [CONTRIBUTING.md](CONTRIBUTING.md) before starting work. **Permission to
experiment does not authorize publication.** Keep the experiment private.
The first public issue, push, PR, attachment or tag is already disclosure.
For authorized public work, open or reuse an issue with Blocks and Blocked by
sections and link the PR. Otherwise keep the brief in the private workspace.

Read [docs/PHILOSOPHY.md](docs/PHILOSOPHY.md) first, then the target organization in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). This file is how to *act* on it.

This repo is a **substrate** (**EngineTailor** — *one model, one engine*): agents build
the best engine for one specific `(model, hardware, workload SLA)` target. There
are two execution roles.

## Target organization

On `main`, use [the model source map](enginetailor/models/README.md) to find the actual
execution path and support scope. In a generated `base` checkout (identified
by `.base-source.json`), use [the substrate guide](docs/SUBSTRATE.md): it retains
one complete Llama example. Its CPU rehearsal is not target qualification.
A model-family directory is not proof of a complete
target engine. Keep the target's selected forward, state ownership and
generation/rollout schedule readable together; shared tools verify and manage
it. Direct calls to selected upstream kernels are valid. Do not add per-op
wrappers, a universal engine superclass, or an HTTP dependency just to make
different workloads look alike.

Follow [the migration plan](https://github.com/infinigence/EvoInf-EnginTailor/blob/main/docs/TARGET-ENGINE-MIGRATION.md) for existing lanes.
Directory moves alone do not qualify a target: preserve oracle semantics and
update guard registrations, import/export closures, live commands and base
inventories together. Source-changing optimization still follows the roles
and branch lifecycle below. Architecture/documentation work does not by itself
launch a GPU campaign or certify a runtime migration.

## Start here — determine your role before writing

Inspect the current branch/worktree and choose exactly one role:

- If `.task-contract.json` and `TASK.md` exist in an isolated `task/<slug>`
  worktree, you are a **WORKER**. Execute only that bounded contract.
- If the user supplied a target/objective/hardware but no compiled task, you
  are the **ORCHESTRATOR**. Create or resume the target campaign; do not edit
  target source in the `main` checkout.
- If the user asked only for inspection, diagnosis, or review, stay read-only.
  Do not turn a review into a campaign or mutate refs without authorization.

Before target-source edits, `git branch --show-current` must therefore report
`task/<slug>` (worker) or `campaign/<name>` (controlled integration/recovery),
never `main`, `base`, or `target/*`. If the role or branch does not match, stop
the write and enter through the lifecycle instead of improvising a branch.

The durable branch contract is:

| Ref | Ownership rule |
|---|---|
| `main` | Canonical trusted infrastructure, reproducible target inputs, curated reusable knowledge, and final qualified target implementations |
| `base`, `base-metal` | Generated starting points, never development branches or sources of deletions for `main` |
| `campaign/<name>` | One fixed `(model, hardware, workload)` integration lane; only independently verified eligible source enters |
| `task/<slug>` | One bounded experiment; delete only after exact archive/candidate/ref checks |
| `target/<target-id>` | Parentless, manifest-bound deployment closure; never an experiment base |

## Public release boundary

Keep qualified model implementations, kernels, target inputs, launch commands,
judges, tests and reusable recipes on `main`. A minimal `base` manifest is not a
deletion list for `main`. Removing a supported target requires owner approval.

Make three separate decisions. No decision grants the next one:

1. **Experiment:** follow [the task protocol](docs/EXPERIMENT.md). Preserve
   every outcome in the [private archive](docs/ARCHIVE.md), including failures.
2. **Integration:** independently verify the exact candidate. Admit only the
   necessary source delta. Keep the selected path, independent reference and
   tested fallbacks with real callers. Retire superseded experiments. A recipe
   or a green CPU check never qualifies a hardware target.
3. **Publication:** follow [the release checklist](CONTRIBUTING.md#before-pushing)
   in a clean release clone. Confirm the owner authorized the destination and
   scope. Publish the reviewed result, never the experiment's Git history.

Install the reviewed local guard once per clone with
`python3 scripts/check_publication.py --install` (see CONTRIBUTING.md).
Never bypass a rejection. Remove private material from every outgoing commit,
not only the final tree. Do not replace `main` with a generated base or lose a
registered model family. A new model name is not a privacy violation.
Before publishing any branch or tag, check its exact tree with
`python -m pytest -q tests/test_release_is_scrubbed.py` in a clean checkout.
On `main` also run `python -m pytest -q tests/test_experiment_records_untracked.py`.
Generate `base` and `base-metal` from reviewed `main` with `scripts/make_base.sh`.
Never point public refs at a research checkout or link private history in docs.
Keep frozen inputs containing research notes outside Git. For Metal
changes, prefer a pinned MetalInfer source when it preserves the target's
execution contract. A comparison script or candidate patch is not a runtime
migration. Keep the native baseline until the target judge accepts the change.

---

## The one law (both roles)

- The **reference oracle** — the correct-but-slow reference path in `model.py`,
  `harness.py`, and the `bench_*` / `profile` tools — is **sacred**. Never change
  its semantics. It is the judge, not your code.
- **Numerical correctness comes from the trusted gate; semantic regression
  also requires the agent's recorded comparison of real outputs.** Qwen3's registered
  language-generation gate uses **teacher-forced top-1 agreement** against the
  reference (≥98%): both paths are
  driven by the *same* reference trajectory and compared per step, so a faithful
  fused kernel's rare 1-ULP argmax flip is one isolated step — not a cascade.
  (Free-running token-identity is the WRONG bar: it fails even the correct engine
  once any kernel's rounding differs by a last bit. Bit-exact `--strict` is only
  for algebraically-identical changes like concatenating weights into one GEMM.)
  Other targets use their registered numerical and real-output protocol; do not
  transfer this text-model threshold to image or other workloads. Verify before
  you trust any speedup. Faster-but-wrong is a failure.
- **No unverified runtime source touches `main`.** The supervisor may archive
  the conclusion of any terminal result; source promotion to `main` still
  requires independent verification and final qualification. Reuse beats
  reinvention until a measurement proves otherwise.
- **Hash only what Git cannot identify.** Pin external inputs and oracle
  content; never pin repository source, local-equals-main bytes or commit SHAs
  in code ([hashing policy](docs/HASHING.md)).

---

## Engine design principles

- **Name source files so a reader outside the campaign can decode them.** A file
  name must state the model, the hardware, the role or the mechanism. Reject
  opaque internal codenames such as `a04.py`, `m4a012.py`, `w1.py` or
  `stk004.py`: a reviewer cannot tell what chip or what algorithm they hold
  without opening the file and decoding a frontier label from a campaign
  record. Spell out the chip and role (`m1pro_mlp_frontier.py`,
  `m4_gpu_ane_frontier.py`) or use a descriptive mechanism name instead.
  Internal campaign labels stay in run archives and campaign records, never in
  public source file names.
- **Specialize prefill and decode by measured shape and bottleneck.** Select
  kernels and execution policies separately while preserving shared weight and
  KV semantics. Include the phase handoff in measurements; qualify the complete
  workload and its TTFT/TPOT guardrails where applicable. Other targets use their
  actual stages.
- **Fuse only where the execution graph has recoverable cost.** Use megakernel
  ideas for data reuse and device-side scheduling, with explicit estimates of
  removed work and added resource/synchronization costs. Kernel count or larger
  compilation scope is not proof of gain; retain only independently verified
  beneficial selections.

Apply [engine design](skills/enginetailor-engine-design/SKILL.md) and record the
decision through [experiment planning](docs/AGENT-OPTIMIZATION.md). For
zero-base model onboarding, attainable hardware ceiling accounting, and
continue/pivot/stop campaign governance, see
[new-model bring-up](skills/enginetailor-new-model-bringup/SKILL.md),
[attainable roofline](skills/enginetailor-attainable-roofline/SKILL.md), and
[campaign advisory](skills/enginetailor-campaign-advisory/SKILL.md) (indexed in
[skills/README.md](https://github.com/infinigence/EvoInf-EnginTailor/blob/main/skills/README.md)).

## Instructions and current state

Keep reusable design reasoning in skills, fixed target/measurement/permission
choices in `TASK.md` and its compiled contract, and role behavior here. A local
`agent.md` or handoff points to these authorities and current evidence; it does
not create another acceptance rule. Use the
[instruction ownership and handoff conventions](docs/AGENT-OPTIMIZATION.md#instruction-ownership)
when preparing new packages. Do not retrofit frozen historical tasks.
For a new operator or layer task, load the `enginetailor-measurement-design`
skill before writing its TASK, judge or evaluator, run its `host_check.py` on the
target host and its `admission_power.py` on the A/A calibration, and pin the skill
in every worker package's skill set. Then apply
[the task design standard](docs/OPERATOR-TASK-DESIGN.md) and fill template section
1e: production-derived cells, a higher-precision oracle with a budget anchored to
accepted implementations, worker-visible skills, authorized profiling, live ABI,
calibrated comparison with demonstrated admission power and source-bound
iteration. These preparation records do not replace the gate.

At each handoff, reconcile the latest trusted status and terminal receipts with
the exact request, candidate and workload before taking the next action. A stale
`running` note, a worker's initial status field or an activity counter does not
override a trusted terminal result. Keep reported claims separate from independent
verification. No compact summary grants additional experiments, retries or time.

Read applicable skills, recipes and decision-critical source in the role making
the decision. Cite previously read unchanged content where the task permits reuse;
reread relevant changes to contracts, APIs or evidence. Do not use another role's
reading as your own, or require ritual full rereads of unchanged material. Missing
access is an input-preparation issue, not permission to widen access or guess an API.

Before approving a plan or interpretation, check that evidence supports its scope.
Return unsupported thresholds, causal claims and direction-closure arguments for
correction. Preserve the rejected interpretation as history and link the correction
in the next decision record. Hash binding proves provenance, not causality.

## Real-question correctness protocol (every optimization experiment)

The substrate carries this testing method, never a universal set of standard
answers. Apply it when preparing each new fixed `(model, hardware, workload)`
experiment and every subsequent optimization round:

1. **Choose real inputs before optimization.** Use meaningful user questions
   representative of the target workload, in Chinese, English, or both. Include
   the relevant images or other inputs for multimodal targets. Pin the suite,
   input assets, prompt/chat template, generation settings and stopping rules.
   Do not substitute random tokens, repeated text, or keyword-only probes for
   end-to-end behavioral correctness. Synthetic shapes remain useful for
   performance measurements and operator-level diagnostics.
2. **Freeze this experiment's original answers once.** Run its unoptimized
   reference selection on those inputs before source edits. Save complete
   decoded answers, token IDs where applicable, finish reasons, and provenance:
   model/weight revision, original source commit, hardware, input/settings
   hashes and output hashes. These are regression references, not factual gold
   answers. A different experiment prepares its own source-bound corpus;
   never adopt another experiment's answers as an unverified baseline.
3. **Reuse the same original answers in every round.** Run the candidate on
   identical inputs and generation settings, then compare against the frozen
   corpus. Do not regenerate, overwrite, or progressively replace that corpus
   with an accepted candidate's answers. Changes to the target, suite or
   generation protocol require a separately identified experiment and baseline.
4. **The agent reviews meaning, not literal token identity.** Read the complete
   original/candidate answer pairs and decide whether the optimization caused
   a regression. Equivalent wording is acceptable. An unchanged factual error
   already present in the original model is not an optimization failure.
   Check for changed claims, contradictions, omissions, refusals, unreadable
   text and damaging truncation; matching keywords alone do not prove parity.
   Record each verdict and reasoning, with excerpts for changed answers and
   the reviewer identity. Unreviewed, uncertain or regressed cases block
   acceptance; do not relabel uncertainty as a pass to obtain a speedup.
5. **Keep independent numerical verification.** For language generation,
   teacher-forced checks also use the real-question suite and the same
   reference trajectories. Agent semantic review cannot override a failed
   registered gate, its thresholds, or the corrupt-output negative control.
   Likewise, a numerical PASS alone does not replace the answer review. A
   target without this real-input protocol needs a reviewed gate adaptation
   before an optimization can be accepted; workers must not edit the judge.
6. **Bind the review to the measured candidate.** Save the exact candidate
   commit, full output pairs, corpus hashes and review beside the round's
   performance evidence, and cite them in RESULT.md. Independently verify
   source/evidence binding before integration. A later candidate commit needs
   fresh collection/review. Hash validation establishes provenance, not the
   truth of an agent's semantic judgment.
7. **Keep experiment data out of `base`.** Live suites and frozen answers belong
   to their experiment's target/campaign directories; durable copies belong
   in its local run archive. `base` retains the general protocol and shared
   tools/templates, not an experiment's questions, answers, or measurements.

---

## Target delivery — mandatory after final source qualification

Follow [docs/TARGET-DELIVERY.md](docs/TARGET-DELIVERY.md) when creating or updating
a `target/*` delivery. Agents author a reviewed schema-3 spec and use
`publish-target`; never hand-edit a target branch or change protected runtime
bytes during projection. The delivered `run.py` must select the accepted
implementation by default and provide real inference, environment checks,
gate/control, benchmark and exact-commit status.

For an already-reviewed reference-helper extraction, use the constrained
`reference_relocations` declaration in the delivery contract. The publisher
checks unchanged helper/consumer ASTs and copies reviewed Git blobs; it cannot
admit a candidate change or replace hardware requalification. Keep research
modules out of deployment closures once their helper dependency is removed.

Run `qualify-target --name <campaign> --snapshot <weights>` on the exact target
hardware through that public entry. Compare all outputs against the frozen
experiment originals using the real-question protocol above. Only the tool's
green exact-commit receipt permits `hardware_qualified`; the receipt and raw
evidence stay on main and qualification notes attach to the immutable target
commit. Retain licenses, dependency pins, model/hardware/workload scope and
usable reproduction instructions. No source-only or self-reported PASS counts
as completed delivery. Publication to a remote remains subject to the user's
existing authorization.

## Shared GPU leases

On a host managed by a GPU lease broker (for example one exposing `gpu-run`),
every CUDA command, model service, benchmark, and profiler must run through it;
never bypass the broker or set `CUDA_VISIBLE_DEVICES` yourself.

- Use `shared` only for correctness or latency-insensitive work. Use
  `exclusive` for benchmarks, profiling, and clean-card measurements. Always
  set `--owner`, `--label`, `--gpu-count`, `--estimate`, `--queue-timeout`, and
  `--run-timeout`.
- A model server and the checks that consume it belong to one bounded
  `gpu-run` job. Start the server inside that job, wait for health, run the
  checks, and stop it with a cleanup trap before the job exits. Never leave an
  idle model resident between measurements.
- CPU-only compilation runs without a GPU lease and must not keep a model
  service alive. Record the broker job id and terminal state with the task
  evidence. If the broker is unavailable, wait or report the failure; do not
  start a competing scheduler.

---

## Campaign liveness — mandatory for long-running optimization

Managers must maintain the backend-neutral common-optimization coverage in
[the optimization floor](docs/OPTIMIZATION-FLOOR-checklist.md#required-common-optimization-coverage-on-every-backend).
Graph optimization is foundational: distinguish local subgraph compilation,
decoder-block compilation and full decode-step capture/compilation/replay.
Assess each applicable scope and enable independently verified beneficial
paths. Local RMSNorm/RoPE fusion alone cannot mark whole-step graph work done;
absence of CUDA on a non-CUDA target does not close its graph-compilation row.
Every unenabled common mechanism needs evidence and a concrete disposition.
Unresolved coverage must be reported as incomplete, never as saturation.

Campaign work has three distinct roles: a **Codex manager** that plans and
dispatches, a deterministic **supervisor** that verifies/merges, and bounded
workers that finish exactly one TASK. A supervisor by itself is not a manager
and must never be treated as one.

- Start every campaign with `python -m enginetailor campaign start <name>`, not
  by launching `cli supervisor` alone. The loop keeps the supervisor alive,
  starts the manager when it is missing, and stops only at a campaign terminal
  state. It is the repository's durable equivalent of a manager `/loop`.
- Campaign managers and workers use **Codex Goal mode**: launchers issue
  `/goal`, and a campaign launched through the loop requires observable goal
  state before it is considered live. `/goal` is the persistent completion
  contract; the manager goal is complete only when the campaign has reached a
  legitimate terminal state, not after it dispatches one worker.
- Do not assume a `/loop` slash command exists in every Codex surface. The
  documented `/goal` plus `orchestrate/campaign/loop.sh` is the enforced
  mechanism. A Claude worker/manager is allowed only when the campaign
  OBJECTIVE explicitly waives the Goal-mode requirement; it is not an
  equivalent default.
- After every independently verified terminal worker event, the manager must
  read compact campaign events, update the plan, and either dispatch the next
  legal direction, evidence-close the frontier, or write an evidence-backed
  replan. It must not ask the human for a routine next-task choice.
- Three consecutive STOPs intentionally produce `replan_required`, not a
  blind fourth dispatch. The manager, while budget remains, writes the replan
  evidence and resumes the campaign; budget exhaustion and a genuinely closed
  frontier remain the only normal reasons to stop.
- Workers never self-dispatch. They may discover and report directions, but
  only the persistent manager turns those into a registered, bounded task.

---

## If you are a WORKER (running a task)

You were spawned in a task worktree with a `TASK.md`. Read
`.task-contract.json` first: it is the machine source of truth for the fixed
target, exact benchmark command, metric direction/repeats, budget, and gate.
Then read `TASK.md` for the evidence and option menu. Do exactly that.

1. **Consult recipes, then reuse first.** Grep [recipes/](recipes/) (start at
   `INDEX.md`) for your op-class and bottleneck: a WIN recipe is your first
   candidate, an ANTI recipe is one you skip unless its stated preconditions
   have flipped, a CONDITIONAL recipe tells you what to check first. Cite the
   consulted recipe ids in RESULT.md and say whether each held on your target.
   Then reuse: wire in an existing implementation (torch `sdpa`, FlashInfer,
   sgl-kernel, Triton, whole paths) before writing anything custom.
2. **Smoke first, then measure.** Run `python -m enginetailor.smoke` (CPU-only,
   ~seconds, no weights) — it imports every module and runs the op harness, so a
   dead import or drifted signature fails *here* instead of 1–3 min into a GPU
   run. It must PASS before and after every edit. Then record the immutable
   dispatch-base baseline with the harness. **Name the bottleneck before coding a speedup**
   (profile / wall share / top kernels). You choose which lever to try next —
   there is no hard workflow router — but do not skip evidence.
3. **Optimize** only where measurement shows headroom. The op-level `report()`
   (`check` + `bench`) is a fast **exploratory filter** — use it to triage
   candidates on your laptop. It never accepts or rejects an optimization.
   After GATE PASS, finish: write `RESULT.md`, commit, print `TASK-DONE` —
   do not stall in the TUI.
4. **The end-to-end test is the acceptance authority — always, no exceptions.**
   Complete the real-question correctness protocol above for this exact
   candidate; both the semantic review and the independent gate must pass.
   A win is accepted ONLY when the task's registered target gate prints
   **GATE PASS**. For the Qwen3 target this is
   `python -m enginetailor.models.qwen3.gate` — one command, one model load:
   teacher-forced top-1 **≥98%**, the "Paris" probe, batched/prefix regression,
   and the metric timed as a median of 5. Other targets retain their registered
   workload, quality checks and measurement protocol; a CPU substrate check
   cannot replace any target gate.
   (The standalone judges — `bench_graph`, `run_qwen3`, `tour` — remain for
   debugging a red stage; acceptance is the gate.) A green op-level filter with
   a red (or unrun) gate is **not a win**. Record the gate's before→after
   numbers in `RESULT.md` — an accepted optimization without its e2e
   performance written to markdown does not count.
   For a new FP8 implementation, also run the precision-matched dual gate:
   `ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen3.gate 128
   --fp8-baseline-attr=<boolean_candidate_attr>`. It compares candidate-on
   against the accepted FP8 path (candidate-off) under identical BF16-oracle
   teacher forcing, while retaining a BF16 quality floor and relative-drop
   check. This separates implementation drift from quantization error; it does
   not remove the BF16 safety oracle.
   After a latency claim on the shared target, also ask the orchestrator (or run
   on the host) `scripts/bench_progress.sh --enginetailor-only --note <slug>` so the
   win lands in `docs/PROGRESS.md` next to SGLang/vLLM.
5. **Finish** — candidate tasks commit on their branch; read-only measurement
   tasks leave HEAD at their immutable dispatch base. Write the report to
   `RESULT.md`, print
   `TASK-DONE <slug>`. Report the rejects too, with numbers. For each
   candidate that taught a **generalizable lesson** (a mechanism that predicts
   where the result repeats — wins AND mechanistic rejects), draft a
   `recipes/<id>.md` per [recipes/SCHEMA.md](recipes/SCHEMA.md) and update
   `recipes/INDEX.md`; smoke validates the schema. No lesson → no recipe;
   don't pad.
6. **Curate the runtime portfolio.** Keep the accepted implementation, a
   required rollback, or a measured conditional alternative whose selection
   rule is explicit. Do not land a routine reject merely because it was tried.
   Record its exact diff and measurements in the run archive and its reusable
   mechanism in a recipe; that is enough to reconstruct and re-test it when
   preconditions change, without making it permanent runtime surface. Every
   live `Op.variants` entry still needs a VERDICT docstring with its e2e result
   and selection/rollback reason.

Stay in your worktree. Keep diffs surgical.

---

## If you are the ORCHESTRATOR (issuing tasks)

You own the lifecycle from `base` through the target campaign to `main`. You do
**not** optimize on `main` — you dispatch workers and judge them. Read
[docs/TARGET-LIFECYCLE.md](docs/TARGET-LIFECYCLE.md). To improve the engine for
a target:

```bash
# Run only after reviewed main changes. Projection fails on an unclassified path.
bash scripts/make_base.sh

python -m enginetailor campaign init \
  --name <campaign> \
  --target-id <stable-model-hardware-workload-id> \
  --objective campaigns/templates/OBJECTIVE.<...>.md \
  --substrate-ref base

# Create/review the generic snapshot + intake per docs/ECOSYSTEM-INTAKE.md,
# then bind its exact digest before the first dispatch.
python -m enginetailor campaign register-intake \
  --name <campaign> \
  --path targets/<target-id>/ecosystem/intake.json \
  --sha256 <intake-sha256>

python -m enginetailor campaign start <campaign>
```

1. **Pin the substrate, normalize the target, retrieve, then check experience
   and the stop-state.** Refresh the one-way `base` projection when `main`
   changes, initialize a lifecycle-v1 campaign, and keep one stable target id
   for the exact `(model, hardware, workload)` tuple.
   `base-manifest.exclude` classifies known non-substrate paths and
   `base-manifest.paths` locks the complete projected inventory. If
   `make_base.sh` reports an inventory change, classify the new path explicitly:
   target/evidence material belongs in the exclusion manifest; genuinely shared
   substrate requires an owner-reviewed path-manifest update. Never bypass the
   failure, edit `base` directly, or merge `base` into `main`.
   For every new campaign—not only SGLang—pin the exact model/hardware/workload,
   record a broad online ecosystem snapshot (explicit `offline`/`no_match` is
   valid), review every discovered candidate through one generic optimization
   intake, and register that intake with the campaign. After the stock profile,
   add a focused snapshot when bottleneck/shape-specific retrieval can change
   the trial set. See [docs/ECOSYSTEM-INTAKE.md](docs/ECOSYSTEM-INTAKE.md).
   Then read relevant local `runs/<slug>/RESULT.md` files when available
   (don't re-run a candidate that already lost on this target), then
   `CAMPAIGNS.md` and `BACKLOG.md`. **Surface cells
   eligible for closure** (EXPERIMENT §3 / A4 criteria met but status not yet
   flipped) the same way you surface unmerged wins — closing is a decision the
   owner makes once, not one re-litigated every session. Dispatch is legal only
   for an **OPEN cell** against an **ELIGIBLE** backlog item; a `NEXT:` line in
   a run result is a backlog entry, never a dispatch justification.
2. **Write the task.** Copy `tasks/TEMPLATE.md` to
   `campaigns/<campaign>/tasks/<slug>.md`. Fill the `(model, hardware,
   workload SLA)` and the reuse-first option menu. Pin the metric hard, leave the
   method open. Bind the experiment's real-input suite, frozen original corpus,
   generation protocol and per-round semantic review requirements in its
   campaign/TASK evidence before dispatch. Per A4 the spec must pre-register an explicit **acceptance
   rule**: either a stable paired positive-gain anchor for an engineering
   `ENABLE`, or a numeric/external SLA for a major `WIN`. `≥5%` remains the
   default major-WIN label, not a minimum integration gain. A stable-gain rule
   has **no fixed positive effect-size floor**: do not require 1%, 5%, or a
   minimum absolute millisecond saving for source integration. Any positive
   gain that satisfies the prospectively fixed stability protocol and all
   guardrails is eligible as ENABLE, including sub-1% improvements. Require
   independent paired confirmation; a positive point estimate alone is not
   stability. Historical task contracts remain immutable: an owner-approved
   rule change takes effect through a dated amendment and new bounded tasks,
   never by relabeling old results or editing an active compiled contract.
   A stable-gain rule must name the pairing/noise criterion and the directional decision; an
   open-ended “improve” is not a contract. Also pin a **budget** (wall-clock /
   candidate cap; acceptance rule missed within budget → STOP, no auto-respawn)
   and a **headroom citation** (the recoverable share from a calibrated
   `profile_ops`/`roofline` report). Keep
   every workload-defining argument in the v2 front matter, then run
   `python -m orchestrate.task_contract campaigns/<campaign>/tasks/<slug>.md --strict`; prose-only
   benchmark parameters are not a dispatch contract. Campaign TASKs also pin
   the campaign's exact optimization-intake path/hash and selected admitted
   candidate ids (`none` is explicit), `lifecycle_policy_version: 1`, the
   campaign's exact `target_id`, one exact current `floor_item`, existing
   `recipe_ids`, and a registered active `direction_id`; prior phases need
   `record-floor` evidence.
3. **Dispatch a worker** through the campaign (separate session,
   agent-to-agent). Dispatch pins the current campaign integration commit; do
   not hand-cut a task from moving `main`:
   ```
   python -m enginetailor campaign dispatch \
     --name <campaign> --slug <slug>
   ```
   Run several in parallel — one slug/worktree/session each — to try different
   candidates or targets at once.
4. **Watch** until it reports:
   ```
   orchestrate/watch.sh <slug>       # RESULT.md + live pane
   ```
5. **Independently verify** — this is the final authority, don't take the
   worker's word:
   ```
   orchestrate/verify.sh <slug>      # guard -> smoke -> semantic evidence -> gate
   ```
   The **guard runs first** because a branch that edited the judges or the
   oracle makes every number meaningless — the teacher-forced gate compares
   graph-vs-eager *inside the worktree*, so an edited oracle passes its own
   gate self-consistently. A guard violation is an **auto-reject** regardless
   of the numbers. An op-level `report()` is not a substitute for any of this.
   Record your measured before→after numbers.
6. **Integrate or discard.** Only an optimization that passed *your* e2e re-run
   is eligible. The deterministic merge path source-squashes eligible
   WIN/ENABLE code into the clean `campaign/<name>` worktree and runs smoke on
   that exact result. STOP/FAIL source stays out of the integration lane. Once
   the campaign approaches scientific closure or its budget limit, dispatch one read-only final
   qualification from its exact tip; only that green, archived result permits
   `promote-target` to apply the bounded target delta to `main`. Then publish
   the strict orphan `target/<target-id>` source projection. Never merge
   `base` back into `main`.
   A terminal `stopped_incomplete` campaign may deliver that exact qualified
   version. Preserve its incomplete search status and unresolved directions;
   source qualification and delivery do not declare scientific saturation.
7. **Record it.** Record wins and losses in `RESULT.md`. The supervisor verifies the local archive. Route any
   `NEXT:`/remaining-lever findings into `BACKLOG.md` with their measured
   recoverable share. A ceiling below the optional major-WIN bar is not an
   automatic PARK when a prospectively defined stability anchor could admit a
   useful engineering gain; park only when the expected effect cannot be
   distinguished under the declared protocol or the implementation/maintenance
   cost is not justified. Missing measurement is not a backlog item. Then check
   the cell against EXPERIMENT §3 (A4): if a closure
   criterion is now met, propose the status flip in `CAMPAIGNS.md` with a dated
   argument — only the owner confirms it. And
   **curate the run's recipe drafts** (`recipes/`): accept, generalize the
   wording, or reject ("an outcome, not a lesson"). If the run re-verified an
   existing recipe on a new target, append to that recipe's `transfer:` line
   instead of duplicating; harvest drafts from rejected branches via the run
   archive. Archived results + exact archived diffs + a bounded runnable
   portfolio + transferable lessons (recipes) let the next task start smarter
   without growing maintained source for every trial.
   For direction lifecycle, use `parked` when an implementation is incomplete
   or faulty and record its reopen trigger. Use `abandoned` only with a cited
   code- or hardware-level mechanism showing the direction cannot help this
   workload; a flat metric or zero acceptance is not such a mechanism.
8. **Archive, then clean up.** The supervisor copies TASK.md, RESULT.md, the
   branch diff, and bounded evidence into `runs/<slug>/` in the main checkout,
   checks the candidate binding and saves file digests in local campaign
   state. Do not stage the archive. The local `runs/` is the experiment's
   raw dataset, so archiving is a *precondition* of cleanup. Never commit a
   record that a rerun regenerates (campaign state, events, receipts, logs,
   traces, profiles); see [what Git keeps](docs/ARCHIVE.md#what-git-keeps). Let the supervisor
   attempt safe cleanup or retry with `cli cleanup-task`; do not force-remove a
   worktree whose candidate ref, archive, or remaining paths cannot be proved.

---

## Why the tmux/worktree split (not one big agent)

- **Worktree** = blast-radius isolation. A worker can rewrite anything; the
  trusted oracle still judges it, and a bad branch is archived then deleted.
- **Separate session** = a clean context per task and true parallelism; the
  orchestrator keeps a small context (specs + verdicts), not the worker's noise.
- **Agent-to-agent** = the task file is a detailed, self-contained contract, so
  communication is a durable artifact, not a chat.
