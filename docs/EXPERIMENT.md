# EXPERIMENT — the protocol (pre-registered)

This file defines what the headline experiment *is*, before it runs. Written
in advance so "the agent did it autonomously" is a checkable claim, not an
anecdote. Companion: [docs/CALIBRATION.md](CALIBRATION.md) (why the gate's
numbers are evidence), [AGENTS.md](../AGENTS.md) (the operating rules under test).

## 1. Claim under test

**H1.** Given an agent-native substrate (legible units, a readable correctness
oracle, second-scale feedback, archived run outcomes), an autonomous agent
system — one orchestrator dispatching worker agents — can *self-evolve* an LLM
inference engine for one pinned target `(Qwen3-4B, 1x SM100, batch=1 decode
latency)`: repeatedly finding, verifying, and integrating optimizations with
no human code edits, until the metric approaches the hardware roofline.

**H2 (cross-cell transfer).** A frozen snapshot of verified experience from the
RTX 5070 and SM100 source cells — recipes, measured bottleneck mechanisms,
costed wins/losses, and executable kept variants — reduces the cost of
reaching the first verified win on a previously unseen target cell, compared
with an otherwise identical cold-start worker. The target gets a fresh oracle
and a freshly calibrated gate; source memory may guide search, but it never
supplies the target's correctness verdict or target benchmark result.

H1 remains the autonomous single-cell claim. H2 is the deliberately scoped
generalization test: it measures transfer of *optimization mechanisms*, not a
claim that one engine or one recipe is universally optimal.

## 2. Definitions

**One cycle** = task spec → `spawn.sh` dispatch → worker loop (reuse →
measure → optimize → gate) → RESULT.md → orchestrator `verify.sh` (guard →
smoke → gate, independent re-run) → merge / keep-on-branch / reject →
record costs in RESULT.md → `archive.sh` → cleanup.

**Autonomy rule.** Inside a cycle, humans (and the orchestrator on `main`)
edit no engine code. The human role is: choosing the target, launching
commands, paying for compute. Any human code intervention is recorded in that
run's `runs/<slug>/META.md` and flags the cycle ASSISTED — assisted cycles
stay in the record but not in the headline curve.

**Verified win** = orchestrator's own `verify.sh` all green (a worker's claim
is never sufficient — see AGENTS orchestrator-step-5).

## 3. Stopping rule

**Prospective Metal amendment, 2026-10-09:** New local Metal stages under the
owner's continuous-optimization request use the stricter
[evidence-closed standard](METAL-OPTIMIZATION-PROGRAM.md). Three STOPs or three
cycles without a5% WIN trigger replan, not saturation. Historical contracts and
recorded verdicts below remain immutable.

*(Amended by **A4**, §5c: §3.3 carries a 5% minimum effect size; §3 is executed
mechanically via the cell-status ledger in `CAMPAIGNS.md`, fed by
`BACKLOG.md`.)*

The run ends when any of:
1. the task-spec goal is met and no further spec is issued;
2. a written roofline argument (CALIBRATION.md §2 terms) shows the remaining
   gap is within ~2x of the memory-bandwidth floor; or
3. **saturation**: 3 consecutive cycles with no verified win **≥5% on the
   cell's pinned end-to-end metric** (A4; sub-bar verified wins stay recordable
   and merge-eligible but do not reset the counter).

## 4. Recorded per cycle (the dataset)

From `runs/<slug>/RESULT.md` and its supporting evidence:
wall-clock (dispatch → TASK-DONE), candidates tried, gate runs, verdict per
candidate (incl. rejects), metric before → after (median of 5, gate's
manifest), and the cumulative-speedup curve across cycles — the headline
figure. Points already on the curve: eager 365 → graph 21.2 → QKV fusion
~18.0 → FlashInfer rmsnorm 13.6 → fused residual-add+rmsnorm 13.2 ms/tok.
The later 2.79--2.80 ms/tok SM100 environment-repair baseline is annotated as
an environment change, not an autonomous win.

## 5. Ablations — what makes the substrate necessary?

Each ablation: same task spec, fresh worktree, ≥2 runs, compare §4 metrics
against the full-substrate arm. Hypotheses stated now, tested later:

| arm | removed | hypothesis | existing evidence |
|---|---|---|---|
| A | prior-result and recipe retrieval (instruction only) | re-runs known losers; more wall-clock per win | — |
| B | op-level filter (e2e gate only) | fewer candidates tried per hour; slower convergence | — |
| C | teacher-forced gate → old free-running bit-exact | false-rejects faithful kernels | measured 2026-07-11: correct baseline scored 14%; every fused kernel rejected |
| D | kept-variant discipline (rejects deleted) | rejected hypotheses cannot re-qualify when the gate moves | flashinfer rmsnorm: REJECTED under bit-exact, re-qualified under top-1 |

C and D already have observational evidence from the repo's own history; the
ablation runs make them controlled.

**Mechanisms** (`orchestrate/ablate.sh <A|B|C|D> <slug> <task-file>` prepares
the modified worktree, then hands off to spawn.sh): arm A instructs the worker not to consult prior runs, recipes or Git history.
Arm C replaces the acceptance authority with
`enginetailor.gate_legacy` (free-running token-identity — the retired bar) via
the task contract; arms B and D are **instruction-level** (a protocol
addendum appended to TASK.md forbidding the op filter / kept-variants), with
compliance checked post-hoc from RESULT.md and the transcript — this is the
honest mechanism for behaviors that live in the worker's process, and it is
disclosed as such. Ablation branches are measurement runs: they are archived
and harvested for §4 metrics but NEVER merge-eligible (verify.sh's guard
rejects arm C by construction — that is expected, not an error).

## 5b. Cross-cell transfer experiment (H2)

The source snapshot is frozen before target dispatch and contains only entries
with provenance in the two completed source campaigns:

- `qwen3.5-2b / RTX 5070`: hybrid-attention decode experience, including
  verified wins and mechanistic rejects;
- `qwen3-4b / SM100`: pure-KV decode/prefill experience, including verified
  wins, rejects, and environment-qualified measurements.

Every transferred item retains its target, hardware, software manifest, gate
verdict, and cost fields. Environment-specific or provisional observations are
marked as such and cannot be presented as portable wins.

### Target selection

Choose the target model and hardware **before** opening any target worktree or
running its baseline. Prefer a strict target whose model and hardware are both
absent from the source snapshot. If the available machine forces a weaker
design, use a compositional target (a previously seen model on new hardware,
or a new model on previously seen hardware) and label it that way in the paper;
the model×hardware pair must still be unseen.

### Arms and controls

Use the same agent version, task specification, compute budget, dispatch
policy, and target gate across all arms. Randomize run order and use at least
three independent dispatches per arm when compute permits.

| arm | information visible before target search |
|---|---|
| cold | generic operating rules and community-kernel inventory; empty target ledger/portfolio |
| recipes | cold information plus source recipes, stripped of target-specific results |
| full transfer | recipes plus source ledger mechanisms and executable kept variants, with provenance intact |

The target oracle, teacher-forced trajectory, 98% threshold, semantic probe,
negative control, and regression checks are created or calibrated separately
for every arm. No target result, target gate score, or target-specific winning
variant may enter the source snapshot.

### Endpoints and decision rule

Primary endpoint: wall-clock **time-to-first independently verified win**;
no-win runs are right-censored at the fixed budget. Secondary endpoints are
candidate count, gate-run count, total wall-clock cost, transfer-hit rate, and
the best final verified speedup at the budget limit. Report both absolute
values and the ratio to cold start, with per-run spread.

H2 is supported only if transfer lowers the primary convergence cost without
reducing final verified quality. For every transferred item, classify the
outcome as a transfer hit, a wrong transfer, or not applicable; a fast but
unverified candidate is never a transfer success. The artifact must preserve
the frozen source snapshot, target-selection timestamp, arm assignment, and
all target run archives.

## 5c. Amendments (recorded scope changes — dated, before the affected runs)

**A1 (2026-07-13) — headline cell moves to SM103.** H1 was registered on
(Qwen3-4B, 1x SM100, batch=1 decode latency). The external anchors (vLLM,
SGLang) could not be installed on the SM100 box and were measured on SM103;
the specialist-vs-generalist comparison (tasks/qwen3-4b-sm103-anchor-gap.md)
is therefore run on **(Qwen3-4B, 1x SM103, batch=1)**. The SM100 ladder
(cycles 1–4) remains valid evidence for the *method*; the anchor comparison
and any headline "vs production" claim are SM103-only. Recorded before the
anchor-gap dispatch reports.

**A2 (2026-07-13, amended by H2) — broad replication remains deferred.**
Dense-size replication (Qwen3-1.7B/14B) and a MoE bring-up (Qwen3-30B-A3B)
remain **deferred to the follow-up paper** to protect the MVP: one target,
exhaustively verified (anchor-gap + ablations + the pre-registered H2 transfer
test), beats four targets done shallowly. This paper may make only the narrow
H2 claim: a frozen 5070+SM100 source snapshot lowers measured convergence cost
on one pre-declared unseen target pair, with fresh target calibration. That is
not a general multi-model claim or a leaderboard. Prerequisite infra for broad
replication (HF-transformers oracle bring-up script, per-target gate
recalibration) is documented in the 2026-07-11 roadmap discussion, not built.

**A3 (2026-07-16) — anchors return to SM100; assisted edge campaign reported
outside H1.** (1) SGLang 0.5.15 now installs and runs on the SM100 box
(docs/PROGRESS.md snapshot 2026-07-16); vLLM install will be re-attempted under
the aligned env. The specialist-vs-generalist anchor comparison is therefore
re-registered on the **original H1 cell** (Qwen3-4B, 1x SM100, batch=1),
superseding A1's SM103 move wherever anchors prove measurable on SM100; the SM103
anchor numbers remain valid recorded evidence and are reported as such.
Recorded before the SM100 anchor runs. (2) The (Qwen3.5-2B, RTX 5070) campaign —
ASSISTED throughout under §2's autonomy rule — will be reported in the paper as
a **disclosed human-agent-teaming demonstration on an edge cell** and may serve
as the paper's headline economic result; it makes NO autonomy claim and
contributes no points to the H1 curve. H1's autonomy claim remains scoped to
the Qwen3-4B cells. Owner's decision (paper-spine change), recorded same day.

**A4 (2026-07-18) — minimum effect size, dispatch budgets, mechanical closure.**
Adopted after observing the failure mode the un-amended §3 permits: agents
reliably produce small verified wins (1–3%) that reset §3.3's saturation
counter, and each result's `NEXT:` lever supplies the "further spec"
that keeps §3.1 from ever firing — so campaigns never terminate. Four changes,
recorded before any run they affect:

1. **Effect bar.** §3.3 saturation now counts only verified wins **≥5%** on the
   cell's pinned e2e metric. Sub-bar wins remain recordable, merge-eligible,
   and ledger-worthy; they just don't keep the campaign alive.
2. **Pre-registered dispatch.** Every task spec must state, *at dispatch*:
   (a) a WIN bar (≥5% e2e or an explicit external-anchor/SLA target), (b) a
   budget (wall-clock and/or candidate cap), and (c) a **headroom citation** —
   the recoverable share from a calibrated `python -m enginetailor.profile_ops`
   / `enginetailor.roofline` report (measured peaks from `runs/calibrate/`, not
   nominal, wherever the box has been calibrated). Bar missed within budget →
   STOP recorded in RESULT.md; no auto-respawn of the same lever.
3. **Cell-status ledger.** `CAMPAIGNS.md` tracks every
   (model, hardware, workload) cell as OPEN / CLOSED-ROOFLINE / CLOSED-PARITY /
   CLOSED-SATURATION / PARKED, each closure with a dated argument citing its
   archived RESULT.md evidence. §3.1–3.3 are *executed* by flipping a cell's status
   there. Agents may propose closures and reopen-triggers; only the owner
   opens or reopens a cell.
4. **NEXT-lever routing.** `NEXT:`/remaining-lever findings in RESULT.md
   are appended to `BACKLOG.md` as hypotheses
   carrying their measured recoverable share — never dispatched directly.
   Items with ceiling <5% e2e are auto-PARKED. The orchestrator dispatches
   only ELIGIBLE backlog items belonging to OPEN cells.

Rationale: optimization is a scalar objective with no natural zero — stopping
must come from budgets and effect-size thresholds, not from the idea stream
drying up (it never does). The headline claims (H1 curve shape, H2 transfer)
gain ~nothing from further sub-5% wins; remaining compute goes to §7's pending
protocol items.

**A5 (2026-07-18) — quality evidence and precision classes for claims.**
The teacher-forced top-1 gate is calibrated for the faithful-kernel class;
for semantic-class changes (quantization, math outside the faithful class) it
bounds breakage but does not establish quality parity. Two rules, recorded
before any run they affect (design pre-registered in
[docs/QUALITY-EVAL.md](QUALITY-EVAL.md)):

1. **Claim rule.** Any headline number produced by a semantic-class config
   must attach a quality-eval artifact (Tier-1 Δppl ≤1% on every slice;
   controls proving the eval convicts). The gate remains sole *merge*
   authority; the eval gates *claims*.
2. **Two-board rule.** Anchor comparisons are precision-parity board or
   deployment board (each engine's best shipping config, quality attached) —
   a "beats X" claim never crosses boards. Precedent: the 2026-07-17
   fp8-fair-anchors claim-downgrade. The ollama deployment anchor is Q8_0
   (owner decision 2026-07-18), F16 remains the parity anchor.

**Repeat-run convention.** Across-run spread (§6 agent nondeterminism) uses
slug suffixes: `<slug>-r2`, `<slug>-r3` — one worktree/branch/archive per
run, zero special tooling; META.md and EXPERIENCE lines carry the suffix.

**A6 (2026-10-03) — stable positive gains have no integration size floor.**
The owner explicitly removed the M4 campaign's 1% ENABLE threshold: every
stable positive improvement is to be adopted subject to unchanged correctness,
semantic review and declared resource guardrails. This applies prospectively
to new task contracts. Use pre-registered paired measurements and independent
paired confirmation as defined in the optimization floor; a positive median
alone is insufficient. There is no fixed minimum percentage or absolute time
saving. The 5% major-WIN label remains a reporting category, not an integration
requirement. This supersedes A4's automatic parking by effect size and any
later 1% task-template default, but does not rewrite historical measurements,
verdicts or immutable dispatched contracts. Previously threshold-only rejects
may receive bounded confirmation under the new rule against the current tip;
they are not automatically wins. Preserve failed draws and prohibit optional
stopping. Budget limits and unresolved-coverage reporting remain in force.

## 6. Threats to validity

- **Agent nondeterminism.** Log the worker model/version per run (spawn.sh's
  `ENGINETAILOR_MODEL`); report across-run spread, not single anecdotes.
- **Hardware variance.** Median-of-5 timing, environment manifest in every
  RESULT.md; same machine for a whole arm.
- **Contaminated knowledge.** Workers may know engine tricks from training.
  Accepted: H1 claims verified *integration* on a novel substrate, not novel
  invention. The gate, not the agent's confidence, decides.
- **Gate power.** 98% top-1 tolerates rare wrong steps (CALIBRATION §1);
  batched/prefix regression stages + the suspicious-win escalation (256
  tokens, second prompt) bound it. The negative control proves the gate
  convicts.
- **Single autonomous target.** H1 remains intentionally pinned to one
  autonomous cell. H2 is a separate transfer test with a frozen source
  snapshot and fresh target judge; it does not turn the H1 ladder into a
  general multi-model leaderboard.
