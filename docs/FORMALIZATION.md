# FORMALIZATION — a scoreable checklist for agent-optimizability

**Historical research draft:** the README references and illustrative scores
below belong to an earlier research narrative. They have not been revalidated
against the current code or the revised navigation README. Use
[docs/ARCHITECTURE.md](ARCHITECTURE.md) for current organization policy and the
[source map](../enginetailor/models/README.md) for actual support scope. This draft is
not a current architectural conformance report.

> **DRAFT for human review.** This is paper-support material (§2, "gap 2"): it
> turns the informal agent-constraints × substrate-properties matrix in
> [README.md](../README.md) ("Why this engine is agent-native") into an
> operational rubric. Every criterion is meant to be *checked*, not felt.
> Claims about SGLang use only facts stated in README.md; anything not directly
> evidenced in this repo is marked **illustrative** or **hypothesis**.

## 0. What this formalizes

The README's central claim is that an inference-engine substrate is
*agent-optimizable* to the degree that it inverts five constraints an autonomous
agent works under (constraints a human engineer does not share). This file
restates those five constraints as **axes**, and for each defines:

1. the substrate **property** that answers the constraint,
2. a **scoreable criterion** — a 0/1/2 test an arbitrary engine either passes or
   not — with the boundaries between scores made concrete, and
3. what **evidence** would settle the score (a file you can open, a command you
   can run), so the grade is auditable rather than asserted.

The unit being graded is the engine's **unit of optimization** — the smallest
thing an agent changes in one edit-verify-measure cycle (in this repo, an `Op`;
in SGLang, an attention backend + its wiring). A substrate scores well when that
unit is small, self-judging, and fast to exercise.

Total score is out of **10** (five axes × 0–2). It is a *relative* instrument
for comparing substrates on the same task, not an absolute quality score for an
engine — a fast production engine can be a poor agent-substrate and vice versa.

There are two useful scopes. The **unit of optimization** is what one experiment
changes. The **bounded target closure** is what the Agent must read to understand
and reproduce one complete engine: its target, observed capabilities, selected
model/execution path and backends, oracle/gate interfaces, and relevant
experience. The closure should grow with the selected target, not with the
repository-wide cross-product of models × hardware × precisions × workloads.

---

## 1. The five axes

### A1 — Bounded context: the unit fits in one readable whole

**Constraint.** The agent cannot hold the whole engine in its context window;
it can only reason about what it can read at once.

**Property.** The unit of optimization is legible in isolation — its reference,
its alternatives, and its correctness/speed tests live where one read reaches
them, not scattered across the engine.

**Scoreable criterion (count the files a single-unit change touches):**

| score | test |
|---|---|
| 0 | changing one unit requires edits entangled across **>3** files, or the unit cannot be understood without also loading global state objects (batch/context structs, memory pools). |
| 1 | one primary file, but comprehension or the change still depends on **≤3** shared files that must be read together. |
| 2 | the unit is a **single self-contained** artifact: reference + variants + input-gen + check + bench readable in one file, no global-state entanglement. |

**Evidence:** the diff of a real one-unit change; a `grep` for how many files
reference the unit's wiring.

### A2 — No standing intuition: correctness is a value the unit returns

**Constraint.** The agent has no learned "feel" for whether a kernel it just
wrote is right; it cannot glance and *know*.

**Property.** Each unit ships a runnable oracle — a naive, obviously-correct
reference plus a checker — that emits an explicit correct/incorrect value the
agent reads, rather than requiring the agent to judge.

**Scoreable criterion:**

| score | test |
|---|---|
| 0 | correctness is **end-to-end and implicit**: there is no per-unit reference; judging a change means reading generated output and deciding if it "looks right." |
| 1 | a reference exists but only at whole-engine scope, or the check requires assembling harness code by hand each time (no standing per-unit `check`). |
| 2 | every unit has an **in-tree reference + one-command checker** that returns an explicit verdict (`IDENTICAL`/`DIVERGED`, or top-1 %); correctness is read, not judged. |

**Evidence:** does opening the unit reveal a `reference` and a `check` that run
without a cluster? Does the checker print a verdict token?

### A3 — Wrongness is silent and cascades: verify gates trust

**Constraint.** When the agent is wrong it is wrong *quietly* — a subtly-broken
kernel yields wrong tokens, not a crash, discovered (if ever) far downstream.

**Property.** The substrate forces verification *before* a speedup is trusted,
and the acceptance test is powerful enough to convict a broken kernel while
acquitting a numerically-faithful one — so "faster" can never be accepted
without "still correct."

**Scoreable criterion:**

| score | test |
|---|---|
| 0 | no gate between "measured faster" and "accepted"; a faster-but-wrong change can be kept. Or the only correctness bar is one that **false-rejects faithful kernels** (e.g. free-running bit-identity), so it is routinely bypassed. |
| 1 | a gate exists but is advisory / manual, or its threshold is not calibrated against a known-broken control (no demonstrated separation between faithful and broken). |
| 2 | acceptance is a **mandatory, calibrated e2e gate**: a documented threshold that a negative control fails and faithful kernels pass, run every time before a win counts. |

**Evidence:** a calibration record showing the broken-control score, the
faithful-baseline score, and the threshold between them (this repo:
[CALIBRATION.md](CALIBRATION.md) §1 — control 14.1%, baseline 100%, gate 98%).

### A4 — Optimizes by search, not insight: the bottleneck names itself

**Constraint.** The agent finds wins by trying and measuring, not by expert
hunch; it needs a *signal* pointing at where the headroom is.

**Property.** Profiling is a cheap, in-loop primitive that reports *where the
time actually goes* (wall vs. real kernel time, launch-bound vs. compute-bound)
in a form the agent can act on directly — not a heavyweight separate ritual.

**Scoreable criterion:**

| score | test |
|---|---|
| 0 | finding the bottleneck requires a **separate, heavy profiling apparatus** (live cluster, external tools) not runnable in the edit loop; the signal is not routinely available. |
| 1 | profiling is available but reports a **misleading metric** (e.g. GPU-timeline occupancy that hides launch-bound idle), or must be assembled by hand each time. |
| 2 | one command **names the bottleneck in an actionable number** (wall vs. kernel time, % idle) and distinguishes launch-bound from compute-bound. |

**Evidence:** a `profile` command in-tree that separates wall from kernel time.
This repo: `profile.py` finds decode is launch-bound (~14 ms work stretched to
~324 ms wall, 96% idle) — README §"The optimization loop".

### A5 — Feedback must be fast and local: one cycle is seconds, in-process

**Constraint.** A slow edit-verify-measure loop serializes the agent and stalls
it; each try must be cheap or exploration collapses.

**Property.** A full comprehend→change→verify→measure cycle runs locally, in
seconds, in-process, on real (not toy) weights — no cluster, no multiprocess
launch, no giant model required to get a real number.

**Scoreable criterion:**

| score | test |
|---|---|
| 0 | a single cycle needs a **GPU cluster / multi-process launch / very large weights**, costing minutes-to-hours per try. |
| 1 | one GPU suffices but the loop still pays heavy fixed cost per try (subprocess scheduler/tokenizer forks, multi-minute model load) that dominates a small change. |
| 2 | a cycle is **seconds, single device, in-process**, on a real model of a size that fits one accelerator (op-level filter runs even CPU-only). |

**Evidence:** wall-clock of one filter run; whether a smoke/op harness runs
without weights (this repo: `smoke` is CPU-only seconds; `demo cpu` needs no
model).

## 1.1 Structural target-closure checks (not part of the 10-point score)

The five axes grade the edit loop and remain unchanged. The following
pass/fail checks guard whether that loop still scales when targets accumulate:

| check | pass condition | decisive evidence |
|---|---|---|
| **T1 explicit target** | model, hardware, precision, workload identity, and service shape are represented in one validated `TargetSpec`; numeric SLA thresholds remain in the task contract | canonical serialized spec and schema/version |
| **T2 observed capability** | device and backend availability are captured once, separately from policy; recorded device identity is checked against the target, including SM when the target names it explicitly | immutable `CapabilitySnapshot`; runtime startup probes the host and treats a supplied snapshot only as an equality assertion |
| **T3 explicit execution** | selected model path, scheduler, memory/KV policy, kernels, precision, and service shape are in one deterministic `ExecutionPlan` | canonical serialization, stable hash, round-trip test, and meaningful plan diff |
| **T4 bound export** | the deployed runtime closure and qualification evidence bind the exact target and plan | manifest/receipt includes the plan hash and rejects a changed plan |

The required compilation order is:

```text
TargetSpec -> CapabilitySnapshot -> ExecutionPlan -> Exported Engine
```

An Agent may maintain a mutable **`OptimizationPlan`** containing hypotheses,
candidate order, intermediate measurements, and rejected directions. It fails
T3 if that search state is treated as the runtime plan. The `ExecutionPlan`
contains only verified, owner-selected runtime decisions and is suitable for
replay; the exported engine does not ship the Manager's search policy.

Environment variables can be accepted during migration only at a named legacy
adapter boundary. They pass T3 when they are parsed and validated once into the
typed plan and no model/token path re-reads ambient environment state. A frozen
environment for an unported backend is then a compatibility projection of the
plan, not a peer source of authority.

Knowledge retrieval also belongs outside the deployed runtime. An Experience
Database passes the provenance check when it is a logical index whose records
resolve to `runs/`, `EXPERIENCE.md`, `Op.variants`, and `recipes/`; copying
outcomes into an opaque replacement store would make the evidence harder, not
easier, for an Agent to audit.

The current Qwen3 export-schema-V2 slice supplies the structural mechanism for
T1–T4: canonical target/capability/plan JSON, semantic recompilation on load,
stable plan hash, a qualified plan sidecar, cross-binding through receipt,
portable contract, engine config, manifest and bundle identity, and a launcher
that calls `Engine.from_plan`; qualification constructs that lane and performs
one real generated token while asserting the receipt-bound expected plan hash.
Feature-specific DeepGEMM capability markers,
startup-bound compatibility seams, fail-closed optional backends, and a
serialized source-SwiGLU shape portfolio keep the plan equal to the execution
policy rather than merely a preferred path. This does not by itself assert a
numeric SLA: benchmark outputs are still recorded for review rather than
parsed into a machine-checked performance claim. Existing V1 exports use a
version-compatible legacy constructor adapter; Llama does not yet claim
plan-bound T4.

---

## 2. Worked scoring — enginetailor (this repo)

Grounded in README.md, docs/PHILOSOPHY.md, AGENTS.md, and CALIBRATION.md.

| axis | score | grounded justification |
|---|---|---|
| **A1 bounded context** | **2** | One op = one file (`ops/*.py`) bundling reference + variants + `make_inputs` + `check` + `bench` (README §"The idea"). Optimizing attention is "open `ops/attention.py`, add a variant." No `ForwardBatch`/memory-pool entanglement. |
| **A2 no intuition** | **2** | Every `Op` carries a naive `reference` oracle and a `check` that returns `IDENTICAL`/`DIVERGED`; `harness.py` + `bench_*.py` make correctness a read value (README §"Why agent-native", "correctness is a value the agent can read, not a judgment it has to make"). |
| **A3 silent wrongness** | **2** | `python -m enginetailor.models.qwen3.gate` is the sole, mandatory acceptance authority: teacher-forced top-1 ≥98%, "Paris" probe, batched/prefix regression, run every time (AGENTS §worker-4). Calibrated: negative control scores 14.1%, faithful baseline 100%, threshold 98% (CALIBRATION §1) — demonstrated separation. |
| **A4 search not insight** | **2** | `profile.py` reports wall vs. actual kernel time and names decode as launch-bound in one number; README notes a naive GPU-timeline metric would hide this and the profiler was itself debugged to tell the truth. |
| **A5 fast local feedback** | **2** | Op filter is seconds, in-process, CPU-or-CUDA; `smoke` runs CPU-only in seconds with no weights; the real target is a 4B model on one GPU, not 671B on a cluster. The demonstrated agent run closed the whole loop in ~11 min (README §"Proof"). |
| **total** | **10 / 10** | The substrate was *designed against this rubric* — it is the reference implementation of a 2 on every axis, so a perfect score is expected, not surprising, and is not independent evidence of the rubric's discriminating power. |

**Caveat (honest):** enginetailor scoring 10/10 is close to tautological — the
axes are lifted from the same README section that describes enginetailor's design
intent. The rubric earns its keep only if it *also* scores other substrates
informatively; the contrast below is where it does work.

---

## 3. Contrasting scoring — production SGLang (ILLUSTRATIVE)

> **Illustrative and deliberately rough.** Scored using **only** facts stated in
> README.md's "what makes SGLang hard to optimize" table and agent-native
> section. It is not a measurement of SGLang and does not draw on SGLang
> internals beyond README's claims. A real score would require running the
> rubric against the actual codebase. Treat every cell as "what README's stated
> frictions imply," not "what was measured."

| axis | score | basis (README claims only) |
|---|---|---|
| **A1 bounded context** | **0** | Swapping one attention kernel touches **~6 files** (new backend → `attention_registry` → `model_runner.init_attention_backend` → 3 CUDA-graph runners → `server_args` flag → `ForwardBatch` fields); `srt/` ~590k lines, ~30 attention backends; the kernel "can't be lifted out of `ForwardBatch`/memory-pool entanglement." >3 files + global-state entanglement ⇒ 0. |
| **A2 no intuition** | **0** | README: "correctness is end-to-end, implicit, and silent when wrong." No per-unit oracle described; the closest isolated kernel test (`test_dsa_indexer.py`) is 1,677 lines and GPU-gated. ⇒ 0. |
| **A3 silent wrongness** | **1** *(hypothesis)* | A subtly-wrong kernel yields "wrong tokens, not a crash" — the failure the gate is meant to catch. SGLang *does* have end-to-end tests, so a gate of a kind exists (score not 0), but README describes no calibrated per-change acceptance threshold separating faithful from broken at unit scope. Marked **hypothesis** — README does not characterize SGLang's CI gate power, only that correctness is "end-to-end and implicit." |
| **A4 search not insight** | **1** *(illustrative)* | Profiling is possible but README frames it as "a heavy separate ritual on a live cluster" rather than an in-loop one-number signal. Not 0 (profilers exist), not 2 (not a cheap in-loop primitive by README's account). |
| **A5 fast local feedback** | **0** | "Even 'offline' `sgl.Engine` forks scheduler/tokenizer subprocesses. Any real number needs a GPU, real weights (DeepSeek-V2 is 671B), and often a distributed setup" — minutes per try. ⇒ 0. |
| **total** | **~2 / 10** | Low on every axis the substrate was built to invert — which is the paper's point: SGLang is optimized *for the machine*, not for an agent changing it. |

The two A-cells scored 1 (A3, A4) are the honest boundary: README asserts the
*friction* but not enough about SGLang's tooling to justify a hard 0, so they
sit at 1 and are flagged. Everything at 0 is directly quoted friction.

---

## 4. How to use the rubric on a new substrate

For an arbitrary engine `E` and a pinned task `(model, hardware, workload)`:

1. **Name the unit of optimization and bounded target closure** in `E` — the
   smallest thing one edit-cycle changes and the complete slice needed to
   reproduce the chosen target. (The unit choice drives every axis; state it
   explicitly.)
2. **A1:** make the change, `grep` the files it touches. >3 or global-state ⇒ 0.
3. **A2:** open the unit — is there an in-tree reference + one-command checker
   returning a verdict? No ⇒ 0, only whole-engine ⇒ 1, per-unit ⇒ 2.
4. **A3:** find the acceptance gate. Is there a calibration record with a broken
   control below threshold and a faithful baseline above it? No control ⇒ ≤1.
5. **A4:** run the profiler. Does one command name the bottleneck as an
   actionable number, distinguishing launch- from compute-bound? Misleading
   metric ⇒ 1.
6. **A5:** time one full cycle. Cluster/multiprocess/huge-weights ⇒ 0; seconds
   in-process on a real model ⇒ 2.
7. **T1–T4:** inspect the target, capability, execution, and export contracts.
   Verify the runtime selection can be replayed from explicit immutable data
   without relying on ambient process state.

Report the five scores and the total, and — following this repo's discipline —
cite the *evidence* (file, command, or measured number) behind each cell.
A score without its evidence "does not count" (the AGENTS.md rule, applied to
grading).

## 5. Known limitations of this checklist

- **Not orthogonal.** A2 and A3 both concern correctness (unit-level oracle vs.
  acceptance gate); A1 and A5 both improve with a smaller unit. The axes trade
  clean separation for tracking the README's five constraints one-to-one.
- **Unit-choice sensitive.** The whole score pivots on what you call "the unit."
  A generous choice (a whole subsystem) or a stingy one (a single kernel) moves
  A1/A5 by a full point. State the unit up front.
- **Says nothing about ceiling.** A perfectly agent-optimizable substrate can
  still have a low performance ceiling; this rubric grades *optimizability by an
  agent*, not the quality or speed of the resulting engine.
- **SGLang column is illustrative.** It is derived from one repo's README, not
  from SGLang. It should be replaced with a measured scoring before any
  load-bearing use in the paper.
