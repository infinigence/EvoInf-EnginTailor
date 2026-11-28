---
name: enginetailor-engine-design
description: >-
  Design an EngineTailor target's complete execution path and bounded optimization
  experiments. Use for prefill/decode specialization, selective fusion or
  megakernel design, changes to execution order, state ownership, graph scope,
  memory layout or production boundaries, and bottlenecks beyond local kernel
  tuning. Keep routine local edits lightweight.
---

# Engine design from measured work

Make one target's execution path easier to understand and measurably better.
The target is its exact model revision, hardware, precision and workload.
Read `docs/PHILOSOPHY.md`, `docs/ARCHITECTURE.md` and the applicable `AGENTS.md`
from the repository root. Use `docs/AGENT-OPTIMIZATION.md` for the campaign's
planning and feedback interfaces. This skill does not authorize a campaign,
extend a budget or change an acceptance contract.

Each family declares its gates, frozen oracles, protected paths and model
loader once in `enginetailor/models/<family>/family.py`. The gate registry,
oracle guard, change policy and exporter read those manifests, so adding a
family and its `targets/<id>/` edits no central table.

## Trace the actual target

Start from the production entry and follow the selected forward, state updates
and generation or rollout schedule. Record concrete source locations for:

- The operation order and what work each boundary requires.
- Who allocates, initializes, mutates, commits, resets, reuses and releases state.
- Which inputs change between calls and which prepared values remain valid.
- Tensor precision, layout, strides, aliasing, shape range and output lifetime.
- Host/device synchronization, asynchronous completion, capture/replay rules and
  streams or their backend equivalent.
- What the benchmark times, what a profiler observes and what the judge checks.

Treat those facts together as the production protocol. Matching tensor shapes
does not establish a valid replacement: a candidate that measures a warmed,
preallocated callable may omit allocation or reset work required by production.
Do not exchange kernel time, callable wall time, module time and full request
latency. Label each, including the inclusion of preparation, copies, waiting,
state reset and output materialization. Record unavailable observations as unknown.

For a change to preparation, caching or graph lifetime, make the affected state
explicit: object, owner, creation, last use, release, reuse condition and size.
Separate logical bytes from observed simultaneous residency. A historical RSS
peak, allocator cache limit or source default does not establish current headroom.
If a missing observation decides whether the design fits, first propose a bounded
diagnostic under the task's existing authority. Do not infer that all reuse is
impossible from one resource-aborted implementation.

Use `skills/enginetailor-profiling/SKILL.md` from the repository root to choose
the evidence altitude; use only tools available for the pinned backend and worktree.
Separate measured bottlenecks, inferred causes and proposed changes. If
instrumentation changes synchronization or execution, bound its disturbance
before treating the observed shares as production headroom.

For claims that select or close a direction, use the compact decision evidence
record in `docs/AGENT-OPTIMIZATION.md#decision-evidence` from the repository root.
Label observations, inferences, conditional forecasts and unknowns. Sampled shader
work is not end-to-end recoverable time; achieved throughput is not a hardware
ceiling; historical unpaired differences do not define measurement resolution.
Such evidence can motivate a hypothesis without establishing its cause or a new
acceptance threshold.

## Specialize prefill and decode; qualify the complete workload

For autoregressive targets, profile and choose execution strategies separately
for prefill and decode at the declared batch, query length and KV length. Record
the selected kernels, layouts, tiling and compilation boundaries for each phase.
Existing shared implementations may remain selected when measurements support
them; specialization does not require duplicate engines or weights. For other
targets, use their actual stages and explain why prefill/decode does not apply.

Treat compute-heavy prefill and bandwidth/launch-sensitive decode as hypotheses,
not labels that replace measurement. Short prefills, large batches and long KV
contexts can change the bottleneck. Attribute device work, host submission,
synchronization and memory traffic where observable; keep missing evidence unknown.

Include the handoff: cache layout conversion, allocation, state readiness and
first-token materialization. Preserve cache ownership, offsets, masks, precision
and lifetime across both phases. Phase measurements are diagnostic filters; the
registered workload metric, TTFT/TPOT guardrails where applicable, real-answer
checks and independent verification decide admission. Never move required work
outside timing or trade away a guardrail to make one phase look faster.

## Choose fusion boundaries by net benefit

Use megakernel ideas to search for useful regions of the execution graph.
Distinguish dataflow fusion, which avoids intermediate materialization, from
device-side scheduling across operations, which may overlap loads and computation
or remove launch gaps. Graph compilation/replay is another option; compiling a
whole function does not prove it executes as one kernel. Assess each mechanism
against the actual backend's synchronization and resource capabilities.

For a proposed fusion, record:

- Phase, shape range, producer/consumer region and exact boundary to change.
- Work removed: intermediate bytes, launches, repeated work or waits, with a
  measured critical-path share and an estimated absolute saving. Avoid double
  counting overlapping costs; a smaller launch count alone is not headroom.
- Added costs: registers and spills, shared/threadgroup memory, reduced resident
  parallelism, synchronization, recomputation, layout conversion, compilation and
  any loss of an efficient upstream matmul or attention implementation.
- A discriminating comparison against the selected path and applicable library,
  graph or smaller-fusion alternatives, plus the result that would falsify the
  predicted benefit. Test only alternatives justified by evidence and budget.

Keep independent kernels when fusion loses on the declared workload. Expand a
region only when its dependencies and expected net benefit justify the cost;
there is no requirement to fuse all operations or try every possible partition.
Preserve required casts, reductions and state effects, and verify numerical and
semantic correctness. Local savings nominate a candidate; only stable end-to-end
gain under the prospective contract and independent verification admits it.

## Compare designs when the structure changes

For a change to ownership, lifetime, execution order, graph scope or a major
interface, compare at least two materially different designs before committing
to one. For example, compare a request-owned contiguous cache against shared
serving storage when both satisfy the target contract. Different filenames or
parameter values alone are not different architectures.

Keep the comparison small and grounded:

| Question | Evidence to record for each design |
|---|---|
| What work disappears? | Required operations, bytes, allocations or waits removed; measured share and expected absolute latency saving |
| Why should it help here? | Target preconditions and the production protocol it preserves |
| What would disprove it? | An observable outcome and the smallest discriminating experiment |
| What does it cost? | Implementation effort, worker time, accelerator time and independent verification time |
| What can regress? | State ownership, supported shapes, quality, memory use and workload guardrails |
| What remains simple? | Readable execution path, explicit selection rule and rollback |

Choose using those tradeoffs. A second opinion can expose a missed assumption;
agent votes or agreement cannot establish a performance gain. Do not require
multiple agents or a design contest for a routine local edit. If implementation
repeatedly violates a design's lifetime or interface assumptions, revise the
design and prediction before adding more compensating layers.

Consider larger reductions in work before cheaper implementations of the same
work: eliminate unnecessary work, avoid repeating it, reduce its amount, delay
it until needed, or remove it from the critical path. Parallelism and lower-cost
operations are useful when the measured dependencies and resource limits permit
them. This is a hypothesis menu, not a mandatory optimization sequence.

Do not introduce a universal engine superclass, per-operation wrappers, or a
backend framework for an unmeasured future requirement. Keep the chosen forward,
state ownership and execution schedule readable together.

## Turn the design into a bounded experiment

For operator/layer work, use `docs/OPERATOR-TASK-DESIGN.md` and section 1e of
`tasks/TEMPLATE.md` from the repository root. Verify skills in the actual worker
checkout, map profiling to existing authorized APIs, preserve live tensor layouts,
and predeclare native controls, confirmation and resume/accounting rules. These
records are reviewed instructions, not new compiler fields or device permissions.

Consult applicable recipes and their reopen conditions. Through the manager's
planning interface, record the hypothesis before the worker starts: exact base,
direction, measured boundary, state protocol, expected gain range, evidence,
falsifier, alternatives and implementation/verification cost. Numerical forecasts
are estimates; cite their basis and preserve uncertainty.

Use one causal hypothesis per bounded trial where practical. If components must
change together, name that dependency and avoid attributing a combined result to
one component without a separating measurement. Use the least expensive evidence
that can decide the next question:

1. CPU structural checks and bounded correctness/canary checks.
2. Paired measurements on affected workloads, with the registered state protocol.
3. The complete registered gate, frozen real-answer comparison and guardrails.
4. Independent supervisor verification before source integration.

Before implementing against an unfamiliar backend API, inspect the actual pinned
headers or implementation for the needed types, dimensions, layouts, address
spaces, synchronization and reduction semantics. Import success and documentation
examples do not prove this selection compiles or executes. Use an authorized
compile/correctness canary when that is the cheapest deciding evidence. Count
device compilation and canaries under the same owner, lock and budget as other
device work. If the service lacks that capability, record the gap for the manager;
this skill does not authorize a direct probe or an invented service action.

State how each plausible result changes the next choice. When a combined change
helps, consider a separating comparison if it affects what to retain or optimize
next; record why it is worth its cost or why attribution remains unresolved.
An API failure establishes an implementation fault at that boundary. It does not
measure performance or falsify the broader mechanism.

These are evidence stages, not alternate acceptance paths. Follow the task's
exact contract and `skills/enginetailor-acceptance/SKILL.md` from the repository root;
do not copy another target's numerical thresholds, change the oracle, or relax
the contract after observing a losing result. Check the harness can detect a
known perturbation when its sensitivity is uncertain; an inconclusive measurement
is not proof of no headroom.

The manager plans and dispatches; a worker executes one contract; the supervisor
controls independent verification and integration. Respect their existing branch,
lease, budget and terminal-state rules. On a single physical Metal device, multiple
worker slots permit concurrent lightweight analysis and preparation only. Model
loading, services, correctness, timing, profiling and recompilation share the
same Metal lock. Do not infer physical accelerator capacity from worker slots.

## Close the learning loop

Compare the recorded forecast with the outcome at the same measurement boundary.
Keep worker claims, controller verification/integration outcomes and manager
interpretation explicitly separate. A hashed manager review proves its provenance,
not independent numerical correctness. Missing independent metrics remain missing.

Record whether the mechanism was supported, falsified, inconclusive or not tested,
why, and what evidence would change that conclusion. Keep rejected and invalid
runs as well as wins; a chart containing only successive best values hides cost
and failed assumptions. Update an existing recipe's transfer conditions when the
same mechanism is tested again; create a new recipe only for a reusable lesson.

Repeated failures should change the hypothesis or evidence plan. They do not
establish saturation. Distinguish an implementation fault, insufficient measurement
sensitivity, exhausted budget and a demonstrated physical or contractual limit.
No advisory plan or review can resume a stopped campaign. Report unresolved
directions with their evidence and reopen conditions.

## Design references

This skill independently adapts methods; it does not install or execute either
upstream workflow. Local contracts and backend capabilities remain authoritative.

- pstack-claude at `bb5501ba40068aadcf3062b70376d576ef660e3f`:
  [architect](https://github.com/michael-denyer/pstack-claude/blob/bb5501ba40068aadcf3062b70376d576ef660e3f/plugins/pstack/skills/architect/SKILL.md)
  for tracing and structurally different designs; its
  [how](https://github.com/michael-denyer/pstack-claude/blob/bb5501ba40068aadcf3062b70376d576ef660e3f/plugins/pstack/skills/how/SKILL.md)
  tracing entry;
  [perf-issue](https://github.com/michael-denyer/pstack-claude/blob/bb5501ba40068aadcf3062b70376d576ef660e3f/plugins/pstack/skills/poteto-mode/playbooks/perf-issue.md)
  for reducing work; and
  [hillclimb](https://github.com/michael-denyer/pstack-claude/blob/bb5501ba40068aadcf3062b70376d576ef660e3f/plugins/pstack/skills/poteto-mode/playbooks/hillclimb.md)
  for measured, bounded iteration.
- The private KDA repository at `e99a6ce1f0ea69101bb03904b00d39ade988e708`:
  task design guide (private KDA repository, not distributed)
  for the production protocol ABI, measurement boundaries, explicit falsifiers
  and staged evidence. Its CUDA-specific thresholds and tools are not defaults
  for an EngineTailor target.
