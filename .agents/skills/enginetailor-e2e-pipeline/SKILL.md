---
name: enginetailor-e2e-pipeline
description: >-
  Manager playbook for driving a whole-model, end-to-end optimization campaign
  as an ordered pipeline: discover the real execution path, measure a baseline
  with per-module time shares, capture production shapes, build and admit
  frozen tasks, tune selected blocks then the whole layer then declared routes,
  integrate, accept with paired A/B on the real serving path, and—when a
  downstream serving engine (APXinf, SGLang, vLLM) is declared—continue through
  post-migration serving-reality audit and engine-level optimization. Use when
  planning or replanning a campaign whose goal is an end-to-end speedup, when
  deciding which modules deserve a worker task, when ordering block/layer/route
  tasks, when designing the final e2e acceptance (A/A noise floor, semantic
  quality judge, tail-latency rule, fast vs full suite), or when designing a
  post-migration serving-engine optimization stage (prefix-cache integrity,
  long-context memory walls, sampling coverage, continuous batching). Adapted
  from the e2e-opt-agent controller. Does not start, renew or widen a campaign.
  Chinese asks: "端到端优化流程", "怎么切任务", "按占比选模块", "block/layer 顺序",
  "接回框架", "e2e 验收", "A/A 噪声底", "语义质量判官", "fast/full 套件",
  "推理引擎下继续优化", "迁移后优化", "长上下文内存墙", "前缀缓存一致性".
---

# Drive an end-to-end campaign as a pipeline of evidence

The e2e-opt-agent controller ran one deterministic DAG per parallel layout:

```text
discover ─► baseline ─► capture ─► block.* (parallel) ─► layer ─► route.* ─► integrate ─► round ─► e2e
```

In EngineTailor, the same pipeline runs inside the floor order, with an
optional post-migration stage when the target delivers into a production
serving engine (APXinf, SGLang, vLLM):

```text
intake ─► calibrate acceptance (A/A, negative + positive control) ─► discover ─► baseline + shares
       ─► focused intake ─► coverage rows + applicable recipes ─► capture/task build
       ─► block.* ─► layer ─► route.* ─► integrate ─► fast rounds ─► final qualification
       ─► [downstream serving engine] migrate (enginetailor2apxinf)
       ─► serving-audit (5-axis) ─► serving-opt.* ─► serving-qualify
```

EngineTailor has no second scheduler. This skill maps each stage to an
existing manager primitive: a registered direction with `--depends-on`, a
bounded TASK with a `purpose`, a `record-experiment-plan`, and the supervisor's
independent verdict. The campaign lifecycle, floor checklist, dispatch
preflight and merge policy in `orchestrate/campaign/templates/MANAGER.md` stay
authoritative. Exact mapping: `references/stage-map.md`.

The one law carries over unchanged: **workers only change code; every number
that drives a decision is re-measured by a frozen tool the worker cannot edit.**
A worker's self-reported speedup is a claim, never an input to selection.

## 0. Before the first task: is the apparatus able to answer?

Plan the whole path, including the final acceptance, before any source
trial. On the reference run, e2e acceptance rejected 8 of 8 candidates. None of
the rejections came from speed. In each case the acceptance rule rejected the
baseline compared with itself. So:

1. Decide the final acceptance protocol now (section 6). Run it **A/A**
   (baseline vs baseline) as a `calibration` task before any `optimization`
   task. If A/A fails, the protocol is broken; fix it before spending tuning
   budget.
2. Run a **negative control** through the same protocol (a deliberately
   damaged candidate). It must be rejected. If it passes, the quality bar
   cannot see real defects.
3. Run a **positive control**: inject a known delay into one segment. The
   bench and the serving measurement must both report that amount. If the
   bench reports it and the server does not, the bench is measuring a
   different path. This is cheap. The source controller never ran it.
4. Check that the minimum gain you plan against exceeds the measured
   restart-to-restart drift. On the reference run, a server restart drifted by
   0.2–1.0 % (median), 3.3 % (max), while the target gains were near 1 %. Such
   a gain needs a sequential rule with a declared sample cap. One more pair will
   not settle it.

Dispatch fails closed until the generic ecosystem intake is registered
(`docs/ECOSYSTEM-INTAKE.md`, `cli register-intake`). Register the broad
snapshot first, including an explicit offline or no-match record. Even the
calibration and discover tasks cannot be dispatched before that.

## 1. discover — the real path, not the architecture diagram

A `diagnostic` task that reads the actual runtime source and records, with
source references:

- each rank-local module in a decoder layer (attention, MoE, dense FFN, …),
  its engine entry symbol and call signature, and whether it is tunable;
- collectives, rank groups and the tensor/state handoffs between modules;
- what the deployment really runs: speculation algorithm or `none`, graph
  capture mode, KV layout, precision, scheduler configuration.

A structural "not applicable" also needs a source proof. Do not use N/A to hide
an adapter failure. Freeze the deployment contract (weights, versions,
sampling, cache, quality and resource policy) as the A/B reference for every
later stage.

## 2. baseline — shares decide what gets a worker

Measure the unmodified serving path on the full batch × length matrix. Also
measure **each module's share of one step**, with a cited trace
(`enginetailor-profiling`, `metal-profile-report`, `nsys-enginetailor`).

The share table must sum to the measured step time. Keep one explicit row
for **unattributed time**: host scheduling, launch and dispatch gaps,
synchronization, readback, and anything not inside a module. On native and
Metal engines, this row is often the largest. It belongs to the floor's graph,
host-scheduling and state-reuse mechanisms, never to a block task.

Selection rule. EngineTailor has no share knob. The manager declares the
threshold and the block cap in `PLAN.md` and cites them in each experiment
plan. This is a review convention; no machine enforces it.

- Give a dedicated block task only to modules whose measured share is at least
  the declared threshold. The reference run used 5 % and at most 4 blocks.
  Those values are not defaults.
- Do not give the remaining modules separate tasks. Tune them inside the
  layer task.
- A module's share bounds its e2e gain. A 2× kernel on a 4 % module is at most
  2 % e2e. Write that ceiling into the direction's `--headroom-citation`.

Register each selected block as its own direction. Register `layer` with
`--depends-on` each block direction. Register each route with `--depends-on`
layer.

After the baseline, add a focused ecosystem snapshot for the measured hotspots
(phase, operator, shape, dtype). Re-register the intake if the trial set
changes.

### 2a. Floor coverage and recipes come before block kernels

Block tasks are custom leaf-kernel work. `MANAGER.md` and
`docs/OPTIMIZATION-FLOOR-checklist.md` require two steps before that work:

1. Fill `campaigns/<name>/OPTIMIZATION-COVERAGE.md`. Assess graph compilation
   at local-subgraph, decoder-block and full-step scope, plus host
   scheduling, state and allocation reuse, weight preparation, fusion, and the
   selected attention and GEMM backend. A large unattributed row points here
   first.
2. Test each applicable recipe with a matching precondition and a measured
   consumer, or close it with evidence.

Recompute the shares after each integrated coverage or recipe win, and only
then select blocks. A graph or scheduling change can move or remove a module's
share.

## 3. capture + task build — the task is a product with its own gate

Declare workload coverage first (`docs/WORKLOAD-COVERAGE.md`). For text, review
the 1k–32k tokenized input grid; each length is a supported case or an
exclusion with evidence, and each case fixes output tokens, batch, concurrency
and cache state. Capture the declared cases and compile every task with
`python -m orchestrate.task_contract tasks/<slug>.md --strict --require-workload-coverage`.

Capture real requests through the real forward: per case and per module,
record phase, rank, dtype, KV layout, actual and padded M, and the KV length
range. Then build one frozen task per selected block, one for the layer, and
one per route. **Building a task is itself a bounded task**
(`purpose: calibration`). It must ship evidence before any tuning task is
dispatched:

| evidence | must show |
|---|---|
| precision | trusted oracle and version; tolerance derived from the baseline's own drift against the oracle; a negative control that deviates ≥5× the tolerance |
| workload | complete case → workload map; actual M, padding, lengths, skew, rank range; why these cells |
| dump | real request and forward source, capture hook, per-tensor manifest and hashes, replay result |
| smoke | the bench runs on the unmodified engine entry |
| noise | ≥2 repeated measurements; the keep threshold is not inside the noise |
| baseline table | per-case baseline timings that later candidates compare against |
| **fidelity** | per-segment bench time matches the same segment in the serving trace, with the same kernel set |

Fidelity is the row that the six broken bench versions lacked. Each one was
caught by a person reading source and traces. No rule caught any of them. See
`references/field-lessons.md` §1 before you admit a bench. Use
`enginetailor-measurement-design` and `docs/OPERATOR-TASK-DESIGN.md` for the
per-operator method; fill TASK §1d/§1e from this evidence.

## 4. block → layer → route — order, seeds and fallbacks

- **Block tasks** are single-device and rank-local. Independent block tasks are
  the natural `dispatch-many` fan-out when leases allow it.
- **On one accelerator** (a Mac or a single GPU), there are no ranks or
  collectives. A block is a module of one decoder layer, and `layer` is the
  whole decoder block, including residual, norm and cross-layer state.
  Parallel authors are possible, but measurement is serial: use a queue-mode
  target (`experiment.resources.device_access: queue`,
  `docs/MEASUREMENT-QUEUE.md`) or one shared `ENGINETAILOR_ACCELERATOR_LOCK`.
  Plan the wall clock as the sum of the measurement jobs, not their maximum.
- **Layer task**: the full layer with communication, residual/norm and
  cross-layer state. It takes the best *verified* block results as seeds. This
  is a soft dependency: a failed block falls back to the stock implementation
  and does not block the layer. In EngineTailor, that means the block direction
  ends in a terminal disposition (`tested_*`, `skip_*`, `subsumed`,
  `deferred_out_of_scope`, or `abandoned`). It does not need a WIN.
  `parked` and `blocked` are **not** terminal, so they hold the layer
  indefinitely. Before the layer can start, disposition each parked block:
  `subsumed` by the layer, `deferred_out_of_scope`, or a cited `skip_*`.
- **Route tasks**: deployment-declared paths such as the speculative draft or
  an extra head. They run after the layer, and only when discover showed the
  deployment uses them.
- Long, supervised worker sessions map to `worker_executor: hmz` with a
  manager-chosen flow and `hmz_max_cost`. Watch for idle churn: in one 6 h
  window, 28 sessions started and the last 20 left HEAD unchanged. Nothing
  enforces this automatically. Write the rule into the hmz flow you build: stop
  or change strategy after N sessions in a row with an unchanged HEAD. Do not
  let the deadline absorb them.

Never compose speedups from separate tasks. On the reference run, a single-layer
bench gain realized only 35–45 % of its value at the server, and gains did not
add. Every combination is a new candidate with its own measurement.

## 5. integrate + round — prove the plumbing is free first

Integration wires the best candidates back into the engine: route conditions,
fallback, weight ownership, plus launch and rollback commands that run from the
delivered checkout. Before measuring a real candidate:

- run an **identity candidate** (integration with the stock kernels) as A/A at
  the server. Integration must add no overhead and must not change numerics;
- for speculative/stateful routes, check full-round KV/state commits per case
  (verify, draft, accept and state-commit time, accepted tokens).

Integration and round measurements test **one fixed commit**. No edits during
measurement.

## 6. e2e acceptance — what the bar must look like

The final authority is the **target's registered gate**
(`orchestrate/gate_registry.py`) together with its registered real-output
comparison. A microbench is never the final authority. Examples:

- the numerical gate, such as `enginetailor.models.qwen3.gate` or
  `enginetailor.models.inkling2.gate` (teacher-forced top-1);
- semantic real-output gates: `mlx.gate_semantic_realqa`,
  `mlx.gate_semantic_agent_text`, `inkling2.gate_native_judge`, and
  `orchestrate/semantic_compare.py`;
- paired service protocols: `mlx.gate_realqa` (quartets) and
  `mlx.gate_agent_text` (pairs);
- serving-runtime targets: `orchestrate/sglang_e2e_runner.py` (correctness
  gate, negative control, repeated E2E) and `qwen35.gate_sglang_tp2`.

Do not invent a gate command, and do not judge a candidate against a protocol
the target does not register (`enginetailor-acceptance`). Use the list below
as a **review checklist** for the registered protocol. For each missing
property, design a `calibration` task that measures the gap, or escalate a
gate amendment to the owner. Never patch it mid-campaign. The protocol below
survived A/A on real hardware.

- **Order**: one session is one server start. Run ABBA or BAAB with equal
  repeats per arm. The first two sessions walk the matrix forward, the last two
  in reverse. Each matrix entry gets warmup waves, then measured waves.
- **Throughput**: per case, compare medians (B1+B2 pooled vs A1+A2 pooled).
  Gate the geomean over cases, and set a floor on every case.
- **Tail latency**: per case, take the ratio of median p99 values. Gate the
  geomean over cases, and set a per-case guard (the reference used +15 %, above
  the largest observed A/A case ratio). Never gate single sample pairs: in A/A,
  8–16 of 30 pairs failed a 3–5 % pairwise rule. TPOT is (last chunk − first
  chunk) / (tokens − 1) per request. Record inter-chunk p99 but do not gate on
  it, because one stall flips it.
- **Quality**: batched decode is not bit-reproducible, so byte identity can
  never hold. A blind judge, with pinned model, prompt and hash, compares
  meaning. The pairs are A1/A2 (the noise floor) and A1/B1, A2/B2, shuffled
  together with sides randomized. A malformed verdict is an error, never a
  pass. Pass iff `r_ab ≥ r_aa − d`, choice accuracy `acc_B ≥ acc_A − d`,
  truncation `trunc_B ≤ trunc_A + d`, and degenerate `deg_B ≤ deg_A`.
- **Cases must carry meaning**: real questions and passages, each passage fact
  with verbatim evidence, zlib ratio ≥ 0.20, and no line repeated more than 3
  times. Leave enough output-token budget for reasoning answers. With a 1k
  cap, 10 of 12 choice questions were truncated, so accuracy measured
  truncation.
- **What actually catches defects**: in the negative control, the deterministic
  choice-accuracy check rejected the damaged candidate. The judge's `r_ab`
  drop stayed inside tolerance. Keep the deterministic checks. Do not rely on
  the judge alone.
- **Suites**: `fast` (a few cases, a fixed quality subset) for iteration, with
  `final: false`. `full` (all cases, all quality items) runs **once** on the
  chosen candidate, with `final: true`. A fast-suite winner stays pending
  until full passes. Budget the full run (hours) in the final reserve.

## 7. Feedback loop per round

After each terminal event, record the review (`record-experiment-review`).
Its schema has no field for the attribution, so put it in a file cited from
`evidence_paths`: block-level gain, the share realized at the layer, and the
share realized at the full target. A large drop between levels is a fidelity finding. Make it a
direction of its own. Do not count it as a tuning failure. Re-profile after
every integrated win, because the shares changed and the block selection may
change. Prefer a discriminating diagnostic when causality is unknown
(`enginetailor-hillclimb`).

## 8. Post-migration serving-engine optimization (when targeting APXinf / SGLang / vLLM)

Optimizing inside EngineTailor's minimal harness (single-turn, short-context,
fixed-shape, greedy batch-1) structurally misses five production-only classes
of defects and headroom: stateful hybrid prefix-cache leakage (`ShortConv` /
SSM / SWA ring cursors under `trim_to`), long-context memory cliffs (`phys_footprint`
on windowed layers), long-context KV bandwidth slopes, non-greedy speculative
sampling fallbacks, and multi-request ragged continuous batching. Do **not**
bloat the minimal harness to emulate a serving engine; run Stage 8 directly
against the migrated serving engine instead.

1. **Migrate first (`enginetailor2apxinf`).** Port the qualified minimal-harness
   candidate into the target serving engine and prove functional + latency
   parity before opening any serving-side optimization direction.
2. **Run the 5-Axis Serving-Reality Audit (`serving-audit`, `purpose: diagnostic`
   + `calibration`).** Execute the five mandatory serving checks defined in
   `references/post-migration-serving-stage.md`:
   - *Axis 1 — Multi-turn stateful prefix reuse:* warm-vs-cold exact identity
     after non-zero decode tokens and after cache compaction.
   - *Axis 2 — Long-context memory wall & KV BW slope:* cold ladder up to
     `≥80%` device RAM, checking `phys_footprint` slope against active-window +
     global KV bytes and fitting $\mathrm{TPOT}(N) = \alpha + \beta (N/1024)$.
   - *Axis 3 — Production sampling & speculative coverage:* `T>0`, `top_k`,
     `top_p`, `seed` parity and active sequence path (no silent 1-token sync
     fallback).
   - *Axis 4 — Multi-request ragged continuous batching:* unequal-length
     concurrent requests (`B=1, 2, 4, 8`) with per-slot parity vs `B=1`.
   - *Axis 5 — Host/API & cold-start graph envelope:* HTTP/tokenizer overhead
     and first-prompt compile/JIT cost of variable-width graphs.
3. **Register bounded `serving-opt.*` directions on measured gaps.** Attack P0
   correctness or memory-cliff blockers first (e.g., non-KV prefix snapshots,
   SWA Ring-KV), then long-context KV bandwidth / routing fusion / speculative
   sampling / ragged batching. Enforce the two-lane discipline in
   `references/post-migration-serving-stage.md`: keep the **Default Lossless
   Lane** bit-exact, and place precision/capacity/cold-start trade-offs in an
   explicit **Opt-In Lane** (default OFF) with its own parity gate.
4. **Re-profile after every integrated win and run `serving-qualify`.** Apply
   the same frozen-ruler law in the serving engine (workers edit engine code;
   frozen serving benchmarks + parity suites decide). Re-check crossover
   thresholds after upstream wins (e.g., routing fusion shifting MoE dedup row
   floors, or ring-KV shifting long-context latency). Promote durable serving
   mechanisms back to `skills/enginetailor2apxinf/references/` or `recipes/`
   without carrying EngineTailor candidate IDs into the downstream engine.

## Never

- Never select or rank on a worker-reported number.
- Never widen a tolerance so that a candidate passes. Derive tolerance only
  from the baseline's drift against itself.
- Never let the bench be re-tuned during tuning. A changed frozen path means
  the controller fails the task.
- Never call a fast-suite winner accepted.
- Never sum or chain speedups that were not measured together.
