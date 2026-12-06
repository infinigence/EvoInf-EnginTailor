---
name: metal-profile-report
description: "Collect and interpret Apple Metal GPU profiling evidence for MLX, MSL kernels and inference engines. Use for Metal System Trace, Xcode Metal debugger, gpudebug, GPU capture, kernel time attribution, counters, host submission gaps, and measured bottleneck reports before MSL optimization. Includes bounded CLI collection and explicit-schema JSON/XML analysis; does not replace ordinary end-to-end timing or correctness gates."
---

# Metal Profile Report

Turn a performance question into attributable evidence, then an MSL experiment.
Report what was measured, what is inferred, and what remains unknown separately.
Use `metal-kernelwiki` for implementation knowledge after finding the bottleneck.

## Choose the evidence

| Question | Tool / evidence | Limit |
|---|---|---|
| Where are CPU submission, synchronization and GPU execution gaps? | Instruments Metal System Trace / `xctrace` | CPU enqueue duration is not GPU execution duration. |
| Which dispatches and shaders dominate? | Xcode Metal debugger or `gpudebug` on a `.gputrace` | Opening a capture can start GPU replay. Embedded performance data may be absent. |
| What limits a shader? | Available GPU counters, shader source and resource statistics | Counter names, availability and replay costs depend on hardware and tool version. |
| What happens inside one kernel? | Source-correlated profiler data, or separately reviewed instrumentation | IKET's CUDA/CuTe APIs are not portable MSL APIs. Do not invent Metal phase counters. |
| What does a rendering layer do? | `metalperftrace` overview/timeline | Frame/layer statistics may not cover headless MLX compute. |
| Does an optimization improve the workload? | The original unprofiled, full-process benchmark and correctness review | Capture/replay measurements cannot establish end-to-end gain. |
| How much headroom is left, and where: GPU idle causes, named shader time, distance to a floor, suite worth? | `python -m enginetailor headroom` capture/report/compare ([headroom report](references/headroom-report.md)) | Occupancy is command-buffer time, not ALU/bandwidth; the shader timeline samples dispatches. |
| Which op owns what share when **two engines overlap** (GPU + ANE) and eval is lazy? | In-process four-mode decomposition (§ *Decompose an overlapped MLX engine in-process*) | A per-site sync trace destroys the overlap; the additive form is a different engine |

## Workflow

1. Read the current task, measurement policy and shared-device lease. Record the
   exact candidate commit, source hash, model/settings, affected case, question,
   proposed window, expected cost and original deadline. Preserve the existing
   image-count policy. A profiling request is not permission for extra images.
2. Run the **CPU-only CLI preflight**:

   ```bash
   python3 scripts/metal_profile.py doctor --out /absolute/new/doctor-directory \
     --developer-dir /Applications/Xcode.app/Contents/Developer
   ```

   Resolve `scripts/` relative to this skill. Inspect each saved stdout, stderr
   and exit status. Help success proves neither capture nor usable counters.
   Do not change global `xcode-select`, install tools or rebuild a frozen MLX
   environment merely to make preflight green.
3. Follow [collection](references/collection.md). Plan a bounded capture on the
   actual selected path. For iterative inference, prefer a representative step
   and a few blocks inside one authorized full request; preserve its output and
   settings. Explain warmup and whether the chosen window represents other steps.
   Preserve the graph: adding an `mx.eval` after every operator changes the
   execution you are trying to measure.
4. Collect through the task's existing trusted executor. The helper defaults to
   planning; `--execute` needs an owner, shared Metal lock and original absolute
   deadline. Neither `--authority` nor an inherited lock grants new permission.
   Capture **and replay** must serialize with ordinary GPU measurement. Do not
   launch a parallel model or bypass a service whose API lacks profiling.
5. Export and inspect raw evidence before mapping it. Follow
   [analysis](references/analysis.md) to declare the actual export's schema,
   units, clock and row scope; then normalize and generate Markdown/JSON reports.
   Unsupported schemas, empty exports and partial rows are failures or unknowns,
   not zero GPU time. Retain every failed capture and the successful raw data.
   If Shader Timeline is enabled but names are absent, check
   [shader registration history](references/shader-timeline.md) before another
   model capture, and run `scripts/shader_timeline_probe.sh` once: on M1/M2-class
   GPUs with macOS 27/Xcode 27 named shader rows are unavailable. A rolling window can discard the pipeline metadata needed to
   resolve sampled program counters.
6. Read the report and complete the diagnosis. For each proposed MSL change cite
   the exact rows/counters, source operation, shape/dtype/layout, competing
   explanation, recoverable cost, added resource cost and a falsifying test.
   Separate dispatch work, command-buffer spans and host spans. Summed overlapping
   kernel durations do not equal wall time or critical-path savings.
7. Implement through the authorized candidate author, then run the original
   unprofiled protocol. Report correctness, image quality, resources and speed
   separately. One image is one observation; stable gain remains unknown unless
   the prospectively authorized statistical protocol supports it.

## Headroom report (Metal System Trace)

`python -m enginetailor headroom report` turns a Metal System Trace into **one self-contained HTML** (data embedded; `--lang zh|en`).
It reads top to bottom:

1. conclusions;
2. ranked levers with suite seconds;
3. where one cycle goes against its floor;
4. a roofline chart;
5. a timeline of three representative cycles (host phases, commits, GPU busy, idle by cause);
6. the suite projection.

Evidence and method follow, collapsed. Inputs:
- the trace;
- optionally the in-process driver JSON, for per-cycle stamps, written by
  `enginetailor.headroom.driver.CycleRecorder`;
- a work model: bytes/FLOPs per class, achievable rates, measured class times. `headroom workmodel` builds one
  from a parameter inventory and a rule table;
- a judge `e2e.json`.

`capture` records with a bound shader-timeline template; `compare` handles N arms with replicates. Read
[headroom report](references/headroom-report.md) before quoting a number. The code lives in
`enginetailor/headroom/`. Tests: `python -B -m unittest tests/test_headroom_report.py tests/test_headroom_driver.py
tests/test_headroom_workmodel.py`.

## Decompose an overlapped MLX engine in-process

Use this when the engine **deliberately overlaps** two units (GPU + ANE, or two
streams) and evaluates lazily, so `xctrace`/`gpudebug` cannot say how the wall
clock divides. It answers "which op owns what share" with in-process hook timing.

**The obstacle.** If the engine queues the handoff, `async_eval`s the GPU leg and
then **blocks on the other unit while the GPU is still flying**, forcing a sync at
every site destroys exactly the overlap that makes it fast. No single schedule is
both production-real and additive.

**Four modes, one process, symmetric order** (e.g. `P W A S S A W P`):

| Mode | Hooks | Per-site eval | Purpose |
|---|---|---|---|
| **P** production | none | none | the **true wall clock** — denominator for every share |
| **W** hook control | yes | no | **prices the hooks themselves** |
| **A** only the other unit | wrap that call only | no | low disturbance (that call already blocks) |
| **S** serialized | yes | yes | **additive** decomposition |

Hooks attach to **runtime module objects** (slot/op `__call__`, the accelerator
handle), are torn down between modes, and leave source untouched.

**Two preconditions or the table is fiction**

1. **Price the hooks**: `W − P` must be small against the effect you will claim
   (measured example: `+0.08%`). Quote it.
2. **Declare nesting**: inner sites (a projection inside a layer's `__call__`)
   live inside their parent bucket; summing both double-counts. Name the
   **disjoint top-level set** in the report.

Verify the checkout is git-clean before the run so the numbers bind to a commit.

**Read it this way**

- **Overlap gets its own row** (`S − P`), never split into buckets. It *is* the
  worth of the overlap already in production (measured `−188.8 ms = −12.3%`).
- **Publish the unattributed remainder** (measured `2.8%`), don't normalize to 100%.
- **A site that forces evaluation absorbs its upstream**: if `mx.eval` sits at a
  recursion point, that site carries the invisible work feeding it — label it
  rather than calling it a clean projection.
- **Fixed vs marginal needs two shapes**: `ms_per_call = a + b·tiles` is solvable
  only with two different tile counts; one point is an interpolation, not a law.

**Worked example (T≈480, MLX + ANE, 32 layers).** `mlp.total 797.0 ms (52.1%)`,
`gdn.total 676.0 ms (44.2%)`, attention projections `198.2 ms (13.0%)`,
unattributed `48.5 ms (2.8%)`, overlap `−188.8 ms (−12.3%)`. Inside the MLP the
split is decisive: the **blocking leg 534.7 ms (67%)** vs the **`async_eval` leg
262.3 ms (33%)** — a lever that adds work to the blocking leg and removes it from
the hidden one can never convert its nominal potential.

**Why this is worth the four runs.** A back-out estimate
(`component share ≈ measured gain ÷ the lever's theoretical maximum`) predicted
MLP ≈ 12% of wall; the decomposition measured **52.1%, off by 4.3×**. Decompose
before publishing any component share; use the back-out to choose a direction only.

## Report contract

Keep raw trace/export, tool command/version/exit status, source and input binding,
schema mapping, normalized events, and `REPORT.md` together. The generated report
provides rankings, counts, summed work, common-clock interval union when possible,
invalid rows and missing attribution. It intentionally leaves the limiter and
end-to-end benefit unknown until the agent adds evidence-backed interpretation.
Caller-supplied commit/case labels are claims: cross-check the trusted execution
receipt and actual source hash before attaching the report to a candidate.

Local helper tests use synthetic CPU fixtures. They establish parser and lifecycle
behavior, not working hardware capture. A deployment must record separately:
`tool_starts`, `capture_valid`, `export_parsed`, and `bottleneck_attributed`.

Read [sources and tool boundaries](references/sources.md) for Apple/MLX references
and the NCU/IKET ideas used here. Do not copy NVIDIA metric names into a Metal report.
