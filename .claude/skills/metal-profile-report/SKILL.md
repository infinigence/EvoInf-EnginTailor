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
