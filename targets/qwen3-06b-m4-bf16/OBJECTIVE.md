# Continuously optimize Qwen3-0.6B BF16 on local Apple M4

## Owner objective

Run a real source-optimization campaign in tmux with Codex. Manager and workers
use the model/effort recorded in campaign `launch.json` (default
`gpt-6.1-sol`, `xhigh`). Iterate profiling, operator optimization, correctness
review and paired performance measurements autonomously until the measured
frontier or configured budget is exhausted. Dispatching one task is not done.

The user is evaluating the inference engine, not retraining the language model.
An original answer can be factually wrong. Do not count that unchanged mistake
against an optimization, and do not spend this campaign fixing Harry Potter
knowledge. Determine whether the optimized engine changes the meaning or
introduces degradation relative to the frozen original output.

## Fixed target and initial selection

- Model: `Qwen/Qwen3-0.6B`, revision
  `c1899de289a04d12100db370d81485cdf75e47ca`, existing local BF16 checkpoint.
  `ENGINETAILOR_MODEL_DIR` is set by the launcher; never download new weights.
- Hardware: one Apple M4 GPU, 16 GiB unified memory, macOS arm64.
- Workload identity: `chat-p512-o128-b1`; prompt 512, generation 128,
  max_context 2048, B=1. No quantization or change in workload/sampling.
- Primary metric: synchronized decode ms/token, prefill excluded, 2 warmups,
  5 repeats, lower is better. TTFT may be diagnostic, not a new primary metric.
- Numerical acceptance command:
  `python -m enginetailor.models.mlx.gate_questions --candidate-variant fusion`.
  Correctness uses the fixed 16 Chinese/English real questions in
  `optimization-qa.json`, never padded synthetic text. Teacher forcing compares
  both paths on the same reference trajectories. The 512/128 synthetic shape
  is used only for performance timing. Negative control uses the
  same command plus `--negative-control`. Do not append unsupported flags to
  the registered TASK gate. Benchmark may use that same command.
- `public` is the frozen original BF16 engine for output comparisons. The
  existing `fusion` external candidate slot is the campaign's selected engine;
  start by measuring its current memoized norm/RoPE implementation. Future
  workers change that slot's source, not the protected variant registry.
- Initial source: exact trusted-main commit pinned by the existing-target
  lifecycle. The generated minimal base remains the separate Llama substrate;
  do not import all target code into it or rewrite lifecycle state by hand.

## Preparation and first legal task

Read `runs/mac-qwen3-local/RESULT.md` and
`runs/mac-qwen3-harry-potter/RESULT.md` as prior evidence. The 512→128 gate passed;
128→128 and 1024→128 failed and are NOT promoted into the supported scope.
The previous median differences are not a paired speedup claim.
Bootstrap profile: `runs/mac-qwen3-opt-bootstrap/RESULT.md` and raw JSON record
17.990644 ms/token for the existing `fusion` slot and a 65.69% diagnostic
host/control zero-cost ceiling (not a promised improvement). OPEN cell
`m4-bf16-p512-o128` and ELIGIBLE backlog `m4-host-dispatch` are registered.

The broad ecosystem intake is pre-registered by the launcher under
`targets/qwen3-06b-m4-bf16/ecosystem/`. Use its exact canonical hash. Source
reuse is limited to admitted, already-installed MLX/MLX-LM and in-repo recipes;
new dependencies need a new focused intake, never mutable global installations.

Start in `correctness_baseline`. Read campaign status, register OPEN cell and
ELIGIBLE measured backlog entries, register directions, and classify relevant
recipes. Run the target environment probe and numerical baseline with control.
Run the existing profiler on `public` and `fusion`, under the Metal lock:
`python -m enginetailor.models.mlx.profile --candidate-variant fusion --output runs/<slug>/profile.json`.
Record measured recoverable shares; don't treat its sync-wait category as
GPU kernel time. The bootstrap may perform read-only baseline/profile to
establish headroom before the first bounded source task. Do not ask the human
which routine optimization to try next.

The implementation search surface is `enginetailor/models/mlx/candidate_fusion.py`
and exact predeclared candidate helper paths. Declare every allowed path in the
TASK; follow change_policy. Keep `runner.py`, `runtime.py`, `variants.py`, the
oracle, loaders, gates, benchmarks, fixtures and all control-plane files fixed.
Optimization options include cached constants, launch reduction, selected
Metal kernels, projection fusion and compilation when the profile supports
them. Reuse applicable recipes first; preserve BF16 parameter precision.

## Every-round acceptance

1. Smoke before and after editing; guard must remain green.
2. Keep raw same-session paired A/B against the exact dispatch base, alternating
   order over at least 5 pairs with the same workload and warmup. Each arm uses
   5 gate timing repeats. An engineering ENABLE needs positive gain in every
   paired block, median gain >=1%, and no declared guardrail regression; major
   WIN additionally needs median gain >=5%. If variability masks the effect,
   STOP with samples, never relabel it a win. Pre-register the same rule in TASK.
3. Commit the candidate source; collect original/candidate free-running outputs
   with the trusted semantic comparator, original=`ENGINETAILOR_SEMANTIC_BASELINE`
   + `public`, candidate=current task HEAD + `fusion`. The launcher saves the
   frozen original corpus once in `campaigns/<name>/original-output/`; every
   round must pass `--reference "$ENGINETAILOR_SEMANTIC_REFERENCE"` to reuse
   those exact outputs, never regenerate or overwrite the standard. Store under
   `runs/<slug>/semantic/`, read all pairs, fill `review.json`, and cite it in
   RESULT. Identical original mistakes are not regressions; changed meaning,
   omissions, new nonsense and truncation need explicit reasoning. Uncertainty
   or regression blocks acceptance. Any later source commit invalidates review.
4. Independent supervisor checks the source guard, smoke, review binding, then
   reruns the unchanged numerical gate and negative control. Agent semantic
   judgment complements the numerical gate; it never overrides a red gate.
5. Finish a bounded task, report rejects too, use worker_handoff, and print
   TASK-DONE. The manager reads compact events and continues the next legal
   direction. Only verified eligible candidates enter the campaign branch.

## Resource and stop contract

The launch JSON and campaign state pin the selected budget; defaults are
12 tasks, 8 wall hours, 1 active worker. Each source task is bounded to
60 minutes and at most 3 candidate trials unless remaining campaign budget is
smaller. No idle model server. Use the immutable pinned venv; no pip installs.

Set `ENGINETAILOR_REQUIRE_VENDOR_CLOSURE=0` only because this is a Metal target;
the launcher replaces CUDA probing with actual MPS/MLX and package-lock checks.
Use `python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- <command>`
for manual Metal runs; the verifier and semantic comparator hold this lock for
their own subprocesses. Do not nest the same lock around the comparator.
One logical worker slot is configured; it is not a CUDA GPU assignment.

Record evidence-backed skips for CUDA graphs, multi-request serving, FP8 and
other out-of-scope floor entries. Three STOPs require a documented replan.
Budget exhaustion means stopped_incomplete, not scientific completion. Final
qualification must come from the exact campaign tip. Do not push or publish
remotely; target promotion remains subject to existing qualification policy.
