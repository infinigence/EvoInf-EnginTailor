# MLX/Metal trusted-baseline runbook

To answer a prompt, use `python -m enginetailor run "PROMPT"` from the
[README](../README.md#run-a-model). The campaign's registered correctness gate
is `python -m enginetailor.models.mlx.gate_questions --candidate-variant fusion`
(see [Exact gate, control, benchmark, and profile commands](#exact-gate-control-benchmark-and-profile-commands)).
This page records the original M1 Pro bring-up; the shipped launch
configuration pins an Apple M4.

This document is the reproducibility and evidence contract for the
Qwen3-0.6B MLX/Metal bring-up. It is an infrastructure/calibration task, not a
performance optimization. The neutral public candidate is allowed to expose a
red correctness stage; that is baseline evidence, not permission to tune the
judge. This infrastructure must never be reported as a performance `WIN`.

The machine-readable authority is `.task-contract.json`; `TASK.md` explains
the rationale. The fixed target is:

- model: `Qwen/Qwen3-0.6B`, official BF16 weights;
- revision: `c1899de289a04d12100db370d81485cdf75e47ca`;
- hardware: Apple M1 Pro, 14-core GPU, 16 GiB unified memory, Metal 4;
- workload: B=1 greedy `/no_think`, 512 prompt tokens, 128 output tokens,
  maximum context 2048;
- product metric: stock `mlx_lm.generate_step` post-first
  milliseconds/token, lower is better, median of five after two warm-ups;
- candidate runtime: MLX 0.31.2 and `mlx-lm` 0.31.3.

The implementation reuses public `mlx-lm` Qwen3 support, model loading, and KV
cache APIs. It does not create a converted or duplicate model snapshot,
implement a local Qwen model, or add a custom Metal kernel. The unchanged
PyTorch model remains the sacred reference oracle.

The neutral default is the unmodified public `mlx-lm` Qwen3 path. A prior
bootstrap run selected `fused-qkv-short-context` only after observing that the
public path passed the long primary stage while universal fusion passed the
short batch stage. That shape-scoped composition remains runnable as a
`REJECTED` variant because deleting attempts loses evidence, but it is not a
trusted default: composing a candidate around already-seen judge cases is not
neutral validation.

A later frozen task may select one retained candidate explicitly with
`--candidate-variant NAME` on gate, benchmark, and profile commands. Selection
changes only the MLX candidate implementation; it never changes reference
prompts, PyTorch trajectories, thresholds, or stage denominators.
`--mlx-variant` remains a compatibility alias. The selected name is recorded
in every machine manifest, and every variant carries a `VERDICT` docstring.
Those retained fusion variants are version-coupled adapters over
`mlx_lm.models.qwen3` internals; they are not presented as stable public APIs.

## Environment and immutable model snapshot

Use the locked Mac environment from the README's
[Run a model](../README.md#run-a-model) step. Do not upgrade or replace
PyTorch, MLX, or `mlx-lm`, and do not run the CUDA vendor probe for this task.

```bash
source ~/.venvs/enginetailor-mac/bin/activate
mkdir -p ~/.cache/enginetailor
export ENGINETAILOR_ACCELERATOR_LOCK=~/.cache/enginetailor/metal-measure.lock
```

Leave `ENGINETAILOR_MODEL_DIR` unset to use the Hugging Face cache. Set it
only to a snapshot directory path, never to a repository id. The runner
resolves the repository at the full revision above and passes the
resolved snapshot directory to both framework paths. The current Hugging Face
cache reference resolves to:

```text
~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/
  snapshots/c1899de289a04d12100db370d81485cdf75e47ca/
```

Every artifact records the repository id, requested and resolved revision,
resolved path, snapshot size, deterministic `sha256-v1` content-manifest hash,
identity policy, and safetensors dtype summary. For a Hugging Face/cache path,
the directory's full 40-hex commit must equal `--revision`; a mismatch fails
before either framework loads. The manifest hashes the stable ordered set of
top-level JSON, safetensors, text, and Jinja files by logical filename, size,
and file SHA-256.

An arbitrary copied local directory cannot claim a Hugging Face commit merely
because the caller supplied that string. It must use
`--revision sha256:<manifest-sha256>` and the computed manifest must match.
This content-addressed mode identifies the local bytes; it does not claim
upstream repository provenance. The mismatch error prints the computed digest
needed to pin an intentionally copied directory.

The safetensors headers must report only `BF16`, and the loaded MLX parameters
are independently summarized and required to be `bfloat16`. Both observations
are emitted instead of treating a hard-coded profile label as dtype evidence.
There must not be a converted MLX copy for this official-commit target. The
checked environment contains PyTorch 2.12.1, MLX 0.31.2, and `mlx-lm` 0.31.3.
The emitted environment manifest is the authority for all other package and
OS versions.

Run the weight-free import/harness check before any model-bearing command:

```bash
python -m enginetailor.smoke
```

All model-bearing commands below acquire the same physical-GPU lock through
`orchestrate.lock_run`, which works on stock macOS (it has no `flock`
command). The launcher uses the same lock file. Do not remove the lock, use a
different lock file, or run two of them concurrently.

## Exact gate, control, benchmark, and profile commands

Acceptance gate registered for the campaign, with its negative control:

```bash
python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- \
  python -m enginetailor.models.mlx.gate_questions --candidate-variant fusion
python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- \
  python -m enginetailor.models.mlx.gate_questions --candidate-variant fusion --negative-control
```

It teacher-forces the 16 fixed Chinese and English questions in
`targets/qwen3-06b-m4-bf16/optimization-qa.json` against PyTorch/MPS
trajectories, then times decode on the 512/128 engineering prompt. It ends
with one `GATE PASS top1=<agree>/<total> median_ms_per_token=<ms>` line, so it
also serves as the benchmark.

The original bring-up gate, `enginetailor.models.mlx.gate`, is kept as
evidence and is not the acceptance gate. On the default variant it can end
`GATE FAIL`: a run on an Apple M2 reached 124/128 teacher-forced agreement
against its 98% bar. Its commands follow.

```bash
python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- \
  python -m enginetailor.models.mlx.gate \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048
```

The bring-up gate drives MLX with the same reference token trajectory as PyTorch and
requires teacher-forced top-1 agreement of at least 98%. It also runs the
Paris probe, split-prefill equivalence, and small sequential-batch regression.
The split-prefill stage compares a full prompt with independently evaluating
the common segment and then appending the suffix. It tests chunk-boundary/cache
append semantics; it does **not** clone one populated cache or reuse it across
multiple branches, and its output says `cache_clone_reuse_tested=false`.
Free-running token-string equality is not the correctness authority.
`GATE PASS` is valid only when every positive stage passes. The public default
may expose a failing stage; do not change the candidate or judge after seeing
that result and then call the composition a trusted baseline.

Bring-up negative control:

```bash
python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- \
  python -m enginetailor.models.mlx.gate \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048 \
  --negative-control
```

The control deliberately corrupts candidate predictions. Its process succeeds
only when the gate convicts that corruption. A successful negative-control
process is evidence that rejection works; it is not a positive `GATE PASS`.

Stock deployment/product benchmark:

```bash
python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- \
  python -m enginetailor.models.mlx.bench_stock \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 \
  --max-context 2048 --warmup 2 --repeats 5
```

This command directly consumes the installed
`mlx_lm.generate.generate_step` generator. The harness adds synchronization
only at request boundaries and targets the exact
`mlx_lm.generate.generation_stream`, preserving the public one-token async
lookahead while preventing work from escaping the timed request. It is the
deployment baseline. The module docstring of
`enginetailor/models/mlx/bench_stock.py` states its timing contract, and every
record carries its own provenance.

Candidate product-path benchmark:

```bash
python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- \
  python -m enginetailor.models.mlx.bench_product \
  --candidate-variant public \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 \
  --max-context 2048 --warmup 2 --repeats 5
```

This protected tool applies one `MlxRunner` per-instance candidate to the
model and then drives that exact model through the same public
`generate_step` asynchronous loop and generation-stream boundaries. Thus the
candidate implementation consumed by `gate_mlx` can also be measured on the
product loop. Its record explicitly says `stock_unmodified=false`; it never
relabels a candidate as the stock baseline and never synthesizes a paired A/B
claim from unpaired samples.

Stock-path topology diagnostic:

```bash
python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- \
  python -m enginetailor.models.mlx.profile_stock \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048 \
  --baseline runs/profile/qwen3-06b-m1pro-mlx/stock-product-baseline.json \
  --output runs/profile/qwen3-06b-m1pro-mlx/stock-product-profile.json
```

The profile accepts only benchmark-v2 / `MEASURED_STOCK_EXACT` input and
matches the same generation-stream request boundaries. It is nevertheless a
perturbative Python-wrapper diagnostic, so its artifact is
`DIAGNOSTIC_ONLY`, its Metal timing stays unavailable/null, and it emits
`NO_QUALIFYING_CONSUMER`. Old profile-v1 default-stream residuals cannot be
mixed with the exact-v2 denominator.

Custom correctness-adapter timing diagnostic:

```bash
python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- \
  python -m enginetailor.models.mlx.bench \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 \
  --max-context 2048 --warmup 2 --repeats 5
```

The adapter diagnostic must print all five raw synchronized
milliseconds/token samples, their median, tokens/s, peak memory when
available, the full model revision, package versions, and hardware. It is not
the stock deployment metric and its raw samples must not authorize a product
optimization.

Custom correctness-adapter profile artifact:

```bash
python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- \
  python -m enginetailor.models.mlx.profile \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048 \
  --output runs/profile/qwen3-06b-m1pro-mlx-bringup/profile.json
```

Optional MLX command-buffer capture attempt:

```bash
python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- \
  python -m enginetailor.models.mlx.profile \
  --model Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --prompt-tokens 512 --steps 128 --max-context 2048 \
  --output runs/profile/qwen3-06b-m1pro-mlx-bringup/profile.json \
  --capture runs/profile/qwen3-06b-m1pro-mlx-bringup/profile.gputrace
```

This JSON profile is an adapter diagnostic, not a stock-path profiler. Its
host/control ceiling cannot authorize a stock product-path optimization. The
`.gputrace` is conditional on the
installed Metal developer tooling; failure to create or inspect it must be
recorded in the JSON rather than silently treated as a zero-duration role or
discarding the synchronized wall evidence.
This machine does not have the full Xcode/Instruments `xctrace` toolchain, so
the synchronized wall-role decomposition is the available local authority.

## MLX lazy execution and the timing boundary

MLX is lazy: constructing logits or calling a model can build a graph without
having completed its Metal work. A Python timer around graph construction
alone is therefore invalid. `mx.synchronize()` by itself also does not force
an unevaluated graph. The trusted runner uses both operations:

1. load through public `mlx_lm.load(...)`, then call `mx.eval` on model
   parameters and `mx.synchronize()` before reporting load completion;
2. perform two full-shape warm-ups on fresh caches, including evaluation and
   synchronization, outside the five measured repeats;
3. prefill a fresh cache outside each decode interval, force the logits and
   mutated KV state with `mx.eval(...)`, and synchronize before starting the
   timer;
4. include the required per-token greedy dependency in the decode interval:
   evaluate the prediction and mutated cache, synchronize the Metal stream,
   and only then read the scalar token used by the next step;
5. synchronize once more before stopping the timer, so no queued command
   buffer escapes the measured interval.

The first evaluation can include graph tracing, compilation, Metal pipeline
creation, allocator growth, and cache warming. It is useful cold-start
evidence but is not a steady-state sample. Warm-up must use the same shapes,
cache behavior, precision, and decode path as the measured workload. If
`mx.compile` is used by a public backend path, its first evaluated invocation
belongs to warm-up; compilation must not be hidden inside one of the five
steady-state samples.

The profile decomposes 16 instrumented decode steps into lazy graph build,
argmax graph build, asynchronous scheduling, synchronization wait, scalar
control, and reconciled total wall time. These are diagnostic wall roles, not
Metal kernel timings. The separately reported five-sample steady decode
metric remains the benchmark-compatible headline value.

## Unified-memory and command-buffer evidence

Apple silicon does not expose a separate CUDA-style device-memory pool.
CPU and GPU share unified memory, while MLX maintains its own active and cache
allocations. The profile records byte-valued snapshots from:

- `mx.get_active_memory()`: allocations currently active in MLX;
- `mx.get_cache_memory()`: inactive buffers retained by the MLX allocator;
- `mx.get_peak_memory()`: the MLX high-water mark;
- `mx.reset_peak_memory()`: a new high-water interval before the measured
  workload.

Record memory before model load, after model load, after warm-up, and after
the measured/profiled region. Active plus cache memory is not equivalent to
total process RSS, physical DRAM traffic, residency, page faults, or memory
bandwidth. Do not turn these counters into a bandwidth or roofline claim.
Likewise, clearing an MLX allocator cache changes the experiment and must not
be inserted between timed samples unless it is part of the declared workload.

MLX 0.31.2 exposes `mx.metal.start_capture(path)` and
`mx.metal.stop_capture()` for `.gputrace` command-buffer capture. The capture
region must be warmed first, bounded to the representative decode work, and
closed in a `finally` path. A capture file is useful only if it can later be
opened with a compatible Xcode/Instruments installation. On this machine,
absence of full Xcode/`xctrace` means the run cannot locally derive shader
occupancy, per-kernel hardware counters, or a command-buffer critical path.
The profile must report capture/tool availability and any error explicitly;
it must not invent kernel names or shares from Python wall roles.

## `profile.json` artifact contract

The default path is
`runs/profile/qwen3-06b-m1pro-mlx-bringup/profile.json`. The schema identifier is
`enginetailor.mlx_metal_profile.v1`; durations are milliseconds, memory quantities are
bytes, and shares are ratios or percentages labeled explicitly. The artifact
contains these top-level evidence groups:

```text
schema
created_at_utc
status
target
environment
method
prefill_cold_warm
steady_decode
phase_decomposition
memory_snapshots
tool_availability
metal_capture
limitations
```

- `target` pins model, full revision, validated safetensors precision,
  hardware, selected candidate, and all workload dimensions.
- `environment` records the resolved snapshot/path/size, Python/platform,
  package versions, and MLX device information.
- `method` records lazy evaluation/synchronization, the monotonic clock,
  warm-up/repeat/instrumented-step counts, the prefill policy, and the limit
  of command-buffer wall accounting.
- `prefill_cold_warm` separates first-evaluation/compile effects from warmed
  prefill evidence.
- `steady_decode` contains five raw synchronized samples, their median,
  tokens/s, and the number of timed decode tokens.
- `phase_decomposition` contains the 16-step role samples, reconciled role
  totals, and `top_roles`. Each named role states its measured wall share and
  basis. Its `recoverable_share` is the
  `host_control_zero_cost_ceiling`: the measured sum of lazy graph build,
  argmax graph build, asynchronous schedule, and scalar-control wall roles.
  It excludes `sync_wait_ms`, because that interval contains useful Metal
  execution as well as queue/command-buffer progress. This is an explicit
  upper bound for the custom adapter only, not a prediction that the entire
  included share can be removed and not stock-path headroom.
- `memory_snapshots` contains the active/cache/peak counters and their units
  at the declared boundaries.
- `tool_availability` distinguishes an installed MLX capture API from an
  installed, usable Xcode/Instruments/`xctrace` analyzer.
- `metal_capture` records whether capture was requested, whether it started
  and stopped successfully, the `.gputrace` path if one exists, and a
  diagnostic error otherwise.
- `limitations` prevents the wall decomposition, sync interval, or allocator
  snapshots from being presented as GPU-busy, kernel, or roofline evidence.

Missing measurements are represented as unavailable/null with a reason; zero
means a measured zero. Do not edit the JSON by hand to fill an SLA field.

## Evidence required from a future optimization task

Freeze the judge and workload before selecting a candidate. A future task must
copy these observations into its `RESULT.md` without dropping raw samples:

- positive gate numerator/denominator, percentage, Paris/split-prefill/batched
  stage verdicts, and final `GATE PASS`: **see `RESULT.md` gate section**;
- negative-control conviction: **see `RESULT.md` control section**;
- the five raw stock `generate_step` product samples and median;
- stock-path bottleneck/headroom evidence from a separately calibrated
  profiler or paired product-path A/B; the custom-adapter phase ceiling is not
  sufficient;
- MLX allocator counters and capture/tool status: **see `profile.json` →
  `memory_snapshots`, `tool_availability`, and `metal_capture`**.

If the full 512/128 workload cannot run because of download, memory, or a
genuine framework incompatibility, a 64/32 diagnostic may be labeled as such,
but it does not satisfy the SLA. A candidate is eligible only after smoke, the
entire frozen positive gate, negative-control conviction, a same-session
paired stock product A/B, and measured stock-path headroom evidence. Otherwise
report `STOP` or `FAIL`.

## Why this is not a CUDA/Nsight campaign

CUDA evidence does not transfer as hardware evidence to Apple Metal. The
portable principle is “measure before optimizing”; the profiling mechanism
must be native to this target.

| CUDA campaign concept | MLX/Metal evidence used here |
|---|---|
| CUDA event or stream synchronization | `mx.eval(...)` followed by `mx.synchronize()` and a host monotonic clock |
| Separate host/device allocations | MLX active/cache/peak counters over unified memory |
| Nsight Systems/CUPTI timeline | synchronized wall-role decomposition, plus `.gputrace` when Metal capture tooling is usable |
| Nsight Compute kernel counters | no equivalent local evidence without compatible Xcode/Instruments; report unavailable |
| CUDA Graph capture/replay | MLX graph compilation and Metal command buffers; these are distinct mechanisms and must not be relabeled as CUDA Graphs |
| CUDA roofline/VRAM bandwidth | not claimed from MLX allocator counters or M1 unified-memory capacity |

Do not run `nsys`, `ncu`, CUDA events, CUDA Graphs, CUDA rooflines, or the CUDA
vendor probe for this target. A CUDA recipe may suggest a mechanism worth
re-measuring, but its kernel names, launch costs, bandwidth ceilings, and
speedups are not evidence for Metal.
