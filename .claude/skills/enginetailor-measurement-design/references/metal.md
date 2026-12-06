# Apple silicon / MLX application

Applies SKILL.md parts 1–4 to Metal. Lazy evaluation and allocator counters are
covered in `docs/MLX-METAL.md`; trace collection in `metal-profile-report`.

## Owner and locks

- One owner runs every model load, check, timing, breakdown and capture,
  serialized on the single GPU. Take every Metal lock other campaigns on the host
  use, in a fixed order, waiting with a bound: the common
  `~/.cache/enginetailor/metal-measure.lock`, plus `/tmp/enginetailor-metal.lock`
  where older judges (`orchestrate/hmz_clef_judge.py`) still take it.
  `orchestrate/lock_run.py` holds a lock set in a consistent order.
- Hold the lock during oracle work too, so another campaign's timing never runs
  beside it, and keep that work short. MLX CPU-stream execution of quantized or
  large BF16 matmuls can take many minutes; prefer a GPU FP32 oracle plus a small
  float64 NumPy cross-check.

## Timed unit and execution mode

- One `mx.eval` per production unit: a forward through the layer stack, a decode
  step, a frame or a denoise step. Never per operation inside the unit.
- If production wraps the unit in `mx.compile` (for example a diffusion step that
  compiles all transformer blocks), time both arms inside an equivalent compiled
  wrapper. A local `mx.compile` that wins eagerly can be a no-op once inlined into
  the production graph. Check that the compiled baseline matches eager output.
- Warm every timed shape and compiled signature; tracing, compilation and
  pipeline creation belong to warm-up.

## Inputs and oracle

- Capture real inputs at the MLX call site with dtype and layout intact. Store
  BF16 as raw `uint16` bits (`x.view(mx.uint16)`) to keep values exact through
  NumPy/safetensors.
- Replace values in place between calls (`x[:] = new`); a prepared callable that
  captured the array object must read current values.
- FP32 oracle on GPU: cast inputs to `float32` and disable BF16-only fused paths;
  `quantized_matmul` with FP32 activations against BF16 scales/biases computes in
  FP32. Or upcast to float64 in NumPy for small operators.
- Typical BF16 implementation error vs an FP32 oracle on a full transformer block
  is 0.4–0.6% relative RMSE (max error 0.3–0.6 × RMS). Gates against one BF16
  implementation that are tighter than this are bit-exactness in practice.
- Numerics: dequantize-then-dense vs native quantized matmul, native vs FP32
  SiLU, different GEMV/GEMM tilings differ by a few ULP. They fit a budget
  anchored to accepted implementations and fail a bit-exact gate.

## Unified memory, paging and thermals

- Per block, read `vm_stat` swap-outs and `vm.swapusage` used before and after.
  Invalidate a block whose swap-out traffic exceeds 1 GiB or whose swap used grows
  by more than 256 MB (`rank_stats.MAX_BLOCK_SWAPOUT_MB`,
  `MAX_BLOCK_SWAP_GROWTH_MB`; owner amendment 2026-10-30). On a 16 GiB host an
  ~11 GB model pages idle desktop memory every block, and "any swap-out" voided
  every block of a clean bench. Do not count swap-ins: idle desktop processes,
  including the agent itself, page in continuously.
- Keep a separate, looser runaway guard that stops a job. Loading a model can push
  other apps' pages to swap by more than 1 GiB; a 1 GiB guard kills healthy jobs.
- Thermal: `notifyutil -g com.apple.system.thermalpressurelevel` (no sudo; 0 =
  nominal, higher = moderate/heavy/trapping). Read it per block (key `thermal` in
  `rank_stats.contaminated`) and invalidate blocks that start or end above 0. On
  fanless machines (MacBook Air) this is the main drift source: keep blocks short,
  interleave arms tightly (ABBA), let the machine cool before calibration, and
  expect throttling within minutes of sustained GPU load.
- Memory guard: after `gc.collect()`, measure `mx.get_active_memory()` growth
  from preparing and warming the baseline, then the candidate; compare the two so
  first-use allocations are not charged to the candidate. This enforces "no
  persistent decoded weights" when the representation forbids them.

## Attribution

- Breakdown without counters: time each stage of the real path alone,
  synchronized, at each cell; require the composed stages to reproduce the block
  output bitwise. Report TFLOP/s for matrix stages and GB/s for weight-streaming
  stages against measured device peaks. Stage times exclude overlap: they locate
  cost, they do not prove what overlap could recover.
- Weight-streaming decode operators: weight bytes / measured DRAM bandwidth bounds
  device time; the gap to measured latency is host and synchronization.
- Shader Timeline: per capture, write a task-local template with
  `shaderprofiler=true` and `counterdeviceinternal` = the current AGXAccelerator
  registry ID from `ioreg` (changes across boots). Launch the probe fresh so
  pipeline registration is recorded. Prefer this over `.gputrace` replay through
  `gpudebug`, which can exceed size and time bounds. Details:
  `metal-profile-report/references/shader-timeline.md`.

## Host differences seen so far

Run `scripts/host_check.py` (CPU only) and
`metal-profile-report/scripts/shader_timeline_probe.sh` (about 30 s of GPU, takes
the Metal lock) on every new host and keep both JSON files with the task.

| Host | GPU | Shader Timeline (macOS 27.0.1, Xcode 27.0) | Measurement notes |
|---|---|---|---|
| MacBook Pro M1 Pro 16 GiB (MacBookPro18,3) | 14-core G13X | Unavailable: 0 shader rows, samples and counter info; "Selected counter profile is not supported on target device" | Use the stage breakdown; desktop apps keep swap high |
| MacBook Air M2 16 GiB (Mac14,2) | 10-core G14G, fanless | Unavailable: same result and warning as M1 Pro | Thermal pressure was 2 (heavy) before any GPU work while Spotlight and ecosystemd were busy; existing envs are MLX 0.31.2 (other hosts 0.32.3), so record versions before comparing hosts |
| Mac mini M4 16 GiB | 10-core G16 | Works: 540–1377 named rows for the 4 s probe, thousands in model captures | Several campaigns share one GPU; queue through locks |

On hosts without Shader Timeline, attribution comes from the synchronized stage
breakdown; command-buffer and GPU-interval tables still record timelines.

## Remote hosts

- Non-login SSH shells on macOS omit `/opt/homebrew/bin`; launch agents and
  services with an explicit PATH or `codex app-server` exits 127.
- Tailscale can reach a host (ping works) while TCP to the tailnet address
  times out; the LAN address may still work. Seen on an MBA running a
  Shadowrocket tunnel. Record which address a run uses.
- `xcrun swiftc` from Command Line Tools can be older than its SDK; set
  `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` for Metal probes.
