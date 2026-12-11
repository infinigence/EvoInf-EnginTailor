---
name: apple-ane
description: "Run and measure transformer GEMMs on the Apple Neural Engine (ANE) through Core ML (coremltools MIL), alone or beside an MLX GPU path. Use for ANE offload, Neural Engine, Core ML compute units, CPU_AND_NE, MLComputePlan placement, ANE vs GPU throughput, GPU+ANE column splits, FP16 or compressed (int8/LUT/int4) ANE weights, and the accumulated ANE lessons ledger. Covers fit checks, bounded probes, accuracy against an FP32 oracle and concurrency; does not qualify a model by itself."
---

# Apple ANE

The ANE is a separate accelerator beside the GPU on Apple silicon. Core ML is the only public way to
reach it. Measure before designing: placement, speed and accuracy all depend on shape, layout,
weight format, chip and OS. Read [lessons](references/lessons.md) first; it is the accumulated record.

## Quick start

```bash
uv venv --python 3.11 ane-venv && VIRTUAL_ENV=$PWD/ane-venv uv pip install "coremltools==9.0" numpy "mlx==0.32.3" safetensors
ane-venv/bin/python scripts/ane_probe.py --weights layers.safetensors --prefix layers.0.mlp.gate_proj. \
  --tokens 256 --format fp16 --layout conv --output results/gate-T256-fp16.json      # under the Metal lock
```

The probe builds one GEMM as a MIL program with the real affine-Q4 weights dequantized, checks that
every compute op is on the Neural Engine, times it, compares it with an FP32 oracle and with MLX on
the GPU, and writes one JSON receipt. `scripts/gpu_ane_overlap.py` measures GPU and ANE at once.

## Workflow

1. **Fit check (CPU only).** Is the target compute-bound with large token-parallel GEMMs (prefill,
   image denoise)? Sequential recurrences and T = 1 decode are poor fits. Is there memory for FP16
   copies of the ANE share (lessons L4)? Write the plan and the stop rule before any measurement.
2. **Probe each GEMM shape** with `ane_probe.py` over T in {64,128,256,512}, `--layout conv`, and the
   weight formats you can accept. Hold the shared Metal lock(s) of the host for every run.
3. **Placement:** `all_on_neural_engine` must be true. `const` and `constexpr_*` ops have no device;
   any other op off the ANE means a CPU/GPU fallback, and its timing is not an ANE number.
4. **Accuracy:** compare with an FP32 oracle of the exact deployed weights, against the task's budget
   (usually 1.05 x the worst accepted GPU implementation). Use realistic input scales (lessons L3).
5. **Speed:** report Core ML internal time (`last_predict_duration_in_nano_seconds`) and Python wall
   time separately; the gap is call overhead an integration must pay or remove.
6. **Concurrency:** run `gpu_ane_overlap.py` on the GPU frontier's real kernel, not a toy. A split is
   only worth building if combined throughput clearly beats the GPU alone. Submit the GPU graph with
   `mx.async_eval`, never `mx.eval`, before a blocking `predict`, and time the trailing `mx.eval` to
   show the wait is near zero; an arm that synchronizes first measures a serial sum by construction
   (lessons L49, L50). Price the schedule's own cost with a same-order host-only arm, or its overhead
   is charged to the ANE.
7. **Integration risks** before an engine change: per-layer synchronization, MLX <-> Core ML copies,
   compile time and caching per shape, memory, and the model-level quality gate. A per-layer ANE
   schedule needs one compiled program per layer: multiply the compiled size by the layer count and
   check it against the host's process cap alongside the framework's measured peak before pricing the
   schedule (lessons L50).
8. **Record the lesson** (below). A negative or surprising result is a lesson too.

## Rules

- Never claim ANE speed without the placement check and a same-shape GPU reference in the same run.
- Never compare a compressed-weight ANE run with the deployed model's accuracy budget silently:
  re-quantized weights are a different model (lessons L5).
- Synthetic inputs need the real activation scale; ANE FP16 products underflow.
- Keep receipts, compiled packages and caches out of Git; commit plans, scripts and lessons.
- Private APIs (`_ANEInMemoryModel`, `_ANEClient`) are research ceilings only, never production.

## Add a lesson

Append to [lessons](references/lessons.md) one entry per finding, newest last, with: id, chip and
OS, date, the exact claim, numbers with units, status (`measured` / `inferred` / `unverified`), the
receipt or script path, and what would overturn it. Update an older entry with a dated correction
rather than deleting it. Hardware and API facts go in [facts](references/facts.md); the measurement
method in [protocol](references/protocol.md).
