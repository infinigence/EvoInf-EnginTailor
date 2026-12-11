# ANE measurement protocol

## Before measuring

- Write the plan first: shapes, T values, formats, arms, metrics and the stop/continue rule.
- Host state: full adapter power (on a laptop at least the original adapter; record its watts and
  whether the battery charges), no other GPU/ANE jobs, no swap growth. Other agents' Metal tests on
  the same host invalidate timing.
- Hold the host's shared Metal lock(s) for every run (EngineTailor: `/tmp/enginetailor-metal.lock`
  then `~/.cache/enginetailor/metal-measure.lock`), including ANE-only runs: the ANE shares memory
  bandwidth and power with the GPU.
- Warm the ANE right before each timed call: after ~60 ms idle a predict costs 4-10x (lessons L44).
- Record swap-outs and swap growth per timed block; a resident ANE set can push a 16 GB host to page (L43).

## One probe (`scripts/ane_probe.py`)

1. Weights: the deployed weights, dequantized exactly (affine Q4/group-64 via `mx.dequantize`). The
   FP32 oracle is the float64 product of the inputs with those weights.
2. Inputs: real captured activations when available; otherwise Gaussian at the measured RMS of that
   layer's input (`--input-rms`). ANE accuracy depends on scale (lessons L3).
3. GPU arms in the same process and inputs: per-call dequantize + BF16 matmul, and
   `mx.quantized_matmul`. Their worse error x 1.05 is the default budget.
4. ANE program: MIL conv on [1, C, 1, T] (default), optional K split (`--k-chunk`), optional
   power-of-two input prescale (`--prescale`), optional weight compression (`--format`).
5. Placement check, then 5 warmups and 30 timed calls; record Core ML time and wall time.
6. Receipt fields: shape, T, format, layout, build seconds, placement per op, both timings and
   TF/s, errors, GPU arms, budget, within_budget, ane_over_gpu.

## Overlap (`scripts/gpu_ane_overlap.py`)

Two processes start at the same instant: one runs the GPU arm back to back, one runs the compiled
ANE program back to back, for a fixed duration. Phases: GPU alone, ANE alone, both. Report each
rate and combined / GPU-alone. Separate processes avoid the Python GIL hiding overlap; an engine
integration must still pay handoff and synchronization costs, so treat this as an upper bound.

## Reporting

State per claim: measured or inferred; which arm; Core ML or wall time; chip, OS, coremltools, adapter.
Do not add speedups measured on different days or hosts. A unit-level ANE gain is not a model gain
until the target's own gate (quality and complete-request timing) passes.
