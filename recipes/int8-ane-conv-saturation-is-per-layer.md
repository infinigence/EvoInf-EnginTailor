---
id: int8-ane-conv-saturation-is-per-layer
op: gemm.projection
technique: weight-fusion
bottleneck: numerics-acceptance
hardware: Apple M4 16 GiB, coremltools 9.0 int8 per-channel linear_symmetric ML programs (CPU_AND_NE) beside MLX 0.32.3 GPU
regime: prefill, PAD-1024 tiles, MiniCPM5-2B 42-layer MLP
verdict: ANTI
effect: one-layer op-level numerics said int8 costs 1.73e-2 rel-RMSE (3.86x budget, recoverable); the per-layer truth is 27 of 42 programs saturating at fixed output ceilings (exactly 512.0 or 256.8-264.8) with rel-RMSE 23-577, and the end-to-end wavefront produces non-language with teacher-forced 0/75 on the long cells
evidence: runs/minicpm5-wf-probe-8/RESULT.md section 1 (registered gate not run on int8; probe-7 measured its free-running non-language); evidence/attr-int8.json, evidence/attr-table.json, evidence/config-all_i8.json; probe-4 section 2's single-layer 1.73e-2 in runs/minicpm5-wf-probe-4/
source: runs/minicpm5-wf-probe-8 (issue #252 round 29)
date: 2026-11-10
model-scope: dense-transformer
preconditions: int8 per-channel linear_symmetric weight quantization of the fused whole-MLP program; judging the lane by one representative layer
failure-modes: extrapolating one layer's op-level rel-RMSE to a 42-program lane (probe-4's layer 20 is one of the 15 good ones); searching weight maxima or activation maxima for the separator - none measured separates the 27 from the 15; expecting MLX quantize-dequantize simulation to say anything about the real ANE int8 path (already REFUTED by probe-7, confirmed per-layer here)
transfer:
---

# int8 on the ANE MLP saturates per layer, and one layer's numerics never described the lane

**Mechanism.** `linear_quantize_weights` (int8 per-channel, global config) on
the fused whole-MLP program does not degrade gracefully and uniformly: at 27
of 42 layers the compiled program's outputs saturate at fixed ceilings
(exactly 512.0, or 256.8-264.8) with rel-RMSE 23-577 against the FP64 oracle
- the signature of an internal fixed-point range failure in the ANE's
quantized conv pipeline, not of weight rounding. The other 15 layers measure
0.007-0.021, the figure a single-layer probe reports. No observable separates
the groups: weight maxima overlap (good layers reach gate 1.195/up 1.203/down
1.461; broken ones go as low as 0.467/0.482/0.828), and the smallest
activation statistics include a saturated layer (L16). Whatever decides it is
internal to the quantized path.

**Why the single-layer read lied.** probe-4 section 2 measured layer 20 -
one of the 15 good layers - and the lane was priced as "1.73e-2, 3.86x over
budget". The end-to-end int8 wavefront then produced non-language on both
long cells (probe-7) with teacher-forced 0/42 and 0/33 (probe-8 control),
deterministic across passes. 27 saturated MLPs do not compound to "mild
error"; they destroy the trajectory.

**Consequences.** (1) Any quantized-weights candidate on an ANE lane needs
per-layer numerics on the real compiled programs before any end-to-end claim;
a one-layer filter is a nomination, not a measurement. (2) The 15 good layers
{0,2,3,4,5,12,15,17,18,19,20,21,23,24,25} are the documented set if
residency ever motivates an int8/fp16 mix - with their own compounding
unmeasured. (3) The fp16 lane with a per-layer scale fit is the measured
working configuration (see `ane-mlp-silu-intermediate-saturates-at-fixed-scale`).
