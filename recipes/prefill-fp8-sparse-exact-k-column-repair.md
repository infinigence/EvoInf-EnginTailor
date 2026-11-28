---
id: prefill-fp8-sparse-exact-k-column-repair
op: gemm.projection
technique: mixed-precision-correction
bottleneck: numerics-acceptance
hardware: sm_120 (RTX 5070 Laptop)
regime: prefill, batch=1, long fixed prompt, rowwise FP8 projection
verdict: CONDITIONAL
effect: exact 128/6144 K-column replacement restored 252/256 gate agreement; initial paired PP@4k gains of +9.64% and +6.93% did not reproduce in exact recovery (+1.24% and +3.75%), so the candidate remained default-off
evidence: gate_qwen35 256 PASS 252/256=98.4%, negative control rejected at 111/128, exact recovery missed the 5% bar in both orderings; runs/prefill-fp8-sm120-residual-r2/
source: runs/prefill-fp8-sm120-residual-r2
date: 2026-07-29
model-scope: fixed-model dense or hybrid decoder with a large MLP intermediate
preconditions: FP8 projection has measured e2e headroom comfortably above the win bar after correction cost, failed-gate error is concentrated in stable K features, calibration data matches the workload but excludes judge prompts, repeated paired sessions confirm the net gain
transfer: sm_120/Qwen3.5-2B 2026-07-29 DID_NOT_HOLD performance under exact recovery (+1.24% and +3.75% versus required 5%) while numerics repair HELD (252/256)
failure-modes: column ids are model- and workload-specific and must be recalibrated; a diffuse error spectrum or unstable held-out column overlap makes the correction overfit; full-output correction cost and run variance can erase an apparent FP8 win
---

When widening a fast rowwise-FP8 projection fails the quality razor, measure
whether its quantization error is concentrated along the input-feature
dimension before giving up the full projection.

The useful numerics mechanism is an exact K-column replacement:

1. On workload calibration activations, score each weight column by the
   Frobenius error of its exact versus dequantized rank-one contribution.
2. Require the selected columns to be stable on held-out calibration slices
   and require a large output-MSE reduction at a sparse density.
3. Zero those columns in the persistent FP8 weight, retain the corresponding
   BF16 weight slice, and add `x[:, selected] @ w[:, selected].T` after the FP8
   GEMM. Zeroing first avoids double-counting and replaces both activation and
   weight quantization error for the selected features.
4. Microbenchmark the complete gather, small-K GEMM, and output add, then
   subtract that cost from the profiled gross role headroom.
5. Keep an exact baseline kill switch and let the end-to-end teacher-forced
   gate—not calibration MSE—decide correctness.
6. Require fresh paired benchmark orderings in an exact integration replay;
   do not promote an isolated apparent speed win.

On Qwen3.5-2B, 128 of 6144 columns (2.08%) reduced sampled lower-half
`mlp_down` output MSE by 42.9%. The two prompt halves shared 83–95% of their
selected columns, while the correction cost 2.25 ms across 12 layers against
21.18 ms of profiled gross recovery. It restored teacher-forced agreement to
252/256. However, the initial +9.64% / +6.93% paired throughput result became
only +1.24% / +3.75% when the identical source was recovered and remeasured,
so the performance condition did not hold and the implementation was not
merged.

Two cheaper repairs did not restore correctness: per-row MSE scale calibration
and exact replacement of 128/2048 output rows both gated at 125/128. This is a
useful diagnostic distinction: when weight-only remedies fail but calibrated
K-column contribution error is concentrated, the decisive error can include
activation quantization and should be repaired along K. The repair is worth
implementing only when profiled gross role headroom minus the complete
correction cost leaves ample margin above the e2e acceptance bar.
