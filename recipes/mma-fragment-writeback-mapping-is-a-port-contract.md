---
id:          mma-fragment-writeback-mapping-is-a-port-contract
op:          gemm.projection
technique:   kernel-substitution
bottleneck:  numerics-acceptance
hardware:    sm_89 (RTX 4090); fragment-ownership mechanism applies to warp-MMA ports generally
regime:      prefill M=64, W4A16 BF16/G32, original packed checkpoint layout
verdict:     CONDITIONAL
effect:      restoring one omitted lane-column term changed full-MLP cosine 0.099311 -> 0.99999984 and relative L2 0.995669 -> 0.00057589; performance still STOP at 1038.696 us
evidence:    frozen real layer-0 screen correctness PASS after repair, performance FAIL; external manifest runs/apxinf-qwen38-27b-rtx4090-original-w4a16-m64/evidence/EXTERNAL-ARTIFACTS.json
source:      runs/apxinf-qwen38-27b-rtx4090-original-w4a16-m64/evidence/EXTERNAL-ARTIFACTS.json
date:        2026-08-21
model-scope: any tensor-core GEMM port with explicit fragment writeback
preconditions: adapting an MMA kernel across dtype/layout/CTA boundaries, output ownership is reconstructed manually, multiple lanes write one accumulator fragment
failure-modes: copying staging and MMA instructions but not the complete lane-to-output mapping can alias columns while launch bounds and memory accesses remain valid
---

**Mechanism.** The accumulator fragment layout is part of the kernel's
correctness contract. In the APXinf AWQ port, shared-memory staging, dequant,
and MMA execution all ran, but output writeback omitted the upstream column
term `(lane % 4) * 2`. Multiple lanes therefore overwrote the same two columns.
The result was finite and shape-correct, yet numerically unrelated to the
oracle (cosine 0.099311).

Restoring the complete lane-to-fragment map recovered cosine 0.99999984 and
relative L2 0.00057589 without changing the judge. This repair did not make the
kernel fast, which is exactly why correctness repair and performance acceptance
must remain separate decisions.

## Procedure

1. Pin the upstream kernel and enumerate every term that maps CTA, warp, lane,
   fragment register, and vector element to an output `(row, col)`.
2. Port that mapping as one unit. Do not infer writeback from the new launch
   shape or from shared-memory load ownership.
3. Before tuning, run an output-wide oracle comparison that covers every column;
   finite values and a valid launch are insufficient.
4. Only after correctness passes, freeze that source and vary one performance
   dimension at a time.

**Gotcha.** An output-alias bug can look like bad zero-point or packing
semantics. Diagnose the earliest write ownership divergence before rewriting
dequantization.
