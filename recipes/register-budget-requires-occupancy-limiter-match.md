---
id:          register-budget-requires-occupancy-limiter-match
op:          cuda.kernel
technique:   compiler-resource-tuning
bottleneck:  low-occupancy
hardware:    sm_100 (SM100), CUDA 12.8/13.0/13.2
regime:      both, CUDA-core kernels; validate separately for TMA/UMMA warp-specialized kernels
verdict:     CONDITIONAL
effect:      a memory-bound K4 variant gained -20.8% at r32 and launch_bounds removed a 42% RMSNorm toolchain cliff; the same axis was <=0.5% on DeepGEMM and within +/-0.31% on the masked activation because its natural pressure was 30 registers and occupancy was thread-limited
evidence:    ptxas resource matrix, byte-normalized SASS comparison, NCU launch occupancy limiters, and interleaved timing; SubCUDA day2/day3/day7/day8 reports
source:      SubCUDA@9870b95,2076bec,19c1ac2,41890a1
date:        2026-08-07
model-scope: any
preconditions: natural registers exceed the proposed cap, registers are the active occupancy limiter, extra resident warps can hide the measured latency, the capped binary changes SASS without harmful local-memory spills
failure-modes: launch_bounds can override maxrregcount and make the sweep byte-identical; natural pressure can already be below the cap; threads/shared-memory/TMEM can be the true occupancy limiter; compute-bound or TMA-arrival-bound kernels often lose from spills or reduced unrolling
transfer: sm_100/Qwen3.5-122B 2026-08-10 HELD (Stage6/REG120/TMEM64/grid148 isolated FC2 1.81% faster but complete MoE graph 0.0345% slower; DeepGEMM num_sms confidence intervals crossed parity), sm_89/Qwen3.8-27B 2026-08-22 HELD (128-FP32-value per-thread recurrent-state residency compiled at REG255/STACK104 versus accepted REG38/STACK0; static STOP before GPU)
---

## Mechanism

`-maxrregcount` and `__launch_bounds__` are profitable only when they cross a
real occupancy boundary that matters to the bottleneck.  A register number by
itself is not a tuning signal.  SubCUDA observed all three ways for this axis to
be closed:

1. **Construction-closed:** an existing `__launch_bounds__` clamps allocation,
   so an external `-maxrregcount` produces byte-identical SASS.
2. **Natural-pressure-closed:** the compiler naturally uses fewer registers
   than the proposed cap; removing launch bounds still produces the same code.
3. **Limiter-mismatch:** registers change, but occupancy is limited by
   threads/SM, shared memory, TMEM, or the grid rather than the register file.

The successful counterexamples had the opposite shape: natural allocation was
above the boundary, the kernel was memory/latency bound, and the capped binary
gained another resident block or warp set without meaningful spilling.

The APXInf Qwen3.8 transfer shows the same gate applies before timing a proposed
state-residency transformation.  Keeping one 128-float recurrent-state column
live per thread raised the accepted SM89 kernel from 38 registers and zero
stack to the 255-register ceiling plus a 104-byte stack frame.  The task stopped
without requesting a GPU lease: once the intended on-chip tile has created a
stack frame, benchmarking no longer tests the claimed mechanism.

## Cheap gate before benchmarking

```text
ptxas -v / cuobjdump:
  natural REG > proposed cap?
  capped SASS hash differs?
  local bytes and spill loads/stores remain acceptable?

NCU launch metrics:
  launch__occupancy_limit_registers is the active limiter?
  the extra occupancy attacks a measured scoreboard/memory-latency stall?
```

If either the SASS is identical or registers are not the active limiter, stop
without a full sweep.  If both pass, compile a small matrix across the actual
deployment toolchains and record nvcc/ptxas version, flags, registers, spills,
cubin hash, and SASS fingerprint in the candidate receipt.  Never promote
`r32`, `r80`, or a particular `launch_bounds` tuple as a model-wide default;
the selection unit is one reachable kernel and one workload shape.

Evidence: Day2 launch bounds (`../../SubCUDA/experiments/day2-launchbounds/REPORT.md`, not distributed),
Day3 kernel matrix (`../../SubCUDA/experiments/day3-kernel-matrix/REPORT.md`, not distributed),
Day7 grouped GEMM (`../../SubCUDA/experiments/day7-glm-moe-gemm/REPORT.md`, not distributed), and
Day8 masked activation (`../../SubCUDA/experiments/day8-moe-pipeline/REPORT.md`, not distributed).
