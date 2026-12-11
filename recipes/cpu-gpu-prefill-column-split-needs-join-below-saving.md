---
id: cpu-gpu-prefill-column-split-needs-join-below-saving
op: gemm.projection
technique: heterogeneous-split
bottleneck: cross-device-join
hardware: Apple M4 (10-core GPU) WIN; applegpu_g13s (Apple M1 Pro) ANTI; MLX 0.31.2
regime: Qwen3-0.6B B1 prefill, M >= 4095 rows per call, BF16 weights, CPU arm FP32 on mx.cpu stream
verdict: CONDITIONAL
effect: M4 fixed 25 % CPU column split at M >= 4095 - registered BENCH ADMIT, paired TTFT HL gain 1.835533 %, 10 valid blocks; M1 Pro same split 2082 -> 2898 ms at 4K (1.392x slower), calibrated per-role table 1.237x slower, 3.125 % control still 1.141x slower
evidence: M4 runs/r2-prefill-cpu-gpu-split/RESULT.md (gate/control PASS, 16 identical frozen answers, worker ENABLE awaiting independent verification); M1 Pro runs/m1pro-prefill-cpu-gpu-split/RESULT.md (S1 falsifier, descriptive in-process screen, no registered bench)
source: M4 76dd94b7 (campaign qwen3-m4-ctx-20261026-r2); M1 Pro task m1pro-prefill-cpu-gpu-split (campaign qwen3-m1pro-decode-bw-20261027-glmh)
date: 2026-10-27
model-scope: dense projections in long prefill where one call has thousands of rows
preconditions: per-call CPU saving exceeds the per-call cross-device join; measure both on the target host before choosing a fraction
failure-modes: porting an M4 split fraction to another chip; treating an isolated per-call speedup (smaller arm 89 % faster) as end-to-end; tuning f(L) when even a tiny fraction loses (that is the join, not the fraction)
transfer: M4 -> M1 Pro 2026-10-27 FAILED-TO-HOLD (per-call join ~2.1 ms vs best per-call CPU saving ~0.8 ms; 140 calls x 2.1 ms = 294 ms at 4K exceeds the whole projection saving)
---

# A CPU/GPU column split wins only where the CPU saving beats the join

**Mechanism.** The split runs a fixed fraction of a projection's output columns
on `mx.stream(mx.cpu)` in FP32 while the GPU computes the rest, then concatenates
the halves. Two costs fight:

- **Saving:** the GPU's share of the matmul shrinks.
- **Join:** the concatenate forces a mid-graph materialization of the CPU arm's
  input, and the result then re-enters the GPU graph. This is paid on every call.

**M4: the saving wins.** At 4095 rows, a 25 % CPU fraction made q/k/v/o
projections 0.85-0.88x of GPU-only per call. The registered bench admitted it
with a 1.835533 % paired TTFT gain and exact tokens.

**M1 Pro: the join wins.** The decisive row is the 3.125 % control. A fraction
that small cannot move meaningful GPU work, yet the layer was still 1.141x slower
at 4K. That isolates a ~2.1 ms fixed join per call against a best-case CPU saving
of ~0.8 ms per call. No length-adaptive f(L) can recover from that.

**Before porting a split.**

1. Measure on the target host: GPU-only, a tiny-fraction control, and the
   candidate fraction, all at the real row count.
2. If the tiny control already loses, stop. The loss is the join.
3. Reopen only with a design that removes the per-call join (no forced
   mid-graph materialization, no cross-device concatenate), or on a host whose
   CPU:GPU BF16 GEMM ratio is at least 1:2.

The M4 gain is a worker ENABLE. Its independent verification and the final-tip
re-measure (`runs/r2-final-tip-r2`, guard FAIL with 9/10 valid blocks) were not
completed. Treat it as conditional until qualified.
