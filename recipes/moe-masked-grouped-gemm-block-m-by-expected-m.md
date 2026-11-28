---
id:          moe-masked-grouped-gemm-block-m-by-expected-m
op:          moe.grouped-gemm
technique:   scheduling
bottleneck:  tile-quantization
hardware:    sm_100 (SM100)
regime:      decode, FP8 masked grouped GEMM, E=32 per rank, expected_m=8-32
verdict:     WIN
effect:      DeepGEMM masked w13+w2 235.6 -> 194.2 us/layer/call (-17.6%) for uniform routing; skewed routing improves -6.3%/-7.6% with BM32 and -8.0%/-10.3% with BM64
evidence:    all swept cells pass the quantized fp32 reference gate (max_rel <=0.0039 <0.008); three process-level interleaved timing rounds; SubCUDA experiments/day7-glm-moe-gemm/REPORT.md
source:      SubCUDA@19c1ac21 experiments/day7-glm-moe-gemm
date:        2026-08-07
model-scope: moe
preconditions: masked swap-AB grouped layout, expected_m much smaller than 128, weight-streaming decode regime, shape/config selection can happen without a device-to-host synchronization
failure-modes: BM16 rereads weights once m exceeds 16; runtime skew detection can cost a graph-breaking host sync; a process-global mk_alignment setter can silently perturb unrelated GEMMs; this is operator evidence and still needs the target end-to-end gate
---

## Mechanism

The SM100 DeepGEMM masked path historically derives `block_m` from an alignment
default of 128.  In decode, each local expert may receive only 8--32 rows.  A
BM128 tile therefore performs and stores 75--94% padding, while also selecting a
shallower pipeline.  This is a configuration mismatch, not an instruction-level
defect: after BM32, measured reads are within 1.7% of the weight-traffic floor and
DRAM reaches 83.6% of the NCU sustained peak, so PTX editing has no remaining
uniform-path case.

The first policy to try is deliberately simple:

```text
expected_m <= 32  -> block_m = 32
expected_m <= 64  -> block_m = 64
otherwise         -> block_m = 128
```

Do not add BM16 to the default portfolio.  At `m=32`, BM16 creates two M tiles
and rereads the expert weight for the second tile; it was 54% slower than BM32
for w13.  BM32 is the robust small-M choice even when routing is skewed.  BM64
is an optional skew-specialized variant only after the selection cost is shown
to be hidden or already known by the scheduler.

## Transfer procedure

1. Prove that the target reaches a masked grouped-GEMM symbol, not a dense GEMM,
   opaque framework MoE, or fixed-expert slice.
2. Reproduce the exact `(experts, topk, M distribution, N, K, dtype, scale
   layout)` with correctness checked against the same quantized values.
3. Sweep BM32/BM64/BM128 before touching PTX, with process-level interleaving
   and the real uniform/skew distributions.  Keep BM16 only as the reread
   negative control.
4. Put the chosen policy in the target's deterministic execution plan or the
   DeepGEMM host heuristic.  Do not tune in the token loop.
5. Re-run the model gate.  The measured `-17.6%` is an operator-chain result,
   not an EngineTailor end-to-end claim.

EngineTailor's vendored DeepGEMM already exposes
`m_grouped_fp8_fp4_gemm_nt_masked`, but a wrapper alone is insufficient if the
host `_C` heuristic still fixes BM128.  Prefer a source-pinned heuristic rebuild
over `set_mk_alignment_for_contiguous_layout`, whose process-global state can
change other consumers.

Primary evidence: SubCUDA Day7 (`../../SubCUDA/experiments/day7-glm-moe-gemm/REPORT.md`, not distributed).
