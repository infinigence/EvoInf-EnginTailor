---
id: decode-body-fp8-layer-mask
op: gemm.projection
technique: kernel-substitution
bottleneck: numerics-acceptance
hardware: sm_120 (RTX 5070 Laptop)
regime: decode, batch=1, M=1 body MLP projections
verdict: CONDITIONAL
effect: even-layer mlp_gate_up fp8 87.8/85.8 -> 91.1/89.9 gen tok/s at 4k/8k; all-layer mlp_gate_up and mlp_down remain gate rejects
evidence: gate_qwen35 128 PASS 127/128, negative-control convicts 110/128, gate_qwen35 256 PASS 255/256; RESULT.md qwen35-2b-rtx5070-decode-gemm-compose
source: task/qwen35-2b-rtx5070-decode-gemm-compose RESULT.md
date: 2026-07-18
model-scope: hybrid decoder with hidden-body projections before residual stack
preconditions: rowwise fp8 body projection is locally faster, layer mask is explicit, teacher-forced gate is the acceptance authority
failure-modes: local fp8 wins are not compositional; odd-layer mlp_gate_up, mlp_down half-masks, and attn_q+mlp_gate_up_even failed gate on this target
---

Use layer masks before discarding every decode-body fp8 projection. On this RTX
5070 target, all-layer `mlp_gate_up` and `mlp_down` failed because body
quantization error enters the hidden residual stream. Restricting fp8
`mlp_gate_up` to even-numbered layers kept the same reference trajectory within
the top-1 bar and delivered a small e2e decode win.

The result is not monotonic. `attn_q` and even-layer `mlp_gate_up` both passed
alone, but their composition failed. Most single odd-layer additions to the even
mask also failed, and `mlp_down` failed even when split into odd/even masks.
Treat every role/mask composition as a fresh candidate requiring the full gate;
do not infer safety from a passing subset or from the M=1 microbench.

Keep the selector opt-in. Promote a body fp8 mask only after same-session e2e
timing clears the target bar and `gate_qwen35` passes at the required depth.
