---
id: decode-gemm-flashinfer-tail
op: gemm.projection
technique: kernel-substitution
bottleneck: dispatch-fallback
hardware: sm_120 (RTX 5070 Laptop)
regime: decode, batch=1, graph-static body / GDN / attn projections
verdict: CONDITIONAL
effect: worker same-session flashinfer-cudnn-tail ~86.4->88.4 / 83.3->87.0 gen tok/s @4k/8k; independent cold verify flatter / @8k noisy
evidence: gate_qwen35 128 PASS 127/128 + CONTROL on cudnn-tail; runs/verify/qwen35-gemm-optins/VERIFY.md
source: task/qwen35-2b-rtx5070-decode-gemm-flashinfer RESULT.md
date: 2026-07-19
model-scope: hybrid decoder graph decode path only
preconditions: FlashInfer mm_bf16 available on sm_120; role map explicit; default torch unchanged
failure-modes: flashinfer-down fails top-1 on this target; cold/long-ctx e2e may not reproduce same-session lifts; never enable by default
---

FlashInfer `mm_bf16` can beat torch on a few exact decode-M shapes, but the
win is role-specific. Keep a graph-only `_decode_linear_static` dispatcher
behind `ENGINETAILOR_QWEN35_DECODE_GEMM_BACKEND` and map only the measured winners:

- `flashinfer-cudnn-tail` → `attn.v`, `gdn.a`, `gdn.b`, `gdn.out` (cuDNN)
- `flashinfer-down` → `mlp.down` (TinyGEMM; gate-riskier on this box)

Default remains torch. Promote a role map only after same-session e2e clears
the bar and `gate_qwen35` passes; treat cold rebench noise (especially WSL
long-ctx) as a reason to stay opt-in, not as a silent default flip.
