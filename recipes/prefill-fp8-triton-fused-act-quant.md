---
id: prefill-fp8-triton-fused-act-quant
op: gemm.projection
technique: kernel-substitution
bottleneck: compute-bound
hardware: sm_120 (RTX 5070 Laptop 8GB WSL2)
regime: prefill B=1 4k, declared prefill-fp8 board, graph capture
verdict: CONDITIONAL
effect: when sgl_kernel absent, one-pass Triton per-token e4m3 act-quant replaces torch amax/divide/cast; op M=4096,K=2048 0.717ms -> 0.018ms (39.7x) bit-exact; clean e2e PP@4k fp8-mask 8833 -> 9112 (+3.2%, noise-limited ENABLE not >=5% WIN); gate 126/128 PASS
evidence: runs/qwen35-2b-rtx5070-prefill-fp8-triton-fused-act-quant/RESULT.md; ENGINETAILOR_FP8_ACT_QUANT kill switch (torch|triton|sgl|auto, default auto -> sgl->triton->torch)
source: runs/qwen35-2b-rtx5070-prefill-fp8-triton-fused-act-quant/RESULT.md @ archive commit 0d7932f34a43a809b527619b8bc55de1aa792f97
date: 2026-07-25
preconditions: sgl_kernel fused act quant is unavailable or slower, the target uses matching per-token E4M3 activation quantization and layout, the Triton path is graph-capturable and bit-exact, and the projected end-to-end effect clears the target-specific noise bar
---

# Recipe — Triton fused per-token fp8 act-quant (prefill)

| Field | Value |
|---|---|
| op_class | gemm.projection / act-quant |
| bottleneck | compute-bound (torch amax fallback tax) |
| verdict | **ENABLE** (default-on when `sgl_kernel` absent; e2e ≥5% WIN not reproducible on 8GB noise) |
| cell | Qwen3.5-2B / RTX 5070 Laptop 8GB sm_120 |
| evidence | `runs/qwen35-2b-rtx5070-prefill-fp8-triton-fused-act-quant/RESULT.md` |
| kill switch | `ENGINETAILOR_FP8_ACT_QUANT=torch\|triton\|sgl\|auto` (default `auto`) |

## Mechanism

When `sgl_kernel` is missing, `quantize_act` previously used a multi-pass torch
amax / divide / cast path. A one-pass Triton per-token (rowwise) e4m3 quant
(`_per_token_quant_fp8_kernel` in `enginetailor/backends/fp8_gemm.py`) replaces it:
graph-capturable, no host sync, **bit-exact** at board K=hidden=2048.

Backend order under `ENGINETAILOR_FP8_ACT_QUANT=auto`: **sgl → triton → torch**.

## Measured

| Level | Result |
|---|---|
| Op microbench (M=4096,K=2048) | torch 0.717 ms → Triton **0.018 ms (39.7×)** |
| Clean e2e PP@4k (fp8-mask) | torch **8833** → Triton **9112** (**+3.2%**) |
| Mechanistic ceiling | ~3% of prefill wall (23×~0.7 ms on ~500 ms) |
| Gate | **126/128 PASS** (== torch tip) |

Do **not** cite the early cross-session 7996→9112 (+14%) as a same-session WIN;
final RESULT downgraded to ENABLE because 8GB PP noise (±~10–40%) covers a 3% effect.

## Preconditions / transfer

- Holds when `sgl_kernel` import fails (common on sm_120 / CUDA 13 laptop env).
- Does **not** close Board B vs SGLang fp8 (~0.56× with best Triton median vs C4 SGL).
- If `sgl_kernel` later lands, re-A/B Triton vs SGL fused quant before claiming win.
