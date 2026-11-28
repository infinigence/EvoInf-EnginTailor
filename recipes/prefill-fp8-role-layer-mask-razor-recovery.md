---
id: prefill-fp8-role-layer-mask-razor-recovery
op: gemm.projection
technique: kernel-substitution
bottleneck: numerics-acceptance
hardware: sm_120 (RTX 5070 Laptop)
regime: prefill, batch=1, graph, mlp_gate_up fp8 projections, teacher-forced n=128
verdict: CONDITIONAL
effect: all-24-layer mlp_gate_up fp8 PP@4k 8353 -> 10167 prompt_tps (1.22x) but gate stage-1 125/128=97.7% FAIL; drop the single razor-hot full-attention layer (mask 0-14,16-23) -> gate 126/128=98.4% PASS at PP@4k 9488 prompt_tps (1.136x), gen -1.8%
evidence: ENGINETAILOR_QWEN35_PREFILL_GEMM=fp8 ENGINETAILOR_QWEN35_PREFILL_FP8_MLP_GATE_UP_LAYERS=0-14,16-23 gate_qwen35 128 PASS 126/128, negative-control convicts 109/128; runs/qwen35-2b-rtx5070-prefill-fp8-board-beat-sgl/RESULT.md
source: task/prefill-fp8-board-beat-sgl RESULT.md
date: 2026-07-25
model-scope: hybrid decoder (Gated-DeltaNet linear-attn + periodic full-attn), full_attention_interval=4
preconditions: declared prefill-fp8 board (opt-in, default stays bf16), per-role layer-mask env wired (ENGINETAILOR_QWEN35_PREFILL_FP8_<ROLE>_LAYERS), teacher-forced gate is the acceptance authority, tip stage-1 razor <=1 token below the bar under whole-role fp8
failure-modes: whole-role (all-layer) mlp_gate_up fp8 razor-fails stage-1 by exactly 1 token (125/128); the hot layer is model/tip-specific so a baked-in default mask is fragile -> keep it as an opt-in env recipe, re-bisect per tip
---

## Mechanism

On the declared prefill-fp8 board for Qwen3.5-2B / sm_120, enabling fp8 on the
MLP `gate_up` GEMM for **all 24 layers** is a real ~1.22x PP@4k win, but it sits
one token below the teacher-forced gate: stage-1 top-1 agreement 125/128 = 97.7%
(bar 98%). Same razor family as `fp8-b1-stage1-razor-rejects-faithful-fusion`:
the B=1 single-sequence prefill computes the KV cache once and every downstream
teacher-forced step reads it, so a per-layer fp8 quant error in the residual
stream amplifies into ~3 argmax flips.

The recovery is a **per-role layer mask**, not abandoning the role. A forward
bisect over `ENGINETAILOR_QWEN35_PREFILL_FP8_MLP_GATE_UP_LAYERS` localizes the flip to a
**single argmax-hot layer** (here layer 15, a `full_attention` layer under
`full_attention_interval=4`): masks `0-11`/`0-12`/`0-13`/`0-14` all PASS
(126-127/128) while `0-15` drops to 125/128. Skipping only that layer —
`0-14,16-23`, 23 of 24 layers still fp8 — restores gate PASS 126/128 = 98.4%
and keeps ~75% of the raw win: PP@4k 9488 prompt_tps (1.136x over bf16 8353),
gen 83.4 vs 84.9 t/s (-1.8%, within the 5% guardrail), peak VRAM 7772/8151 MiB
(no thrash). Negative control still convicts (109/128 = 85.2%).

## Where it transfers / where it won't

- **Transfers** to any declared per-role fp8 prefill board whose whole-role
  config razor-fails stage-1 by 1-2 tokens: bisect the role's layer band, find
  the argmax-hot layer(s), mask them out. Cheaper than widening to new roles and
  keeps the acceptance authority green. Bisect from the top (later layers are
  the usual culprits — flips concentrated in 12-23 here).
- **Does NOT** close Board B. The masked fp8 is 9488 vs same-day SGLang
  `--quantization fp8` 17238 prompt_tps = 0.55x (SGL 1.82x ahead). SGL runs
  prefill eager (no CUDA graph) and is still far ahead purely on fp8 tensor-core
  GEMM throughput. The role-mask recovers a gate-safe opt-in Board-A win; it is
  not a substitute for a sm_120 block-scaled fp8 GEMM kernel (DeepGEMM
  "Unsupported architecture" on sm_120, sgl-kernel blocked on libnvrtc.so.12).
- The specific hot layer is tip/model-specific — treat the mask as a
  re-bisected opt-in recipe, never a baked default. Default path stays bf16.

## What would flip Board B to a WIN

A memory-safe sm_120 block-scaled (or rowwise) fp8 GEMM at SGLang-class MFU for
`gate_up`/`down`/`q`/`o`, or an sgl-kernel/DeepGEMM unlock on sm_120. Until then
the ~1.82x Board-B gap is GEMM-bitwidth/kernel-throughput-bound, not a topology
or role-coverage deficit.
