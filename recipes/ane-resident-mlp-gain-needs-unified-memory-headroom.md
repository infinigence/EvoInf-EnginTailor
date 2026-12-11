---
id: ane-resident-mlp-gain-needs-unified-memory-headroom
op: gemm.projection
technique: accelerator-offload
bottleneck: memory-capacity
hardware: Apple M4 16 GiB and applegpu_g13s (Apple M1 Pro) 16 GiB, Core ML FP16 ML Programs beside MLX BF16
regime: MiniCPM5-2B long-context prefill (4K-8K) MLP on the Neural Engine, decode on GPU
verdict: CONDITIONAL
effect: per-layer ANE MLP 0.47x the GPU at 8192 tokens on M4 (82.99 vs 176.50 ms) and 2.05-2.18x faster on M1 Pro, yet end to end - M4 K=39 resident (2.94 GB) long-prompt TTFT 2.25-3.78x slower under swap; M4 K=21 swap-contaminated; M4 K=12 swap-clean but missed the long-case floor; M4 length-thresholded K=12 measured 8.2 % TTFT gain then failed semantic review; M1 Pro K=12 TTFT +10..14 % and TPOT +39..60 %, ~1.3 GB ANE-resident
evidence: runs/minicpm-ane-ctx-mlp-probe, minicpm-ane-prefill-mlp, minicpm-ane-prefill-bounded, minicpm-ane-prefill-k12, minicpm-ane-ctx-per-neuron-split, m1p-minicpm-ane-prefill (RESULT.md each); EXPERIENCE 2026-10-27 manager-note minicpm-ctx-candidate-admission
source: campaigns minicpm5-m4-ane-ctx-20261028 and earlier M4 ANE prefill tasks; minicpm5-m1pro-ctx-20261028
date: 2026-10-28
model-scope: any model whose ANE programs stay resident beside a GPU engine on a 16 GiB unified-memory host
preconditions: the resident ANE program set plus the GPU working set stays below the point where vm_stat swap-outs rise during the measured pass; a free-running complete-answer review covers the long cases
failure-modes: multiplying an isolated per-layer ANE speedup across layers; sizing K by speed alone; trusting a two-oracle numerical gate to catch long-answer drift (it passed while an agent answer changed 85.10 -> 84.10); per-channel int8 ANE weights (2.9-6.9x the GPU error with no memory or speed gain)
transfer: extends resident-dense-layer-gain-needs-model-lifetime-bound from prepared GPU weights to resident Core ML programs; see apple-ane skill for ANE placement and overlap measurement
code: enginetailor/models/clef_flash/a04.py:_Q4View,_MLPView,_int8_per_channel,_ane_mlp_program,_to_channels_first_tiles,_from_channels_first_gpu,create_mlp
---

# A faster ANE MLP does not pay if its resident programs push the host into swap

The Neural Engine runs MiniCPM5's FP16 MLP faster than the GPU per layer on both
chips: 0.47x the GPU time at 8192 tokens on the M4, 2.05-2.18x faster on the M1
Pro, with every op placed on the ANE. Every end-to-end port still lost or was
rejected.

**Why.** Each resident ANE layer program holds its own FP16 weights beside the
MLX engine's BF16 weights. On a 16 GiB host the resident set decides the outcome
before the per-layer speed does:

| host | resident layers | ANE bytes | outcome |
|---|---:|---:|---|
| M4 | 39 | 2.94 GB | swap in both measured passes; long TTFT 2.25-3.78x slower |
| M4 | 21 | 1.59 GB | 35,208 swap-outs in one arm; clean arm 0.62 % slower |
| M4 | 12 | 0.91 GB | swap-clean, missed the registered long-case floor |
| M4 | 12, length-gated | 0.91 GB | 8.2 % TTFT gain over 9 clean blocks, then failed semantic review |
| M1 Pro | 12 | ~1.3 GB | TTFT +10..14 %, TPOT +39..60 %; host was already swapping |

The length-gated M4 candidate is the sharpest lesson. It passed the two-oracle
numerical gate, yet the free-running complete-answer review caught it changing an
agent answer (software 85.10 -> 84.10, a total inconsistent with its categories).
The ANE-off control reproduced the frozen answer exactly. Keep the long-case
semantic review in the protocol for any precision-changing offload.

**Before an ANE offload.**

1. Size K by memory headroom first. Watch `vm_stat` swap-outs through the whole
   measured pass, not only the per-layer timing.
2. Prefer a lifetime-bounded design (streamed or per-request programs) when the
   headroom is tight.
3. Price long-answer semantics, not only top-1 or RMS budgets.
4. Do not use per-channel int8 ANE weights here. They raised error 2.9-6.9x with
   no memory or speed gain.

Reopen on a host with at least 1.5 GB of spare wired headroom above the working
set, or with a design that keeps ANE weights out of long-lived residency and
still beats the GPU MLP.

**catalog: clef-a04-gpu-ane-int8-column-split.** The Clef A04 frontier is the column-split form of this mechanism: 5632 of each MLP's 12288 intermediate columns run on the ANE as per-channel int8 weights in 512-token 1x1 CoreML convolutions with a K-split down projection, while the GPU keeps the remaining columns and decodes the stored Q4 weights inside each call with no decoded copy retained. Normalize the SwiGLU factors before the product and restore scales in FP32 on the GPU. The resident ANE weights (~2.2 GB) live in CoreML outside MLX accounting; guard the install with 64 MiB of MLX persistent growth and treat the bundle as M1-Pro-specific.
