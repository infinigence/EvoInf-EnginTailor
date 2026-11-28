---
id: prefill-fp8-board-8gb-weightprep-empty-cache-vram-crater
op: gemm.projection
technique: kernel-substitution
bottleneck: deploy-footprint
hardware: sm_120 (RTX 5070 Laptop 8GB WSL2)
regime: prefill B=1 T=4096, declared prefill-fp8 board, graph capture
verdict: CONDITIONAL
effect: the declared Qwen3.5-2B prefill-fp8 board (C7 roles) intermittently craters to ~322 prompt_tps (0.04x bf16, 25x) on the 8GB card because fp8 weight-prep (torch.cat of gate/up + fp32 amax/divide in quantize_weight) leaves ~3.7GB of freed temporaries pinned in the torch caching allocator, pushing *reserved* to 8.9-10.5GB > 8.15GB physical; under WSL2 the driver host-backs the overflow and captured-graph prefill pages over PCIe. One torch.cuda.empty_cache() before graph-pool allocation returns them (reserved 8.9->5.2GB, deterministic) and prefill recovers to ~10500 t/s warmed (1.24x bf16), GATE PASS 127/128. The crater is session-memory-state dependent (a warmed fix-OFF process can avoid it), so the fix is DEFENSIVE reserved-headroom, not a guaranteed speedup — ENABLE not WIN. Critically PP is VRAM-edge-bound not fp8-GEMM-bound: rowwise _scaled_mm is already 1.5-2.45x bf16 on every board shape (microbench) and the profile top kernels are the still-bf16 roles, so a faster fp8 GEMM is NOT the lever and role-widening (full_o gates 126, razor-safe) adds weight VRAM that pushes toward the crater with no reliable PP gain
evidence: runs/prefill-fp8-board-b-close-sgl/ (probe_capture/probe_empty reserved trace, microbench_M4096.log, gate_final.log 127/128, negctrl 111/128, board_final.log, killswitch_ab.log, sgl_fp8_anchor.log 12338); enginetailor.tools.fp8_role_microbench
source: task/prefill-fp8-board-b-close-sgl RESULT.md (cell 7, C8)
date: 2026-07-25
model-scope: hybrid decoder (Gated-DeltaNet linear-attn + periodic full-attn), full_attention_interval=4
preconditions: declared prefill-fp8 board (opt-in, default stays bf16), 8GB VRAM, WSL2 unified-memory oversubscription, both bf16 (decode-resident) and fp8 (prefill) weight copies held, sm_120, teacher-forced gate is acceptance authority; fix gated to fp8 boards via ENGINETAILOR_QWEN35_FP8_EMPTY_CACHE (default 1), bf16 path byte-identical
failure-modes: (1) trusting a single cold-process PP number on the 8GB board — it is bimodal (cold ~5700-7100, warm ~9400-11200) and can crater to ~322 at session start; trust reserved<physical, not one wall number; (2) reading a warmed fix-OFF A/B as "empty_cache does nothing" — the crater is state-dependent, the deterministic effect is the reserved reduction; (3) chasing a faster sm_120 fp8 GEMM to close Board B — GEMM is already 1.5-2.45x bf16, the residual vs SGL is that SGL loads fp8-native (3.16GB, no bf16 copy) and fits while enginetailor's additive bf16+fp8 (5.3GB) sits at the VRAM edge; (4) role-widening for PP on 8GB — full_o composes razor-safe (126) but process-order allocator noise swamps the GEMM speedup
---

## Mechanism

`Qwen35._prepare_prefill_fp8_weights` builds fp8 copies of the masked roles with
`torch.cat` (gate+up) and `quantize_weight`'s `w.to(float32)/scale` — large
transient bf16/fp32 tensors that the caching allocator frees but *retains*. On an
8.15 GB card the retained pool drives `reserved` to 8.9–10.5 GB. WSL2's CUDA
driver oversubscribes silently into host memory, so the captured prefill graph's
working set pages over PCIe: measured **322 prompt_tps (25× crater)** at session
start with `reserved` probed at 8.9–10.5 GB.

`GraphDecoderQwen35.__init__` now calls `torch.cuda.empty_cache()` once (before
allocating any prefill/decode graph pool) when the model holds resident fp8
weights. `reserved` drops to **5.2 GB deterministically**; prefill fits and
recovers to ~10500 t/s warmed. Memory hygiene only — gate stays 127/128, negative
control REJECTs 111/128, bf16 tip path byte-identical, kill
`ENGINETAILOR_QWEN35_FP8_EMPTY_CACHE=0`. Landed in `graph_decode_qwen35.py` (guard-clean),
not `model_qwen35.py` (protected → REVIEW-REQUIRED under `--warnings-as-errors`).

## Why it doesn't close Board B

Same-day SGLang fp8 PP@4k = **12338 prompt_tps** (mem-fraction 0.5). enginetailor fp8
warmed ~10566 = **0.86× SGL** (cold ~0.57×), short of SGL×0.95 = 11721. SGL loads
**fp8-native 3.16 GB** weights and fits with 3 GB to spare; enginetailor's opt-in board
keeps **both** bf16 (decode needs them) and fp8 (prefill) = 5.3 GB and lives at
the oversubscription edge. The Board-B residual is this VRAM-footprint asymmetry
plus non-GEMM graph glue — **not** fp8 GEMM MFU (op microbench: rowwise
`_scaled_mm` 1.5–2.45× bf16 on all shapes). Reopen a faster-GEMM or role-widen
lever only with a board that reduces resident footprint (e.g. sharing/dropping
the bf16 copy of a fully-fp8 role — blocked while decode consumes bf16 weights).
