---
id: prefill-fp8-board-8gb-weightprep-cpu-stage-defrag
op: gemm.projection
technique: kernel-substitution
bottleneck: deploy-footprint
hardware: sm_120 (RTX 5070 Laptop 8GB WSL2)
regime: prefill B=1 T=4096, declared prefill-fp8 board, graph capture
verdict: WIN
effect: the C7/C8 opt-in prefill-fp8 board (mlp_gate_up 0-14,16-23 + gdn_out + gdn_qkv) craters to 366-1166 prompt_tps @4k on the 8GB card because fp8 weight-prep leaves a ~1.6GB fragmentation TAIL that empty_cache cannot reclaim: the persistent e4m3 tensors are allocated INTERLEAVED with the ~4.8GB torch.cat/fp32-divide transients, so their segments stay pinned (reserved 8502->6562 after empty_cache, peak 7048 = the 8GB physical edge minus a co-resident process). GPU-quant + CPU-stage + empty_cache + repack drops reserved to 4978 (frag tail 24MiB), peak below the edge, PP recovers to ~11.3k prompt_tps (9.65x same-session, +865%) with gen 78->87 t/s (no regression). fp8 bytes are BYTE-IDENTICAL to the GPU path (quant still runs on GPU; only the staging round-trip is added), GATE 127/128 unchanged, negctrl 111/128 REJECT
evidence: runs/prefill-fp8-footprint-close-sgl/ (residency_probe reserved trace, boardA_lowmem_off.log 1166 / boardA_lowmem_on.log 11253, gate_lowmem_on.log 127/128, negctrl_lowmem_on.log 111/128, hash_lowmem fp8-hash identical 28c15b19); ENGINETAILOR_QWEN35_FP8_LOWMEM_PREP kill switch (default 1)
source: task/prefill-fp8-footprint-close-sgl RESULT.md (cell 7, C11)
date: 2026-07-26
model-scope: hybrid decoder (Gated-DeltaNet linear-attn + periodic full-attn), full_attention_interval=4
preconditions: declared prefill-fp8 board (opt-in, default stays bf16), 8GB VRAM, WSL2 unified-memory oversubscription, both bf16 (decode-resident) and fp8 (prefill) weight copies held, sm_120, teacher-forced gate is acceptance authority; fix gated to fp8 boards via ENGINETAILOR_QWEN35_FP8_LOWMEM_PREP (default 1), bf16 path never enters _prepare_prefill_fp8_weights so it is byte-identical
failure-modes: (1) quantizing CPU-side to dodge the GPU transient (the obvious move) changes the e4m3 rounding — CPU vs GPU torch._scaled_mm-class casts differ by ~0.05% of bytes (12738/25M on layer0 gate_up), costing 2 razor flips 127->125 = GATE FAIL; you MUST keep the quant on the GPU and only stage the RESULT off it; (2) relying on empty_cache alone (C8 recipe) reclaims the fully-free segments but NOT the ones holding a persistent fp8 tensor -> ~1.6GB tail remains -> still at the VRAM edge; the defrag needs NO persistent fp8 resident at empty_cache time; (3) the crater magnitude is session-memory-state dependent (366 cold / 1166 warm-ish here, ~10500 on a cleaner box) so trust reserved<physical and same-session ratios, not one wall number; (4) this removes the FRAGMENTATION tail, it does NOT reduce the 5.3GB additive bf16+fp8 residency -> Board B vs SGL fp8-native 3.16GB is unchanged (~0.91x, SLA x0.95 still unmet)
---

## Mechanism

`Qwen35._prepare_prefill_fp8_weights` quantizes the masked roles with
`torch.cat(gate,up)` + `quantize_weight`'s `w.to(f32)/scale` — large bf16/fp32
transients. The caching allocator frees them but retains the segments. The bug
the C8 `empty_cache` recipe missed: the *persistent* e4m3 outputs are allocated
**inside those same segments**, so `empty_cache` (which can only return a
segment that is entirely free) leaves a ~1.6 GB tail (reserved 8502 → 6562, not
→ ~4.9 GB). On the 8 GB RTX 5070 with a co-resident ~1 GB process, peak reserved
7048 ≈ physical, and the captured prefill graph pages over PCIe → 366–1166
prompt_tps (up to 25×).

Fix (`ENGINETAILOR_QWEN35_FP8_LOWMEM_PREP=1`, default): quantize **on the GPU exactly as
before** (so e4m3 rounding is byte-identical — see failure-mode 1), but move each
small e4m3 result to CPU inside the loop. After the loop **no persistent fp8 is
GPU-resident**, so `empty_cache` returns *every* transient segment (reserved →
~3.7 GB), then the packed fp8 is re-uploaded into a clean pool (reserved 4978,
frag tail 24 MiB). Peak drops below the edge; PP recovers to ~11.3k (9.65×
same-session), gate 127/128, gen +11%. Byte-identical, kill
`ENGINETAILOR_QWEN35_FP8_LOWMEM_PREP=0`. Lives in `model_qwen35.py`
`_prepare_prefill_fp8_weights` (non-frozen; guard-clean once committed).

## Why it doesn't close Board B

Same-day SGLang fp8 loads **one fp8-native 3.16 GB** stack; enginetailor's opt-in board
keeps **both** bf16 (decode) and fp8 (prefill) = 5.3 GB resident. This lever
removes the fragmentation *tail*, not the *additive residency*, so Board B stays
bitwidth/footprint-bound (~0.91× SGL, SLA ×0.95 unmet). Closing Board B needs a
board that holds ONE copy (e.g. decode also fp8 on these roles, dropping the
bf16 backing) — a separate razor-gated board, not this defrag.
