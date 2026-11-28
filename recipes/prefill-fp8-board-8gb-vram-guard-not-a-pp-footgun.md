---
id: prefill-fp8-board-8gb-vram-guard-not-a-pp-footgun
op: gemm.projection
technique: kernel-substitution
bottleneck: deploy-footprint
hardware: sm_120 (RTX 5070 Laptop 8GB WSL2)
regime: prefill B=1 4k, declared prefill-fp8 board, graph capture
verdict: CONDITIONAL
effect: the C4 "declared fp8 board craters PP 20x (416 t/s), pin ENGINETAILOR_FP8_GEMM=rowwise -> 8427 (1.077x)" DOES NOT REPRODUCE under the contract's own --warmup 1 --repeats 3. Steady-state (median-of-3): tip bf16 7740.8 prompt_tps, declared fp8 board (ENGINETAILOR_FP8_GEMM=deepgemm default) 7713.4 (0.996x). The 20x "crater" was a COLD-START artifact -- with --warmup 0 --repeats 1 the SAME collapse hits bf16 too (21.8 t/s, PP 187s) because the single timed prefill absorbs one-time Triton/flashinfer JIT + CUDA-graph capture. ENGINETAILOR_FP8_GEMM is a NO-OP on the gate/bench Qwen35 path: model_qwen35.py prefill-fp8 is rowwise-only (_linear_fp8), never calls dg_available()/dg_quantize_weight (git log -S dg_available on that file = empty). The +4GB DeepGEMM weight-prep lives only in model.py (Qwen3-4B class) and is already import-guarded. The declared fp8 board does NOT clear the >=1.05x win bar (parity, act-quant torch tax without sgl_kernel). The genuine 8GB risk is VRAM, not PP: fp8 init drives free 3.51->0.00 GB (peak 7.83/8.55).
evidence: gate_qwen35 128 PASS 127/128 (99.2%), CONTROL 111/128 REJECT; smoke PASS; VRAM instrument [weights 3.76GB alloc -> fp8-init 4.85GB alloc / 7.83GB peak / free 0.00GB]; _scaled_mm microbench fp8 0.22-0.59x bf16 (GEMM is NOT the footgun); scratch/bench_results/ollama_std_2026072507*.json
source: task/prefill-fp8-board-pin-rowwise-guard RESULT.md (cell 7, C5)
date: 2026-07-25
model-scope: hybrid decoder (Gated-DeltaNet linear-attn + periodic full-attn), full_attention_interval=4
preconditions: declared prefill-fp8 board (opt-in), 8GB VRAM, enginetailor env WITHOUT sgl_kernel/deep_gemm, sm_120, torch 2.13.0+cu130
failure-modes: (1) trusting a PP number measured at --warmup 0 / --repeats 1 -> the single timed prefill eats JIT + graph capture (~180s) and looks like a 20x-340x crater for BOTH bf16 and fp8; ALWAYS honor the contract's --warmup>=1; (2) attributing an ENGINETAILOR_FP8_GEMM=rowwise "recovery" on the Qwen35 path -> that env is dead code there (rowwise is the only path), so before==after by construction; (3) shipping the DeepGEMM +4GB block-scaled weight-prep import-guard as sufficient on 8GB -> it fires the copy whenever deep_gemm IS importable regardless of free VRAM; a second VRAM-threshold guard is required to keep an 8GB box safe if deep_gemm ever lands
---

## Mechanism (what the C4 story got wrong, measured on current code)

C4 (recipe `prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun`)
reported the declared Board-B fp8 env cratering PP to 416 prompt_tps and pinning
`ENGINETAILOR_FP8_GEMM=rowwise` restoring 8427 (1.077x). On the current codebase, honoring
the task contract's own benchmark (`--warmup 1 --repeats 3`), **none of that
reproduces**:

| arm (median-of-3, PP@4096) | prompt_tps | vs bf16 |
|---|---|---|
| tip bf16 (no env) | **7740.8** | 1.00x |
| declared fp8 board, `ENGINETAILOR_FP8_GEMM`=deepgemm (default) | **7713.4** | 0.996x |
| declared fp8 board, `ENGINETAILOR_FP8_GEMM`=rowwise | ≡ (no-op) | — |

Two root causes:

1. **The "20x crater" was cold-start, not a footgun.** A `--warmup 0 --repeats 1`
   probe gives 24 t/s for the fp8 board *and 21.8 t/s for plain bf16* — PP ~180s.
   The single timed prefill absorbs one-time Triton GDN / flashinfer JIT and
   CUDA-graph capture. With `--warmup 1` both jump to ~7700 t/s (PP ~0.53s). C4's
   416/8427 split is a warmup-contamination artifact of the *deepgemm* arm paying
   the JIT while the *rowwise* arm was measured warm.

2. **`ENGINETAILOR_FP8_GEMM` is dead code on the Qwen3.5 path.** `model_qwen35.py` (the
   class `gate_qwen35` and `bench_ollama_std` instantiate) runs prefill fp8 only
   through rowwise `_linear_fp8` → `_scaled_mm`; it never calls
   `dg_available()`/`dg_quantize_weight`. The +4 GB DeepGEMM block-scaled
   weight-prep lives exclusively in `model.py` (the Qwen3-4B/SM100 class), where
   `dg_available()` already imports `deep_gemm` *before* the alloc loop (returns
   False when absent). So there is no reachable "+4 GB weight-prep OOM" on this
   target, and no rowwise "recovery" to be had — before == after by construction.

`torch._scaled_mm` fp8 is genuinely fast on sm_120 (microbench 0.22-0.59x bf16),
so the declared gate_up-only fp8 board *should* be ~1.1x; it lands at parity
because without `sgl_kernel` the per-token act-quant takes the torch amax/divide
fallback (the same tax C4 measured shrinking 1.136x→1.077x, here eaten to ~1.0x).
**The >=1.05x win bar is not reachable on this env.** STOP on the speedup.

## The real 8GB hazard is VRAM headroom

fp8 init holds the rowwise fp8 gate_up copies *alongside* the bf16 weights:
`free 3.51 GB → 0.00 GB, peak 7.83/8.55 GB`. Razor-edge. And `model.py`'s
DeepGEMM +4 GB copy, while import-guarded, still fires whenever `deep_gemm` is
importable **regardless of free VRAM** — a latent OOM if anyone installs
DeepGEMM on an 8 GB card.

## What shipped (ENABLE, durable safety substrate)

`fp8_gemm.dg_weightprep_allowed(device)` adds the second guard the task asked for:
DeepGEMM weight-prep proceeds only if `dg_available()` **and** free VRAM ≥
`ENGINETAILOR_FP8_DG_MIN_FREE_GB` (default 12.0 GB). `model.py` gates `_bp_fp8_dg` on it.
SM100/SM90 clear 12 GB → keep DeepGEMM (no regression to the batched −13.5% WIN);
every 8 GB-class box downgrades to the no-extra-weights rowwise path instead of
thrashing. Runs once at load, off the graph-captured prefill path — no host sync
on the hot path (satisfies the STOP guard about graph-capturability). Default-safe
(bf16 default untouched, gate 127/128). `ENGINETAILOR_FP8_DG_MIN_FREE_GB=0` opts out.

## Reopen

- A >8 GB box, or freeing the bf16 gate_up copy for fp8-masked layers, to expose
  real fp8 headroom on the Qwen35 path.
- `sgl_kernel` / a Triton per-token fp8 quant (C6) to remove the act-quant tax so
  the gate_up-fp8 board can actually clear 1.05x (currently parity).
