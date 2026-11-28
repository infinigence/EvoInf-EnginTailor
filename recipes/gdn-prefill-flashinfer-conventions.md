---
id:          gdn-prefill-flashinfer-conventions
op:          gdn.prefill
technique:   kernel-substitution
bottleneck:  compute-bound
hardware:    sm_120a RTX 5070 Laptop
regime:      prefill B=1 long-context 4k/8k
verdict:     WIN
effect:      enginetailor prompt_tps 7116.6 -> 9618.9 @4k, 6573.3 -> 9551.5 @8k
evidence:    gate_qwen35 128 PASS 127/128; negative control convicted 111/128; bench_ollama_std qwen35-gdn-flashinfer-final
source:      task/qwen35-2b-rtx5070-prefill-gdn-flashinfer
date:        2026-07-17
preconditions: FlashInfer 0.6.14, nvidia-cutlass-dsl==4.5.3 on driver 595/CUDA 13.2, head_dim=128, fresh prefill cache.len==0
failure-modes: raw torch g gives NaNs; FlashInfer in-kernel QK norm drifts; final state must transpose [N,H,V,K] -> [B,H,K,V]; explicit SM100 TP2 GDN backends changed frozen service outputs, and FlashInfer decode's BF16 SSM requirement itself changed B8 under Triton
---

## Mechanism

Qwen3.5's torch chunk oracle receives raw log-decay `g` and applies Q/K L2
normalization before the recurrence. FlashInfer's SM120 prefill kernel expects
positive per-token alpha and has a different in-kernel QK normalization path.
For this oracle, the matching adapter is:

- pre-normalize Q and K with the local torch helper,
- pass `alpha = exp(g)` and `beta = sigmoid(b)` as float32 varlen tensors,
- call FlashInfer with `use_qk_l2norm_in_kernel=False`,
- transpose the final state from FlashInfer's `[N,H,V,K]` layout into the
  existing cache's `[B,H,K,V]` layout.

Using raw `g` is not a harmless convention mismatch; it produces NaNs because
the SM120 path logs alpha internally. Passing unnormalized Q/K with
`use_qk_l2norm_in_kernel=True` was finite for real layer-0 tensors but drifted
badly (`core_rel` about 2.98 at T=512), while local pre-normalization reduced
the same isolation to `core_max_abs=0.00390625`.

## Steps

1. Gate the swap to fresh prefill only (`cache.len == 0`, `T > 1`).
2. Keep prefix/chunked prefill and decode on the existing torch/Triton paths.
3. Warm the exact sequence length before CUDA graph capture so FlashInfer's DSL
   compile and `cu_seqlens` allocation happen outside capture.
4. Re-run the e2e gate and the Ollama-standard PP/TG matrix; the op-level win
   is only an exploratory filter.

## SM100 transfer boundary

The SM120 result does not transfer directly to Qwen3.5-122B TP2 on SM100. A
2026-08-10 service requalification first established an exact three-round
baseline across decode B1/B8/B32/B108 and prefill 1K/8K/32K, then rejected
both explicit FlashInfer and CuteDSL prefill at frozen B108. Default-state
CuteDSL decode failed frozen B1.

FlashInfer decode on SM100 requires BF16 SSM state. Both automatic and explicit
FlashInfer routes changed frozen B8, while a matched BF16-SSM Triton control
also changed B8. Therefore the dtype prerequisite is itself outside the frozen
service semantics and no FlashInfer decode timing is admissible. Reopen this
transfer only after the dtype control and every B1/B8/B32/B108 output pass.
