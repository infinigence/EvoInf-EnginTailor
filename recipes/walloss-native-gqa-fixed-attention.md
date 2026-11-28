---
id:          walloss-native-gqa-fixed-attention
op:          attention.prefill
technique:   kernel-substitution
bottleneck:  memory-bandwidth
hardware:    sm_100 (SM100)
regime:      both, batch=1, fixed full+postfix causal masks under CUDA graph
verdict:     WIN
effect:      Wall-OSS R11 native GQA default-on saved 80.834248 -> 66.441925 ms e2e (-14.392323 ms / -17.804734%) with gate PASS
evidence:    gate_walloss PASS rel_l2=2.646992e-03; runs/walloss05-sm100-native-gqa-attention-d2; APXInf FA2 STOP and exact split-CTA M8 PASS at runs/apxinf-qwen38-27b-rtx4090-causal-m8-fa2-screen/evidence/EXTERNAL-ARTIFACTS.json and runs/apxinf-qwen38-27b-rtx4090-attention-exact-m8-screen/evidence/EXTERNAL-ARTIFACTS.json
source:      runs/walloss05-sm100-native-gqa-attention-d2; runs/apxinf-qwen38-27b-rtx4090-causal-m8-fa2-screen/evidence/EXTERNAL-ARTIFACTS.json; runs/apxinf-qwen38-27b-rtx4090-attention-exact-m8-screen/evidence/EXTERNAL-ARTIFACTS.json
date:        2026-07-29
transfer:    sm_110/Wall-OSS-0.5 2026-07-29 HELD (Thor 340.177290 -> 292.655631 ms, -13.969674%, gate/control PASS); qwen3.8-27b/RTX4090 2026-08-22 FA2 FAILED despite 3.5235x core speed, but batching incumbent split-CTA arithmetic across M8 HELD bitwise, reduced 14.718337 -> 6.809355 ms, and qualified at runtime with TTFT 1.593429 -> 1.487688 s (-6.6360%) and exact 5/5 records
preconditions: real boolean mask exactly matches bottom-right causal semantics, Hq is an integer multiple of Hkv, installed FlashAttention-2 is graph-capturable, CUDA-event exact-shape projection clears the e2e bar
model-scope: gqa, continuous-action VLA
failure-modes: PyTorch SDPA enable_gqa can silently dispatch to math and lose; FA/CuTe imports can be incomplete; arbitrary masks that are not bottom-right causal are not this recipe; even exact bottom-right geometry and native GQA layout do not guarantee target-level numerical fidelity across attention backends
---

# Wall-OSS Native GQA Fixed Attention

Do not expand two K/V heads to sixteen heads when the fixed full and postfix
masks are exactly representable as FlashAttention causal masks. Keep the R11
rollback path intact, verify the real masks first, and call FlashAttention-2 on
the BTHD native K/V tensors before the old transpose/repeat/SDPA branch.

Mechanism: the old path materializes K and V as `(1,16,638,128)` for every
attention call, while the native path keeps `(1,2,638,128)`. On the Wall-OSS
D2 shapes this removes 4,573,184 bytes of K/V payload per attention call, while
FA2 supplies a graph-capturable GQA kernel for the exact causal geometry. The
winning profile reduced graph-child busy from D1's 71.656678 ms to 56.332766 ms
and graph children from 19,790 to 17,234.

Steps:

1. Capture real Q/K/V and masks from the accepted fixed path; random tensors are
   only a compile smoke.
2. Prove mask equivalence to bottom-right causal semantics. For full attention
   the allowed row counts are `1..638`; for postfix they are `607..638`.
3. Measure expanded SDPA, PyTorch `enable_gqa=True`, and FA2 native GQA with
   CUDA events inside captured graphs. Reject eager wall-clock claims.
4. Integrate only if measured per-call savings times real invocation coverage
   clears the e2e bar, then run the complete-layer/model family gate and
   negative control. Mask equivalence is not a substitute for that gate.

Gotchas:

- PyTorch `enable_gqa=True` was correct but dispatched to math SDPA here and was
  slower than expanded SDPA.
- FlashAttention-2's ordinary API was enough; `flash_attn.cute` was blocked by
  a missing `cutlass` module in the pinned environment.
- The mask check must run before CUDA graph capture. During capture, rely on the
  already-attested fixed metadata and source hashes.
- On APXInf Qwen3.8/RTX4090, direct head-major causal FA2 was 3.5235x faster and
  left KV caches bitwise unchanged, but complete-layer output rel-L2 was
  0.052676 versus a 0.005 bar. Keep backend fidelity target-specific.
- The successful follow-up kept the incumbent split-CTA arithmetic and changed
  only scheduling across eight queries. It was slower than FA2 but bitwise
  exact, showing that backend substitution and shape batching are distinct
  transfer hypotheses.
