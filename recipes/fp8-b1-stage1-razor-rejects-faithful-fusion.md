---
id:          fp8-b1-stage1-razor-rejects-faithful-fusion
op:          rope
technique:   op-fusion
bottleneck:  numerics-acceptance
hardware:    sm_100 (SM100)
regime:      prefill, batch=1, fp8 projection GEMMs, teacher-forced n=128
verdict:     ANTI
effect:      full qknorm+rope+kv-store fuse: fp8 PP@8k 51.7 -> 49.1 ms (-2.6 ms/-5.0%) BUT fp8 gate stage-1 124/128=96.9% (tip 127/128=99.2%, bar 98%) -> STOP
evidence:    ENGINETAILOR_B1_QK_FUSE=1 fp8 dual-gate FAIL stage-1 96.9% (fp8-baseline parity 512/512=100%); bf16 gate PASS stage-1 126/128=98.4%; runs/qwen3-4b-sm100-b1-qknorm-rope-kvstore-fuse/RESULT.md
source:      runs/qwen3-4b-sm100-b1-qknorm-rope-kvstore-fuse
date:        2026-07-22
model-scope: gqa
preconditions: fp8 projection board, B=1 single-sequence prefill whose KV feeds a long teacher-forced decode, tip stage-1 already near the 98% bar (<=3-token margin)
failure-modes: a faithful <=1-ULP q/k fusion that PASSES bf16 flips 3 teacher-forced tokens on the razor-edge fp8 B=1 stage-1 because the perturbed prefill KV feeds ALL decode steps
transfer: qwen3-4b/sm100/deepgemm-fp8-prefill 2026 — a different B=1 fp8 perturbation (UE8M0 scale coarseness) STOP'd at the IDENTICAL 124/128=96.9%; same razor, same op-class. qwen3-4b/sm100/b1-bf16-qk-fuse-salvage 2026-07-23 — the "flip to WIN on bf16" branch fired: same fuse default-ON under ENGINETAILOR_PREFILL_GEMM=bf16 (gate 126/128=98.4% PASS, PP@4k/8k −1.8/−2.7 ms same-session A/B), hard-guarded OFF under fp8 (fp8 gate byte-identical to base 126/128) — confirms the ANTI is fp8-margin-only, not a kernel defect
---

## Mechanism

The B=1 fp8 `forward_prefill` gate stage-1 (teacher-forced top-1 vs the bf16
oracle, n=128) sits on a **≤3-token razor**: tip is 127/128 = 99.2%, so only
three flips reach the 98% bar. A single-sequence prefill computes the KV cache
for the whole prompt **once**; every one of the 128 teacher-forced decode steps
then reads that KV. So any perturbation to the prefill's rotated K — even a
faithful ≤1 bf16 ULP one — is not a single-step error: it shifts **every**
downstream attention read. On the razor-edge fp8 board that reliably flips ~3
tokens and fails.

The vendored `FusedQKNormRopeStoreKernel` (a MERGED bf16 batched WIN) recomputes
q/k RMSNorm in-kernel (16-lane fp32 reduction, skipping the intermediate bf16
round FlashInfer does) → q/k differ from the two-kernel path by ≤1 bf16 ULP.
That is the accepted "faithful" class and it PASSES bf16 (stage-1 126/128 =
98.4%, one token of the 1-token bf16 slack). It FAILS fp8 (96.9%) — same
kernel, same faithful class, different margin.

**The lesson is about the margin, not the kernel.** The fp8-baseline parity
sub-check is 512/512 = 100% (the fuse is byte-identical to the accepted fp8
path on the *batched* stages), proving there is no bug — only the B=1 stage-1
margin is too thin to absorb a faithful drift.

## Where it transfers / where it won't

- **Transfers** to any B=1 (single-sequence) fp8 prefill fusion that changes q/k
  or K numerics by any amount, when the tip stage-1 is already within ~3 tokens
  of the bar. The DeepGEMM B=1 fp8 port hit the exact same 96.9% by a completely
  different perturbation (weight-scale coarseness) — the razor, not the move,
  decides. Check the tip stage-1 margin BEFORE porting a faithful fusion to a
  B=1 fp8 path.
- **Does NOT transfer** to the bf16 board (1-token slack absorbs it) nor to the
  **batched** fp8 stages (stage-2/3/4 at 98.2–99.0% have more slack, and there
  each row's KV feeds only its own short decode — the single-KV-feeds-all-steps
  amplifier is absent). The identical fuse is a MERGED batched bf16 WIN.

## What would flip it to a WIN

Make the fused kernel's in-kernel RMSNorm reduction **bit-exact** to
FlashInfer's (match lane count / reduction order + the intermediate bf16 round)
so q/k drift → 0 on the fp8 board — then stage-1 returns to tip's 99.2% and the
−2.6 ms @8k lands. This is the same "copy the norm reduction verbatim" move that
let `norm-quant-fold-blockscale-fp8` pass a razor-edge fp8 gate. Fp8-safe
*partial* fusions are dominated: rope_store-only still swaps FI-on-the-fly rope
for cached rope (~2-ULP q/k change on the same razor); store-only is byte-safe
but recovers <0.5 ms.
