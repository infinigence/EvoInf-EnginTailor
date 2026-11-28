---
id: triton-flash-headdim256-sm87-shared-mem-floor
op: attention.prefill
technique: kernel-substitution
bottleneck: compute-bound
hardware: sm_87 (Jetson Orin, Ampere)
regime: prefill, B=1, medium-context (S≈968), GQA 8:1, head_dim 256, bf16
verdict: ANTI
effect: hand-written Triton flash 1.85 ms/call = 0.50× mem-eff SDPA (0.92 ms) at head_dim 256; BM≥128 OutOfResources (needs 230 KiB > 164 KiB sm_87 shared mem); tip's compiled-eager attention (236.5 ms L) already < mem-eff SDPA (243.6 ms L)
evidence: GATE PASS tip unchanged (relerr 5.859e-3 @ 8e-3); microbench runs/pi05-enginetailor-orin-bf16-attn-v/mb_flash.py + mb_attn_lprefix.py
source: runs/pi05-enginetailor-orin-bf16-attn-v, task/pi05-enginetailor-orin-bf16-attn-v
date: 2026-07-24
model-scope: gqa
preconditions: head_dim ≥ 256, sm_87 (or any arch whose shared-mem budget is < ~2·BM·head_dim·4 B for a usable BM), flash/cuDNN SDPA backend ABSENT so mem-eff is the incumbent, attention is a small (<win-bar) share of e2e wall
failure-modes: at head_dim 256 the fp32 Q/K/V flash tiles force BM=BN=64 (any 128-tile overflows 164 KiB shared) → tensor cores starve; a wall-clock "SDPA is only 30% of peak" reading tempts a flash rewrite, but the incumbent mem-eff kernel is already the best available and inductor-fused eager beats it in-context
---

A hand-written Triton flash-attention-2 for the π₀.₅ L-prefix attention (Gemma-2B:
Q[1,8,968,256], K/V[1,1,968,256] GQA 8:1, additive block mask, scale 0.0625) was
screened as candidate (a) of the bf16-attn-v STOP. It is **numerically faithful**
— relerr 5.85e-3 vs an fp32 softmax reference, the mem-eff-SDPA class, well under
the 8e-3 gate bar — but **2× slower** than the kernel it would replace.

**Mechanism — head_dim 256 is the killer.** A flash inner loop keeps the Q tile,
the running K/V tiles and the fp32 accumulator in shared memory / registers.
At head_dim **256**, a BM=128 query tile alone needs ≈230 KiB of shared memory,
over the sm_87 **164 KiB** hardware limit → `triton OutOfResources`. The largest
tile that fits is **64×64**, which starves the tensor cores (low arithmetic
intensity per launch, poor MMA pipelining). Best config reached **1.85 ms/call**
vs mem-efficient SDPA's **0.92 ms** = **0.50×**. Larger head_dim, on this arch,
inverts the usual "roll your own flash beats the generic SDPA" intuition: the
generic **EFFICIENT_ATTENTION** backend has a hand-tuned head_dim-256 path a
stock Triton flash cannot match under the shared-memory ceiling. (FLASH and cuDNN
SDPA backends are **absent** on sm_87, so mem-eff is the incumbent — do not assume
a flash is missing headroom just because "%peak" looks low.)

**And the tip doesn't even run mem-eff SDPA here.** Under the shipped candidate,
the L-prefix is inductor-compiled over *eager* attention: compiled-L eager
**236.5 ms** < compiled-L sdpa **243.6 ms** (isolated stage). Inductor fuses the
eager QKᵀ/softmax/PV into the L-prefix graph and beats the opaque mem-eff SDPA
call (which also forces 18 graph breaks). So the replaceable attention is already
faster than the flash's own target.

**Even a free attention can't clear the bar.** Total L-prefix attention is
~15 ms (mem-eff ×18) of the 340.9 ms tip — below the ≥5%/≥17 ms win bar. No
attention kernel, at any speed, moves the e2e gate on this target.

Reopen only if: a head_dim-256 FLASH/cuDNN SDPA backend lands on sm_87; Triton
gains a head_dim-256 tiling that fits the 164 KiB budget (e.g. bf16-accumulate or
split-D); or the workload grows attention to a non-trivial wall share (much longer
S, or a batched regime). Kept env-gated-OFF as `flash_attention()` in
`enginetailor/backends/pi05_bf16_ops.py` (not model-wired: a confirmed 2× loss).
