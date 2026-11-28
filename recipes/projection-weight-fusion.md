---
id: projection-weight-fusion
op: gemm.projection
technique: weight-fusion
bottleneck: launch-bound
hardware: sm_89 (RTX 4090), sm_100 (SM100)
regime: decode batch=1 and prefill B=1 small-M GEMMs
verdict: CONDITIONAL
effect: graph decode 21.25 -> ~18 ms/tok (~1.19x); APXInf GDN a/b M8 batching gave 4.2412x operator speedup and a paired exact-output TTFT win of 2.036059 -> 1.850118 s (-9.13%); ~1.0x at large prefill M
evidence: Qwen A/B was bit-exact on its tested shapes; Llama-3.1-8B/SM100 bootstrap showed fused GEMM shape can change BF16 accumulation (unfused HF-shaped oracle 127/128 vs HF, fused oracle 126/128 after RMSNorm repair); APXInf Qwen3.8-27B/RTX4090 direct M8 a/b batching changed 329/768 BF16 values, passed the calibrated complete-GDN screen at 4.2412x operator speedup, then passed an exact 5/5 paired service gate at -9.13% TTFT; EXPERIENCE 2026-07-11, 2026-07-22, and 2026-08-22
source: EXPERIENCE.md 2026-07-11; runs/apxinf-qwen38-27b-rtx4090-gdn-ab-m8-screen/evidence/EXTERNAL-ARTIFACTS.json; runs/apxinf-qwen38-27b-rtx4090-gdn-ab-m8-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json
date: 2026-07-11
model-scope: dense-transformer (separate q/k/v and gate/up projections)
preconditions: launch- or memory-bound small-M regime; keep an unfused reference and verify teacher-forced top-1; use strict/bit-exact only after the exact target shapes prove it
failure-modes: GEMM N can select a different BF16 accumulation schedule despite algebraic identity; at large prefill M the big GEMMs saturate (~1.0x); popping originals breaks any unfused reference/consumer
transfer: qwen3.5-2b/rtx5070 prefill already separate q/k/v (N/A); llama3.1-8b/SM100 keeps fused candidate weights but executes separate reference projections; qwen3.8-27b/RTX4090 first-1K GDN a/b direct M8 passed at 4.2412x operator speedup and -9.13% paired TTFT with exact 5/5 runtime records; Qwen3-0.6B/Apple M4/BF16/B1 P512 O128 synchronized decode (2026-10-02) DID_NOT_HOLD — gate/up, decode QKV and compiled gate/up consumer median paired gains -1.162237%, -1.103601%, -0.371341%, positive blocks 1/5,1/5,0/5; numerical gate 220/222 throughout; runs/m4-projection-fusion/RESULT.md; Qwen-Image-2.1/Apple M4/affine-Q4 (2026-10-11) exploratory gate/proj packing showed no single-observation lead at either size, exact RGB on 2/2 images, stability unknown; campaigns/qwen-image21-m4-12h-20261011-s01/hmz-evaluations/exp01-screen/ROOT-RESULT.md
---

Concatenate q/k/v into one QKV weight and gate/up into one gate_up weight:
3+2 projection GEMMs per layer become 2 (180 -> 72 GEMMs across 36 layers).
Same math — concat weights, split outputs.

**Mechanism:** at decode shapes (M=1..8) each GEMM is launch/memory-bound
and pays fixed overhead; one bigger GEMM amortizes it and tiles better. At
prefill M the GEMMs are compute-saturated and fusion buys ~nothing — profile
decode and prefill separately before claiming the win.

**Verification note:** concatenating rows preserves each mathematical dot
product, but it does **not** guarantee the same BF16 result: changing GEMM N can
select a different kernel/tiling and accumulation order. Qwen's tested shapes
were bit-exact; the Llama-3.1-8B/SM100 bootstrap was not. Keep an unfused,
HF-shaped reference and use teacher-forced top-1 as the general bar. Use strict
only when the exact target shape first proves bit identity. **Consistency
trap:** popping original weights breaks any unfused reference/consumer. Row
views of the concatenated storage let the reference issue separate GEMMs
without duplicating weight memory, while the candidate retains the fused GEMM.

## Transfer: at prefill-M, SPLIT the fused QKV when a per-head norm follows (task qwen3-4b-sm100-batched-prefill-residual, 2026-07-17)

The "~1.0× at prefill-M" above is too generous when the QKV output feeds a
**per-head RMSNorm** (Qwen3 q/k-norm over head_dim). The fused-QKV GEMM produces
`(N, q+2kv)`; `.split()` + `.view(N, H, D)` hands the norm STRIDED views (row
stride = full qkv width), so `fused_rmsnorm`'s `reshape(-1, D)` cannot alias and
forces a per-head **copy**. At batched prefill (N=B·T=8192) that copy was the
single largest non-GEMM kernel — 5.86 ms of a 60 ms wall. **Splitting the
row-cat weight back into 3 contiguous GEMMs** (`q_w/k_w/v_w`, free views) gives
the norm contiguous inputs → copy collapses to 1.59 ms, e2e **−5.2%** (B=16×512
58.6→55.5 ms; B=64×128 60.3→56.4 ms). Bit-identical (same weights). So the sign
flips with the *downstream consumer*: fuse for launch-count at decode-M; SPLIT
for norm-input contiguity at prefill-M. Verify per (regime × downstream-op), not
per regime alone. Keep BOTH: decode graph uses fused `qkv_w`, prefill paths
(B=1 `forward_prefill` and batched `forward_prefill_batched`) use the split
views. (Related dead-end: sgl `fused_qk_norm_rope`, which would sidestep the
copy by norming in-place on the fused tensor, is precision-dead for the prefill
`k` head — max_err 1.0 — see EXPERIENCE / RESULT for that task.)

## Transfer: batching rows can also change BF16 accumulation (APXInf Qwen3.8-27B/RTX4090, 2026-08-22)

The same numerical warning applies when the weight is unchanged but several
small-M rows replace serial GEMVs. On the accepted first-1K GDN path, eight
serial `[1,5120] x [96,5120]^T` calls took 40.256910 us; one existing cuBLAS
M8 call took 9.497180 us (4.2412x, 9/9 wins). The wider call changed 329/768
BF16 a/b values because cuBLAS selected a different accumulation schedule.
Nevertheless, the complete conv/recurrent/norm boundary stayed within the
pre-registered filter: minimum cosine 0.999996206 and worst relative L2
0.002755951 before and after timing. Projected recovery is 0.188988 s over
6,144 tiles, above the current 0.100107 s admission bar.

This remains a CONDITIONAL lesson across targets. A numerical operator screen
can admit one runtime candidate, but it cannot turn algebraic equivalence into
model correctness. On this target, the separate paired service gate reproduced
byte-identical canonical records for all 5/5 baseline and candidate requests
while TTFT changed from 2.036059 to 1.850118 s (-9.13%); observed recovery was
98.39% of the operator projection. Preserve the serial-row implementation as
the oracle/rollback and require each new shape to pass its own frozen model
gate.

## Transfer: M4 BF16 sibling projections (2026-10-02)

On the accepted Qwen3-0.6B/M4 compiled-seam path, three trials reused installed
MLX GEMMs: gate/up concatenation, decode-only QKV concatenation, and compiled
gate/up–existing-SwiGLU–down composition. All thirty paired arms retained
220/222 numerical agreement, but median paired gains were -1.162237%,
-1.103601%, and -0.371341%, with 1/5,1/5,0/5 positive blocks. None met the
prospective all-positive >=1% rule. Source was restored; the supervisor
independently verified and archived the STOP.

Complete-consumer local M1 probes did not predict admission: MLP signs varied
by layer and small positive QKV norm/RoPE gains disappeared in paired E2E.
Gate/up added 45,645,824 peak bytes; decode-only QKV added 234,881,024 bytes
because prefill still needed original weights. A wider vendor GEMM alone does
not predict latency. Measure the split/layout consumer and selected E2E path;
isolated synchronized walls are not additive GPU-busy attribution. These are
implementation-specific STOPs, not an impossibility proof. Reopen only with
changed measured complete-consumer evidence. Exact hashes and samples are in
runs/m4-projection-fusion/RESULT.md and its evidence directory. The final
restored runtime's sixteen identical answers do not semantically qualify the
rejected prototypes.

## Transfer: Qwen Image affine-Q4 on M4 (2026-10-11, exploratory)

Candidate `a5b825db` packed sibling quantized MLP gate/proj weights, scales and
biases without requantization, then split the combined projection. One fresh
image process per affected size took 208.627 s (512x512) and 482.558 s (1024x576),
compared descriptively with earlier stock medians of 202.176 s and 463.554 s.
Both outputs retained exact RGB and root visual review found no regression.
The trial stopped with no observed lead; no source was promoted.

This is an exploratory transfer check, not a paired performance rejection or a
new ANTI recipe. Cancelled A/A remains unapproved, and the small-image timing
is within the historical stock range. Stability and full numerical qualification
are unknown. The source-level projection-call reduction does not measure
recoverable GPU time; packing cost and split-consumer layout remain unisolated
hypotheses. Revisit only with changed implementation or relevant cost evidence,
not a same-candidate reroll. See the bound plan, receipts, images, diff and review
in `campaigns/qwen-image21-m4-12h-20261011-s01/hmz-evaluations/exp01-screen/`.

The 2026-10-11 follow-up `3d93b3ab` used native leading-axis batching with
contiguous sibling output planes. Its single-image walls were 210.104 s and
482.691 s, again with exact RGB and no observed lead. This weakens the strided
split hypothesis but does not isolate packing, dispatch, compiler or drift.
Keep the CONDITIONAL verdict and unknown stability. The third-STOP replan
switches mechanisms instead of rerolling either layout. Evidence: the same
campaign `hmz-evaluations/exp03-screen/ROOT-RESULT.md`.
