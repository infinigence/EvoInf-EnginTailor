---
id:          single-mean-page-correction-underestimates-softmax-mass
op:          attention.prefill
technique:   surrogate-correction
bottleneck:  numerics-acceptance
hardware:    sm_89 policy screened CPU-side from a real RTX 4090 E4M3 attention tile
regime:      B=1, M8 causal long-context prefill, Q4-shared GQA, page32/64/128, selected pages exact and dropped pages represented by one K/V mean
verdict:     ANTI
effect:      page32 Q4-union 50% correction reduced max relative-L2 0.074480->0.060691 at cost 0.706212 but underestimated mean dropped mass 0.030429->0.006782; best corrected error 0.036655 required cost 0.797092 above the hard 0.7706 ceiling
evidence:    72-row BF16/E4M3 mean-correction matrix in runs/apxinf-qwen38-27b-rtx4090-attention-mean-correction-screen/evidence/EXTERNAL-ARTIFACTS.json
source:      APXInf mean-correction task 4801e484, frozen snapshot 8588c1ad
date:        2026-08-24
model-scope: dense-trained GQA decoder using training-free page sparsity
preconditions: selected pages are exact; every dropped page contributes page_size times exp(query dot mean_key) times (mean_value,1); one centroid represents the whole page; no within-page covariance or variance correction is stored
failure-modes: the key mean is a geometric-mean proxy and can severely underestimate exponential mass; one value mean misses first-order logit/value covariance; evaluating only output cosine can hide worst-row mass loss; BF16 means do not repair an information-model error; a paper-level average accuracy claim does not replace a target-specific cost/fidelity screen
transfer:     Qwen3.8-27B/RTX4090 2026-08-24 FAILED-TO-HOLD (0/72 one-centroid eligible; 4.49x mean dropped-mass underestimate at page32/Q4-union/50%), hierarchical 2/4/8 contiguous E4M3 means ALSO FAILED (0/36 eligible; 8 means reached rel-L2 0.054837 only at cost 0.928380)
supersedes:
---

## Mechanism

For logits inside one page, the mean-key surrogate uses
`exp(q · mean(K))`. This is the geometric mean of the token exponentials and a
lower bound on their arithmetic mean. When within-page logits vary, the page's
true softmax mass can therefore be much larger than the surrogate mass.

The numerator has a second error. Replacing every value by `mean(V)` discards
the first-order covariance between logit deviation and value deviation. On the
real 32K tile, one-centroid correction recovered some of the uncorrected output
error, but at the speed-feasible point its mean dropped mass was 4.49x too
small. BF16 and E4M3 means produced nearly the same frontier, proving that the
missing page structure—not mean quantization—was the primary failure.

## Procedure on a new target

1. Start from a dense-reconstructable real snapshot and exact selected-page
   contributions.
2. Record exact dropped probability mass and surrogate dropped mass per row;
   do not infer correction quality from final cosine alone.
3. Evaluate the complete corrected numerator and denominator against the
   accepted output, including the target's real causal boundary.
4. Charge K mean, V mean, scales, selector statistics, and one pseudo-token of
   compute per dropped representative. Compare the maximum of memory and
   compute lower bounds with the current end-to-end floor.
5. If one centroid underestimates mass, do not tune only the page budget. Split
   the page into a small number of contiguous sub-centroids or add an explicit
   variance/covariance representation, then charge those bytes.
6. Admit CUDA only after one representation clears both operator fidelity and
   cost with control-overhead headroom; model semantics remains a later gate.

## Reopen conditions

Reopen mean-representative correction only when measured within-page logit
variance is small enough that surrogate and exact dropped mass agree at the
speed-feasible point, or when a non-mean representation captures the missing
covariance with materially fewer bytes than token-level attention. On this
target, 2/4/8 contiguous means also failed: approaching token-level means buys
fidelity too slowly relative to metadata and pseudo-token cost. The next check
is the exact page-mass oracle frontier. More index work is legal only if that
ideal selector proves page sparsity has a fidelity-and-cost solution at all.
