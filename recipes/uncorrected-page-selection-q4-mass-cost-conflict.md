---
id:          uncorrected-page-selection-q4-mass-cost-conflict
op:          attention.prefill
technique:   sparse-page-selection
bottleneck:  repeated-memory-read
hardware:    sm_89 (RTX 4090 24GB)
regime:      B=1, M8 causal long-context prefill, GQA 24:4, head_dim 256, shared-Q4 E4M3 KV consumer at 32K
verdict:     ANTI
effect:      direct UNIQUE page32 Q4-union reduced the payload+metadata lower bound to 0.705826 but retained only 0.838862 worst-row attention mass and reached 0.074358 max relative-L2; the 0.017184-error point cost 0.910158 before control overhead
evidence:    real layer-3 snapshot reconstruction PASS plus 54-row CPU selector matrix in runs/apxinf-qwen38-27b-rtx4090-attention-snapshot-32k and runs/apxinf-qwen38-27b-rtx4090-attention-page-selector-screen
source:      APXInf snapshot task 8588c1ad; selector task aa2180d4
date:        2026-08-24
model-scope: GQA decoder whose accepted attention kernel reuses one K/V read across four adjacent causal queries
preconditions: selected pages are consumed exactly with no surrogate for dropped pages; page lists come from training-free UNIQUE mean-plus-std or Quest min-max scores; the runtime must preserve Q4 shared-KV reuse; the model-level win bar requires at least 1.297597x attention speedup
failure-modes: a one-tile operator screen is not a semantic gate; another layer/model may have more concentrated attention; charging only selected-token density hides selector metadata and Q4-union growth; per-query page lists silently give up the accepted four-query K/V reuse; a low-error point above the Amdahl cost ceiling cannot become an end-to-end win
transfer:     Qwen3.8-27B/RTX4090 2026-08-24 FAILED-TO-HOLD for uncorrected direct sparsity (speed-feasible best: cost 0.705826, rel-L2 max 0.074358; low-error point: cost 0.910158)
supersedes:
---

## Mechanism

Sparse-page attention has two coupled costs when the incumbent already shares
K/V across a causal query tile. A per-query selector may choose fewer pages for
each row, but executing those rows independently rereads K/V four times and
therefore loses the incumbent Q4 reuse. A shared list preserves reuse, but it
must cover all four queries; taking the union increases executed density.

The remaining tradeoff is attention mass. On the frozen real tile, UNIQUE
ranked pages better than Quest, yet the Q4-union list needed almost 88% density
to push maximum layer-output relative-L2 near 2%. At that point the lower bound
on payload plus metadata was already 91%, before top-k, indexing, and control
cost. The speed-feasible 70.6% lower-bound point dropped 16.1% of the worst
row's dense probability mass and changed its output by 7.44% relative-L2.
Kernel engineering cannot repair that algorithmic frontier.

## Procedure on a new target

1. Capture a real accepted query/K/V/output snapshot. Synthetic or zero-filled
   historical rows cannot support a sparse-quality decision.
2. Reconstruct dense attention from the stored representation first. Stop if
   cache decoding, scales, causal limits, or softmax do not reproduce the
   accepted output.
3. Derive the local speed requirement from the current end-to-end floor. Charge
   selected K/V bytes, selector metadata, page-list construction, and any loss
   of existing query-group reuse.
4. Compare fixed-budget shared lists, unions, and per-query lists. Report actual
   post-union density, retained dense probability mass, and output error—not
   nominal top-k alone.
5. Do not write a sparse CUDA consumer unless one point has material headroom
   below the cost ceiling and acceptable operator fidelity.
6. If direct selection hits a mass-cost conflict, change the mechanism: add a
   bounded surrogate for dropped pages, improve the index representation, or
   abandon sparsity. Do not merely tune more tile sizes.

## Reopen conditions

Reopen uncorrected direct selection only when a new model/layer snapshot shows
a substantially more concentrated attention distribution or a selector moves
the faithful point below the measured cost ceiling with implementation
headroom. On the current target, the legal next experiment is zero-order mean
correction: exact selected pages plus one pooled K/V surrogate contribution for
each dropped page, merged into the same online softmax. That is a different
mechanism and needs its own cost and semantic gates.
