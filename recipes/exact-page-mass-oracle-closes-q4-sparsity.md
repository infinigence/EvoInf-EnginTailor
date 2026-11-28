---
id:          exact-page-mass-oracle-closes-q4-sparsity
op:          attention.prefill
technique:   sparse-page-selection
bottleneck:  repeated-memory-read
hardware:    sm_89 policy screened CPU-side from a real RTX 4090 E4M3 attention tile
regime:      B=1, M8 causal 32K prefill, GQA 24:4, accepted Q4-shared KV consumer, page sizes 16/32/64/128
verdict:     ANTI
effect:      exact page-mass oracle produced 0/184 eligible points; closest faithful page16 greedy top-p99 required 0.674187 density before any index cost, while best <=0.65 point had 0.026717 max relative-L2
evidence:    frozen dense reconstruction plus exact-mass fixed-budget/top-p oracle in runs/apxinf-qwen38-27b-rtx4090-attention-page-mass-oracle/evidence/EXTERNAL-ARTIFACTS.json
source:      APXInf oracle task f881dcd0, snapshot 8588c1ad
date:        2026-08-24
model-scope: dense-trained GQA decoder whose accepted kernel shares one page list across four causal queries
preconditions: page granularity is at least 16 contiguous tokens; selected pages are exact and renormalized; one list is shared across each Q4 group; fidelity requires max relative-L2 <=0.02 and min cosine >=0.9998; index implementation needs payload density <=0.65 to leave headroom below the 0.7706 hard ceiling
failure-modes: an exact-mass oracle is not implementable and therefore understates real cost; unioning per-query lists can erase nominal sparsity; average retained mass hides the worst query; shrinking below page16 changes coalescing and metadata economics and is not covered; one layer/tile does not prove other models have the same density floor
transfer:     Qwen3.8-27B/RTX4090 2026-08-24 FAILED-TO-HOLD for page>=16 Q4-shared sparsity (0/184 oracle points; faithful lower bound density 0.674187 before index cost)
supersedes:   uncorrected-page-selection-q4-mass-cost-conflict
---

## Mechanism

An exact page-mass oracle removes selector quality from the question. It knows
the dense softmax probability assigned to every page and can choose fixed
budgets or top-p lists without reading an index. If this oracle cannot preserve
the accepted output under the payload budget, no practical UNIQUE, Quest,
learned gate, or compressed index can do so at lower total cost for the same
page/list execution contract.

On the real M8 tile, retaining 99% mass with the best greedy shared-list
heuristic still required 67.4% of page16 payload. That point met the operator
error bar but left less than ten percentage points under the hard model ceiling
for all index and irregular-execution work, and failed the pre-registered 65%
headroom gate. The best point inside 65% retained 98% mass but changed one row
by 2.67% relative-L2. This closes page>=16 sparsity independently of the three
practical selector/correction failures that preceded it.

## Procedure on a new target

1. Capture and reconstruct one real accepted attention tile before writing an
   index or sparse kernel.
2. Aggregate exact dense probabilities at the intended physical page size.
3. Evaluate the same list-sharing contract the kernel will use: fixed shared
   scores, unions, and a greedy top-p shared-list lower bound.
4. Report actual post-union density, worst-row retained mass, output error, and
   the end-to-end-derived payload limit. Charge the oracle zero index cost so
   the result is an optimistic bound.
5. If no oracle point leaves implementation headroom, close the direction. Do
   not respond by trying more approximate selectors.
6. If an oracle point passes, then screen index representations against its page
   recall and budget before CUDA; semantic acceptance remains model-level.

## Reopen conditions

Reopen this direction only when a new model/layer snapshot has a materially
more concentrated page-mass distribution, the end-to-end floor relaxes, or an
execution design below page16 demonstrates a measured coalescing/control model
that still preserves Q4 reuse. Token gather, page8, and per-query execution are
different mechanisms; they need their own byte, launch, and numerical evidence
rather than inheriting this oracle result.
