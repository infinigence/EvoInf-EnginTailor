---
id:          adarms-modulation-table-precompute
op:          rmsnorm
technique:   precompute-hoist
bottleneck:  memory-bandwidth
hardware:    sm_87 (Jetson Orin)
regime:      flow-matching / diffusion denoise, batch=1, fixed N steps, AdaRMS (conditioned) norms under a CUDA graph
verdict:     WIN
effect:      Pi05 A-stage (manual denoise graph, 10 steps) 144.5 -> 128.5 ms (+16.0 ms / +11.1%); full B=1 e2e 367.3 -> 351.9 ms (+15.4 ms / +4.2%), bit-identical (gate relerr 5.859e-3 UNCHANGED @8e-3)
evidence:    gate_pi05 candidate-vs-oracle relerr 5.859e-03 identical table-ON vs OFF (bit-identical), faithfulness max|Δ|=0.000e+00 over 37 sites x 10 steps, neg-control convicts; runs/pi05-enginetailor-orin-adarms-mod-table
source:      task/pi05-enginetailor-orin-adarms-mod-table
date:        2026-07-25
model-scope: any iterative-denoise head with per-step conditioned (AdaLN/AdaRMS) norms on a DETERMINISTIC step schedule
preconditions: the per-step conditioning `cond[i]` is a deterministic function of the (frozen) step schedule — NOT data-dependent; each norm's modulation is a fixed linear `dense(cond)`; the denoise step is captured/replayed as a CUDA graph (or is otherwise launch/exec-bound on the tiny projections); a candidate-only module-swap seam exists to hoist `dense` without touching the frozen oracle
failure-modes: if `cond` depends on the running sample (guidance that reads x_t) the table is NOT loop-invariant — do not precompute; if the schedule length can exceed the built table rows, index_select goes OOB (clamp or rebuild); batched (M=N) projection can differ ~1 ULP from the per-step (M=1) GEMM — build the table at M=1 to stay bit-identical
transfer:    sm_100 (SM100)/Oasis-500M DiT-S/2 2026-08-01 ADOPTED but only after the enclosing GEMM changed: the 33 adaLN sites had already been N-concatenated into ONE (K=1024, N=198656) GEMM, so the hoistable quantity was not launches but the 388 MiB that GEMM re-reads on each of the 9 incremental DDIM steps per frame; M-stacking the frame's 9 conditioning vectors made it one read, 600.5 -> 65.8 us/frame, e2e 28.63 -> 28.09 ms/frame (+1.87%, median-of-5 round-blocked, 5/5 same sign) at enginetailor.models.oasis.gate 200f GATE PASS rel-L2 0.000e+00. TWO corrections to this recipe: (1) the failure-mode "batched M=N can differ ~1 ULP from per-step M=1 -- build at M=1" did NOT fire on this shape family (0 of 1,787,904 elements at M=9, and torch.equal on the whole 198,656-wide row at M=5 and M=9 including both t_embedder MLP GEMMs) -- treat it as a hypothesis to verify per shape, not a law, because what perturbs the bits is changing the BATCHING AXIS (bmm/baddbmm/grouped_mm over stacked weights disagree on ~24.7% of elements) and not widening M; (2) the precondition "cond is schedule-only" can hold for PART of cond -- here c = t_embedder(t) + external_cond(actions), and hoisting the schedule-only t_embedder(t) term across FRAMES while rebuilding only the action-dependent remainder per frame is what took the delivered gain from +1.59% to +1.87%
---

An AdaLN/AdaRMS iterative-denoise head recomputes a per-norm conditioning
projection `modulation = dense(cond)` **inside every norm on every denoise step**.
When the step schedule is **deterministic** (fixed Euler/DDIM timesteps, not
sample-dependent), `cond[i]` — and therefore every site's `modulation[i]` — is
**loop-invariant across the run**: it depends only on the step index. So project
the whole `(num_steps, cond)` table **ONCE** at graph-build and per step just
**index** it (PhyAI's `build_modulation_tables` / `_mod_tables.step(i)`).

**Why it pays even under a CUDA graph.** On Pi05/Orin the action expert has 37
AdaRMS sites × 10 steps = **370 tiny `1024→3072` GEMMs**, memory-bound weight
reloads (~2.33 GB traffic) = ~16 ms of the captured A-stage. A CUDA graph already
collapses *launch* overhead, so replaying those GEMMs still pays their **execution**
(weight-bandwidth) time every replay. Hoisting them out of the captured step —
replaced by a tiny `index_select(step_idx)` gather — recovers that GPU time: A-stage
144.5→128.5 ms (+16.0), full e2e 367.3→351.9 ms (+15.4). Same lesson class as the
`gemma_rmsnorm` / `iterative-denoise-graph-replay` wins: under a graph you recover
*exec* time, not launch time.

**Bit-identical by construction.** Each table row is built by calling the **real**
`dense` at the **same M=1 input** the oracle uses per step (`dense(all_conds[i:i+1])`),
then the captured step reads that row back via gather. It is the *same* deterministic
linear over the *same* cond values, just hoisted — so the candidate norm equals the
oracle norm to the **bit** (faithfulness max|Δ| = 0.0 over all sites/steps) and the
end-to-end acceptance relerr is **unchanged** (here 5.859e-3, driven by the *other*
stacked levers; this one adds ZERO drift). Build at M=1, not batched M=N — a wide
GEMM can pick a different kernel and drift ~1 ULP.

**Reuse, not rewrite (guard-clean).** Do not edit the frozen oracle or the
reuse-boundary norm (site-packages). Swap each norm's `.dense` → a cached
step-indexer **only for the duration of graph CAPTURE** (mirror the existing
`swap_l_down_proj` context-manager seam) and restore in `finally`; keep the
per-site tables + the shared `step_idx` device tensor alive on the persistent graph
object so the captured `index_select` reads valid fixed addresses across replays.
Ship env-gated default-OFF (`ENGINETAILOR_PI05_ADARMS_TABLE`); default path is byte-identical.

Campaign note: below the cell's 20 ms / beat-PhyAI WIN bar (a stacking ENABLE,
recommend default-ON as a strict bit-identical improvement), but the *mechanism* is
a clean WIN that transfers to any deterministic-schedule conditioned-norm head.
