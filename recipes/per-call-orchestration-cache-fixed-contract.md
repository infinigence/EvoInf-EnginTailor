---
id:          per-call-orchestration-cache-fixed-contract
op:          e2e.pipeline
technique:   orchestration-cache
bottleneck:  launch-bound
hardware:    sm_87 (Jetson Orin)
regime:      flow-matching / diffusion decode, batch=1, FIXED contract (invariant padding/shape), torch.compile + CUDA-graph entry
verdict:     CONDITIONAL
effect:      Pi05 forward_candidate 351.97 -> 346.76 ms (+5.08 ms / +1.5%, paired) at the #2 (adarms) stack; cumulative adarms+orch 368.44 -> 347.92 ms (+20.53 / +5.6%); bit-identical (gate relerr 5.859e-3 UNCHANGED @8e-3)
evidence:    gate_pi05 candidate-vs-oracle relerr 5.859e-03 identical orch-ON vs OFF (bit-identical), faithfulness max|Δ|=0.000e+00 over 7 orchestration tensors, neg-control convicts; runs/pi05-enginetailor-orin-orchestration-trim
source:      task/pi05-enginetailor-orin-orchestration-trim
date:        2026-07-25
model-scope: any fixed-contract iterative-denoise / VLA engine that rebuilds observation-layout + attention masks per forward call
preconditions: the observation layout / attention masks / RoPE tables are INVARIANT across calls for the target contract (functions of the padding pattern + frozen shapes, NOT the pixels/tokens/noise) — key on an exact torch.equal of the padding masks so a changed pattern rebuilds; a per-call rebuild + (for a torch.compile entry) a clone-to-normal of those masks exists to eliminate; MEASURE the per-call orchestration wall-share first (here ~5 ms of 350 ≈ 1.5%) — the reclaim is bounded by it
failure-modes: if the mask/layout is data-dependent (variable prompt length, dynamic camera set) the invariance breaks — the torch.equal key rebuilds but yields ~0 reclaim; component sync'd-wall over-counts the reclaim vs in-flight host/GPU overlap (the true number is the full-candidate paired A/B, not the isolated-component sum); caching inference-mode tensors and feeding them to torch.compile raises "inference tensors cannot be saved for backward" — build the cache under inference_mode(False)+no_grad so the tensors are NORMAL
transfer:
---

For a FIXED-contract iterative decode (a VLA flow-matching action head, a
diffusion sampler), the engine rebuilds the **observation layout + attention
masks + RoPE tables** on **every** forward call — yet for the frozen contract
they are **invariant across calls**, not just across the inner denoise steps.
The `iterative-denoise-graph-replay` recipe already reuses these constants
*across steps* (persistent KV / denoise-cache under one captured graph); this
recipe extends the same principle *across calls*: build them **once** for the
contract and reuse, exactly as the reference engine does (~0 per-call
orchestration). The reference-attribution measured this bucket at ~18 ms of
"full-step minus stage-sum" host glue; the clean, bit-identical slice of it
(the mask/layout/RoPE rebuild + the compile-entry clones) reclaims a smaller,
real amount.

**Measure the orchestration wall-share BEFORE writing the cache.** Isolated,
each invariant piece is cheap: on Pi05/Orin the prefix additive mask
(`make_att_2d` + `where→bf16[1,1,968,968]`) is ~0.5 ms, the A-stage
`_denoise_cache` (suffix mask + RoPE) ~1.3 ms, the compile-entry mask clones
~0.13 ms, the persistent-buffer refresh ~0.14 ms — ~2 ms of GPU work plus the
host-serialized launch overhead of ~30 kernels. The **true** reclaim is the
full-candidate **paired A/B** (cache 0 vs 1), not the isolated-component sum
(which over-counts because each isolated stage pays its own sync and misses
in-flight overlap). Here the paired A/B gave **+5.08 ms** (+1.5 %) — real, but
bounded by how small the orchestration share is. Don't expect >2 % unless
orchestration dominates the wall; it is nonetheless **free** (bit-identical) so
always worth taking once the contract is fixed.

**Bit-identical by construction, keyed on the padding masks.** The cached
tensors are built by the **same** frozen helpers the per-call path uses, so
`cached == rebuilt` to the bit (faithfulness max|Δ| = 0.0 over all 7 tensors)
and the end-to-end acceptance relerr is **unchanged** (5.859e-3 from the
*other* stacked levers; this one adds ZERO drift). Faithfulness rides on the
key: an exact `torch.equal` of `prefix_pad_masks` / `prefix_att_masks` (small,
one cheap reduction) — a changed padding pattern or shape **rebuilds**, never
silently reuses a stale mask. The denoise cache depends only on the padding
mask (+ fixed suffix shape / kv max-len / dtype), so it can validate on the pad
key alone.

**Two mechanics that bite (both from the torch.compile entry path).**
1. `torch.compile` cannot consume **inference-mode** tensors ("Inference tensors
   cannot be saved for backward"), so the tip clones every mask to a NORMAL
   tensor per call. Build the cache under `inference_mode(False)+no_grad()`
   (reading the inference-mode inputs is fine; the outputs are NORMAL) — then the
   compile entry consumes the cached masks **directly, skipping the clone**. Gate
   this in the entry with `t.is_inference()` so the default path still clones.
2. The manual CUDA-graph A-stage copies the denoise cache into its **persistent
   captured buffers** every call (`refresh_denoise_cache`). Since the values are
   invariant, do the copy **once per graph** (key on `id(graph)`) and skip it
   thereafter — the captured buffers already hold the constant values. Re-refresh
   on a graph rebuild (the id changes).

**Reuse, not rewrite (guard-clean).** Nothing touches the frozen oracle
`forward` / `make_att_2d_masks` / `_denoise_cache` / `_all_conds` — the cache
*calls* them to build once, and the default path (`ENGINETAILOR_PI05_ORCH_CACHE=0`) runs
the original rebuild verbatim (byte-identical). Ship env-gated default-OFF; a
stacking ENABLE (recommend default-ON as a strict bit-identical improvement) —
below a 20 ms standalone bar alone, but it lifts the adarms+orch stack to
+20.53 ms cumulative.
