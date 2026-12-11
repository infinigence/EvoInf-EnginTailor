---
id: chunked-prefill-bf16-tiling-breaks-bit-exactness
op: attention.prefill
technique: chunked-prefill
bottleneck: numerics-acceptance
hardware: m4
regime: prefill, B=1, K=2 chunks ([1024, rest]) over ~2K-token requests, BF16
verdict: CONDITIONAL
effect: K=2 chunked prefill is bitwise equal to the full prefill when k/v projections are kept off MLX's split-K GEMM path, and diverges by one BF16 ULP at layer 0 when they are not. Pinned: 0 of 42 KV layers differ and logits are bit-exact on both long cells. Unpinned: layer-0 KV diverges at one ULP (0.04-0.06% of elements), amplifying monotonically with depth (layer 20: 93% of elements; layer 41: 88%), logits max-abs 0.625/0.75 with top1 and whole answers preserved.
evidence: runs/minicpm5-wf-probe-2/evidence/wavefront.json (wavefront-order GPU arm vs production prefill, both long cells, all 42 KV layers and logits bit-exact); per-op isolation and the M>=1025 row sweep in graft reports/m4-wavefront-rootcause-20261102/; original unpinned profile runs/minicpm5-wf-probe-1/evidence/evidence/gpu-chunking.json
source: runs/minicpm5-wf-probe-2
date: 2026-11-02
preconditions: MLX 0.32.3; actual native KVCache objects, original RoPE offsets (cache.offset), all layers, residual/norm order preserved; k/v_proj inputs padded so every chunk GEMM clears the split-K dispatch condition
model-scope: dense-transformer, gqa
transfer: m4/MiniCPM5-2B 2026-11-02 CONFIRMED-DISPATCH (cause located in MLX matmul dispatch and removed by pinning; bit-exact bar now met); applegpu_g17d/Inkling-2-Mini 2026-11-24 HELD (re-blocking full-attention prefill queries under a 2^31 mask cap was bit-identical at S 6144/10240/51200 but changed ULPs at S 98304, where the block count changed)
failure-modes: treating the bitwise mismatch as model-quality failure; treating it as irreducible BF16 rounding when it is a removable shape-keyed dispatch switch
---

# Chunked prefill breaks bit-exactness via MLX split-K dispatch, and the pin removes it

## CORRECTION (2026-11-02)

This recipe previously recorded the cause as an unconfirmed hypothesis: "the GPU
picks different BF16 matmul tilings" at different M shapes. The cause is now
located exactly, and it is removable. The mechanism section below replaces the
hypothesis; the original divergence profile is retained as the unpinned
behaviour.

## MECHANISM (confirmed)

In MLX 0.32.3 `mlx/backend/metal/matmul.cpp`, a GEMM is routed to
`steel_gemm_splitk_axpby` when `ceil(M/16) * ceil(N/16) <= min_tmn_threshold`
(1024 on the M4 device class, 2048 on the 's'/'d' architectures) **and**
`K >= max(M, N)`. MiniCPM5-2B's `k_proj` and `v_proj` are N=256, K=2048, so they
take split-K for M <= 1024 and the regular kernel for M >= 1025. A full 2029-row
prefill uses the regular kernel; a K=2 split into 1024 and 1005 rows sends both
chunks to split-K, which reduces in a different order.

That is the entire source. Per-op comparison on identical input rows shows only
`k_proj` (0.058% of elements, 2 ULP) and `v_proj` (0.055%, 2 ULP) differing;
`q_proj`, gate/up/down MLP, RoPE, norm and SDPA are all bit-equal. The 2-ULP
value difference is amplified to 64 ULP in the keys through the RoPE and
attention chain, and the layer-0 output reaches ~29680 ULP downstream — the
monotone depth growth this recipe originally described.

Padding `k_proj`/`v_proj` inputs to 1025 rows (and slicing the result back) keeps
every chunk on the regular kernel. With that pin, K=2 KV is bit-equal to the full
prefill in all 42 layers and, with the same M=1 head on both arms, logits are
bit-exact too.

## PROCEDURE

- Validate the comparator first: two fresh full-T prefills must be bit-exact
  (top1, logits, KV). Zero intrinsic noise is what makes a chunked-vs-full
  difference real.
- Localize before theorizing: run each projection, norm, RoPE and SDPA on the
  *same* input rows under both shapes and compare bitwise. A whole-layer
  comparison cannot distinguish "which op" from "how much".
- Sweep M around the suspected boundary (512 … 2048 against an M=512 reference)
  rather than comparing two shapes. The step at 1025 is what identifies a
  dispatch switch instead of a gradual tiling effect.
- Then read the dispatch condition in the backend source and check the model's
  actual (M, N, K) against it. The condition, not the measurement, is what makes
  the result predictable for other models.
- Pin and re-check end to end: all KV layers plus logits, both long cells, with
  the same head shape on both arms so the head's own GEMM shape is not confounded.

## GOTCHAS

- Keep the head shape identical across arms. Comparing a 2029-row full prefill's
  head against a 1005-row chunked head reintroduces a shape difference at the
  last GEMM and masks an otherwise bit-exact decoder.
- The pin costs padded rows on every k/v projection. It was free at the
  measurement scale here (the wavefront-order GPU arm is only ~2% over the
  production prefill, which includes this cost), but it is a real cost to price
  per target rather than assume.
- Thresholds are device-class dependent (1024 vs 2048) and version dependent.
  Re-read the dispatch condition on any MLX upgrade before relying on the pin.
- Per the owner's direction (2026-11-02): a bitwise KV mismatch alone does not
  establish model-quality failure. That still holds, and is now mostly moot for
  this path — the exact arm exists, so a tolerance protocol is not needed to use
  chunked prefill here.
- Converse trap: gate PASS does not make chunked prefill safe. 3/16 natural
  answers changed wording even on the unchunked baseline under a passing gate
  (`semantic-review-catches-what-numeric-gate-passes`).
