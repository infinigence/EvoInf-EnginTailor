---
id:          causal-axis-context-kv-cache-denoise
op:          kv-cache
technique:   context-cache
bottleneck:  redundant-recompute
hardware:    sm_100 (SM100)
regime:      diffusion-forcing video rollout, B=1, sliding window T=32, 10 DDIM steps/frame, fixed-contract saturated window under CUDA-graph replay
verdict:     WIN
effect:      Oasis-500M ms_per_frame_saturated 123.73 -> 39.49 (-68.08%, median-of-5 round-blocked, all 5 rounds same sign, span 0.10/0.18 ms vs a 5.00 ms budget); ms_per_denoiser_forward 12.37 -> 3.95; GPU busy/frame 127.05 -> 39.72 while launches/frame RISE 8430 -> 8692
evidence:    enginetailor.models.oasis.gate GATE PASS at both 36 and 200 frames with rel-L2 0.000e+00, worst single-frame 0.000e+00, 0/138,240,000 decoded bytes differing at production length; negative control CONVICTS (6.700e-01); runs/oasis-context-frame-redundant-recompute/{paired-ab.json,step-split.json,gate-final.log}
source:      task/oasis-context-frame-redundant-recompute
date:        2026-08-01
model-scope: any iterative denoiser whose inner loop rewrites ONE position of a sequence that is attended causally — diffusion forcing, autoregressive world models, video DiTs with a causal frame axis
preconditions: the inner loop's attention is CAUSAL over the axis the loop writes to, and that axis is the LAST position (verify by perturbing only that position and asserting the others are torch.equal, on the real model); the loop writes back only that position; the conditioning of the other positions is loop-invariant; the caller's step index is not available, so reuse must be keyed on an exact equality test of the invariant inputs; the saturated window has a fixed shape so both bodies can be captured
failure-modes: `is_causal=True` with q_len=1 masks everything but position 0 (torch aligns the mask top-left) — the incremental body must pass is_causal=False over the full K/V buffer; a per-call cache with no key silently serves a stale context when the window slides, and in a feedback rollout a wrong answer once is worse than no cache; any op the incremental body runs at a DIFFERENT SHAPE (here nn.Linear(25,1024) at M=1 vs M=32) can round differently and must be cached from the full pass, not recomputed — this passed a 36-frame gate at 0.000e+00 and FAILED a 200-frame one at 1.637e-01 before it was fixed (see feedback-rollout-gate-length-must-match-production); K/V buffers must be allocated OUTSIDE both captures or one graph's private pool owns memory the other reads
transfer:
---

**87% of a diffusion-forcing denoiser's device work can be a recompute of a
context that provably cannot change.** Oasis-500M builds all 16
`SpatioTemporalDiTBlock`s with `is_causal=True` on the FRAME axis, and nothing
else in the block mixes frames — spatial attention batches them, `modulate` /
`gate` broadcast a per-frame vector, MLPs and LayerNorms are per-token. The
rollout writes back only `x[:, -1:]`, and the context's noise level is a
constant fill. So on 9 of every 10 DDIM steps the whole 16-block forward over
the 31 context frames is recomputed identically and discarded:
`(9/10) x (31/32) = 87.2%`.

**The fix is a KV cache on the frame axis** — the same structure an
autoregressive engine uses on the token axis. DDIM step 1 runs the full `T=32`
body and copies each block's post-projection, post-rotary K/V for positions
`0..T-2` into a persistent buffer; steps 2-10 run `dit(x[:, -1:], t[:, -1:],
actions[:, -1:])`, write their own row into `K[:, :, -1:]`, and attend over the
whole buffer. Everything per-frame then costs `1/32` of what it did.

**Verify the causality claim on the real model before building anything.**
Perturb only `x[:, -1:]` and assert the output on `[:, :-1]` is `torch.equal`;
assert the converse (perturbing position `T-2` DOES move the last frame) so the
first assertion is not vacuous; assert the context slice and its conditioning
are `torch.equal` across the inner loop. That is one script and it is the
load-bearing claim of the whole direction — if it fails there is nothing to
build.

**Reuse must be KEYED.** The denoiser is called with no step index, so the
decision is an exact equality test on `x_curr[:, :-1]`, `t[:, :-1]` and the
action window (`per-call-orchestration-cache-fixed-contract`). `&` the three
reductions on device and read ONE scalar back — `torch.equal` three times is
three pipeline drains for the same predicate. Any mismatch refills. NaN
compares unequal, which fails safe.

**The number that names the mechanism is the launch count, and it goes UP.**
Per frame: GPU busy 127.05 -> 39.72 ms while launches rise 8430 -> 8692. The
incremental body issues *almost as many kernels* as the full one (867 vs 843) —
it deletes the WORK inside them, not the launches. That is why the tip's
profile (99.4% GPU-busy, host gap 0.82 ms/frame) predicted this lever and not a
graph/launch one, and it is `fixed-contract-vla-megagraph-ladder`'s point in
reverse: launch count is a topology descriptor, not an objective. It also caps
the win — the incremental body is 4.3x cheaper, not 32x, because at `T=1` those
867 kernels are occupancy-bound at ~3.4 us each.

**Two captures, one set of buffers.** The steady state is two fixed-shape
bodies, so capture both (`iterative-denoise-graph-replay`) — its "capture ONE
graph" caution is about aliasing *private pools*, and two graphs are fine
provided the shared K/V buffers are allocated eagerly, outside both captures,
and refilled in place at a fixed address. The ramp keeps the eager path: its 31
distinct shapes are a different regime whose cost is first-touch
(`growing-window-ramp-cost-is-first-touch`), and it measured unchanged (287.22
-> 289.15 ms/frame).

**Bit-identical by construction is a claim about EVERY op on the new path.**
The cached K/V are literally the fill step's own tensors, so their exactness is
an argument, not a measurement. The last frame's own kernels are not — and the
one that bit was `DiT.external_cond`, an `nn.Linear(25, 1024)` the full body
runs at M=32 and the incremental body would run at M=1. Cache its last row from
the fill step too. Without that, the candidate is exact on a short gate and
destroys a production-length rollout.
