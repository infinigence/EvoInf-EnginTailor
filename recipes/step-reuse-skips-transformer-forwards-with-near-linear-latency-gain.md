---
id: step-reuse-skips-transformer-forwards-with-near-linear-latency-gain
op: e2e.pipeline
technique: scheduling
bottleneck: compute-bound
hardware: Apple M4 (Mac mini, Apple Silicon arm64), MLX 0.32.3, mflux 0.22.0
regime: diffusion image-denoise, batch 1, fresh process, 40 steps, 512x512 + 1024x576
verdict: WIN
effect: M4 Qwen-Image-2.1 40 steps - skip 10/40 (ratio 0.25): paired AB/BA trace-OFF process -24.39% geomean @512x512, -24.36% @1024x576; skip 20/40 (ratio 0.5): -47.11% @512, -48.28% @1024; zero-skip control (ratio 0.01, pays the signal eval) +0.03%
evidence: runs/qwen-image21-round10-step-cache-teacache-20261106/RESULT.md (paired AB/BA trace-OFF, off-control, calibrated five-dim review; owner override made 0.25 the runtime default with a documented poster-1024 artifact limitation and 0=off rollback, issue #195 comments 6679331408 / 6681781739)
source: runs/qwen-image21-round10-step-cache-teacache-20261106
date: 2026-11-06
model-scope: dense-transformer diffusion denoise
preconditions: transformer forward is >= ~90% of the denoise step (95.4% of generate here); skipped steps still run scheduler + latent update + mx.eval; the step-selection signal eval amortizes over the full run; skip set deterministic; first/last steps protected
transfer: predicted gain ~= skip_count/steps * transformer_share; re-verified twice per ratio (AB+BA) at two resolutions on M4
failure-modes: ratio too high trades structural/textual quality for speed (a per-tier semantic review is required - see step-reuse-ratio-needs-per-tier-semantic-review); very short schedules make the fixed signal-eval cost visible; reusing the previous guidance-adjusted noise assumes adjacent steps are similar enough
---

# Skipping denoise steps removes compute at the skipped-forward share

Evidence (#195 round 10, trace-OFF paired AB/BA, fresh process under both
Metal locks):

| skip ratio | steps skipped | 512x512 process | 1024x576 process | zero-skip control |
| --- | --- | --- | --- | --- |
| 0.25 | 10/40 | -24.39% geomean | -24.36% geomean | +0.03% |
| 0.5 | 20/40 | -47.11% geomean | -48.28% geomean | (same control) |

**Mechanism.** In this pipeline the transformer forward is 95.4% of
`generate`; the per-step alternative (scheduler update + latent write +
`mx.eval`) is cheap. A TeaCache-style controller scores each step with one
batched `time_text_embed` eval (~7-10 ms over the whole run), picks the
`round(ratio*steps)` lowest-change interior steps, and on those steps reuses
the previous step's guidance-adjusted noise while the scheduler still steps.
Because the removed work is exactly the skipped transformer forwards, the
latency gain tracks `skip_count/steps` almost linearly (0.25 -> ~24%, 0.5 ->
~47-48%), at both resolutions and in both run orders, with the candidate RGB
bit-identical across orders and resolutions for a fixed schedule.

**How to apply.**

1. Profile the denoise step first: adopt only when the transformer forward
   dominates; the gain cannot exceed the skipped share of that forward.
2. Keep a zero-skip control arm (a ratio that selects no steps but pays the
   signal eval) so the fixed setup cost is priced separately from the gain.
3. Use paired AB/BA with a deterministic skip set; verify `hits == selected`
   and that the candidate RGB is identical across run orders.
4. Protect the schedule edges (a `PROTECTED_FRACTION` plus a `MIN_STEPS`
   floor): the first and last steps carry the most information.
5. Pair the speedup with a per-tier semantic review (see
   `step-reuse-ratio-needs-per-tier-semantic-review`): the gain is linear in
   the skip count, the quality cost is not.
