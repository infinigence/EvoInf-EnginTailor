---
id: mlx-commit-policy-helps-only-long-context
op: e2e.pipeline
technique: scheduling
bottleneck: queue-submission
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: decode with MTP exact verify (L = 3 rows), batch 1, split submission every 4 layer visits; e1k and e100k contexts
verdict: CONDITIONAL
effect: tokens identical in every run; e1k 14 configs x 3 interleaved rounds: none beats the default (best MLX_MAX_MB_PER_BUFFER=400 -0.18%, others +0.6..+3.4%); e100k MB=400 vs default -1.95% cycle (19.61 vs 20.00 ms, 4/4 pairs -1.5..-2.8%), TTFT flat, peak memory +4.2 GB (43.75 vs 39.57 GB); unbounded policy reached 91.4 GB peak and one 539 s TTFT (swap)
evidence: campaigns/inkling2-native-m5ultra/evidence/commit-policy-sweep-20261127/README.md (e1k-sweep.json, e100k-sweep.json, e100k-confirm.json) and evidence/commit-policy-controllability/README.md; read-only, trusted capture driver on tip dd4cfdf3, not applied (owner decision 2026-11-27)
source: campaigns/inkling2-native-m5ultra/evidence/commit-policy-sweep-20261127/sweep.py
date: 2026-11-27
model-scope: any
preconditions: MLX reads MLX_MAX_OPS_PER_BUFFER / MLX_MAX_MB_PER_BUFFER when the Metal device is built at `import mlx.core`, so the variables must be in the process environment before python starts; the engine already submits in pieces (async_eval) so the GPU is busy while the host builds
failure-modes: setting the variables after import has no effect; looser policies cut host build time but the GPU then waits for larger buffers to be committed (e1k: build 12.4 -> 8.8 ms, GPU wait 1.7 -> 4.6 ms); unbounded limits keep large intermediates alive and can swap a 96 GB machine; the memory cost rules it out on smaller machines
---

## Mechanism

MLX commits a Metal command buffer when it reaches an op-count or byte limit. A looser policy means fewer, larger
command buffers: less host encoding overhead, but the GPU cannot start a buffer until it is committed, so the
overlap between host encoding and GPU execution shrinks. On a decode step that is already GPU-bound and submitted
in pieces, those two effects cancel.

On this engine the net is zero at short context and a small gain at long context, where each verify cycle has more
GPU work per command buffer and the extra host-side headroom is worth more:

- e1k: no configuration beats the default; the host saves 3.6 ms of build per cycle but the GPU waits 2.9 ms longer.
- e100k: `MLX_MAX_MB_PER_BUFFER=400` is 1.95% faster per cycle (≈ 1.9 suite s over the two e100k cells), at
  +4.2 GB peak memory.

The between-command-buffer idle that a roofline names (here +0.98 ms per e1k cycle) is not recovered by the commit
policy.

## What to do

- Do not expect the commit policy to close command-buffer idle on a GPU-bound, split-submitted decode loop.
- If you try it, sweep it in fresh processes with the variables set before python starts, interleave
  configurations, check tokens, and record peak memory per configuration.
- Never ship an unbounded policy.
- If a judge or harness builds the engine environment, a candidate cannot reach this setting; it is a harness
  decision, and the reference trial must use the same setting.

## Where it does not hold / revisit

- A host-bound decode loop (host build ≫ GPU time) may gain more from fewer buffers; the predecessor oMLX campaign
  ruled the policy out when decode was host-bound, so both regimes have now been measured without a short-context win.
- Machines with less memory: the +4.2 GB peak at 100k context matters (the owner kept the default for a 64 GB target).
