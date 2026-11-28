---
id: concurrent-gpu-work-during-diffusion-determinism-risk
op: e2e.pipeline
technique: scheduling
bottleneck: numerics-acceptance
hardware: applegpu_g17d (M5 Ultra 96 GB, macOS 27.0, Metal 4, vendored h3.c)
regime: byte-exact (Layer E) acceptance of a 20-step video diffusion run, 1344x768 cell
verdict: CONDITIONAL
effect: two candidates that added concurrent memory/GPU activity each produced one non-exact run (all frames + PCM) in a judge trial (trial 15: decoder built on a second Metal context during denoise; trial 18: 18 GiB Metal-buffer fill from 4 pread threads beside the encoders), both on the s4 pair-1 run; the tip itself was exact in 20/20 s4 runs including 28 instrumented local runs with and without its VAE-encode overlap
evidence: judge ledger trials 15, 18; campaigns/minimax-h3-native-m5ultra/evidence/s4-nondeterminism-20261127.md, determinism-s4-a/worker-RESULT.md
source: campaign minimax-h3-native-m5ultra
date: 2026-11-27
preconditions: acceptance requires byte-identical output; the engine had a prior missing-barrier race (D1) on this hardware
failure-modes: cause not localized (did not reproduce in 28 local runs); a fast trial with one bad run and a clean repeat is not evidence of exactness
model-scope: Metal engines judged byte-exact
transfer: applegpu_g17d/MiniMax-H3 2026-11-27 (observed twice, unresolved)
---

## Rule

A candidate that adds a concurrent allocator, upload or GPU context must pass ≥ 8 consecutive exact runs of the
largest cell in the judge's pair-1 state (page cache evicted by a baseline-sized read) before its first judge trial.
Do not run GPU work concurrently with denoise.
