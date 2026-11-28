---
id: local-paired-setup-gains-do-not-transfer-to-judge
op: campaign.method
technique: measurement-discipline
bottleneck: measurement-validity
hardware: applegpu_g17d (M5 Ultra 96 GB, macOS 27.0, Metal 4, vendored h3.c)
regime: fresh-process video diffusion judged by paired AB/BA trials of many back-to-back processes
verdict: ANTI
effect: two exact candidates with large local paired gains measured ~0 in the judge - process-wide shader library/pipeline cache (local -4.9..-6.8 s per cell, judged <= 0.2 s, fast trials 21-22); building the video VAE decoder during denoise (local -5..-9%, judged inc -0.07%/+0.28%, fast trials 15-16, the local host prefix 3.9 s vs 1.3 s judged)
evidence: judge ledger trials 15, 16, 21, 22; runs/process-startup-compile-a, runs/video-vae-decode-a
source: campaign minimax-h3-native-m5ultra
date: 2026-11-28
preconditions: the lever removes per-process setup (shader compile, pipeline build, context or decoder construction) or host-side preparation; the worker's machine state differs from the judge's (extra prepared sets or build trees resident, cold first arms)
failure-modes: local A/B with two or three 20 GB prepared sets resident ran the base build 2-12 s slower than the judge; the system shader/pipeline caches are warm in a judge that runs dozens of processes of the same binary, so per-process compile cost is small there; hiding host work behind a GPU-bound phase can slow that phase by as much as it saves when the hidden work allocates or uploads
model-scope: any campaign that judges fresh processes
transfer: applegpu_g17d/MiniMax-H3 2026-11-28 HELD (2 of 2 setup levers)
---

## Rule

Price setup and host-prefix levers **inside the judged protocol**, from the judge's own run records, before building
them. Read only paired deltas within one local pass, and only as screening.
