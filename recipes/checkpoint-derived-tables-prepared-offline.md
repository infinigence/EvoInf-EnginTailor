---
id: checkpoint-derived-tables-prepared-offline
op: e2e.pipeline
technique: weight-preparation
bottleneck: weight-load-io
hardware: applegpu_g17d (M5 Ultra 96 GB, macOS 27.0, Metal 4, vendored h3.c)
regime: single-shot video diffusion (MiniMax-H3 FL2VA, 20 steps, B=1), one video per fresh process, weights 134 GB > RAM
verdict: WIN
effect: AdaLN schedule tables (24.2 of 61.7 GiB DiT weights read per process only to build ~0.4 GB tables) prepared once -> judge suite inc -9.56% vs the previous tip (trial 7, all runs byte-identical); int8 DiT weights (35.9 GiB BF16 re-quantized per process) prepared once as 20.8 GB of files -> further inc -6.20% (trial 9); cumulative suite -21.6% vs the pinned baseline
evidence: judge ledger trials 7 and 9 (orchestrate/minimax_h3_judge.py, Layer E byte-identical, AB/BA x2 vs pinned baseline); campaigns/minimax-h3-native-m5ultra/evidence/dit-weight-census.md, order-effect-trial4.md
source: runs/dit-adaln-offline-a, runs/dit-int8-offline-a (campaign minimax-h3-native-m5ultra)
date: 2026-11-27
preconditions: the derived tensor is a pure function of the checkpoint, committed code and settings common to every request (step count, condition flags) - never of a request's own inputs; the producer is the runtime's own kernel at the runtime's own shapes (bit-equality by construction); the acceptance harness runs a timed, twice-repeated deterministic prepare step and guards that runs leave the build tree and model directory unchanged; per-process weight reads exceed the page cache
failure-modes: mapping the prepared files no-copy moves their first touch into the first GPU consumer (see mapped-prepared-weights-first-touch-in-consumer); a prepare that skips work when its output exists fakes determinism unless the harness deletes outputs between the two runs; artifacts named outside the build's product rule change the source digest; cell-keyed caches (embeddings, latents, frames) pass byte checks but violate one-video-per-process
model-scope: diffusion-transformer with per-step modulation tables and load-time weight quantization
transfer: applegpu_g17d/MiniMax-H3 2026-11-27 HELD (AdaLN -9.56%, int8 -6.20% judged)
---

## Symptom

Every fresh process spends seconds producing bytes that never change between processes. In MiniMax-H3 that is:

- the AdaLN modulation table, built by one small-M linear per block over 24 GiB of `adaln_proj` weights;
- int8 copies of 35.9 GiB of BF16 block matrices.

The weights are larger than RAM. So the reads also evict each other between processes, and a candidate's gain then
depends on what the previous process left in the page cache (the cross-process order effect).

## Mechanism

Make the derived bytes once, with the same kernels at the same shapes, and load them at runtime:

- the AdaLN tables: about 1.6 GB for the four condition-flag combinations;
- the int8 weights and scales: 20.8 GB.

The output stays byte-identical by construction. The gain is larger than the removed compute share. Each GiB that
is not read stops evicting other weights, so the order effect nearly disappears: pair-0 −15.7% and pair-1 −17.3%
after AdaLN, against −4.3% and −10.9% before.

## Steps

1. Census the weight bytes by consumer. A large weight stream with a tiny, request-independent output is the target.
2. Add a prepare mode to the binary. Write files whose names match the build's product rule. Put a fingerprint in
   each header: checkpoint config, safetensors headers, and the shader source digest for kernel-produced bytes.
3. At runtime, load a file only when its header matches. Otherwise fall back to the in-process path.
4. Have the judge run prepare twice per trial, deleting the output between runs, and time it. Never count prepare
   inside a cell's measurement.
