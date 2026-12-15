---
id: flux-vae-mid-attention-sm100
op: attention.prefill
technique: kernel-substitution
bottleneck: dispatch-fallback
hardware: sm_100 (SM100)
regime: Batch-one VAE decode with spatial attention
verdict: WIN
effect: Confirm the selected attention implementation and measure the whole decoder.
evidence: Archived 2026-08-04 observation; recheck on the target as described below.
source: EngineTailor recipe archive, flux-vae-mid-attention-sm100
date: 2026-08-04
---

# Batch-one VAE decode with spatial attention

Confirm the selected attention implementation and measure the whole decoder.

Compare matched inputs and precision with other decoder optimizations fixed. In the original SM100 workload the cuDNN path reduced full VAE decode from 20.97 to 18.29 ms. Recheck image quality and dispatch on a new resolution.
