---
id: streaming-loader-recycle-layer-buffers
op: e2e.pipeline
technique: buffer-reuse
bottleneck: page-fault
hardware: applegpu_g17d (M5 Ultra 96 GB, macOS 27.0, Metal 4, vendored h3.c)
regime: layer-streamed text encoder (Qwen3-VL 50 layers, BF16, prefetch depth 3 x 8 lanes), one encode per fresh process
verdict: WIN
effect: per-layer fresh newBufferWithLength weight buffers (47.1 GiB cumulative alloc vs 3.9 GiB peak) replaced by one recycled set per prefetch slot -> judge suite inc -2.42% (trial 20, every cell -1.6..-3.9%, all runs byte-identical); fresh anonymous pages cost ~1.8x on first touch (~1.6-1.8 s per process)
evidence: judge ledger trials 19-20; runs/text-encoder-buffers-a/RESULT.md
source: runs/text-encoder-buffers-a (campaign minimax-h3-native-m5ultra)
date: 2026-11-27
preconditions: the loader allocates a fresh device buffer per streamed layer and frees it after use; layer shapes are uniform; the consumer's submit waits for GPU completion before the buffer is handed back for refill
failure-modes: recycling a buffer before the GPU finished the layer that read it corrupts the next layer (keep the submit-wait as the handoff point); zero-copy file mapping of the same stream is an ANTI on this host (fault-granular reads)
model-scope: any layer-streamed loader
transfer: applegpu_g17d/MiniMax-H3 2026-11-27 HELD (-2.42% judged)
---

## Mechanism

A streaming loader that allocates fresh buffers for every layer pays zero-fill page faults for the whole model in
every process, then copies the bytes in on top. Allocate one buffer set per prefetch slot, plus one for the layer
being computed. Reuse them: the set the GPU just finished with (after the layer's submit-wait) becomes the slot's
spare for the next refill. The bytes and kernels are unchanged.
