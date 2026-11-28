---
id: mapped-prepared-weights-first-touch-in-consumer
op: e2e.pipeline
technique: residency-prefetch
bottleneck: page-fault
hardware: applegpu_g17d (M5 Ultra 96 GB, macOS 27.0, Metal 4, vendored h3.c)
regime: single-shot video diffusion denoise (20 steps, B=1, 896x512 and 1344x768), fresh process, 20.8 GB of prepared int8/AdaLN files
verdict: CONDITIONAL
effect: prepared files mapped mmap(MAP_PRIVATE)+newBufferWithBytesNoCopy are evicted between processes and first-touched by the GPU in denoise step 1 (+2.3-3.3 s per 896x512 cell, 1.27 M major faults); a background 8 MiB pread warm-up concurrent with the encoders brings it to ~+1 s (judge inc -2.02%, trial 12); a one-byte-per-page touch walk is an ANTI (1.66 GB/s vs 13.3 GB/s, load window +4.6 s, trial 10); copying into newBufferWithLength buffers removes the last ~1 s but its full trial had one non-exact run (trial 18, cause unresolved)
evidence: judge ledger trials 9-12, 17-18; campaigns/minimax-h3-native-m5ultra/evidence/int8-denoise-first-touch.md, prepared-weight-denoise-excess.md, s4-nondeterminism-20261127.md
source: runs/int8-residency-prefetch-a, runs/prepared-weight-buffers-a (campaign minimax-h3-native-m5ultra)
date: 2026-11-27
preconditions: prepared weight files mapped no-copy; per-process reads exceed the page cache (so the files are cold at process start); an independent pre-consumer phase (encoders) of at least ~1.5 s to hide a sequential read in
failure-modes: per-page touch through the mapping reads at fault granularity (16 KiB) and cannot be hidden; zero-copy mapping of a once-read layer stream (H3_ZERO_COPY_WEIGHTS=1 on the text encoder) ran > 400 s vs 40-47 s; no-copy file mappings keep a ~1 s per 896x512 cell denoise excess over Metal-allocated buffers (0 at 1344x768, compute hides it)
model-scope: any Metal engine that maps large prepared weight files no-copy
transfer: applegpu_g17d/MiniMax-H3 2026-11-27 HELD (pread warm-up -2.02% judged)
---

## Symptom

After moving weight preparation offline, the denoise of a fresh process is slower than the baseline's. The major
fault count equals the prepared set's size divided by 16 KiB.

## Mechanism

A no-copy mapping reads nothing. Its first use is a GPU page fault per 16 KiB page, inside the first step of the
consumer, and the queues are empty while it waits. A background `pread` of each file, in 8 MiB chunks, runs at the
SSD's sequential rate and finishes inside the independent encoder phase. A per-page CPU touch does not: each page is
its own fault and its own small read. The bytes the GPU sees are unchanged.
