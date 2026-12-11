---
id: text-encoder-layer-prefetch-overlap
op: e2e.pipeline
technique: scheduling
bottleneck: weight-load-io
hardware: applegpu_g16g (M4 16 GB, MLX 0.32.3, mmap-backed safetensors)
regime: text-encode (per-request one-time phase, layer-wise weight streaming)
verdict: WIN
effect: long-prompt text_encode 14.149 -> 10.938 s (-3.21 s, -22.7%), Generated -2.61 s (-1.49%) @512x512 ABBA; tier encode -0.32/-0.22/-0.18 s @512x512/1024x576/1328x1328; bit-exact (PPM SHA-256 all 16 arms on frozen anchors); 1328x1328 swapouts +0 (round-17 +12.26M paging eliminated); cache residency during encode ~0.1-0.5 GB vs ~3 GB legacy (4 Hz vm_stat probe)
evidence: EngineTailor #217 round 17 (conditional) + #222 round 19 (re-validated, mechanism fix); runs/qwen-image21-round17-text-prefetch-20261107 (18 arms) and runs/qwen-image21-round19-prefetch-small-window-20261108 (16 arms, dual Metal locks, fresh process per arm); apxinf-metal PR #44 (round 17) and PR #47 (round 19)
source: runs/qwen-image21-round19-prefetch-small-window-20261108
date: 2026-11-08
preconditions: lazy mmap-backed per-layer weight loads with eval-boundary page-in; per-layer compute >= per-layer read for a hideable window (long-prompt regime; short prompts stay disk-bound and gain ~0.2-0.3 s); a working host eviction primitive (see failure-modes — VERIFY on the host, do not assume); a memory gate (free-ish floor + swap ceiling) so warming never starts under pressure
failure-modes: warmed pages never evicted -> 15.1 GB cache pressure pages the host at large tiers (round-17 1328^2 falsifier); eviction primitive silently wrong on the host (macOS: madvise(MADV_DONTNEED/MADV_FREE) are NO-OPS on file-backed pages — only mmap(MAP_SHARED)+msync(MS_INVALIDATE) actually frees them); eviction executed inline on the encode critical path (+0.8-3.1 s per encode, eats the gain); short-prompt disk-bound loop gains ~0 (min(load,compute) window tiny); ambient swap churn hits arms regardless of lever — quarantine before attributing
model-scope: dense-transformer text encoder with layer-wise checkpoint streaming (Qwen-Image-2.1 36-layer BF16, 15.1 GB)
transfer: round-17 measured on Qwen-Image-2.1/M4 (conditional); round-19 same target, mechanism completed (window + async purge + memory gate) and 1328^2 admitted. The purge primitive finding generalizes to any macOS mmap weight-streaming cache-bounding: test msync-invalidate first.; applegpu_g17d/MiniMax-H3 2026-11-27 HELD (text-independent DiT core load + AdaLN precompute behind the VAE/vision/text encoders, judge trial 4 -7.63%, byte-identical; a CPU prefault through the mapping was an ANTI, +22-27 s)
---

## Symptom

A model whose checkpoint is read **one layer at a time** (low-RAM lifecycle:
`load layer i -> compute layer i -> release -> load layer i+1`) pays the full
disk page-in serially between compute bursts. Per-layer load is uniform and
prompt-independent (~125 ms x 36 = 4.5 s for a 14 GB BF16 encoder), while
per-layer compute scales with the workload (0.9 s -> 9.2 s for T=69 ->
T=2048 tokens). The GPU idles during every load.

## Mechanism

MLX's `load_safetensors` returns lazy mmap-backed arrays; the disk read
happens synchronously at the eval boundary on the requesting thread. A
background worker that sequentially `read()`s the *next* layers' exact shard
byte ranges (absolute payload offsets from the safetensors headers, merged
per file) into the OS page cache converts the later mmap+eval into a cache
hit. Same bytes, same kernels, same eval order -> bit-exact by construction.
Overlap bound = sum over layers of min(load_{i+1}, compute_i); measured gain
is ~73% of that bound (embed read and first-layer races are not hideable).

The un-bounded version keeps every warmed page resident: 15.1 GB flows
through the cache per encode, which paged a 16 GB host at the largest tier.
The completed form bounds the footprint to a small window: the worker warms
only `window` layers ahead (default 1, ~0.8 GB), and every consumed layer's
shard bytes are queued back to the same worker for eviction right after the
layer's compute drops its mmap — steady-state cache ~0.1-0.5 GB measured.

## Applicability / falsifiers

- Gain ~= sum over layers of min(load_{i+1}, compute_i). When per-layer
  compute << per-layer load the loop is already disk-bound: prefetch adds
  little (measured: T=69 -> -0.2..-0.3 s of 4.5 s).
- The embed/first-layer read at pipeline start is only partially hideable.
- **The eviction primitive must be proven on the host.** On macOS,
  `madvise(MADV_DONTNEED)` and `MADV_FREE` on a fresh private/shared mapping
  leave file pages resident (measured: inactive delta +0); only
  `mmap(MAP_SHARED)` + `msync(MS_INVALIDATE)` deterministically returns them
  to the free pool (2 ms per 386 MB). An eviction that silently does nothing
  turns this recipe back into the un-bounded version with extra steps.
- **Evict asynchronously.** Inline mmap+advise+munmap of ~37 ranges on the
  encode thread cost 0.8-3.1 s per encode (contention with the worker's
  reads); queue the purge to the prefetch worker so the critical path pays
  only a channel send.
- Gate by live memory, not just workload size: admit warming only when
  instantly-reusable pages (free+inactive+purgeable+speculative) exceed a
  floor (~4 GB) and swap-used is below a ceiling (~3 GB); degrade to
  purge-only reads (still evict!) under pressure, with a log line.
- NOT applicable when loads are already eager reads into RAM (no mmap), or
  when the lifecycle loads all layers before any compute (no steady window).
- Ambient swap churn (co-tenant benchmarks, post-benchmark page pressure)
  hits arms regardless of the lever — quarantine and rerun before
  attributing paging to a candidate.

## Implementation shape

One worker thread per encode call carrying a message queue: Warm(ranges) /
Purge(ranges) / Quit. Submit Warm for layers 0..=window at entry and layer
i+window+1 after each load(i); submit Purge for each layer's ranges after its
compute completes and its mmap is dropped (and once for the embedding table
after the gather). Purge = page-aligned (contained whole pages only, so a
page shared with a kept neighbor is never dropped) mmap(MAP_SHARED) +
msync(MS_INVALIDATE) + munmap per merged shard range. Join at encode return
(drained queue stays on the encode shadow, never a later phase's). Gate on
image-token count (measured tiers only) AND the live memory gate; env vars
force either direction for measurement (`TEXT_PREFETCH`), size the window
(`PREFETCH_WINDOW`, default 1), disable purge alone (`PREFETCH_PURGE`), and
tune the gate (`PREFETCH_MIN_AVAIL_MB`, `PREFETCH_MAX_SWAP_MB`).

## NEXT (revalidation conditions)

Tiers above 1328^2 (e.g. 1664^2) remain unmeasured and gated off; the window
makes their encode footprint identical in principle, but DiT-phase memory at
those sizes needs its own qualification before admitting them.
