---
name: enginetailor-launch-graph
description: >-
  Work a launch-bound / host-sync / CUDA-graph-capture bottleneck: prove you are
  launch-bound, make capture legal, close the gap between replays, and know when
  a faster kernel makes e2e slower. Use when nsys shows GPU idle between graph
  replays, when capture fails or a kernel needs a host value, when choosing
  buckets for dynamic shapes, or before fusing pointwise ops — including Chinese
  asks like "是不是 launch-bound", "graph 抓不住", "kernel 变快了 e2e 反而慢",
  "要不要上 megakernel".
---

# enginetailor-launch-graph

**Goal:** spend effort on **graph coverage**, not on the fastest standalone
kernel — and prove reachability before you fuse anything.

Corpus: 26 recipes (`bottleneck: launch-bound` 18, `host-sync` 4,
`capture-incompatibility` 3, graph-coverage 1). Read
[`enginetailor-profiling`](../enginetailor-profiling/SKILL.md) first to establish the altitude;
this skill assumes you already have wall-vs-GPU or nsys evidence.

## 1. The thesis: coverage beats kernels

A faster attention kernel that graph-breaks the surrounding fusion **loses**:

> `flashinfer-lprefill-attn-sm87-graph-coverage-not-kernel` (CONDITIONAL) —
> FlashInfer ragged prefill was a genuine **1.497×** attention-kernel win at
> head_dim 256 on sm_87. Wiring it forced the L-prefix eager (FlashInfer is
> opaque to `torch.compile`), losing whole-prefix inductor fusion: net e2e
> **421.9 ms vs tip 365.2 = 0.866×**. The kernel won; the engine lost.

And a kernel can be irrelevant *and* capture-hostile at once:

> `attention-decode-kernel-swap` (ANTI) — attention is ~0.29 ms/tok = **~2%** of
> the 13.63 ms/tok metric, so no swap can move e2e. Worse, `flashinfer
> single_decode` and length-aware SDPA both need `kv_len` as a **host** value;
> under capture `kv_len` is a runtime GPU tensor, so a static graph either
> attends over zero-padding (wrong cost model) or needs an illegal mid-graph
> host sync.

**Before touching a kernel, name its share of the metric and check whether its
call signature is capture-legal.**

## 2. Make capture legal: hoist host constants

The usual blocker is a host read of a device value inside the region you want to
capture. Hoist anything that depends only on **frozen shapes/schedule** — never
on the running activation:

> `host-constant-hoist-unblocks-denoise-capture` (WIN) — Oasis-500M DiT:
> device→host syncs **32 → 0** per denoiser forward, host launches 2447 → 2206,
> bit-identical (gate rel-L2 `0.000e+00`). *"It is also what made CUDA graph
> capture legal at all."*

Two rules that recipe pays for:

- **Build the table by calling the original.** A shadow that *recomputes* the
  constant becomes a second source of truth. Memoize, do not re-derive.
- **Never hoist something secretly data-dependent** — that turns a bit-identical
  change into a numerics change, and you will find out at the gate.

## 3. Dynamic shape → buckets, and the cold-request caveat

> `prefill-bucket-graph-capture` (WIN) — `GraphDecoder.prefill` at 64/128/256:
> **15.356 / 15.540 / 15.501 → 3.790 / 4.245 / 5.000 ms**.

Preconditions: fused prefill already correct, prompt length known before
prefill, KV/state buffers and stream addresses stable and reusable, capture
warmup excluded from steady-state timing.

**The claim you may make is narrower than the number.** First request at a new
length pays capture cost; dynamic lengths need a bucket policy; a captured graph
must write directly into the decode KV/state buffers or mirror copies remain.
A replay-only speedup is **not** a cold-request claim — say so in `RESULT.md`.
Related: `decode-attention-context-bucket-graph`,
`masked-varlen-grid-bound-by-real-token-upper-bound`.

## 4. The gap *between* replays is often the biggest prize

Capture collapses launch overhead inside the graph. It does nothing about the
host serializing the next replay:

> `decode-retirement-overlap-device-feedback` (WIN) — c16 aggregate
> **+42.8%** pooled (1578.3 → 2253.6 tok/s); steady full-B16 inter-graph
> GPU-idle gap **3.726 → 0.306 ms/step**, cadence 9.139 → 5.721 ms/step.

Its preconditions are the diagnostic checklist: next-token argmax already
**on device** (in-graph); nsys shows a ≥1 ms/step host-serialized inter-graph
idle gap with negligible memcpy in it; the decode loop shares a process/GIL with
request I/O threads. Same family: `sse-delivery-async-native-gil-decontention`,
`prestage-across-the-guard-drain`, `parity-seam-table-memoization`.

## 5. Inside a captured body — four traps that pass silently

Python in the body runs **only at capture time**, and every buffer address is
frozen. That makes these bugs invisible to ordinary testing:

1. **Lazy allocation inside capture** puts the buffer in the graph's private
   pool. Allocate before.
2. **Capturing warmups against a zeroed slot.** From
   `captured-body-hoist-armed-slot-value-keyed`: a zeroed slot (scale = shift =
   0) silently degrades a downstream per-shape `torch.equal` verdict into
   trivially-true, **permanently demoting a fused kernel**. Fill the slot with a
   real row before capture.
3. **Rebuilding tables on re-enable** frees memory the captured graph still
   points at.
4. **Alias guards that trust autograd view metadata.**
   `inference-mode-view-metadata-not-storage-authority` (ANTI): under
   `torch.inference_mode()`, `_base is original` flipped true→false and
   `_is_view()` true→false while data/storage pointers, offset, nbytes, layout
   and shared mutation stayed **identical** — the guard aborted a Qwen B16
   candidate before its first fused call. Validate aliasing by **byte identity
   plus observed shared mutation**, never by private view metadata.

## 6. There is a kernel-count floor *inside* the graph too

Launch overhead is not the only per-kernel cost. Under replay, each kernel still
pays a fixed execution floor:

> `fused-expert-glue-kernel-count-floor-sm87` (WIN) — when per-op data is
> memory-**tiny** (M ≤ ~64 tokens), each eager pointwise is dominated by a fixed
> per-kernel **in-graph** floor (~3.5 µs on sm_87), *not* HBM bandwidth. Fusing
> AdaRMSNorm affine + RoPE into one kernel reclaimed **347.55 → 316.00 ms
> (−9.1%)**, beating the PhyAI anchor.

Note its trap: a fused op that is **more** accurate than the eager bf16
reference (fp32-accumulate RoPE) drifts *away* from the bf16 oracle and can
breach a relerr bar in isolation — check the e2e gate, not per-op max|Δ|. See
[`enginetailor-acceptance`](../enginetailor-acceptance/SKILL.md) §3.

## 7. Ladder, don't leap — more graph is not monotonically better

> `fixed-contract-vla-megagraph-ladder` (WIN) — Wall-OSS **684.920 → 80.212 ms
> (8.54×)** as a *ladder*: RMSNorm −8.75%, suffix graph −71.705%, flat action
> graph −31.320%, vision graph −32.421%, prepared boundary −5.877%. **One
> whole-call graph regressed +2.266%.**

Its failure modes are the reason to climb rung by rung: fewer graph launches can
regress when one graph has tens of thousands of nodes; a prepared-input bridge
can *move* rather than remove synchronization; local graph timing can hide a
cross-process kernel race; micro-oracle exactness can fail at the first real
layer.

## 8. Prove reachability before you fuse

> `native-fragment-reachability-gates-fuse` (ANTI) — of six merged env-gated
> native C-ABI ops, **only one** was baked into the decode graph: measured
> graph-decode call counts were swiglu **144**, the other five **0**. A
> qknorm+rope_store fuse could not pay.

**A set env flag is not execution.** The megakernel prelude bypassed the native
seams even with the flags ON, and one seam fell back to FlashInfer *silently* —
visible only as a zero `CALL_COUNT`. Split dispatch counts **by regime** (capture
vs prefill) before believing your op is on the critical path, and remember the
primary metric may exclude the regime that actually reaches your code.

## 9. Measuring under graph

- Prefer **GPU-time / nsys node stats** over naive wall for launch-count
  stories: launch cuts are routinely sub-linear.
- A launch reduction can **add** host cost — `captured-body-hoist-armed-slot-value-keyed`
  cut the in-graph body 2.057 → 1.965 ms and 533 → 522 launches/forward for
  e2e 28.63 → 28.09 ms/frame (+1.87%), while the host tax moved the other way.
  Report both, and let the e2e metric decide.
- Warm graphs before capture; exclude capture/JIT from steady-state timing.
- Paired, opposite-order A/B on an **idle, pinned** GPU
  (`docs/BENCHMARK-METHODOLOGY.md`). A foreign process landing mid-run has
  produced false tips in this repo before.

## See also

- [`enginetailor-profiling`](../enginetailor-profiling/SKILL.md) — establish the altitude first
- [`nsys-enginetailor`](../nsys-enginetailor/SKILL.md) — the timeline evidence §1/§4 require
- [`enginetailor-acceptance`](../enginetailor-acceptance/SKILL.md) — margin, and fused-op numerics
- `recipes/INDEX.md` — the 26 recipes behind this skill; do not re-fight an ANTI
  without a documented precondition flip

## Non-negotiables

- Name the op's **share of the metric** before optimizing it. 2% cannot pay.
- Check **capture legality** of a candidate's call signature before wiring it.
- Prove **reachability** by call count per regime, not by an env flag.
- A replay-only speedup is not a cold-request claim.
- The cell's registered gate is acceptance; a launch-count drop is not a win.
