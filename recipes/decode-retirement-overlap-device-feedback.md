---
id:          decode-retirement-overlap-device-feedback
op:          e2e.pipeline
technique:   host-sync-elimination
bottleneck:  host-sync
hardware:    sm_100 (SM100)
regime:      decode, continuous-batch B=16 serving (VibeSys c16), short context
verdict:     WIN
effect:      c16 aggregate tok/s +42.8% pooled (1578.3 -> 2253.6); steady full-B16 inter-graph GPU-idle gap 3.726 -> 0.306 ms/step, cadence 9.139 -> 5.721 ms/step
evidence:    GATE PASS 127/128 (candidate-ON, model unchanged); OFF-vs-ON service-semantic parity 32/32 byte-identical; runs/llama31-sm100-serve-cbatch-retire-overlap/RESULT.md
source:      runs/llama31-sm100-serve-cbatch-retire-overlap
date:        2026-07-24
model-scope: dense-transformer, gqa
preconditions: CUDA-graph decode already produces next-token argmax ON DEVICE (in-graph); a live nsys trace shows a >=1 ms/step host-serialized inter-graph GPU-idle gap (GPU idle between graph replays, negligible memcpy in the gap); the decode loop shares a process/GIL with the request I/O threads (SSE/detok) so the per-step host work is stretched by contention
---

# Overlap the continuous-batch decode host work with the next graph via on-device token feedback

## Mechanism

A CUDA-graph continuous-batch decode loop that, per step, (a) marshals the next
input tokens from a host list and uploads them (H2D), (b) `graph.replay()`, and
(c) `next_ids.tolist()` (D2H) before the host detokenizes / streams / retires,
serializes the **next** replay behind the host's observation of **this** step:
token N+1's input is token N's argmax, so the host must read the result before it
can launch N+1. Under a graph-replay decode this makes the GPU sit **idle**
between graphs for the whole host turn.

The fix is the SGLang overlap-scheduler idea specialized to this engine: the
decode graph already writes `next_ids = argmax(logits)` **on device**, so feed it
straight back — `input_ids.copy_(next_ids)` on the stream (no host roundtrip),
positions tracked host-side (they are just +1, no dependency on the graph
output) — and launch the next replay immediately, then detok/stream/**retire the
PREVIOUS step** while this graph runs. An async pinned D2H of `next_ids` lets the
host observe tokens concurrently. Retirement/admission run **one step behind**:
exactly one speculative token per retiring row is computed and **discarded** by a
slot-identity guard (a retired+readmitted slot holds a new slot object), so
emitted tokens / finish reasons stay byte-identical to the synchronous loop.

## Why it wins here (and where it won't)

The measured inter-graph gap was **3.726 ms/step** GPU-idle (p50, 128 steady
full-B16 steps), yet a clean single-threaded probe put the *intrinsic* host cost
(torch.tensor marshal 0.046 ms, tolist 0.017 ms) at ~0.1 ms — the gap is
**GIL/thread contention** between the decode thread and the 16 concurrent SSE
consumers, not raw marshalling. Because the graph runs on the GPU without the
GIL, moving the contended host turn *off the critical path* (overlap) collapses
the gap to 0.306 ms/step, so cadence -> graph duration (5.4 ms) and throughput
rises ~1.4-1.6x. It transfers to any host-bound graph-replay decode loop whose
step is gated by host observation of the argmax.

It will NOT help when the decode step is already GPU-bound (wall ~= graph busy,
no idle gap) — then there is nothing to overlap (contrast the sibling
`llama31-sm100-serve-b16-rope-fuse` STOP: a real 0.55 ms/step GPU saving moved
c16 only +0.8% because the step was host-bound; this recipe removes the *host*
bound instead of the *device* one). Complements the B=1 in-graph-argmax
host-sync lesson (EXPERIENCE 2026-07-16, qwen3.5-2b) — same "feed argmax back on
device" mechanism, extended to continuous-batch retirement/admission.

## Gotchas

- The speculative step must be discarded by **slot identity**, not job identity
  or index — comparing the wrong object type silently discards *every* token, so
  nothing ever retires and positions grow until an index-out-of-bounds crash.
- Two pinned host buffers (double-buffered by step parity) — one buffer aliases
  step N's async D2H over step N-1's unread tokens.
- Admission prefill still host-syncs (argmax->int) and drains the pipeline; it is
  rare (~1 per 14 steps) so the steady overlap dominates, but it caps the gain.
- Keep the synchronous loop as an env-gated rollback; OFF must be byte-identical.
