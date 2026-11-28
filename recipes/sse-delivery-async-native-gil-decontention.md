---
id:          sse-delivery-async-native-gil-decontention
op:          e2e.pipeline
technique:   gil-decontention
bottleneck:  host-sync
hardware:    sm_100 (SM100)
regime:      decode, continuous-batch B=16 serving (VibeSys c16), short context
verdict:     WIN
effect:      c16 aggregate tok/s +12.03% pooled (2487.9 -> 2787.4); opposite-order pairs +11.14% (OFF->ON) / +9.86% (ON->OFF); TTFT p50 ~107 -> ~75 ms, e2e p99 ~1178 -> ~1028 ms; per-token delivery micro-bench 218.3 -> 9.6 us/tok idle (22.7x), 316.4 -> 16.2 us/tok GIL-contended (19.5x)
evidence:    GATE PASS 127/128 (model unchanged); SERIAL OFF-vs-ON service-semantic parity 45/45 byte-identical (2873 chunks, 0 errors); 0 failed requests across all 4 A/B arms; runs/llama31-sm100-serve-sse-gil-decontention-r3/RESULT.md
source:      runs/llama31-sm100-serve-sse-gil-decontention-r3
date:        2026-07-26
model-scope: dense-transformer, gqa
preconditions: single-process, GIL-bound continuous-batch HTTP server whose SSE consumer drains each request's token queue with a PER-TOKEN `await loop.run_in_executor(None, sync_q.get)` (a ThreadPoolExecutor thread-hop + a concurrent.futures.Future resolved on the loop — set_result / _call_set_state / set_running_or_notify_cancel — per token); the decode thread and the asyncio loop share the one GIL; the decode step is ALREADY host-bound (an overlap / retirement loop is in place) so the per-token futures machinery re-absorbs the GPU savings; the decode thread emits through a small set of `.put(item)` call-sites (so the sink can be swapped without touching retirement)
---

# Deliver SSE tokens async-natively (call_soon_threadsafe + asyncio.Queue), not a per-token run_in_executor bridge

## Mechanism

A continuous-batch server streams each request's tokens from the decode thread
to the per-request SSE coroutine through a `queue.Queue`. The naive async bridge
is, per token,

    item = await loop.run_in_executor(None, sync_q.get)   # OFF

which for EVERY token (a) submits a task to the default `ThreadPoolExecutor`,
(b) blocks a pool thread on `queue.Queue.get()`, (c) resolves a
`concurrent.futures.Future` whose `set_result` schedules `_call_set_state` back
onto the event loop, and (d) re-enters the executor. In a single-process server
the decode thread, the pool thread, and the loop thread all contend for the one
GIL, so this plumbing is a per-token host tax on the exact GIL that serializes
decode — it re-absorbs the GPU savings of any overlap/retirement work upstream.

The fix keeps the decode thread's emission code byte-identical and swaps only the
delivery SINK. The decode thread already emits via `out.put(item)`; bind `out` to
a tiny sink that hands each item to the loop with ONE

    loop.call_soon_threadsafe(async_q.put_nowait, item)   # ON

and have the SSE coroutine `await async_q.get()` natively. `call_soon_threadsafe`
is the correct decode-thread -> loop bridge; `put_nowait` runs on the loop thread
so the `asyncio.Queue` is never mutated cross-thread. No per-token pool hop, no
per-token future. This is the same pattern a B=1 producer path in the same engine
already used; here it is extended to the cbatch path behind an env kill switch.

## Why it preserves semantics

A single decode (producer) thread schedules callbacks in FIFO order and the loop
runs them in that order, so per-token emission order, EOS / max_tokens /
max-context finish reasons, and per-request counts are identical to OFF. Proof:
with concurrency forced to 1 (deterministic slot assignment) SERIAL OFF-vs-ON is
45/45 BYTE-IDENTICAL. Under genuine 16-way concurrency an OFF-vs-OFF control
disagrees on 5/45 cases purely from batch-position (slot-race) attention numerics
flipping a near-tie greedy token; OFF-vs-ON disagrees on 6/45 — statistically the
same, i.e. the transport adds no divergence (total chunk count conserved, 0
dropped/duplicated/reordered).

## Why it wins here (and where it won't)

WIN needs the server to be single-process GIL-bound AND the decode step already
host-bound (else the freed GIL time overlaps nothing). Measure the seam with a
per-token delivery micro-bench (the run_in_executor round-trip vs
call_soon+put_nowait) BEFORE coding — here it was ~20x / ~200-300 us/token. Note
`py-spy --gil` is the WRONG instrument to size this seam: its stop-the-world
sampling serializes the process and reports the delivery frames at ~0% GIL in
BOTH arms (the cost is cross-thread scheduling latency, not GIL-holding compute).
Multi-process serving (SGLang: separate tokenize / detokenize / SSE processes)
already avoids the seam, so this lever is specific to the one-process design.

VERDICT: WIN — default flipped ON (`ENGINETAILOR_SERVE_SSE_ASYNC_DELIVERY=1`); byte-identical
OFF rollback via `=0`.
