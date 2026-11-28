---
id: decode-attention-context-bucket-graph
op: attention.decode
technique: graph-capture
bottleneck: memory-bandwidth
hardware: sm_100 (SM100)
regime: decode, continuous batch B<64, short live context vs large max_len
verdict: WIN
effect: focused B=16 decode step 4.872 -> 4.261 ms/step (attention+mask -0.611 ms/step under graph); exact c16 pooled 2511.4 -> 2741.7 tok/s (+9.17%, both pairs +8.43%/+5.55%)
evidence: gate_llama top-1 127/128=99.2% PASS, control convicts; 1920/1920 graph faithfulness incl. bucket transition; 40/40 service parity; RESULT.md
source: runs/llama31-sm100-serve-postoverlap-attn-scale
date: 2026-07-24
model-scope: gqa
preconditions: served decode SDPA reads the full max_len KV behind a per-row causal mask, real live context is much smaller than max_len, forward path already accepts sliced KV/key_pos buffers, decode step is GPU-bound (a saving translates ~1:1 to throughput), positions are host-tracked so max live position is known each step
failure-modes: bucket must STRICTLY exceed every row's live position or the KV write/causal read goes out of bounds (device-side assert); a workload whose context approaches max_len falls back to the full graph (no saving); each bucket is a separate whole-step CUDA-graph capture (boot time + graph-pool memory ~N x); eager SDPA microprobe under-reports the saving (launch-overhead-dominated) — measure GPU-time under graph; changing only the decode batch capture shape changed frozen Qwen3.5 TP2 B108 output, so context-bucket exactness does not transfer to arbitrary batch buckets
transfer:
---

When a continuous-batch decode graph reads the full `max_len` KV every step but
the real per-row live context is far shorter (measure it — tokenize the actual
workload prompts + gen cap), the attention SDPA wastes ~`1 - ctx/max_len` of its
work on masked-out positions. Below the sync bucketing threshold (here B<64) there
is no relief by default. The fix reuses the *prefill* bucketing idea
(`prefill-bucket-graph-capture`) on the *decode* step: capture several whole-step
decode graphs at context buckets (e.g. 256/512/1024 + the full max_len as the
always-valid fallback), each slicing `k_buf[:, :bucket_len]`, `v_buf[:, :bucket_len]`
and `key_pos[:bucket_len]`, and dispatch each replay to the smallest bucket whose
length STRICTLY exceeds the max live position across the batch.

Why it is exact (not just faithful): the masked-out positions contribute exactly 0
to the softmax, so slicing the key buffer to a length that still covers every row's
real context is algebraically identical to the full-`max_len` SDPA — verified here
as 1920/1920 bit-identical emitted tokens, including across a mid-stream bucket
transition (256→512) because all bucket graphs and the full graph share the same
persistent KV tensors from position 0.

Why it is guard-safe: the whole change lives in the editable graph-capture layer
(`graph_decode.py`) — the model's frozen forward already accepts sliced buffers
(it is exactly what the existing `_run_bucket` passes), so `model.py` stays
byte-identical and the oracle guard sees no diff.

Gotchas that bite: (1) the strict `bucket_len > max(idx)` dispatch is a
correctness invariant, not an optimization — a stale idx replayed against a too-small
bucket is an out-of-bounds KV write (device assert). (2) The saving only shows up
under the graph: an isolated eager SDPA microprobe is dominated by per-call launch
overhead that does not shrink with key length (here eager reported -0.23 ms/step
vs the true under-graph -0.61 ms/step), so measure CUDA-event GPU-time under the
warm graph (see `attn-backend-gputime-under-graph`). (3) The default should flip ON
only for the arch you validated (serve-layer `setdefault` scoping), leaving other
archs/tools on the byte-identical full-`max_len` path.

## Batch buckets are a separate numerical contract

Do not infer from exact context slicing that a tighter batch capture is also
exact. On Qwen3.5-122B TP2/SM100, adding batch 108 to the otherwise unchanged
SGLang decode graph list passed frozen B1/B8/B32 but changed frozen B108. The
default provider could host 109 requests, so the experiment replaced a
one-row padded replay with an exact 108-row replay. That shape change alone
altered the emitted sequence.

Treat context and batch bucketing as independent hypotheses. A new batch tier
must pass every target-batch output guard before its padding saving is timed.
See `runs/qwen35-tp2-p10-cuda-graph-bucket/`.
