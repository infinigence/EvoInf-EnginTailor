---
id: prefill-bucket-graph-capture
op: e2e.pipeline
technique: graph-capture
bottleneck: launch-bound
hardware: sm_100 (SM100), sm_89 (RTX 5070/4090)
regime: prefill, batch=1, fixed prompt buckets or fixed execution envelopes
verdict: WIN
effect: GraphDecoder.prefill 64/128/256 ms 15.356/15.540/15.501 -> 3.790/4.245/5.000
evidence: gate top-1 128/128 = 100.0% PASS, decode 2.80 ms/tok; RESULT.md; APXInf Qwen3.8 exact first-1K replay screen and service gate at runs/apxinf-qwen38-27b-rtx4090-prefill1k-cudagraph-screen/evidence/EXTERNAL-ARTIFACTS.json and runs/apxinf-qwen38-27b-rtx4090-prefill1k-cudagraph-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json
source: task/qwen3-4b-sm100-prefill-ttft; runs/apxinf-qwen38-27b-rtx4090-prefill1k-cudagraph-screen/evidence/EXTERNAL-ARTIFACTS.json; runs/apxinf-qwen38-27b-rtx4090-prefill1k-cudagraph-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json
date: 2026-07-14
model-scope: dense-transformer
preconditions: fused prefill already correct, prompt length known before prefill, KV/state buffers and stream addresses are stable and reusable, capture warmup excluded from steady-state timing, repeated requests can amortize capture
failure-modes: first request for a new prompt length pays capture cost; dynamic prompt lengths need bucket policy; captured graph must write directly into decode KV/state buffers or mirror copies remain; replay-only speedup is not a cold-request claim
transfer: qwen3.5-2b/rtx5070 GraphDecoderQwen35 (2026-07-17, 1.30x/1.25x PP@4k/8k); qwen3-4b/sm100/serve-two-graph-r2 (2026-07-28) HELD — one B=1/T=64 admit graph covered prompt max 62, cut pool-weighted admit 37.555 -> 3.430 ms, and raised exact-c16 throughput 3078.559 -> 4654.812 tok/s (+51.20%) with 98.4% gate agreement; APXInf Qwen3.8-27B/RTX4090 (2026-08-22) HELD — exact 64-layer first-1K screen 1.271803 -> 1.126272 s, then startup-captured service TTFT 1.755751 -> 1.587710 s (-9.5709%) with byte-identical 5/5 canonical records, +0.1198% TPOT, +1010 MiB peak memory, and explicit capture amortization after 5.64 observed requests
---

When an eager prefill path has already collapsed the obvious pointwise kernels
but still shows a large wall-vs-GPU-busy gap, capture the whole fixed-length
prefill bucket as a CUDA graph. The graph should include the optimized prefill
body and write KV directly into the decoder's fixed buffers, so replay avoids
both per-kernel launch overhead and post-prefill KV mirror copies.

The measurement contract matters: warm up enough to create the graph before
timing, then report replay-only medians for steady-state TTFT. Keep an eager
toggle for A/B (`ENGINETAILOR_PREFILL_EAGER=1` here), because the graph only pays when
prompt lengths repeat or can be bucketed.

The APXInf transfer sharpened the lifecycle boundary: startup capture cost was
1.155905 s while each replay saved 0.145531 s, so a resident service can
pre-capture and amortize after about eight requests, but a cold first request
cannot inherit the replay-only claim.

The separately gated service confirmed the mechanism: TTFT recovered
0.168041 s (115.47% of the screen projection), while production capture cost
0.948058 s and amortized after 5.64 observed requests. Graph memory is part of
the policy too: peak use rose by 1,010 MiB and still left 3,807 MiB free.

This is a path-level win, not an operator win. It applies after fused norm,
add-norm, and RoPE have already reduced GPU-busy time; it attacks the remaining
submission overhead around many still-small kernels.
