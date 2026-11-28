---
id: full-context-fp8-kv-per-row-scale
op: kv-cache
technique: quantization
bottleneck: memory-capacity
hardware: sm_89 (RTX 4090 24GB)
regime: B=1 decode attention, full retained cache, 1K/8K/32K layer screen; 128K capacity target
verdict: WIN
effect: per-(KV-head,token) E4M3 halves the KV payload; 16-layer 128K storage is 8 GiB BF16 -> 4 GiB E4M3 + 64 MiB FP32 scales. Real Qwen3.8 layer-3 attention kept cosine 0.9999926--0.9999938 and relative-L2 0.00356--0.00388 while paired layer latency fell 7.39%/25.61%/17.79% at 1K/8K/32K; direct-append model runtime then retained all 130,944 prompt tokens, generated 128 tokens, and passed full-semantic 128K qualification on one 24GB RTX 4090.
evidence: layer screen PASS in runs/apxinf-qwen38-27b-rtx4090-fp8-kv-128k-screen/evidence/EXTERNAL-ARTIFACTS.json; runtime teacher-forced 173/173, controls 86.67--87.50%, 64K and 128K early/middle/late retrieval 3/3, peak 21,861 MiB with 2,703 MiB headroom in runs/apxinf-qwen38-27b-rtx4090-fp8-kv-128k-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json
source: APXInf screen e19da0f2 -> runtime a2f0804a -> qualified campaign af0fc26e
date: 2026-08-24
model-scope: GQA decoder or hybrid decoder with periodic full-attention layers
preconditions: the model natively supports the target positions; all historical KV rows must remain semantically visible; projected BF16 KV is the capacity blocker; the attention consumer is bandwidth-sensitive; runtime can append quantized rows directly; final consumer output and model trajectory are independently gated
failure-modes: raw E4M3 element error is about 2.6% and must not be confused with final attention-output error; paging alone does not reduce a single sequence's bytes; full-cache conversion in a probe does not prove a direct-append runtime; 32K layer fidelity does not prove 128K retrieval quality or service headroom; split count and launch policy may need retuning at 128K; a binary in a shared target directory is not performance evidence for a later source commit unless the exact source-to-binary identity is sealed
transfer: sm_89/Qwen3.8-27B 2026-08-24 HELD at model runtime (full semantic 128K, teacher-forced 173/173, 64K and 128K retrieval 3/3, 21,861 MiB peak); late-32K profile FOUND 34.67% E4M3 attention-stage share; exact-source rebuild localized eight per-query stage calls to the late forward_attention_prefill8 route; shared-Q4 scheduling HELD end to end with exact IDs and TTFT -12.33%/-~22%/-30.92% at 32K/64K/128K
supersedes:
---

## Mechanism

For head-major K/V shaped [Hkv, T, D], quantize each D-element
(head, token) row independently:

1. Compute scale = max(abs(row)) / 448 in FP32, clamped to 1e-12.
2. Store the saturated row as E4M3 and one FP32 scale.
3. In attention, multiply each loaded key/value element by its row scale while
   retaining the existing FP32 dot, online-softmax state, and cross-CTA merge.
4. Quantize new K/V rows at append time. A one-time BF16-to-FP8 conversion is
   useful only for screening or migration, not as the steady-state design.

The byte equation for K and V is:

    payload = layers * 2 * Hkv * T * D * bytes_per_element
    scales  = layers * 2 * Hkv * T * 4

For Qwen3.8-27B, only 16 of 64 layers use full attention, Hkv=4, D=256,
and T=131072. BF16 therefore needs exactly 8 GiB. E4M3 needs 4 GiB plus
64 MiB of row scales. This is a representation change, not token eviction:
all 131,072 positions remain addressable by every full-attention layer.

## Why the acceptance contract has two levels

Three-bit E4M3 mantissas make a raw row relative-L2 near 2--3% unsurprising.
Rejecting the quantizer at a 0.5% raw-element bar is therefore the wrong test.
In the deciding run, appended K/V rows measured about 2.54--2.58% relative-L2,
yet the complete attention output measured only 0.356--0.388% and passed the
pre-registered 0.5% consumer bar with cosine above 0.99999.

Use a loose quantizer sanity check to catch broken scaling, NaNs, saturation,
or layout errors; apply the real accuracy bar to the consumer output and then
to the model-level teacher-forced/quality gate. This is the same authority
separation as operator filters versus end-to-end acceptance.

## Procedure on a new target

1. Confirm native positional support; do not hide RoPE extrapolation inside a
   KV-storage experiment.
2. Count only layers that actually retain full-attention KV, then calculate
   BF16/FP8 payload and scale bytes exactly before coding.
3. Screen real projected Q/K/V and real cache shapes at short, medium, and the
   current maximum context. Compare the complete attention output to BF16.
4. Record conversion resources and the consumer kernel's registers, spills,
   shared memory, and paired latency. Inline dequantization can be a speed win
   when the reduced reads dominate its arithmetic.
5. Wire direct append and run a capacity staircase; report free memory and
   keep the service inside one broker lease.
6. At the target length, test long-dependency retrieval at multiple placements.
   Capacity success without a semantic quality result is not a runtime PASS.

## Transfer boundary

The subsequent APXInf runtime qualification closed the screen-to-service gap:
direct E4M3 append retained all 130,944 prompt tokens, generated 128 more, and
passed teacher-forced agreement, exact 32K/64K/96K/128K allocation, memory
headroom, and early/middle/late retrieval at both 64K and 128K. The mechanism
is therefore a capacity WIN on this target. It is not a competitive long-
prefill result: 128K TTFT was about 1,346 seconds. On a new model or GPU this
recipe remains an advisory hypothesis; remeasure attention fidelity, compiled
resources, split policy, memory headroom, and model-level semantics before
enabling it.

The first late-prefill profile measured the E4M3 stage at 34.67% of a 97.28%
GPU-busy window and the length staircase's quadratic 128K component at about
832 seconds. Its almost-eight stage instances per M8 prepare were initially
misclassified as binary/source drift. A clean campaign build reproduced both
the route ratio (8.000) and TTFT within 0.171%, then source inspection found the
actual owner: the first-1K layer-major path uses the M8 entry, but later M64
chunks enter `forward_attention_prefill8`, which prepares M8 and launches eight
single-query E4M3 consumers. The reusable lesson is to trace the complete route
before inferring provenance from a kernel-count mismatch. The subsequent Q4
shared-KV screen is recorded separately in
`shared-kv-across-causal-query-tile`; it remains runtime-pending.
