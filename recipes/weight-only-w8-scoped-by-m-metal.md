---
id:          weight-only-w8-scoped-by-m-metal
op:          gemm.projection
technique:   weight-only-quantization
bottleneck:  memory-bandwidth
hardware:    applegpu_g13s (Apple M1 Pro, 14-core GPU, Metal 4, 16 GiB unified)
regime:      decode, B=1, prompt=512 output=128, max-context=2048
verdict:     WIN
effect:      synchronized decode 15.880 -> 12.553 ms/token scoped, and 11.324 ms/token (88.306 tok/s) with the tied lm_head included; beats the Ollama q8_0 anchor on both conventions (-19.29% vs 14.030 ms/eval-token, -26.07% vs 15.317 ms/wall-token); decode-phase paired A/B -20.94% scoped; peak memory 2607.37 -> 2457.33 MB when lm_head joins
evidence:    GATE PASS throughout and IMPROVING as roles were added -- transformer-only 127/128, +M-scoping 126/128, +tied lm_head 127/128 with sequential B4 64/64; split-prefill 2/2, Paris, negative control convicted 0/128 + 0/64 at every step
source:      runs/mlx-w8-transformer-decode, runs/mlx-w8-confirm, runs/mlx-w8-scope-by-m, runs/mlx-w8-scoped-land, runs/mlx-w8-lm-head
date:        2026-07-25
model-scope: dense-transformer, gqa, tied-embeddings
preconditions: decode is bandwidth-bound at M=1 (measure achieved GB/s against a calibrated roofline first); the framework has a fused quantized matmul (mx.quantized_matmul); weight bytes are a majority share of the per-token budget; a teacher-forced top-1 gate exists to price the quality change
failure-modes: quantizing globally instead of scoping by M (costs +30.51% TTFT at M=512); assuming lm_head must stay high-precision (it did not -- measure it); reading a cross-session B/A ratio as a regression when arm A itself improved; expecting W4 to deliver its byte ratio (dequant-limited); promoting the quantized lane straight to the framework default and breaking the A/B harness's arm-A invariant
---

## Mechanism

At M=1 decode a projection GEMV reads its whole weight matrix to produce one
output row, so time is bytes ÷ achieved bandwidth and nothing else. Weight-only
quantization attacks that term directly. On this target the census was explicit
before any code was written: **1265.5 MB/token** of BF16 weights against a
measured **166.93–191.2 GB/s** achievable roofline, with decode running at only
**42.9%** of it.

Measure the realisation ratio per bit-width before choosing one. Interleaved
decode-shape GEMV microbenchmarks gave:

| width | byte reduction | measured speedup | realised |
|---|---|---|---|
| **W8** | 1.882× | 1.59–1.93× | **85–103%** |
| W4 | 3.556× | 2.26–2.60× | **64–73%** — dequant-limited |

W8 realises essentially its full byte cut; W4 does not. That single table is why
this recipe is W8 and not W4, and it cost one microbenchmark to establish.

## Scope by M — the part that is easy to get wrong

Quantizing **globally** wins decode and loses prefill: measured **−20.41%**
decode against **+30.51% TTFT** at M=512, for a net request e2e of only −12.98%.
That is `blockscaled-fp8-scope-by-M` (CONDITIONAL) reproducing on a completely
different backend — at large M the GEMM stops being bandwidth-bound and the
dequant becomes added compute.

Dispatching **W8 at M=1, BF16 at M>1** kept the decode win (−18.76% to −20.94%)
and restored TTFT to noise (**+7.535 / +1.408 / −6.499 ms** across three
independent measurements), taking net request e2e to **−18.51%**. The cost is
residency: both weight sets must exist, which on this target was **+115.61 MB**
against a default that still carried a redundant BF16 copy, and **+467.93 MB**
once that redundancy was separately freed.

## Do not assume the output head must stay high-precision

Every lane here initially excluded the tied `lm_head`/`embedding` table on the
reasoning that it produces the logits the gate's top-1 judges. That reasoning was
never measured, and when it finally was, it was **wrong**: quantizing the tied
table gated **127/128 with sequential B4 64/64** — *strictly better* than the
126/128 / 63/64 lane it extended — while returning **145.86 MB/token (17.1% of
the lane's remaining byte traffic)** and **150.04 MB** of peak.

The precaution cost more than it bought. Price the quality change with the gate
you already have instead of reasoning about which role "should" be sensitive.

## Rule out the small levers with numbers, not silence

KV8 at this workload: **36.70 MB/token = 4.3%** of the step at ctx 640 — below a
5% bar, so *not* pursued. But KV scales with context while weights do not, so it
is a **workload-dependent reopen**, not a permanent no. Record it that way; a
lever ruled out with a number can be re-scored when the workload changes, while
one ruled out by omission cannot.

## Byte accounting is predictive to the byte

Every memory claim in this lane was predicted before it was measured and landed
exactly: a redundant BF16 gate/up copy predicted at 352.32 MB freed
**352321536 bytes**; the lm_head release predicted at 145.86 MB returned
**145.86 MB** of weight and 150.04 MB of peak. Where a prediction and a
measurement disagreed, the disagreement was the finding — it is how the redundant
copy was discovered in the first place, from a peak saving (855 MB) that exceeded
the weight bytes removed (413 MB).

## Two traps that are not about quantization at all

1. **Cross-session ratio comparisons.** The scoped lane read B/A 0.790 and the
   lm_head lane 0.899 against "the default" — which looks like a regression and
   is not: the default itself had improved between sessions, compressing the
   achievable ratio. Compare **absolute** numbers across sessions and reserve
   paired ratios for within-session judgements.
2. **Promoting the quantized lane to the framework default.** If the harness
   builds its A/B baseline arm from the default and forbids that arm from
   carrying candidate provenance, promoting an external candidate module to
   default **breaks the A/B for every subsequent candidate**. Graduate the
   accepted lane into a native variant spec first. On this target that mistake
   recurred three times.

## Applicability

Transfers to any B=1 decode path that is bandwidth-bound with weights dominating
the byte budget. Order of work: (1) calibrate achieved bandwidth and the
per-token byte budget by role; (2) microbenchmark realisation per bit-width at
the real decode shapes; (3) scope by M before measuring e2e, not after; (4) price
every role against the gate, including the output head; (5) rule out the
remainder with numbers.
