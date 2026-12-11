---
id: ane-gpu-unit-pricing-shape-regime-flips
op: gemm.projection
technique: accelerator-offload
bottleneck: dispatch-fallback
hardware: Apple M4 16 GiB, Core ML 9.0 FP16 ML programs (CPU_AND_NE) beside MLX 0.31.2 GPU
regime: per-op unit pricing, M in {1, 8} decode/verify and T in {512, 1408} prefill, real layer-20 weights (MiniCPM5-2B 2048/6144, Qwen3.5-4B 2560/9216)
verdict: CONDITIONAL
effect: ANE fp16 wins every MLP/attention projection GEMM at every bucket (1.2-3.1x wall, including M=1/M=8) but loses norm/rope 3-4x at T>=512 the moment those programs actually place on the ANE; k/v-shaped GEMMs (N=256) and all decode-shape norm/rope programs silently CPU-place; GPU fp16 beats GPU bf16 in both speed and accuracy on this MLX build; per-channel int8 halves compiled bytes, gains 1.5-1.6x only at decode buckets at ~4.3x the GPU-bf16 error; ANE->GPU join at T1408 costs 1.8-3.1 ms (~40% of the ANE down_proj time)
evidence: experiments/op-atlas-20261107 (cells/*.json, index.md, RESULT.md anchor check); MiniCPM5-2B snapshot f9740005, Qwen3.5-4B 851bf6e, layer 20
source: measurement-only op-atlas vertical slice for WASABI (issue #211), 2026-11-07, under both Metal locks on the M4 mini
date: 2026-11-07
model-scope: SwiGLU LLMs of hidden 2048-2560 on Apple-silicon M-class; op-level prices only
preconditions: paired same-process same-seeded arms; MLComputePlan placement verified per program (plus a CPU-time/wall cross-check); fp16 Core ML conv layout with K split <=4096; unit tables never read as composition prices
failure-modes: reading a decode-bucket norm/rope CPU placement as an ANE speed; pricing compositions without the 1.8-3.1 ms T1408 copy/join; assuming int8 per-channel pays at prefill (it is ~1.0-1.3x there); assuming GPU bf16 is the cheaper GPU tier on MLX 0.31.2; trusting per-program vm_stat wired deltas on a shared host (program_bytes x N is the stable residency bound)
transfer: complements ane-resident-mlp-gain-needs-unified-memory-headroom (unit prices) and cpu-gpu-prefill-column-split-needs-join-below-saving (join cost); apple-ane skill lessons L16/L27/L31/L37/L41/L49/L50 supply the mechanisms
code: experiments/op-atlas-20261107/atlas_probe.py
---

# ANE vs GPU unit pricing flips by shape regime, and the flips are the table

A same-process paired measurement of six op families on an M4 shows the ANE/GPU
winner is not a per-chip constant — it flips by (op class, M bucket, output
width, placement), and three of the flips are invisible unless placement is
verified per program.

**Why.** The ANE predict has a low fixed overhead and runs GEMMs
weight-bandwidth-bound at M=1 (~50 GB/s), while MLX small-M launches are
dispatch-bound and its N=256/K=2048 shapes hit a slow split-K kernel region at
T~512. Elementwise programs only exceed the ANE's tiny-program floor at
T>=512, and once placed they move little data per flop — the GPU's fp32
accumulators win. int8 per-channel weights halve compiled bytes but the ANE's
int8 compute edge concentrates where the GEMM is bandwidth-bound (decode).

**The regimes (wall medians, m5 = 2048/6144, real weights).**

| regime | ANE fp16 | GPU bf16 (MLX) | winner |
|---|---|---|---|
| MLP gate/up/down, M1/M8/T512/T1408 | 0.54-0.58 / 2.8-3.0 / 6.4-7.3 ms | 0.65-0.75 (+fp16 0.48-0.50) / 3.8 / 9.8 ms | ANE 1.15-2.16x |
| q_proj (N=2048), M1/M8 | 0.30 / 0.27 ms | 1.49 / 1.98 ms | ANE 5.0-7.3x |
| k_proj (N=256), T512 | 0.50 ms (on-ANE) | 5.52 ms (slow split-K region) | ANE 11x |
| k/v_proj, M1 | 0.047 ms **on CPU** (flagged) | 0.33 ms | check placement first |
| RMSNorm / RoPE, M1/M8 | **CPU-placed** (flagged) | 0.16-0.18 ms | neither is an ANE number |
| RMSNorm / RoPE, T512/T1408 | 0.97/2.53, 1.02/2.56 ms | 0.29/0.61, 0.39/0.88 ms | GPU 3-4x |
| SDPA T1408 (GPU-only family) | — | 2.78 ms bf16 / 2.74 fp16 | fp16 also 8x lower error |
| int8pc MLP, M1/M8 vs fp16-ANE | 1.5-1.6x faster, 24->12 MB | — | decode-only gain, error ~4.3x GPU bf16 |

**Procedure.** Price cells paired (same process, same seeded input, 5+15
calls, median + p25/p75); verify every ANE program with MLComputePlan plus a
CPU-time/wall cross-check and flag CPU fallback instead of averaging it in;
record compiled program bytes (stable) and treat vm_stat wired deltas on a
shared host as noise; attach the ANE->GPU copy/join (np view + MLX
transpose/cast/eval) to every op you intend to split across engines.

**Gotchas.** A CPU-placed timing looks *fast* — 0.047 ms for k_proj M1 — and
is not an ANE capability. MLX bf16 is the wrong default GPU tier on this
build: fp16 is faster and ~8x more accurate (matmul and SDPA alike). The
join cost (~40% of the down_proj ANE time at T1408) is paid per handoff, so a
per-op table that omits it overprices any split schedule by that margin.
