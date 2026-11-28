---
id: attn-backend-gputime-under-graph
op: attention.prefill
technique: kernel-substitution
bottleneck: compute-bound
hardware: sm_100 (SM100)
regime: prefill, batched (B16), medium-context (T=512)
verdict: ANTI
effect: FA4/Cute dense wall-clock 1.5x (eager perf_counter) but GPU-time 1.001x vs cuDNN; e2e graph-replay wall −0.33 ms (1.007x) — below a 0.8 ms bar
evidence: GATE PASS with FA4 path (top-1 127/128=99.2%); scratch/bench_fa4_sdpa.py (CUDA-event GPU-time) + scratch/bench_prefill_wall.py (graph replay)
source: runs/qwen3-4b-sm100-fa4-sdpa-bakeoff, task/qwen3-4b-sm100-fa4-sdpa-bakeoff
date: 2026-07-20
model-scope: gqa
preconditions: production path is a captured CUDA graph; incumbent kernel already at/near roofline for the shape; candidate replaces one op inside the graph
failure-modes: perf_counter/wall timing of a single eager op credits launch-overhead reduction that a captured graph already erases — the "1.5x" is a mirage under replay
transfer: Re-verified on flux1-vae-sm100 under its actual fixed-shape compiled execution mode. The 3.672677 ms long-sequence attention closure is eligible by GPU exposure, but no backend win is inferred until candidate CUDA-event and e2e timing exist; this target uses direct launches rather than graph replay.
---

A drop-in attention backend (FlashAttention-4 / CuTe-DSL dense) looked 1.5x
faster than cuDNN SDPA by eager `perf_counter` wall-clock at the exact Qwen3-4B
prefill layout (B16, T512, H32, H_kv8, D128, causal GQA, bf16) — but that gap is
**launch/dispatch overhead**, not GPU work. Measured by **CUDA events**
(kernel-only GPU-time) the two **tie** (0.0686 ms each, 1.001x). Under the
production path — a captured CUDA graph — per-op launch cost is already zero, so
only GPU-time transfers: the e2e graph-replay prefill wall moved just −0.33 ms
(1.007x), far under the win bar.

**Mechanism:** when the incumbent kernel is already compute-bound and near
roofline for the shape (T=512 causal GQA saturates the tensor cores), no
same-precision backend beats it on GPU-time — you can only recover *around* it
(here: FA4's token-major NHD output skips SDPA's output transpose+reshape copy,
worth the ~0.3 ms). A candidate's eager wall-clock lead over the incumbent is
**launch overhead**, which a CUDA graph erases for both — so wall-clock A/B of a
single op is the wrong instrument whenever the real path is graph-captured.
**Measure GPU-time (CUDA events), and confirm on the captured-graph e2e, before
believing an attention swap.**

The same shape *does* leave GPU-time on the table at small T (T=128: FA4 1.77x
GPU-time) where the kernel is launch/tail-effect-bound rather than roofline-
bound — but there attention is a tiny wall share, so the absolute e2e saving
(−0.37 ms) still misses the bar. FA4/Cute is graph-capturable (replay maxabs
0.0) and faithful (maxabs 4.9e-4 vs cuDNN, sdpa-FLASH class) — kept as an opt-in
A/B lever (`ENGINETAILOR_BATCHED_ATTN=fa4`), default stays cuDNN. Reopen only if a much
longer T / larger H makes attention a bigger non-roofline share, or a backend
exposes an fp8/quant epilogue cuDNN lacks.
