---
id: qmm-bm64-doubles-weight-tile-reuse
op: gemm.projection
technique: kernel-substitution
bottleneck: compute-bound
hardware: Apple M4 16GiB, MLX 0.32.3, mflux 0.22.0, macOS 27.0.1
regime: image-token GEMM, M 1024/2304 (512x512 and 1024x576, 40 steps), affine-Q4 group64, BF16 activations
verdict: WIN
effect: op-level affine qmm 6/6 real projection shapes bit-exact and 4.25-6.26% faster (time-weighted -5.45% across two independent locked probes); e2e paired AB/BA -5.99% generate geomean at 512x512, per-case -4.62% process at 1024x576; per-process Metal JIT compile 6.3 ms
evidence: runs/qwen-image21-round6-qmm-tiles-20261106/RESULT.md (KEEP gate PASS, crosscheck integrity PASS both structure arms); probe receipts and e2e receipts in the Mini local run archive
source: runs/qwen-image21-round6-qmm-tiles-20261106, agent/qmm-tile-tuning-35cc5c000dd1
date: 2026-11-06
transfer: 2026-11-06 qwen-image21 M4 runtime integration (PR #190, round 7): HELD — probe time-weighted -6.013% bit-exact 12/12 tiles x 6 shapes + batched; 512x512 paired AB/BA generate geomean -5.43% / process -5.37% (both pairs positive), 1024x576 process geomean -4.97% (pairs -4.21% / -5.74%), RGB bit-exact both resolutions, device peak and swap flat, per-process JIT 6.6/7.3 ms, F1-F5 not fired; lever promoted from experiment shim to enginetailor.backends.mlx_affine_qmm default-on with QWENIMG_QMM_BM64=0 rollback
preconditions: MLX affine quantized matmul with transpose=true, group_size=64, bits=4; FP32 accumulation order over K is fixed by the 16-lane MMA and independent of BM/BN/BK; threadgroup memory (BM+BN)*(BK+16/sizeof(T))*2 fits the M4 limit; BM divides M and BK%32==0, BN<=group_size/2
model-scope: dense-transformer, image-token projections (attn Q/K/V/O and MLP gate/up/down), 3-D batched input
failure-modes: changing BN below 16 tiles (all 12 tested BN=16 tiles were 3.3-42% slower), using BM=128 (threadgroup memory pressure made it 1.6-14.5% slower on M4), assuming the tile change is numerically neutral without an explicit bit-exact A/A on both 2-D and batched inputs, forgetting the per-process Metal library compile when pricing e2e
---

In MLX 0.32.3's affine quantized GEMM (`quantized_nax.h`, `qmm_t_impl`), the
installed `qmm()` hardcodes `bm=bn=32, bk=32`. For `transpose=true` affine
q4 group64, the legal tile space is `BK in {32,64}`, `BN <= group_size/2 = 32`,
`BM in {32,64,128}` dividing M. Raising **BM from 32 to 64** halves the
threadgroup count, so each dequantized weight tile load serves 64 M rows
instead of 32: **weight traffic halves**, while activation traffic and the
per-output FP32 K accumulation order stay identical. Because the 16-lane MMA's
K order does not depend on BM/BN/BK, the change is bit-exact — verified as
`max_abs_diff = 0.0` on all 12 legal tiles × 6 real shapes, plus batched
`(1, M, K)` inputs (the real mflux shape, which takes MLX's
`non_batched=false` dispatch path).

**Selection rule.** Within the legal space, only `BM=64, BK=32, BN=32` was
faster on every real shape (4.25-6.26%); `BM=32, BK=64, BN=32` was a distant
second (about -1%) and not positive on all shapes. `BN=16` tiles and
`BM=128` tiles regress — the former wastes N lanes, the latter inflates
threadgroup memory. The control tile `(32,32,32)` reproduces stock within
+0.04% to +0.25%, so the measured -5.45% is the BM=64 effect, not a
"changing the tile" artifact.

**What it does not transfer to.** The gain is a weight-traffic reuse effect
at large M with a K-ordered FP32 accumulate. It does not apply to small-M
calls (text/modulation heads, M<512), to other group sizes without redoing
the static-assert filter, or to backends whose GEMM already reuses weights
across larger tiles. `BM=128` looks attractive (fewer threadgroups) but
crossed the M4 threadgroup-memory limit in this kernel; re-check the memory
formula before extrapolating to another GPU.

**Pricing.** The candidate is installed by monkeypatching `mx.quantized_matmul`
before model load; the rollback (`--candidate none`) is the raw op itself, so
the two arms differ only in the lever. MLX custom-kernel sources are cached
in memory only (`library_map_`), so every fresh process pays one header
inline (~3 ms for 142k chars) plus one `newLibraryWithSource` compile
(~3 ms) — measured as 6.3 ms per process end to end, negligible beside
the e2e gain. Size a BM choice by threadgroup memory before trusting the
threadgroup-count argument.
