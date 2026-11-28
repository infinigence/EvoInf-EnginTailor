---
id: exact-fusion-copies-the-stock-reduction-order
op: rmsnorm
technique: op-fusion
bottleneck: numerics-acceptance
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: B = 1 glue chains that contain a row reduction (RMSNorm with casts, L2 clip, small top-k sum); single-token decode, exact MTP verify (L = 3 rows) and eager prefill chunks up to 2048 rows; BF16/FP32 mixed
verdict: WIN
effect: Local (paired, in-process): fused L2 clip + RMSNorm-with-casts + conv window cut the exact verify 4098 -> 3108 primitives and one-command-buffer GPU 20.33 -> 19.16 ms per verify; paired TPOT e1k +4.56% (clip + rms) then +1.51% (conv window), 5/5 pairs each. The same per-row kernels routed to 2048-row prefill chunks stayed array_equal (768/768 visit halves), chunk GPU -18.6/-18.9 ms, paired e100k TTFT +4.11% (5/5). Independent: native judge trial 32 ADMITTED 482.44 -> 464.96 s (-3.62%, every cell faster); trial 34 ADMITTED 464.96 -> 453.10 s (-2.55%, together with the other prefill glue rungs)
evidence: runs/native-decode-glue-fusion-exact-a/RESULT.md (clip 480/480 and rms 720/720 synthetic cases array_equal incl. strided views; 26 real verify cycles with logits, taps, KV rows and conv state array_equal; tokens identical on six full-length judge cells; trial 32); runs/native-prefill-glue-b/RESULT.md (R2 v1 contract(off) head 31/12288 rows off by one bf16 ULP, v2 384/384 real calls; R3 768/768 at 1023/2047/2048 rows; trial 34); local drafts runs/native-decode-glue-fusion-exact-a/evidence/r2/recipes/exact-glue-fusion-by-copying-mlx-reduction-order.md, runs/native-prefill-glue-b/evidence/r2/recipes/copied-reduction-keeps-stock-fp-contraction.md, runs/native-prefill-glue-b/evidence/r3/recipes/per-row-reduction-copies-extend-to-prefill-rows.md (local run archive, untracked)
source: runs/native-decode-glue-fusion-exact-a (candidate 6b94fac0, lane integration 1bcbd3e5); runs/native-prefill-glue-b (candidate 9adf985b, lane integration af5b9d2a); both on campaign/inkling2-native-m5ultra-stage2
date: 2026-11-25
model-scope: any
preconditions: the stock kernel source is readable for the installed version (MLX ships its Metal headers in the wheel); the fused call stays inside the same stock dispatch branch (here rms_single_row for axis <= 4096, row_reduce_simple for D = 128, row_reduce_small for D = 16); the acceptance bar is bit-exact (array_equal per call, then full state and tokens)
failure-modes: compiling a copied reduction with fp contract(off) when the stock metallib contracts it (31/12288 rows off by one ULP); leaving contraction on for a chain of separately rounded eager ops (one FMA replaces two roundings); computing the output product in FP32 where stock promotes to the input type (bf16 x with bf16 weight at layer 0); per-element 64-bit elem_to_loc addressing made an exact kernel slower than the four launches it replaced; a width or MLX version that crosses a dispatch threshold (axis > 4096 goes to rms_looped, longer rows to a different row reduce); a 1-row check can miss mismatches that hit ~0.25% of rows
---

## Mechanism

A custom kernel that replaces a stock MLX chain is bit-exact only if every
rounding step is the same. For elementwise ops that means the same ops, order
and casts. For a reduction it also means the same fold order, and that order is
set by the stock kernel's thread mapping. MLX 0.32.4 ships those kernels as
headers (`reduction/reduce_row.h`, `reduction/ops.h`, the `rms_single_row`
structure), so they can be copied exactly.

What had to match on this engine:

- `mx.fast.rms_norm` (`rms_single_row`): threadgroup 32*ceil(ceil(D/4)/32);
  4 consecutive elements per thread, `acc += xi*xi`; `simd_sum`; zeroed shared
  partials; `simd_sum` again; `metal::precise::rsqrt(acc / D + eps)`; output
  `w * static_cast<T>(x * inv)` in the promoted type T.
- Row sums: D = 128 copies `row_reduce_simple` (32 lanes, 4 consecutive elements
  per lane, then `simd_sum`); D = 16 copies `row_reduce_small` (one thread per
  row, sequential from 0).
- A small strided `mx.sum` (a size-8 top-k axis) accumulates left to right from
  0: 200/200 random trials were bit-equal to `0.0 + a0 + ... + a7`.
- Unary and binary bodies from `unary_ops.h` / `binary_ops.h` (`precise::sqrt`,
  `precise::tanh`, plain `/`).
- FP contraction, per part. The stock metallib lets the compiler turn
  `acc += xi*xi` into an FMA, so a copied reduction keeps the default mode. A
  chain of separate eager ops rounds after every op, so its fused copy needs
  `#pragma clang fp contract(off)`. One kernel file can need both modes.

The per-row order depends on the row length, not on the number of rows. A
kernel proven at 1 row (decode) or 3 rows (verify) therefore stays exact at
2048-row prefill chunks, as long as the same dispatch branch is selected.

## What to do

1. Read the stock kernel source for your MLX version and your shape's branch.
2. Copy thread mapping, fold order, rounding points and the promotion type.
3. Put contract(off) only on the parts that replace eager elementwise ops.
4. Address strided inputs with a 32-bit row base from the strides.
5. Check array_equal on thousands of rows (eager, compiled, strided views), then
   per call on real tensors, then logits/state and tokens.
6. Route only supported shapes to the kernel and keep the stock op as fallback.

## Where it does not hold

- Another MLX version, or a width past a dispatch threshold: re-read the source.
- A fused kernel with a different thread layout than stock. The CUDA case in
  `norm-quant-fold-blockscale-fp8` drifted one ULP that way.
- Triton/CUDA needs more than a pragma (`bitexact-triton-needs-scalar-lowering-sm100`).

## Evidence

- Decode/verify: verify 4098 -> 3300 -> 3108 primitives. R1 v1 used
  `elem_to_loc`: GPU 20.31 -> 20.63 ms, paired TPOT -0.23% / -0.64%, REJECTED.
  R1b with a 32-bit row base: GPU 20.35 -> 20.05 ms, still 480/480 exact.
- Prefill: the copied RMS head under contract(off) moved 31/12288 rows by one
  bf16 ULP; in the default mode 0/12288 synthetic and 384/384 real.

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/kernels.py rms_norm_fused, l2_clip_fused, conv_window, prefill_mix_head (campaign lane; add code: after promotion to main).
