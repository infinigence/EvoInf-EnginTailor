---
id: native-elementwise-256bit-vectorization
op: rmsnorm
technique: layout-change
bottleneck: memory-bandwidth
hardware: sm_100 (SM100)
regime: both, batched (N=B*T tokens), hidden=2560 bf16
verdict: WIN
effect: standalone fused add-RMSNorm 2254 -> 7267 GB/s at (2048,2560) (3.2x); L1 requests 245760 -> 30720 (8x fewer, 32 sectors/req); 96.6% of the SGL JIT path, faster than flashinfer (6533 GB/s)
evidence: ncu dram/l1tex + LDG.E.ENL2.256 SASS + CUDA-graph paired medians; per-op oracle-correct (residual bit-exact, normed <=1.56e-2 vs rmsnorm.reference); runs/qwen3-sm100-ne-rmsnorm-std-b-optimized/{microbench_graph_v7.txt,ncu_native_v256.txt}
source: runs/qwen3-sm100-ne-rmsnorm-std-b-optimized
date: 2026-07-24
model-scope: any (memory-bound bf16 elementwise+reduction)
preconditions: sm_100 (256-bit LDG.E.ENL2.256), bf16, hidden % 16 == 0, 32-byte-aligned base pointers (fresh contiguous tensors are 256-byte aligned), one CTA per token
failure-modes: a bf16x2 struct-array (`__nv_bfloat162 v[N]`) OR reaching packs through a pointer PARAMETER (`fold(pack_t* v)`) silently degrades to scalar 32-bit LDG.E (8x the L1 requests, ~1/3 BW) even at __align__(32); ptxas shows no error and no local spill (REG:32, LOCAL:0) so the regression is invisible without SASS/ncu
---

For a memory-bound bf16 elementwise+reduction kernel (RMSNorm, add-RMSNorm,
qknorm, RoPE, silu-mul) the whole game is **L1 request count**: the same DRAM
bytes moved in half the requests doubles achieved bandwidth. On sm_100 the lever
is the **256-bit vector memory op** (`LDG.E.ENL2.256` / `STG.E.ENL2.256`) — one
request/warp/tensor covering 32 sectors, vs two for 128-bit and *sixteen* for
scalar.

**Mechanism — how to actually emit the wide load (the non-obvious part):**
ptxas will only widen a load when the vector is a first-class aligned aggregate
kept in registers. Three things must all hold, or it silently falls back to
scalar 32-bit `LDG.E`:

1. **Aligned union, not a bf16x2 array.** `union V256 { u256 raw; __nv_bfloat162
   p[8]; }` with `struct __align__(32) u256 { uint4 a, b; }`. A bare
   `__nv_bfloat162 v[8]` (even `__align__(32)`) is loaded element-by-element.
2. **Load/store the `.raw` as one object; process via the union alias `.p[j]`
   inline.** `v.raw = p[tid];  ... v.p[j] ...`.
3. **No pointer parameters into the pack loop.** Passing `pack_t* v` to a helper
   forces the union to memory → scalar reloads. Inline the fold/scale, or pass
   the union by value/reference. Keep only *scalar* reductions (`float`, shared)
   in helpers.

Verify with `cuobjdump -sass | grep LDG.E` (want `LDG.E.ENL2.256`, not bare
`LDG.E`) and ncu `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`
(want ~N/16 per tensor, not N/2). One CTA/token, threads = hidden/16 rounded to a
warp (160 for 2560), warp-shuffle → shared → single-warp CTA reduce, fp32
accumulation, and hold the bf16-rounded residual in registers across the barrier
so the norm needs no second global load.

**Numerics bonus (transferable):** reducing over the *bf16-rounded* residual
(the value written back) instead of the fp32 pre-round sum matches
`ops/rmsnorm.reference` more tightly than the OSS kernels — residual bit-exact
AND normed max-abs 7.8e-3–1.6e-2 (vs the SGL/flashinfer ~6.25e-2 class), still
the <=1-ULP faithful class, well inside a stated bf16 tolerance.

**Gotcha that cost the most time:** a `build.sh` piping nvcc to `/dev/null` with
`&& echo ok` hid a hard compile error (`uintptr_t` needs `<cstdint>`); the loader
kept running a *stale* .so and every microbench read the same wrong number.
Always check the build exit code and stamp the .so mtime.
