---
id:          cublaslt-jit-algos-unreachable-by-explicit-enumeration
op:          gemm.projection
technique:   kernel-substitution
bottleneck:  dispatch-fallback
hardware:    sm_100 (SM100), CUDA 13.0, torch 2.11.0+cu130
regime:      any attempt to beat a cuBLASLt heuristic pick by explicitly configuring tile / stages / split-K / cluster
verdict:     ANTI
effect:      `cublasLtMatmulAlgoGetIds` returned algorithm IDs {16, 21, 23, 24} for fp16/CUBLAS_COMPUTE_32F on sm_100, and the incumbent the heuristic actually selects is `algo_id=66` -- the JIT `nvjet` family, NOT in that list and NOT constructible with `cublasLtMatmulAlgoInit`. All 2,760 explicitly configured points (4 shapes x 2 layouts x every valid tile/stages/cluster/split-K) ran at 0.437x-0.613x of the heuristic incumbent, i.e. 1.6-2.3x SLOWER. Separately: split-K>1 was NEVER bit-exact (0 of 2,064), and split-K=1 was exact in only 640 of 696 -- the 56 exceptions all `algo_id` 16 and 24
evidence:    runs/oasis-gemm-tile-occupancy-cublaslt-enumeration/evidence/{cublaslt-sweep.json,cublaslt-enumeration.json,cublaslt_sweep.py}
source:      task/oasis-gemm-tile-occupancy-cublaslt-enumeration
date:        2026-08-01
model-scope: any
preconditions: sm_100 with a cuBLAS whose selected kernels are named `nvjet_*` (the JIT path); the candidate is an EXPLICIT algo configuration rather than a heuristic result
failure-modes: reading a small `cublasLtMatmulAlgoGetIds` return as "this shape has few algorithms" when it means "the interesting ones are not enumerable"; assuming a tile change preserves bit-exactness because split-K=1 (8% of the split-K=1 space here does not)
supersedes:
transfer:    strengthens walloss-sm100-m32-gemm-portfolio — if the VENDOR's own non-JIT algorithms lose to the JIT incumbent by 1.6-2.3x, a source-written Triton kernel is not going to close it either
---

A task contract that says *"enumerate cuBLASLt algorithms
(`cublasLtMatmulAlgoGetHeuristic` plus explicit
`cublasLtMatmulAlgoConfigSetAttribute` over tile / stages / split-K / cluster)"*
describes two APIs that, on sm_100, reach **disjoint** sets of kernels. Only one
of them contains the kernel you are trying to beat.

## What the two paths return

Same problem (`M=144, K=1024, N=3072`, fp16, `CUBLAS_COMPUTE_32F`):

| path | algorithm IDs | count | best exact |
|---|---|---:|---|
| `cublasLtMatmulAlgoGetHeuristic` | **66** only | 8 | 0.965x of `F.linear` |
| `cublasLtMatmulAlgoGetIds` + `AlgoInit` + `ConfigSetAttribute` | 16, 21, 23, 24 | 1,563 configurable, 345 valid | **0.613x** |

`algo_id=66` is the JIT'd `nvjet_sm100_*` family — the kernels that actually run
when torch calls `F.linear`. It never appears in `AlgoGetIds`, and
`cublasLtMatmulAlgoInit(handle, ..., 66, &algo)` does not reconstruct it. The
explicit path can only configure the older CUTLASS-style algorithms, and on
these shapes every one of them loses:

| shape (M=144) | `F.linear` | best explicit exact | ratio |
|---|---:|---:|---:|
| `to_qkv` 1024->3072 | 3.888 us | 6.338 us | 0.613x |
| `to_out` 1024->1024 | 3.269 us | 6.078 us | 0.538x |
| `fc1` 1024->4096 | 4.204 us | 9.049 us | 0.465x |
| `fc2` 4096->1024 | 7.176 us | 16.438 us | 0.437x |

**Practical consequence:** the explicit-configuration sweep is worth running
once, to *disposition* the direction — it is strong evidence that the heuristic
is right — but it is not a search space in which you will find a winner. The
reachable space is the heuristic's own shortlist (8 results per shape here) plus
whatever you can change about the *problem* (operand layout, epilogue, shape).

On this target the only exact improvement came from the problem side: handing
cuBLAS a materialised `(K,N)` weight instead of `nn.Linear`'s `(N,K)` flips the
selected nvjet kernel from `..._TNT` to `..._NNT` and is 4.7-6.9% faster. That
is still a heuristic pick — just of a different question.

## The bit-exactness rule, and its 8% exception

Across 2,760 timed explicit points plus 32 heuristic ones, every one checked
with `torch.equal` against `F.linear` on real activations:

| configuration | exact | inexact | max abs diff |
|---|---:|---:|---:|
| `splitk > 1` (explicit) | **0** | 2,064 | 3.906e-03 |
| `splitk > 1` (heuristic) | **0** | 6 | 3.906e-03 |
| `splitk == 1` (explicit) | 640 | **56** | 3.906e-03 |
| `splitk == 1` (heuristic, `algo_id=66`) | 26 | 0 | — |

Split-K cuts the K reduction into pieces and adds them back; that is a
re-association and it never survives. Tile, stages, cluster and operand layout
do not touch the K loop and almost always do. **Almost.** The 56 exceptions are
entirely `algo_id` 16 and 24 — legacy families that evidently re-associate
internally even at `splitk == 1` — and they miss by the same 3.906e-03, one fp16
ULP at this magnitude and the recurring signature of a moved reduction.

So: *"split-K is the only thing that moves the bits"* is a good hypothesis and a
bad guarantee. If bit-exactness is an acceptance condition — as it is on any
feedback rollout (`autoregressive-rollout-compounds-fusion-drift`) — the runtime
per-shape `torch.equal` check is load-bearing, not ceremonial, and a candidate
selected by config attributes alone is not safe.

## How to run the sweep cheaply

`cublasLtMatmulAlgoCheck` rejects invalid combinations before any of them is
timed, which took 1,563 configurable points down to 345 per shape per layout.
Read back `CUBLASLT_ALGO_CAP_TILE_IDS` / `..._STAGES_IDS` /
`..._CLUSTER_SHAPE_IDS` per algorithm ID rather than guessing the enum ranges.
Two ctypes gotchas that cost real time: `CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES`
is enum **1** (enum 0 is `SEARCH_MODE`, a uint32, and passing 8 bytes to it
returns `CUBLAS_STATUS_INVALID_VALUE`), and torch's row-major `out(M,N)` is
column-major `(N,M)`, so the call is `m=N, n=M, k=K, transa=T, transb=N` — which
is exactly the `T?T` in the incumbent's kernel name.
