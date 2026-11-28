---
id:          header-jit-source-fusion
op:          e2e.pipeline
technique:   op-fusion
bottleneck:  memory-bandwidth
hardware:    sm_100 (SM100)
regime:      any path where adjacent kernels come from a header-JIT library
verdict:     WIN
effect:      enables cross-op fusion without rewriting GEMM bodies; DeepGEMM
             SwiGLU epilogue −9.6% bf16 B16x512 is the canonical instance
evidence:    EXPERIENCE 2026-07-20 deepgemm-fi-swiglu-epilogue / body-default-on;
             docs/library-source-fusion.md
source:      orchestrator analysis 2026-07-20 (post gemm-tail)
date:        2026-07-20
model-scope: dense-transformer
preconditions: library JIT-compiles from editable headers (NVRTC/NVCC); cache key
               folds header hash; can vendor a private package copy; fusion lives
               in epilogue or adjacent elementwise .cuh, not inside black-box
               cuDNN/cuBLAS heuristics
failure-modes: treating all "open source" as editable (FlashInfer _C.so, cuDNN);
               cross-library residual stacks (fp8 FI+SGL); extracting a standalone
               that loses the library's sm_100 tuning; whole-layer megakernel
---

## Mechanism

When the hot path is "library A then library B", fusion dies at the ABI boundary:
A stores an intermediate, B reloads it. If A (or B) is a **header-JIT** library,
the epilogue / elementwise source is editable at runtime compile. Vendor a private
copy, patch the store or merge two `.cuh` files, leave stock `site-packages`
untouched. The win is **deleted HBM traffic**, not a faster GEMM body.

## Decision tree

1. Same library, two adjacent JIT kernels → merge `.cuh` (or call existing fused
   entry if gate-clean). Prefer this.
2. GEMM then pointwise, library has / allows value epilogue → epilogue fusion
   (see [gemm-swiglu-epilogue-fusion](gemm-swiglu-epilogue-fusion.md)).
3. Pointwise-only and library is opaque → extract the critical loop into an enginetailor
   standalone CUDA/Triton kernel, then fuse on *your* boundary.
4. Black-box attention/GEMM heuristic (cuDNN SDPA, cuBLAS cluster) → swap backend
   or accept the wall; do not expect source fusion.

## Anti-patterns

- Re-trying a STOP'd fused op without checking whether the **consumer** changed
  (layout verdicts are owned by stride handling — see bf16-gemm-tail).
- Defaulting fp8 onto a new fused norm stack without dual/standard gate
  (see `docs/fp8-sgl-flashinfer-numerics.md`).
- Assuming launch-count cuts win under CUDA Graph (layer-megakernel ~1%).
