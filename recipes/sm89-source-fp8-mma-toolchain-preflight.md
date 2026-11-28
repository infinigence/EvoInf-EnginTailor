---
id:          sm89-source-fp8-mma-toolchain-preflight
op:          cuda.mma
technique:   toolchain-preflight
bottleneck:  compile-support
hardware:    sm_89 (RTX 4090), CUDA 12.3
regime:      source-built E4M3 tensor-core kernels
verdict:     CONDITIONAL
effect:      CUDA 12.3 generated K32 E4M3 PTX but ptxas rejected the CUTLASS-matching MMA atom before any GPU run
evidence:    full Marlin adapter and dependency-free 24-line m16n8k32.f32.e4m3.e4m3.f32 probe both failed with Unexpected instruction types specified for mma; only CUDA 12.3 is installed
source:      APXInf@704799d3,0388f631; runs/apxinf-qwen38-27b-rtx4090-w4a8-fp8-m8-toolchain-stop
date:        2026-08-24
model-scope: source-built Ada FP8 kernels
preconditions: the installed nvcc/ptxas must assemble the exact target MMA atom, or a precompiled kernel must expose the complete weight/scale/output contract
failure-modes: successful cuBLASLt or vendor-library FP8 execution does not prove local source-compiler support; PTX generation alone does not prove ptxas acceptance; do not spend a GPU lease before the standalone atom compiles
transfer:     APXInf Qwen3.8-27B/RTX4090 CUDA 12.3 — HELD as a static STOP for source-built W4A8-FP8 Marlin; reopen at CUDA >=12.4 or with a contract-matching precompiled kernel
---

## Mechanism

Ada hardware and installed runtime libraries may execute FP8 tensor-core
kernels even when the local CUDA toolkit cannot assemble equivalent source.
That distinction matters for agent-written kernels: a framework feature flag or
successful cuBLASLt FP8 call is not evidence that NVCC can compile an inline
E4M3 MMA.

Before integrating an FP8 template, compile the smallest atom that matches the
intended accumulator and operand types. For SM89 W4A8-FP8 this is
`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`. Require ptxas success,
not merely emitted PTX. Only then compile the full adapter and inspect SASS.

## Qualification procedure

1. Record the exact NVCC and ptxas versions.
2. Compile a dependency-free atom with the production `-arch`.
3. If ptxas rejects it, stop before project compilation or GPU allocation.
4. Reopen only after a toolchain change or a precompiled backend proves the
   complete ABI: activation quantization/scales, weight format, accumulation,
   and output dtype.
5. A reopened implementation still needs ordinary correctness, SASS/resource,
   paired operator, and model gates.

On the APXInf RTX 4090 host, CUDA 12.3.52 emitted the expected K32 E4M3 PTX but
ptxas rejected it with `Unexpected instruction types specified for mma`.
The same failure occurred in the full vendored Marlin instantiation and the
standalone atom. No executable or GPU measurement exists, so this recipe says
nothing about W4A8 speed or accuracy.
