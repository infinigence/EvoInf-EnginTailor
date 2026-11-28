---
id:          batch-independent-rows-to-fill-the-grid
op:          rmsnorm
technique:   scheduling
bottleneck:  small-grid-underutilization
hardware:    sm_89 (RTX 4090)
regime:      B=1 layer-major prefill with M64 outer tiles and independent per-row fused kernels
verdict:     WIN
effect:      eight M8 fused residual-add plus offset-RMSNorm launches -> one M64 launch, 60.752430 -> 7.959970 us per group (7.638886x), bitwise exact; paired service TTFT 1.851318 -> 1.708570 s (-7.7106%), E2E -3.0659%, exact 5/5 records
evidence:    exact-tip attribution, frozen operator screen, paired exact-output runtime gate, and post-WIN profile; runs/apxinf-qwen38-27b-rtx4090-gdn-ab-m8-tip-profile/evidence/EXTERNAL-PROFILE-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-residual-rmsnorm-m64-screen/evidence/EXTERNAL-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-residual-rmsnorm-m64-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json, and runs/apxinf-qwen38-27b-rtx4090-residual-rmsnorm-m64-tip-profile/evidence/EXTERNAL-PROFILE-ARTIFACTS.json
source:      runs/apxinf-qwen38-27b-rtx4090-residual-rmsnorm-m64-screen/evidence/EXTERNAL-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-residual-rmsnorm-m64-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-residual-rmsnorm-m64-tip-profile/evidence/EXTERNAL-PROFILE-ARTIFACTS.json
date:        2026-08-22
model-scope: row-independent kernels whose consumer already waits for a larger contiguous tile
preconditions: each row maps to independent blocks with no cross-row state; contiguous larger-row storage is already available; the larger grid fits the hardware/resource envelope; grouping does not cross a causal or consumer boundary; paired operator recovery clears the current end-to-end floor
failure-modes: batching rows that share state changes semantics; a larger grid can lose if blocks already saturate the device or compete for scarce shared memory; delaying an early consumer can erase the launch saving; an operator projection does not establish model-level latency or correctness
transfer:     derived after Qwen3.8/RTX4090 causal and projection wins moved the bottleneck to an already-fused residual-norm kernel; the same row-batching idea is broader than GEMM, but every new operation and shape must re-prove independence and exactness; on the originating target the runtime realized 132.03% of the operator projection
---

An outer schedule can already operate on 64 rows while an inner helper still
submits them as eight serial M8 grids. If the kernel maps one independent block
per row, this is not a fusion problem: retain the accepted kernel body and
submit more independent row blocks in one launch.

## Observed mechanism

The accepted Qwen3.8 layer-major path runs an M64 MLP, but invokes its fused
residual-add plus offset-RMSNorm in eight M8 slices before and after each MLP
tile. Across 64 layers and 16 tiles, that is 16,384 launches. A fresh accepted-
tip trace measured 16,376 visible calls at 0.161278 s; source inspection showed
that the kernel uses `blockIdx.x` only to select a row and has no cross-row
state. The Rust and C adapters, not the kernel, imposed `rows <= 8`.

The frozen screen kept the CUDA kernel and FFI signature unchanged, loaded a
real layer-0 norm weight, and compared eight M8 calls with one M64 call on
64x5120 deterministic BF16 inputs. Residual and normalized outputs were
bitwise identical before timing and after 100 groups. M64 measured 7.959970 us
against 60.752430 us for eight M8 launches, won all nine alternating pairs,
and projected 0.108118958 s recovery across 2,048 runtime groups.

A separately frozen runtime then replaced only the two eight-subtile loops
around each M64 MLP. In one exclusive paired service gate, TTFT changed from
1.851318 to 1.708570 s (-7.7106%), E2E by -3.0659%, and TPOT by +0.0772%.
Both arms passed 5/5 requests with byte-identical canonical records. The
0.142748 s observed TTFT recovery realized 132.03% of the 0.108119 s operator
projection. This establishes the originating target as a WIN; transfer to a
new operation or shape still requires the complete procedure below.

## Post-WIN bottleneck migration

The next exact-tip profile reduced the residual-norm family from 16,376 visible
M8 launches and 0.161278 s to 2,047 M64 launches and 0.026206 s (-83.75%).
The first-1K trace window recovered 0.138107 s, close to the service gate's
0.142748 s TTFT recovery. This is independent realization evidence, not a
reason to widen the same change: the family is now below the new 0.085429 s
admission floor. Re-profile and move on.

## Procedure

1. Re-profile the accepted tip and count the exact repeated small grids inside
   an already-larger outer tile.
2. Prove row independence from kernel indexing and source dependencies; reject
   the direction if grouping crosses recurrent, KV, or other ordered state.
3. Reuse the same kernel and compare serial small grids with one larger grid on
   real weights and deterministic nonzero inputs.
4. Require exact output/state equality when arithmetic is unchanged, then use
   alternating paired timings and project over exact runtime group counts.
5. Admit runtime work only if projected recovery clears the current tip's bar;
   retain the small-row path for tails/decode and require a separate model gate.
