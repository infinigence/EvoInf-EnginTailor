---
id:          hybrid-shared-register-state-residency
op:          gdn.recurrent
technique:   state-staging
bottleneck:  memory-latency
hardware:    sm_89 (RTX 4090), CUDA 12.3
regime:      prefill, B=1, M=8 ordered recurrence
verdict:     WIN
effect:      recurrent M8 77.639430->31.978760 us (2.428851x); first-1K runtime TTFT -14.2736%; post-Q4 paired-norm late route TTFT 156.199794->148.128914 s (-5.1670%)
evidence:    operator bitwise PASS at REG96/STACK0/SHARED48160/LOCAL0 with zero SASS local-memory instructions and 9/9 paired wins; first-1K runtime 5/5 exact; paired-norm late runtime 6/6 exact, 0.01455% TTFT CV, unchanged 18,741 MiB peak; independent SM89 integration reproduced byte-identical normalized SASS; post-WIN profile reduced GDN 28.708->12.079 ms per sampled M64 and left only 3.89% share
source:      APXInf@30e94b1f,7614da65,5317a5b8,92cbc38f,726a9c5b,609d125a,6ac8ae42,05442234,eb8f301e,5c04cbac; runs/apxinf-qwen38-27b-rtx4090-gdn-hybrid-state-screen; runs/apxinf-qwen38-27b-rtx4090-gdn-hybrid-state-runtime; runs/apxinf-qwen38-27b-rtx4090-hybrid-gdn-tip-profile; runs/apxinf-qwen38-27b-rtx4090-gdn-paired-norm-runtime; runs/apxinf-qwen38-27b-rtx4090-gdn-paired-norm-tip-profile
date:        2026-08-22
model-scope: ordered recurrent/state-space mixers
preconditions: the same state tile is reused across multiple ordered token steps, the tile fits in shared memory plus bounded registers, the shared layout is bank-conflict-free, accumulation and FMA order remain unchanged, and one-block shared-memory residency does not reduce useful grid concurrency
failure-modes: full per-thread residency can hit the register ceiling and stack; shared staging can reduce occupancy for larger grids; changed accumulation order breaks bitwise equivalence; an operator win may not survive end-to-end integration
transfer:     APXInf Qwen3.8 post-shared-Q4 late-prefill 2026-08-24 HELD at model scope — routing alone remained exact but STOPPED at -4.8992%; paired query/key norm reduction reached 29.368780 us / 2.643604x versus base and then passed the 32K model gate at -5.1670% TTFT with exact 6/6 outputs; selected six-file source integrated and independently rebuilt for SM89; fresh tip profile reduced GDN share 8.90%->3.89% and closed further GDN under the 5% floor
---

## Mechanism

An ordered recurrent kernel normally reloads and stores the same state column at
every token step.  Keeping all 128 FP32 values in each thread's registers was
the obvious first attempt, but on SM89 it compiled at REG255 with a 104-byte
stack frame versus REG38/STACK0 for the accepted kernel.  That candidate was
stopped before GPU timing because spilling would defeat state residency.

The viable split stored 92 state rows in shared memory and held the remaining
36 values per thread in registers.  The shared tile is laid out
`[key_dimension][value_dimension]`, so threads in a warp access contiguous
value columns without bank conflicts.  Together with the accepted 1,056-byte
scratch tile, it uses 48,160 of the default 49,152 shared-memory bytes per
block.  The measured grid has only 48 blocks on 128 SMs, so one resident block
per SM does not reduce useful grid concurrency.  The kernel retained the exact
0..127 reduction order and the same eight causal state transitions, producing
bitwise-identical BF16 outputs and FP32 final state.

The split point is not portable.  Derive it from the target architecture's
shared-memory limit, natural register allocation, grid size, and occupancy
limiters.  Do not copy the measured 92/36 partition as a default.

## Qualification procedure

1. Attribute repeated state traffic and convert its wall share into an
   end-to-end admission bar.
2. Compile the full-register attempt first; stop if stack or local-memory
   traffic appears.
3. Choose a shared/register split that fits the launch limit, preserves
   coalescing and bank mapping, and does not reduce useful grid concurrency.
4. Inspect `cuobjdump` and SASS for registers, stack, shared/local bytes, and
   local-memory instructions before requesting a GPU.
5. Check one-call and post-timing state/output bytes, then run interleaved
   operator timings.  An operator PASS only admits an end-to-end runtime task;
   it is not a deployment WIN.

On Qwen3.8-27B/RTX 4090, the admitted split measured 77.639430 to 31.978760 us
over nine alternating pairs (2.428851x, 9/9 wins), projecting 0.280539 s of
first-1K recovery.  The independent runtime gate selected it only in that
first-1K path and measured TTFT 2.335487992 to 2.002130277 s (-14.2736%) and
E2E 5.143094935 to 4.818487249 s (-6.3115%).  TPOT regressed 0.3764%, peak
memory was unchanged, and all five candidate trajectories matched the frozen
128-token sequence and text.  Observed TTFT recovery was 0.333358 s, close to
and slightly larger than the operator projection; this promotes the recipe to
WIN for its measured SM89 regime without making the 92/36 split portable.

A read-only profile of the merged tip measured the same recurrent family at
0.180514 s versus 0.446073 s before the change.  The 0.265560 s reduction
realizes 94.66% of the operator screen's 0.280539 s projection and shows the
expected bottleneck migration.  Re-profile after promotion: this closes the
mechanism-to-runtime attribution more directly than paired request wall time
alone and prevents the next task from following an expired profile.

## Long-context late-route transfer

After shared-Q4, the accepted first-1K layer-major path still used this hybrid
kernel while later M64 prompt chunks called the base recurrent M8 kernel. A
fresh 32K profile assigned 8.90% of GPU-busy time to that uncovered route and
projected 8.165034 seconds recovery, just above a 7.797438-second floor.

The selected-only route transfer was exact and exceptionally stable, but the
end-to-end floor held. Three accepted TTFT samples had median 156.006590
seconds; three candidate samples had median 148.363511 seconds, a 4.8992%
reduction with 0.0113% candidate CV. Every measured output-token array and
retrieval result was exact, TPOT improved 1.61%, and memory stayed 18,741 MiB.
Observed recovery was 7.643079 seconds, 93.61% of projection, but the candidate
missed 5% by 0.1008 percentage points and therefore remained outside runtime.

This is not evidence to lower the bar or repeat routing. It calibrates the next
implementation: the affected recurrent wall is about 12.992 seconds, so a new
chunkwise core must reach roughly 2.503x versus the base kernel at the complete
state/output boundary. Preserve the hybrid variant as executable composition
evidence, not a default. Evidence:
`runs/apxinf-qwen38-27b-rtx4090-late-gdn-hybrid-stop/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json`.

The cheapest post-STOP core change fused the two independent query/key
square-sum reductions. It retained each scalar's exact warp and cross-warp
summation order but shared the block synchronization points. Exact-binary SASS
reduced `BAR.*` from 9 to 7 while preserving SHFL/FFMA and global-memory
instruction counts; resources remained REG96/STACK0/SHARED48160/LOCAL0 with no
`LDL`/`STL`. The candidate was bitwise exact against both base and hybrid before
timing and against hybrid after timing. It measured 29.368780 us versus
30.308990 us in the same run (1.032116x incremental, 9/9, 0.2586% CV), or
2.643604x versus the frozen base. The calibrated runtime projection is now
5.1777%; this admits one model gate, not source promotion. Evidence:
`runs/apxinf-qwen38-27b-rtx4090-gdn-paired-norm-screen/evidence/EXTERNAL-ARTIFACTS.json`.

## Paired-norm model qualification

The model gate confirmed the narrow synchronization mechanism rather than
merely the route. Three accepted TTFT samples had median 156.199794 seconds;
three paired-norm samples had median 148.128914 seconds, a 5.1670% reduction
and 0.022412 seconds below the frozen absolute ceiling. End-to-end latency
improved 5.0076%, TPOT improved 0.1544%, candidate CV was 0.01455%, and peak
memory stayed 18,741 MiB. All six measured requests returned exactly the same
128 output IDs and retrieval result.

Independent integration copied only the paired reduction, paired hybrid kernel,
C adapter, FFI, Rust wrapper, and late route. The exact SM89 release build
retained REG96/STACK0/SHARED48160/LOCAL0; normalized pairnorm SASS was
byte-identical to the gated task binary with BAR=7, SHFL=31, FFMA=125,
LDG/STG=45/41, and no LDL/STL. This promotes the long-context transfer from
operator evidence to a model-level WIN. Evidence:
`runs/apxinf-qwen38-27b-rtx4090-gdn-paired-norm-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json`.

The fresh integrated-tip profile closed the attribution loop. In comparable
late-prefill windows, GDN fell from 0.864224 to 0.377769 seconds; normalized by
the sampled M64 tiles, it fell from 28.708 to 12.079 ms (-57.93%). Its residual
3.89% share projects only 5.757388 seconds of the 147.884405-second request,
below the new 7.406446-second floor. Further GDN work is therefore parked until
the workload or floor changes. Evidence:
`runs/apxinf-qwen38-27b-rtx4090-gdn-paired-norm-tip-profile/evidence/EXTERNAL-PROFILE-ARTIFACTS.json`.
