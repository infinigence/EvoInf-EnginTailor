---
id:          batch-token-independent-projections-around-causal-state
op:          gemm.projection
technique:   scheduling
bottleneck:  small-M-underutilization
hardware:    sm_89 (RTX 4090)
regime:      prefill B=1, hybrid GDN/attention model, layer-major 64-row causal tiles
verdict:     WIN
effect:      paired M64 service gate improved TTFT 4.260324 -> 2.323304 s (-45.47%); an M8 transfer improved TTFT 2.036059 -> 1.850118 s (-9.13%); padded mixer-only tail passed 1.490209334 -> 1.391733535 s (-6.61%) under semantic/provenance gate v1
evidence:    accepted-tip attribution at runs/apxinf-qwen38-27b-rtx4090-accepted-tip-profile/evidence/EXTERNAL-PROFILE-ARTIFACTS.json; projection and complete-causal screens at runs/apxinf-qwen38-27b-rtx4090-mixer-projection-m64-screen/evidence/EXTERNAL-ARTIFACTS.json and runs/apxinf-qwen38-27b-rtx4090-complete-causal-mixer-screen/evidence/EXTERNAL-ARTIFACTS.json; exact-token paired runtime WIN at runs/apxinf-qwen38-27b-rtx4090-causal-mixer-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json; post-WIN bottleneck-shift profile at runs/apxinf-qwen38-27b-rtx4090-causal-mixer-tip-profile/evidence/EXTERNAL-PROFILE-ARTIFACTS.json; later M8 GDN a/b transfer screen and exact-token runtime WIN at runs/apxinf-qwen38-27b-rtx4090-gdn-ab-m8-screen/evidence/EXTERNAL-ARTIFACTS.json and runs/apxinf-qwen38-27b-rtx4090-gdn-ab-m8-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json; direct W4 width boundaries at runs/apxinf-qwen38-27b-rtx4090-tail-w4-m40-screen/evidence/EXTERNAL-ARTIFACTS.json and runs/apxinf-qwen38-27b-rtx4090-tail-w4-m16-screen/evidence/EXTERNAL-ARTIFACTS.json; enclosing stateful screen, rejected runtime, and role discriminator at runs/apxinf-qwen38-27b-rtx4090-fullprompt-composition-screen/evidence/EXTERNAL-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-fullprompt-padded-m64-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json, and runs/apxinf-qwen38-27b-rtx4090-tail-role-selective-screen/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json
source:      runs/apxinf-qwen38-27b-rtx4090-accepted-tip-profile/evidence/EXTERNAL-PROFILE-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-mixer-projection-m64-screen/evidence/EXTERNAL-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-complete-causal-mixer-screen/evidence/EXTERNAL-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-causal-mixer-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-causal-mixer-tip-profile/evidence/EXTERNAL-PROFILE-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-gdn-ab-m8-screen/evidence/EXTERNAL-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-gdn-ab-m8-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-tail-w4-m40-screen/evidence/EXTERNAL-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-tail-w4-m16-screen/evidence/EXTERNAL-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-fullprompt-composition-screen/evidence/EXTERNAL-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-fullprompt-padded-m64-runtime/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json, runs/apxinf-qwen38-27b-rtx4090-tail-role-selective-screen/evidence/EXTERNAL-RUNTIME-ARTIFACTS.json
date:        2026-08-22
model-scope: causal hybrid transformer with layer-local GDN/attention state
preconditions: projection inputs for the tile are available, projection rows are token-independent, recurrent and KV state operations remain in token order, complete causal output/state drift passes the calibrated screen, batched preparation plus execution clears the end-to-end bar
failure-modes: demanding bitwise intermediate equality can falsely reject a model-faithful Marlin path; batching a state transition changes semantics; output projection cannot start until causal outputs exist; layout preparation or materialization can exceed the small-M saving; tail headroom is valid only inside an enclosing schedule that pays preparation equally; widening a per-thread direct-dequant accumulator vector can cross a register/parallelism cliff even with STACK0/LOCAL0; conflating semantic equality with incumbent route counters rejects the very dispatch change under test
transfer: MiniCPM5-2B official BF16 DSpark / Apple M4 (2026-10-06) FAILED_TO_HOLD for tested wide target projections: genuine8-row causal verification with wide projections429/433 ZH167/171 fails unchanged98percent language gate; uniform M1 projections around unchanged multirow attention restore430/433 ZH168/171. Default-OFF correct support costs2.262378x normal/3.290367x fixed versus OFF, not a speedup. Exact95f6019/runs/minicpm-dspark-block-parity; this bounds inspected composition, not every role/shape batching or free-running bit identity; MiniCPM5-2B official BF16 DSpark / Apple M4 (2026-10-06) HELD for consumed padded M1 shared-weight vector batching: worker/independent median source gains68.303315/67.845717percent, unchanged430/433 EN262 ZH168 and full1280-output review; runs/minicpm-dspark-batched-m1-projections. Scope and earlier failures retained; see mlx-padded-batch-retains-m1-projection-reduction.
---

**Observed mechanism boundary.** After MLP preparation was hoisted by a
layer-major schedule, the accepted Qwen3.8-27B tip remained 93.67% GPU-busy in
the traced prefill window. Time-bounding the first 1,024 rows by the final
Marlin completion separates them from the 40-row M8 tail. Inside that 1K
region, `w4a16_gemm_m8_bf16_kernel` consumed 2.132598 s over 26,496 launches;
the tail contributed another 0.270617 s that is explicitly outside this recipe.

The reusable idea is selective batching around a causal core. GDN qkv/z and
attention q/k/v projections are row-independent once their input tile exists,
so they can be formed for 64 rows together. Recurrent GDN and causal attention
must still advance in token order. Their output projections can be batched only
after those ordered outputs have been materialized. This is not permission to
batch the whole layer or reorder state transitions.

The profile first established a candidate surface, not a win. A later frozen
screen then reused the real qkv/z/out and q/k/v/o weights: every role passed
the calibrated Marlin threshold, every paired role timing won 9/9, and the
48-GDN/16-attention weighted 16-tile schedule fell from 2.085249 s to 0.190394 s.
After scaling 26,624 nominal launches to the 26,496 observed launches, the
projected recovery is 1.885745 s, 8.91x this target's 0.211586 s admission bar.
A subsequent frozen screen executed the complete layer-1 GDN and layer-3
attention mixers over 1,024 rows. It kept recurrent and causal-attention work in
the incumbent order and batched only the input and output projections. GDN fell
from 46.581 to 16.805 ms (2.77x); attention fell from 50.009 to 20.823 ms
(2.40x), both 9/9. Outputs, convolution/recurrent state, and KV caches all met
cosine at least 0.999 and relative L2 at most 0.005; producer-to-cache copies
were bitwise exact in both arms. The weighted adjusted recovery was 1.886831 s,
8.92x the target's admission bar.

A separately frozen runtime candidate then applied the same boundary to every
layer in the accepted first-1K schedule. One exclusive lease paired the fresh
accepted baseline and candidate: TTFT fell from 4.260324 s to 2.323304 s
(45.47%), end-to-end latency fell 27.39%, TPOT regressed only 0.0087%, and all
five candidate requests exactly matched all five baseline 128-token
trajectories and text. The screen's 1.886831 s projected recovery closely
predicted the observed 1.937020 s TTFT recovery. Peak memory rose 384 MiB while
leaving 4,817 MiB free; cleanup stopped Qwen and released the broker lease.

The calibrated screen therefore closed the representative composition risk,
while only the exact-token paired service gate established the WIN. Attention
output relative L2 0.004372 remained the narrowest screen margin, illustrating
why a numerical component screen must not claim model acceptance. Do not
require bitwise equality across Marlin and M8 intermediates; retain exact
frozen tokens and text plus paired TTFT as runtime acceptance authority.

## Post-WIN bottleneck migration

Re-profile after promotion; the old profile is no longer an optimization map.
On the accepted causal-mixer tip, the first-1K window fell to 1.913766 s and
GPU busy fell from 93.67% to 89.41%. The former 2.132598 s M8 projection
bottleneck disappeared. Ordered GDN recurrence became the largest named causal
kernel at 0.446073 s over 6,144 instances, followed by Marlin projection
execution at 0.429437 s. The current 5% admission floor is 0.116165 s, so GDN
needs a measured 26.0% reduction before it can justify another runtime task.

This is the reusable stopping rule: successful batching changes both the
bottleneck and the bar. Do not keep widening the same scheduling change after
promotion. Re-measure the accepted tip, preserve the ordered state boundary,
and admit only a concrete mechanism above the new end-to-end floor. Here that
mechanism is a probe-only question—whether the M8 recurrent kernel can keep
FP32 state on chip across its eight ordered steps—not a claim that generic
fusion or fewer launches will win.

The recipe was reused again after that recurrent-state WIN moved the
bottleneck. A new accepted-tip profile identified 49,152 serial BF16 a/b GEMVs
over 6,144 GDN tiles. Replacing each eight-row group with one existing M8 GEMM
reduced the real projection from 40.256910 to 9.497180 us (4.2412x, 9/9) and
projected 0.188988 s recovery against the new 0.100107 s bar. The complete GDN
screen passed despite 329/768 non-bit-exact projection values; minimum cosine
was 0.999996206 and worst relative L2 0.002755951.

A separate exact-token runtime gate then changed TTFT from 2.036059 to
1.850118 s (-9.13%), E2E by -3.77%, and TPOT by +0.11%, with byte-identical
canonical records across 5/5 requests in both arms. Its 0.185941 s observed
TTFT recovery realized 98.39% of the operator screen's 0.188988 s projection.
This closes the transfer loop: a recipe extracted from an earlier episode can
nominate a new candidate after the bottleneck shifts, but the new instance
still earns acceptance only through its own paired model gate.

## Batch-width boundary

Batching is not monotonic when one thread owns one accumulator per token.  A
later accepted-tip trace isolated 0.269947563 s of exact direct W4 M8 work over
the 40-row tail.  A probe reused each streamed weight across all 40 rows while
preserving every per-row FMA, warp reduction, and BF16 write.  All nine real
weighted roles were bitwise equal, but registers rose from 45 at M8 to 148 at
M40.  The weighted schedule changed from 269446.021 to 627246.656 us: M40 lost
all nine pairs and projected the family to 0.628414201 s rather than the
0.195563141 s admission ceiling.  Only the narrow 1024-output attention K/V
roles improved, and their contribution was too small to matter.

The defensible conclusion is not that weight reuse is exhausted.  It is that
batch width must be selected jointly with output width and compiled resource
usage.  STACK0/LOCAL0 only proves the intended on-chip construction exists;
it does not prove enough resident parallelism remains.  Screen at least one
lower-register width and aggregate real role weights before changing runtime
dispatch.

That lower-register control was M16.  Two M16 calls plus one M8 call covered
the same 40 rows at REG54/STACK0/LOCAL0, versus REG45 for M8.  Despite avoiding
the M40 cliff, the nine-role weighted schedule changed from 270604.859 to
272740.523 us: 1/9 aggregate wins, 0.1934% CV, and a 0.7892% regression.  GDN-z
and attention K/V improved individually, but an oracle policy selecting only
those roles can recover at most 0.003150155 s, 4.23% of the current 5% TTFT
floor.  M40 plus M16 therefore close this direct accumulator-width direction
for the registered tail while leaving the broader batching recipe intact.

## Enclosing full-prompt composition

The direct-width STOPs did not forbid changing the enclosing schedule.  A
separate M64 tail call would repeat preparation and is ineligible, but extending
the same layer-major schedule to 1,064 rows prepares once in both arms.  On one
real GDN and one real attention layer, the padded seventeenth-call composition
kept state order, passed minimum cosine 0.9999969573 and worst relative L2
0.0024669530, and preserved attention producer-to-cache copies bitwise.  The
48/16 weighted median fell from 1.292507 to 1.193706 s, recovering 0.098801 s
with 9/9 wins.  This demonstrates that a rejected kernel-local batch width can
reopen at a higher composition boundary, but it still requires a new runtime
gate rather than inheriting acceptance from either prior WIN.

The all-family runtime made the boundary explicit.  It recovered 0.278366 s
TTFT, yet both deterministic trajectories first differed at token 11.  Thus a
calibrated mixer screen cannot authorize composed mixer-plus-MLP arithmetic.
The role discriminator then isolated the result: MLP-only remained token-wrong
at index 11, while mixer-only improved TTFT 7.1999% and reproduced the complete
semantic trajectory byte-for-byte.  Its only full-record mismatch was the
expected top-level `m8_tiles` route counter (5->0).  Keep the old task STOP; a
new gate may re-qualify the executable mixer source only after semantic bytes
and candidate-specific route expectations are independently calibrated with
negative controls.

That calibration is now complete. Accepted self and mixer-only were the two
positives; MLP-only, all-family, a synthetic token change, and an incorrect
route were the four negatives. This admits one new mixer-only runtime gate and
does not reopen either token-divergent source.

The fresh five-repeat gate completed the transfer: mixer-only improved TTFT
6.6082%, E2E 2.4489%, and TPOT 0.1079%, with 5/5 functionality, 3,881 MiB free,
and six semantic/provenance records PASS. The screen-to-runtime estimate differed
by only 0.592 percentage points.

The same role-scoped policy then separated MLP gate/up from down. Gate/up-only
recovered 0.112573676 s and screened -8.1395% TTFT with exact semantic records;
down remained on M8 because its 0.062739712 s projection was below the new 5%
floor. This avoids inheriting the token-wrong MLP-all result.

Its five-repeat runtime gate confirmed -8.2482% TTFT with 6/6 exact semantic/
provenance records and 5/5 functionality, promoting only gate/up while keeping
down on the accepted arithmetic.

## Procedure

The M4 transfer was subsequently tested with a different consumed geometry,
preserving the earlier wide-projection failure. Owned K+1 vector rows kept M1
GEMV reductions in a genuine eight-row causal consumer; attention/state order
stayed fixed. MiniCPM5-2B official BF16 DSpark independently HELD this narrower
method with worker/independent five-pair gains68.303315/67.845717percent and
all quality/state/1280 output reviews. Source a84f8e94 has the exact b98f0229
runtime. See [mlx-padded-batch-retains-m1-projection-reduction](mlx-padded-batch-retains-m1-projection-reduction.md)
and runs/minicpm-dspark-batched-m1-projections. The old429/433 ZH167/171 result
is neither erased nor evidence that every row-batching geometry fails.

1. Split each mixer into token-independent projections and token-ordered state
   operations; reject any projection whose input is not available for the tile.
2. On one real GDN layer and one real attention layer, prepare and execute the
   existing large-M kernel for the independent projections only.
3. Keep recurrent/KV updates in the accepted order, then batch any output
   projection only after all ordered outputs exist.
4. Compare complete layer outputs under the calibrated numerical screen, keep
   copy/state invariants bitwise where applicable, and time preparation plus
   execution—not GEMM execution alone.
5. Extrapolate from measured role counts and admit runtime work only when the
   projected reduction clears the current end-to-end bar without a second
   resident layout or persistent scratch; accept each transferred instance
   only after its own exact frozen-trajectory and paired end-to-end gate.
6. For direct-dequant kernels with per-token accumulator vectors, compile and
   time batch widths separately; record registers, stack/local memory, output
   width, and a role-weighted projection instead of assuming larger M is safer.
7. Treat semantic output and execution provenance as separate owned records:
   exact-match the former and compare the latter with candidate-specific values
   fixed before execution; do not delete a mismatching counter after the run.
