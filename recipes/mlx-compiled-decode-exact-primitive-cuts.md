---
id: mlx-compiled-decode-exact-primitive-cuts
op: e2e.pipeline
technique: graph-simplification
bottleneck: launch-bound
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: single-token decode, B = 1, per-visit mx.compile envelopes (48 layer visits per step); host-encode-bound step (mx.async_eval encode 16.25 ms = 86.5% of an 18.78 ms e1k step)
verdict: WIN
effect: Local (paired, in-process): kernel-launching primitives per decode step 4296 -> 3197 (-25.6%), async_eval encode 16.25 -> 15.01 ms, paired TPOT +7.37% e1k / +4.65% e100k (5/5 pairs each), full-vocab logits bit-equal. Independent: native judge trial 17 ADMITTED 636.95 -> 601.31 s (-5.60%), every cell TPOT -4.4..-8.6% and TTFT faster. A follow-up round removed 280 more primitives exactly (3197 -> 2917): encode -0.28 ms but build +0.2 ms, paired TPOT +0.93% / +1.08%, judge trial 18 600.97 s (-0.06%, inside noise) -> STOP, not integrated
evidence: runs/native-decode-primitive-cut-a/RESULT.md (census per class and call site, 24-step full-vocab logit bit-equality, token identity 5/5 cases, paired AB BA AB BA AB, trial 17); runs/native-decode-residual-cut-a/RESULT.md (trial 18, slices-vs-split build cost, small strided Sum order test); local drafts runs/native-decode-primitive-cut-a/evidence/recipes/mlx-compiled-decode-exact-primitive-cuts.md and runs/native-decode-residual-cut-a/evidence/recipes/mlx-small-strided-sum-sequential-unroll.md (local run archive, untracked)
source: runs/native-decode-primitive-cut-a (candidate 3f71add3, lane integration 7a64f9e3 on campaign/inkling2-native-m5ultra); residual note from runs/native-decode-residual-cut-a (candidate 347720db, archived STOP, not integrated)
date: 2026-11-24
model-scope: any MLX decode built from compiled per-layer envelopes; measured on a hybrid MoE with short causal convs
preconditions: the decode step is host-encode-bound (measure the build / async_eval / wait split first); each cut is value-preserving by construction and checked bit-equal on full logits; every cut site is seen in an mx.export_to_dot census of the real step
failure-modes: forecasting at the step-average primitive price (3.8 us here) instead of the measured ~1.1 us; re-expressions that add view primitives (per-index slices) move the cost into graph build; MLX CSE folds recompute-instead-of-share tricks back and can add an AsType; a compiled region that returns an updated in-place buffer is exposed to output donation (keep the KV publish eager); constants created inside a trace that are not leaves replay every step; a memo that outlives its step
---

## Mechanism

On MLX, `mx.async_eval` encodes every kernel-launching primitive on the host.
When that encode is the critical path, each primitive costs host time even if
its kernel is tiny. Many primitives in a compiled decode step are not math:
casts, concatenates, copies, index ranges. Some can go without changing a
single value. Four exact classes removed 1099 here:

1. **Conv windows as row tuples (-560).** A K-tap causal conv at length 1 built
   `concat([state, x.astype(f32)])` and then copied the next state with
   `[:, -3:] * 1.0`. Keep the state as a tuple of K-1 `[B,1,C]` rows instead.
   The products and their order are the same, the cast fuses into the conv
   kernel, and the next state is `(*state[1:], xf)`. Convert to and from the
   array form at the prefill/verify boundary.
2. **Leaf constants (-159).** `gather_qmm` without `lhs_indices` builds an
   `arange` on every call. Pass the identical indices as a leaf built from a
   Python list. Memoize position-only values per step; clear the memo at each forward.
3. **Weight-promotion casts (-232).** A BF16 weight against an FP32 activation
   inserts an AsType on every replay. A once-made FP32 copy is exact.
4. **One norm over rows you stack anyway (-148).** `rms_norm` is per row, so
   `rms_norm(stack(rows))` equals `stack(rms_norm(r))` bit for bit.

## What to do

1. Split the step into Python build, `async_eval` encode and wait. Continue only if encode dominates.
2. Census one warm mid-decode step with `mx.export_to_dot`; rank non-view primitives by call site.
3. Put each class behind its own kill switch; check full-logit bit-equality and token identity.
4. Forecast from the per-arm `async_eval` delta, confirm with paired AB/BA in one process.
5. Re-measure the whole host step (build + encode) after each cut.

## Where it does not hold (the residual round)

The next round cut a cached FP32 norm weight, a stack replaced by a view, and
two small top-k sums unrolled into sequential adds so they fuse. Encode fell
0.28 ms (about 1.0 us per primitive), but build rose about 0.2 ms. With
per-index slices the round added 1188 view primitives and +0.27 ms of build, so
the step did not move. One `mx.split` per operand cut the extra views to 132;
build still rose. The judge saw -0.06%, inside its 1% noise. The cheap
primitives were gone; the rest were math or reference rounding points. The
cached norm weight alone (-112 AsType) gave no resolvable encode change.

Once a step becomes GPU-bound, the price of a removed primitive changes again:
see `dispatch-removal-pays-only-on-the-critical-path`.

## Evidence

- Census 4296 -> 3197: AsType 956 -> 501, Concatenate 292 -> 80, Arange 104 -> 1,
  RMSNorm 397 -> 309; math primitives (617) unchanged. Build 2.49 -> 2.42 ms.
- Encode fell 1.24 ms for 1099 primitives, about 1.13 us each.
- Trial 17 ADMITTED (WIN); trial 18 ADMITTED but STOP.

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/model_impl.py _static_conv_rows, _dynamic_conv_rows, _pc_f32, set_primitive_cuts (campaign lane; add code: after promotion to main).
