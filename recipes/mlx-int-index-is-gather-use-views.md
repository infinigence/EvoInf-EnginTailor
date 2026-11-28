---
id: mlx-int-index-is-gather-use-views
op: indexing
technique: copy-elision
bottleneck: launch-bound
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: single-token decode and exact MTP verify (L = 3 rows), B = 1, inside mx.compile envelopes; dispatch-bound verify cycle
verdict: WIN
effect: Local (paired, in-process): 181 Gather copies per verify cycle removed at four sites, exact depth-2 verify 2844 -> 2663 primitives, paired e1k TPOT 12.00 -> 11.78 ms (+1.92% median, 5/5), 0.43 ms per cycle = 2.38 us per removed dispatch, e100k TPOT +1.27% (5/5). Independent: bundled with three other exact rungs in native judge trial 45 ADMITTED 398.11 -> 360.95 s (-9.33%, WIN); not judged alone
evidence: runs/native-verify-glue-fusion-exact-a/RESULT.md (rung R1 RUNTIME_G_VIEWS; logits, taps, KV rows and conv state array_equal over 26 verify cycles and 36 decode steps; MTP-off tokens identical x128; trial 45); local draft runs/native-verify-glue-fusion-exact-a/evidence/r1/recipes/mlx-int-index-is-gather-use-views.md (local run archive, untracked)
source: runs/native-verify-glue-fusion-exact-a (rung commit 4ffe1c05, candidate 76b1accb, lane integration a0d621d8 on campaign/inkling2-native-m5ultra-stage3)
date: 2026-11-25
model-scope: any
preconditions: the index is a static Python int, not an index array; the consumer accepts the view (same dtype; a leading-axis slice of a contiguous array is itself contiguous); the path is dispatch-bound, so one copy kernel's launch is a real cost
failure-modes: data-dependent indices (expert scales, routing, a relative-bias window) are real gathers and must stay; a consumer that requires row-contiguous input copies a strided view anyway, so the copy only moves; where the copies are off the critical path or kernels dominate, the gain can vanish; many per-index slices add view primitives that cost host build time; another MLX version may lower indexing differently, so re-probe
---

## Mechanism

In MLX 0.32.4, integer indexing on a leading axis lowers to a `Gather`
primitive, even inside `mx.compile`. That covers `x[0]`, `w[lag]` and
tuple-unpacking an array (`a, b, c = arr`). Each use launches one
`gather_front` copy kernel.

The equivalent `x[i:i+1].squeeze(0)` (or `x.squeeze(0)` when that axis has
size 1) is Slice + Squeeze: a view, with no kernel. The consumer reads the
same values, so outputs are bit-identical by construction.

The cost is easy to miss because the source looks like plain indexing. It only
shows up in a primitive census.

## What to do

1. Census the hot step with `mx.export_to_dot`; count `Gather` labels per call site.
2. Probe a suspect expression cheaply on CPU: `mx.export_to_dot(path, x[0])`
   shows `Gather, Squeeze`; the slice form shows only views.
3. Replace static integer indices with slice + squeeze. For array unpacking use
   per-slot slices, or one `mx.split` if build time matters.
4. Keep the change behind a kill switch. Check array_equal and the census
   delta, then run paired timing in one process.

## Where it does not hold

- Index arrays are real gathers.
- If the consumer would copy the view to make it contiguous, nothing is saved.
- If the copies run beside other work that stays on the critical path, removing
  them saves little (`dispatch-removal-pays-only-on-the-critical-path`).
- On a host-build-bound step, many slice views add build time
  (`mlx-compiled-decode-exact-primitive-cuts`, residual round).

## Evidence

Inkling-2-Mini exact depth-2 verify, base e90c4137. The four sites:

- `x[0]` feeding custom multi-row GEMVs (o_proj per visit, the sliding in_proj,
  the full-layer q/k/v projections, lm_head);
- the full layers' static conv taps `sw[lag]` (8 per full visit);
- the `xq, xk, xv = mixed3` unpack on looped full visits;
- the MLP message mix `[0]`.

181 Gathers -> 0 per cycle. Logits, taps, KV rows and conv state array_equal
over 26 verify cycles and 36 decode steps; MTP-off tokens identical x128.
Paired AB BA AB BA AB: e1k TPOT 5/5 positive, e1k TTFT within 0.5%. The
rung's saving, 2.38 us per removed dispatch, matched the 2.4-2.6 us per
dispatch the same task measured by injecting identity kernels into the real
cycle. The full judge trial measured all four rungs of the task together.

Implementation: dd4cfdf3:enginetailor/models/inkling2/vendor/model_impl.py RUNTIME_G_VIEWS, set_glue_views (campaign lane; add code: after promotion to main).
