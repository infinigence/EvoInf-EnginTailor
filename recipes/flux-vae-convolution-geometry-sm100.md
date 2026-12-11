---
id: flux-vae-convolution-geometry-sm100
op: convolution.fprop
technique: kernel-substitution
bottleneck: dispatch-fallback
hardware: sm_100 (SM100)
regime: decode, B1, fixed BF16 128x128 latent to 1024x1024 RGB
verdict: ANTI
effect: four paired AB/BA cuDNN Frontend cells all reported the incumbent SM100 s64 named kernel entry point; optimistic geometry-only over-credit projects 3.008544 -> 3.004207 ms (0.004337 ms saved), and even adding the full 0.350786 ms disjoint prepack/launch envelope reaches only 0.355123 ms (1.861% e2e, 37.23% of the 0.953934 ms bar)
evidence: faithful gate/control PASS; runs/flux1-vae-sm100-conv-geometry-currenttip-bakeoff/RESULT.md and runs/flux1-vae-sm100-conv-geometry-currenttip-bakeoff/evidence/evidence/{cudnn-conv-bakeoff.json,candidate-projection.json,nsys/EXTERNAL_ARTIFACTS.md}
source: runs/flux1-vae-sm100-conv-geometry-currenttip-bakeoff
date: 2026-08-04
model-scope: diffusion-VAE with fixed-shape BF16 decoder convolutions
preconditions: incumbent exact class already dispatches the cuDNN SM100 s64 weight-stationary entry point, frontend plan cells report that same named entry point, recurring layout/setup costs are measured separately, no source-visible alternative proves a different physical implementation or instruction path
failure-modes: treating different plan knobs as proof of a different physical implementation or gain; inferring an identical launch schedule from a dynamic-CGA binary name alone; crediting a perfect-deletion convolution ceiling as achieved gain; adding overlapping CUDA API and GPU-active intervals; counting fused residual/upsample/normalization work as removable layout; writing a generic CUTLASS wrapper without a distinct tile/cluster/tail mechanism
---

# Frontend plan knobs do not prove a distinct physical SM100 convolution implementation

At the fixed FLUX VAE decoder contract, the thirteen task-cited current-tip
K3 3x3 leaves use cuDNN's one-SM
`cutlass3x_sm100_tensorop_s64x256x16_conv3d_fprop_weight_stationary...`
family. The two repeated highest-ceiling raw geometry buckets are five
`256->256 @ 512x512` calls (1.478963 ms/decode) and five
`128->128 @ 1024x1024` calls (1.529581 ms/decode). Each bucket splits into
two exact output-seam classes (two next-normalization and three residual
members).

Raw cuDNN Frontend 1.26.0 heuristics enumerated 44 plans for each exact
real-tensor representative contract. The bounded bakeoff timed two plan
configurations per geometry. Engine 75 exposed different knob objects,
including different CGA-N values, but all four cells reported the same named
incumbent s64 kernel entry point with zero workspace, zero auxiliary allocation,
and bit-identical output. Six-sample, order-balanced AB/BA medians gave best
cells of `0.327456 -> 0.326528 ms` and `0.336304 -> 0.336272 ms`.
Correctness was proven only on one residual-seam representative per geometry;
applying those ratios to all ten geometry-matching production sites is an
intentional optimistic over-credit and projects only `3.008544 -> 3.004207
ms`, a `0.004337 ms` saving.

## Mechanism

Vendor plan enumeration is a capability surface, not proof of a new physical
implementation. Several plan/knob descriptions can report one named runtime
entry point, while that dynamic-CGA entry may still receive different runtime
launch scheduling. Therefore neither different knob objects nor a shared
kernel name alone establishes a distinct schedule or a gain. Record the actual
launch metadata and use paired runtime plus a disjoint production projection as
the authority before source integration or NCU. Here, all four cells reported
the same named entry point and none produced a qualifying measured projection.

The generated wrapper also repacks every immutable 3x3 OIHW weight into the
channels-last call layout on every decode. Those 33 pure reorder launches move
92.116 MiB of BF16 payload and consume 0.114234 ms GPU-active per decode. A
fixed inference engine could cache them using tensor identity, metadata, and
version guards, at about 96.6 MB extra resident storage. Even granting perfect
deletion with zero recurring setup, however, the saving is only 0.599% e2e; it
cannot rescue a plan portfolio whose acceptance bar is 0.953934 ms or 1 ms.

## Reuse sequence

1. Recover every live source leaf from a production trace. Group calls only
   when shapes, strides, storage offsets, attributes, dtype, weight layout,
   epilogue, and output seam all match.
2. Time raw frontend plans on frozen real tensors after warming construction,
   allocator first touch, and reusable preparation. Record engine/knobs,
   workspace, exact output error, kernel count, physical kernel name, and
   runtime launch grid/cluster metadata; do not infer a schedule from a
   dynamic-CGA name.
3. Project measured ratios only over disjoint matching sites. Keep bias,
   residual, normalization, upsample, and padding helpers outside the credit
   unless the candidate actually deletes them.
4. Measure recurrent layout preparation separately. An immutable prepack is a
   valid auxiliary lever only with fail-closed identity/version/device guards,
   preserved oracle weights, and its full resident-memory lifecycle reported.
5. Stop before integration when the most optimistic non-overlapping projection
   misses the e2e bar. NCU is reserved for a candidate that first qualifies.

## Boundary and reopen trigger

This ANTI applies when frontend cells report the same named entry point as the
incumbent and paired measurement does not project the bar. It does not claim
that equal binary names force equal dynamic launch schedules, or that cuDNN
Frontend or CUTLASS cannot improve convolution. Reopen when measured runtime
launch metadata and exact-class timing establish a qualifying schedule, when a
library/framework revision emits a different kernel identity, or when a
source-visible CUTLASS/CuTe implementation names a concrete tile, cluster,
tail, or epilogue mechanism, proves a different PTX/SASS path, and its
exact-class measurement conservatively projects at least the current e2e bar
after all recurring preparation and seam costs.
