---
id: resident-dense-layer-gain-needs-model-lifetime-bound
op: e2e.pipeline
technique: weight-preparation
bottleneck: memory-capacity
hardware: Apple M4 16GiB, MLX 0.32.3, mflux f0bf9cf
regime: resident Qwen Image block0, BF16 activations, T1024/2304 and text128/512
verdict: CONDITIONAL
effect: fc09 145.35->130.51,147.42->131.99,366.63->328.38,372.43->335.31 ms; all32 transfer produced no candidate image
evidence: docs/research/qwen-image-bf16-layer-m4-20261013/SUMMARY.md; original reports and receipts in the Mini's local run archive; operator observations only, no E2E admission
source: Mini local task commit 5c6e76ab9d5463162c51ab8262c5e895e2527417
date: 2026-10-13
preconditions: prepared weights for every layer fit beside the Q4 tensors activations and VAE, cold setup and peak lifetime measured in the transfer, GEMM M/N multiples of 64 and K a multiple of 32
failure-modes: multiplying a warm resident-layer percentage across 32 layers, 13GiB private weights on a 16GiB host stopping before an image, reporting an incomplete transfer as a kernel failure, treating fc10 as a paired gain over fc09
---

A resident-layer timer excludes one-time private weight preparation. A streaming model can pay and retain that preparation for every layer. Bound this representation's lifetime and total payload before transferring an operator design.

fc09 combines prepared BF16 QKV/gate-up weights, compiled glue and a custom 64x64x32 NT GEMM with FP32 accumulators and BF16 stores. Inputs M/N are tile multiples and K is a multiple of32. Four historical cells reported about9.97%-10.47% reductions, exact observed layer outputs and CPU-independent recomputation of statistical receipts. No fresh independent GPU rerun or isolated component attribution exists.

fc10 adds gated output/down epilogues and reported10.39%-11.29% versus its separately measured native arm. It was not a paired incremental proof over fc09 and was not selected as a superior all-model implementation.

The all32 fc09 transfer prepared13GiB logical private weights on a16GiB M4, besides the original Q4 tensors, activations and VAE. The first candidate stopped at0/40 without an image; the controller lost its exit code during cleanup. Capacity pressure is plausible, OOM is unproven. Four reference images completed, three further candidate cases were unrun. No E2E fidelity, latency or admission exists.

Use block-local or otherwise explicitly bounded preparation when the real workload streams layers. Keep cold/setup costs and peak lifetime in the transfer experiment. Do not multiply a warm resident layer percentage across32 layers or label incomplete transfer a kernel failure.

**catalog: image-fc25-block-scope-weight-lifetime.** fc25 bounds prepared-weight lifetime at block scope: hold the per-request compiled output-block list only inside the upstream `inference_projections` context and clear it before and after; select the streaming path only for 1024/2304 image tokens, use the original image path for unsupported shapes or blocks, and evaluate each block before releasing its temporary decoded arrays. This keeps decoded weights to one block instead of accumulating all layers. The archived snapshot completed both resolutions with exact RGB and no resource-guard failure, unlike the all32 fc09 transfer that prepared 13 GiB on a 16 GiB host and produced no image. The measured fc25 reduction (1.469% small / 6.339% wide, two pairs per size, p >= 0.25) is composition-level and does not isolate preparation lifetime.
