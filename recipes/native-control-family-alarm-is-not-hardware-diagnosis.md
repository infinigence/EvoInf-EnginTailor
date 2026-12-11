---
id: native-control-family-alarm-is-not-hardware-diagnosis
op: campaign.method
technique: measurement-design
bottleneck: statistical-apparatus
hardware: Apple M4 16GiB, MLX 0.32.3, mflux f0bf9cf
regime: resident Qwen Image block0, BF16 activations, T1024/2304 and text128/512
verdict: CONDITIONAL
effect: 800 native calls over20 diagnostic panels; later v5 calibration had one control alarm, no candidate admission
evidence: docs/research/qwen-image-bf16-layer-m4-20261013/SUMMARY.md; original reports and receipts in the Mini's local run archive; operator observations only, no E2E admission
source: Mini local task commit 5c6e76ab9d5463162c51ab8262c5e895e2527417
date: 2026-10-13
preconditions: protocol frozen before data, alarm rate computed over the full family of directions and panels, every sample kept including failed native controls, randomized ABBA/BAAB block order
failure-modes: reading a native/native contrast as hardware instability, retrying or deleting samples until a control passes, replacing a missing cell's timing with earlier cells, using a later calibration to rescue earlier decisions
---

Checking both directions at0.05 gives an ideal per-panel alarm probability near0.10. Four independent panels have an any-panel probability near0.3428. These assumptions are illustrative; correlated runtime data need their own analysis. A statistically significant native/native contrast alone cannot diagnose hardware instability.

The bounded800-call diagnostic found alarms even with the same callable, early output release and20 warmups. Timing moved together across both arms. Eight randomized-order blocks had no alarms in that run, but schedule and hardware state were confounded. No isolated DVFS, cache, thermal or scheduler cause was established.

A prospective v5 used randomized ABBA/BAAB four-call blocks and an eight-direction Bonferroni0.00625 control family. Its one initial calibration still alarmed at t2304/text128, p0.0048828125. That calibration was unusable and did not rescue historical fc03-fc10 decisions. fc01/fc02/fc07/fc08/fc11/fc12 failures remain failed; missing fourth-cell timing cannot be replaced by earlier cells.

Freeze new protocols before data, save all samples including failed native controls, avoid retry-until-pass or post-hoc sample deletion, and use exact represented-time sign comparisons with ties retained. Operator correctness, timing controls, component diagnosis and E2E admission are separate facts.
