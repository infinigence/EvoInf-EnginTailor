# Focused BF16 tied-head review

Reviewed2026-10-02 after independently archived exact-tip qualification.
Actual installed MLX0.31.2 custom Metal API compiled/ran a validated explicit
BF16 copy inruns/m4-final-qualification/evidence/residual.py andresidual.json.
That runtime evidence, rather than the online latest docs version, establishes
API availability. MLX remains pinned68cf2fddd8de5edd8ab3d926391772b2e2cedad8;
MLX-LM remainsed1fca4cef15a824c5f1702c80f70b4cffc8e4dd. No dependency change.

Focused primary retrieval:
https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html
https://github.com/ml-explore/mlx/tree/68cf2fddd8de5edd8ab3d926391772b2e2cedad8
The current0.32.3 docs are advisory; installed0.31.2 observed behavior governs.
A pinned raw gemv.metal URL was unavailable through the fetch tool; this review
does not claim examination of an incumbent shader or its physical traffic.

Admit one bounded installedAPI BF16 full-logits head-GEMV hypothesis at the
actualM1(1,1,1024) consumer and tied(151936,1024)weights. Reuse native selected
as_linear for baseline/fallback and instance ownership; do not invoke W8
installer, quantize, duplicate/release/alter the tied table, fuse argmax,
change sampling/sync or mutate stock classes/site-packages. A row-reduction
Metal implementation may reassociate accumulation; it needs unchanged full
numerical gate, source-bound16-pair semantic review and paired E2E evidence.
Actual complete native/new consumer must first demonstrate useful headroom;
the isolated3.518750ms wall is not an additive recoverable share. No hardware
ceiling or speedup is granted by this admission. Full fallback and cleanup
must preserve every other shape and the input embedding lookup.
