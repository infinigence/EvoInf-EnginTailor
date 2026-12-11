---
id: m1-row4-packed-projection-with-fused-swiglu
op: gemm.projection
technique: op-fusion
bottleneck: memory-bandwidth
hardware: Apple M4, MLX
regime: decode, batch=1, M=1
verdict: CONDITIONAL
effect: cumulative +11.8% per frame operator on the qwen3-tts Predictor (hidden 1024 / intermediate 3072, five MLP sites); final 8-utterance trial byte-exact with +1.66% suite gain (one-sided p 0.013, 12/12 swap-clean A/T/B blocks)
evidence: experiments/qwen3_tts_m4_e2e/kernel_944fd18d.py; enginetailor/models/qwen3_tts/mlx/kernels.py; no registered full-TTS quality gate exists, so this stays CONDITIONAL
source: experiments/qwen3_tts_m4_e2e/kernel_944fd18d.py; enginetailor/models/qwen3_tts/mlx/kernels.py
date: 2026-10-22
preconditions: M=1 decode GEMV regime; projection weights packable as four contiguous output rows per K chunk; fused SwiGLU epilogue consumable by the same GEMV; prepared packing called through mx.compile; rejected variants on the same campaign (unrolls, row8, M=2 packs, simd_sum) must not be re-tried blindly
code: experiments/qwen3_tts_m4_e2e/kernel_944fd18d.py:_run_prepared_m1,prepare_benchmark; enginetailor/models/qwen3_tts/mlx/kernels.py:install_944
---

**catalog: tts-predictor-row4-packed-m1.** At M=1 on Apple MLX, pack projection weights so four output rows are contiguous per K chunk (reshape 4, transpose, concatenate gate|up), run one simdgroup per four rows with an explicit lane reduction, fuse SwiGLU into the gate/up GEMV, and call the prepared packing through mx.compile. On the qwen3-tts Predictor (hidden 1024 / intermediate 3072, five MLP sites) this is the k944 frontier: cumulative +11.8% per frame operator, and the final 8-utterance trial was byte-exact with +1.66% suite gain (one-sided p 0.013, 12/12 swap-clean A/T/B blocks). No registered full-TTS quality gate exists, so this stays CONDITIONAL; do not infer whole-model default/admission. Rejected variants on the same campaign: unrolls, row8, M=2 packs, simd_sum.
