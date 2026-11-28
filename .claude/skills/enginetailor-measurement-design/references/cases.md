# Incidents behind the rules (2026-10-13/14)

All three ran on 16 GiB Apple silicon with MLX 0.32.3. Numbers come from the
retained receipts; branch names refer to `qhy991/EngineTailor`.

## Clef Flash9B block0, M1 Pro, 12 h (`task/clef-prefill-harness-20261014` history)

- Gate: max_abs ≤ 1e-3 and mean_abs ≤ 1e-4 against a frozen BF16 output of the
  per-call dense MLP path. For |y| ≥ 0.25 one BF16 ULP exceeds 1e-3, so the gate
  was bit-exactness. Every passing candidate had max_abs = 0; the native Q4 MLP
  (one ULP different, 4.4× faster at T=1) was rejected.
- Cells: T = 1/128/512/2048 for a prefill-only classifier whose 542 requests have
  median 853 and maximum 3514 tokens and never decode. Every cell had to be
  significant (intersection-union); T=2048 (~320 ms) could not resolve the
  ~0.1 ms that scheduling changes save.
- Result: six candidates in 12 hours, none admitted; profiling never produced
  shader rows on that host.
- Replacement (`task/clef-prefill-harness-20261014`): quartile cells
  370/756/878/1016 tokens weighted by request count plus a 3514-token guard, real
  token embeddings, FP32 CPU oracle, weighted Wilcoxon. The stock Q4 MLP passed
  quality bitwise-equal yet measured 13.5% slower, a known-answer check of both
  gates. Resampling its A/A blocks with label swaps, 40 blocks give 88% admission at
  a true 2% gain, 59% at 1%, 4% false admission and a 95% calibration-usable rate;
  "every pair faster" gives 0% at every effect.

## Qwen3-TTS Code Predictor MLP, M4, 10 h

- Gate: BF16 bitwise equality with the reference. Stability: all 7 ABBA blocks
  faster for both M=1 and M=2, then again on an identical resubmission. With the
  measured block noise (M=2 SD 5.6%, worst block −14.6%) a true 5% gain was
  admitted about 6% of the time, a true 10% gain about 25%.
- M=1 and M=2 were weighted equally, while each codec frame runs fourteen 1-token
  and one 2-token predictor forwards. Each MLP call was synchronized alone
  (~400 µs) while production evaluates per frame.
- GEMV kernels were 98.8% of sampled shader time; every change to them alters
  accumulation order, so the bit-exact gate excluded the only material headroom.
- Replacement: float64 oracle with a budget anchored to the reference and the
  upstream native-SiLU form, 60 captured real inputs over 5 layers, a 5-layer
  forward per eval, 14:1 cell weights, 40 Wilcoxon blocks. A candidate the old rule
  had rejected was admitted at +0.78% (p = 0.03) while the A/A run gave p = 0.49.

## Qwen-Image 2.1 Q4 block0, M4, 12 h

- Gate: relative RMSE ≤ 1e-3 and max error ≤ 0.02 × RMS against the native BF16
  output. Native's own error against an FP32 oracle on the same weights is
  0.48–0.60% relative RMSE and 0.36–0.62 × RMS max error, so the gate was 5–30×
  tighter than native's distance from the exact math. The one admitted candidate
  had error exactly 0.
- Cells: image tokens 1024/2304 matched the two requested resolutions, but text
  K/V lengths 128/512 were synthetic; the campaign's real prompts give 55 and 60
  text tokens. K/V, hidden states and modulation were random normals.
- Execution mode: production compiles the whole image step
  (`mx.compile(_image_forward)` over all blocks); the task timed eager
  `block.image_forward`. The admitted candidate combined QKV/gate-up packing with
  local `mx.compile` seams; how much of its ~1% survives inside the production
  compile was not measured.
- Statistics were adequate here (A/A SD 0.2–0.8%, power about 85% at 0.75%), but
  author/backend lifecycle failures of a two-author relay consumed most of the
  window: one candidate in 12 hours.

## Qwen3-ASR-1.7B TextMLP, MacBook Air M2, 10 h (2026-10-13)

- The quality gate was sound (98% teacher-forced top-1 per language, corrupt-output
  control, semantic review of complete transcriptions), but the local screen also
  required zero BF16 bit mismatches, so both kernels kept native accumulation order.
- Local A/A screen: 5 ABBA/BAAB quartets of 16 single-layer calls (1.2-1.8 ms each,
  one eval per layer call while production evaluates once per decode step over 28
  layers), statistic = quartet contrast of arm means, pass only if the point estimate
  is within +-3%. Relabelling the retained native/native legs over all 32 balanced
  orders shows a healthy apparatus passes 56% (r08) and 0% (r17, ten calls above 3x
  the median, up to 55.7 ms). Both STOPs were therefore uninformative.
- Complete-request admission (run on 2026-10-12 for two earlier candidates): every
  arm leg a fresh process with one request per case; between-process log-SD per case
  0.15-0.40 and leg geomeans drifting 1.7-3.6 s on the fanless host; A/A also needed
  each of six cases within +-3%. Both A/A series failed two of six case bands; A/B with
  five quartets (df 4) resolves only effects of roughly 5-7%.
- Xcode Shader Timeline was required before source decisions but is unavailable on M2;
  six of eighteen rounds went to trace export and attribution that could not succeed.
- Result: two candidates in 10 hours, both stopped at A/A, no A/B measured.

