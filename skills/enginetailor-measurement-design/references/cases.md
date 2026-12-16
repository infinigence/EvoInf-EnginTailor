# Incidents behind the rules (2026-10-13/14)

All three ran on 16 GiB Apple silicon with MLX 0.32.3. Numbers come from the
retained receipts; branch names refer to the historical EngineTailor checkouts.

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


## Qwen3-0.6B GPU/ANE prefill wavefront, M4 mini 16 GB (2026-11-03)

One bench run (14 blocks, ~1.5 h) and the band-edge probe window before it were
spent on a candidate that the apparatus could not report on. Two independent
defects, each invisible to the judge.

- **Probe baseline was not the rollback path.** The band-edge probe
  (`wf_probe_dense.py`) timed its baseline through `prefill_logits(ids,
  chunk_size=4096)` while its wavefront arm ran one full-length call. The
  installed lever forces that same full-length call for every band-length
  prompt, so the probe's `+12.19%` priced a schedule change while silently
  excluding the prefill-shape change that ships with it. Measured on the mini:
  one full-length 16384-row call costs 15570-15827 ms against the chunked
  path's 13729-13769 ms, with MLX peak 8.31 GB against 3.59 GB, and that arm
  pages almost nothing (0-76 MB). Over 70% of the installed lever's slowdown
  was in the baseline mismatch, not in the ANE lane.
- **The candidate's own footprint read as `environment_unusable`.** The
  installed path paged 1.3-2.6 GB per request against a 1024 MB per-block
  tolerance, so `rank_stats.contaminated` (arm-blind by design) voided all 14
  blocks. The verdict named the host; 13 earlier `bench-context` runs on the
  same host at the same tiers had a per-block swap-out median of 0 MB, and the
  wavefront run carried the *lowest* peak load average of the fourteen.
- **Granularity was not the cause, and a sweep proved it cheaply.** K=2/PAD8192,
  K=4/PAD4096 and K=8/PAD2048 all reported MLX peak 7.840759288519621 GB,
  identical to 16 significant digits, so the peak was not a function of chunk
  size. The excess was one term: Qwen3-0.6B ties embeddings over a 151936 vocab,
  and the wavefront applied the head to all 16384 rows
  (16384 x 151936 x 2 B = 4.64 GiB) where the chunked path never keeps a
  full-sequence logits tensor. Slicing the last hidden row *before* the vocab
  projection brought MLX peak to 3.438 GB, swap-out to 0, and prefill to
  12226/12573 ms — faster than the rollback path it was losing to, same first
  token. Receipts: `runs/wavefront-ship-gate-m4/evidence/` on the M4 mini
  (`wavefront-footprint-attribution.json` and the `wf_decompose` / `wf_grain` /
  `wf_head` arm logs).
- The lesson that generalizes: peak memory was a 12 GiB kill switch, never a
  reported per-case metric, so a 2.2x regression in it produced no verdict
  reason at all.
