---
id: step-reuse-ratio-needs-per-tier-semantic-review
op: e2e.pipeline
technique: scheduling
bottleneck: numerics-acceptance
hardware: Apple M4 (Mac mini, Apple Silicon arm64), MLX 0.32.3, mflux 0.22.0
regime: diffusion image-denoise, batch 1, fresh process, 40 steps, 512x512 + 1024x576, A007 four-case suite (composition-en + poster-zh)
verdict: CONDITIONAL
effect: ratio 0.25 (skip 10/40) kept latency -24.4% process at both resolutions but failed the frozen four-case five-dim review 3/4 - poster-zh-1024x576 artifacts hottest-window 12.74/255 > 8.0 (baseline validated pixel-identical, stock RGB == frozen 7e81a6fd) while global SSIM 0.9975 / PSNR 41.9 dB stayed "fine"; comp-512 passed artifacts at 7.97 (margin 0.03). ratio 0.5 (skip 20/40) kept -47.1% / -48.3% but failed 0/4 (hottest 24.75-116.55). Disposition: owner override (issue #195 comment 6681781739) accepted 0.25 as the runtime default with the poster-1024 artifact recorded as a known limitation and a QWENIMG_STEP_CACHE_RATIO=0 rollback; 0.5 tier stayed stopped and never default
evidence: runs/qwen-image21-round10-step-cache-teacache-20261106/RESULT.md section 5 (eight-cell five-dim table + reasons), evidence/QUALITY_SUMMARY.json (experiment archive); owner visual acceptance of the 0.25-tier 512x512 draw (issue #195 comment 6679331408)
source: Qwen-Image 2.1 step-cache evaluation on Apple M4, historical issue 195
date: 2026-11-06
model-scope: skip/reuse-based diffusion denoise (TeaCache-style step reuse, cached-timestep reuse, step distillation)
preconditions: a calibrated frozen per-case semantic rubric with demonstrated admission power (semantic-five-dim-v1, 8/8 controls); the review bar fixed before measuring; baseline validated pixel-identical to the frozen reference; complete-output review per case; 不确定=不通过; an owner tolerance reference for accepted noise
failure-modes: global metrics (SSIM/PSNR/relerr) pass while a localized hottest-window artifact check fails; near-threshold passes (7.97 vs 8.0) are fragile; a ratio accepted at one (resolution, prompt) can fail another; widening the bar or adding unregistered ladder rungs after seeing the failure turns the gate into a rubber stamp
transfer: pair with step-reuse-skips-transformer-forwards-with-near-linear-latency-gain - price latency per tier, but admit each tier only after its own complete-output semantic review; localize the diff (hottest window + diff-energy concentration), do not trust global similarity alone; re-verified semantic-review-catches-what-numeric-gate-passes from answer meaning to localized image artifacts
---

# A skip tier must pass its own complete-output review, not the tier next to it

Step-reuse latency scales smoothly with the skip share, but quality does not.
On the same 40-step Qwen-Image-2.1 schedule, the frozen `semantic-five-dim-v1`
review (five dimensions per case: text / subject / composition / artifacts /
collapse) returned:

| case | ratio 0.25 | artifacts hottest | ratio 0.5 | artifacts hottest |
| --- | --- | ---: | --- | ---: |
| composition-en 512x512 | PASS | 7.97 (margin 0.03) | FAIL artifacts | 28.51 |
| composition-en 1024x576 | PASS | 5.27 | FAIL artifacts | 27.87 |
| poster-zh 512x512 | PASS | 5.57 | FAIL artifacts | 24.75 |
| poster-zh 1024x576 | FAIL artifacts | 12.74 | FAIL artifacts | 116.55 |

The owner had independently accepted the 0.25-tier 512x512 draw as renoise,
not structure (issue #195 comment 6679331408: max|d| 50/255, mean 0.5/255,
PSNR 45.3, SSIM 0.997, changed 54.2%, d>32 0.02%). The review still convicted
one case at the same tier: on the 1024x576 poster, 85.6% of squared-diff energy
sits in the top 1% of pixels and one 32x32 window averages 12.74/255, while
SSIM (0.9975), PSNR (41.9 dB), OCR text, subject feature print and foreground
IoU all look unchanged. A localized artifact hides from global similarity.

The bar was not guessed: `semantic-five-dim-v1` was calibrated on eight
controls before measuring (A/A, +/-1 LSB and mild blur sigma 0.4 pass; a 1-px
shift, blur sigma 1, JPEG q70, 2x downsample and a poster-vs-composition
negative control all fail; the 0.25 tier's 12.74 sits between the mild-blur
4.35 and the 1-px-shift 16.31 rows). The 1024x576 baseline was itself
validated after the fact: a fresh stock arm reproduced the frozen reference
RGB exactly (max|d| 0).

## Acceptance rule (per tier, prospective)

1. Fix the ladder and the review bar before measuring; never widen a bar to
   admit a candidate (recalibration is an owner action with fresh separation
   evidence).
2. Require all four A007 cases to pass all five dimensions at the tier under
   review; one failure fails the tier; 不确定 = 不通过.
3. Validate the baseline (stock output pixel-identical to the frozen
   reference) before attributing a failure to the lever.
4. Report global metrics as reference columns only - they are necessary but
   not sufficient; the localized checks carry the admission.
5. A failed tier may be accepted only by an explicit owner override that names
   the failing evidence as a known limitation and ships a rollback switch; the
   worker records the override as an owner decision and never widens the bar or
   recalibrates to admit its own candidate.

## Disposition and reopen trigger

The rubric failed both measured tiers; the owner then overrode the resulting
STOP for 0.25 (issue #195 comment 6681781739): 0.25 is the runtime default,
the poster-1024 artifact is a documented known limitation, and
`QWENIMG_STEP_CACHE_RATIO=0` (or `--step-cache-ratio 0`) rolls back to stock.
0.5 stayed stopped and is never the default (0/4 PASS).  The worker did not
widen the bar or recalibrate - the override is an owner acceptance decision,
recorded as such in RESULT section 5.3 / 10.

For a new (lower) tier, reopen with a separately pre-registered ratio and give
it its own four-case review, AB/BA pairs and before/after timeline - note that
0.25 is also the floor that can reach the round's -23..-29% latency target, so
a lower tier trades the target band for quality headroom.  If the known
artifact becomes a product complaint, the rollback switch is the first action.
