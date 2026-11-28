---
id: ceiling-estimates-expire-when-the-tip-moves
op: campaign.method
technique: search-planning
bottleneck: coverage-accounting
hardware: any
regime: multi-task optimization campaign where merged wins move the primary metric by a large factor while directions are being dispositioned against a fixed profile
verdict: ANTI
effect: On oasis-sm100 two directions were closed on manager arithmetic and BOTH were wrong once measured. The SDPA ceiling was closed as "probably below bar" on a guess about which kernel served which attention site — the guess was backwards (the sm_80 kernel serves the TEMPORAL site at 1.95x its sibling's cost for far less work). The GEMM-substitution ceiling was closed as "faithful ceiling ~0, the incumbent is the tuned sm100 2-CTA nvjet path" — true at the 214.49 ms tip, and false at the 29.53 ms tip, where the T=1 body dispatches to degenerate 24x64 / 64x8 / 64x16 tiles totalling 8.20 ms/frame = 27.9% of the device budget.
evidence: campaigns/oasis-sm100/PLAN.md sections 3a and 7; runs/oasis-incremental-body-kernel-count-floor/evidence/evidence/kernel-profile-graph.json; runs/oasis-sdpa-sm80-legacy-dispatch/RESULT.md section 7; APXInf accepted-tip profiles runs/apxinf-qwen38-27b-rtx4090-gdn-ab-m8-tip-profile/evidence/EXTERNAL-PROFILE-ARTIFACTS.json and runs/apxinf-qwen38-27b-rtx4090-prefill1k-cudagraph-tip-profile/evidence/EXTERNAL-PROFILE-ARTIFACTS.json
source: campaign/oasis-sm100; runs/apxinf-qwen38-27b-rtx4090-gdn-ab-m8-tip-profile/evidence/EXTERNAL-PROFILE-ARTIFACTS.json; runs/apxinf-qwen38-27b-rtx4090-prefill1k-cudagraph-tip-profile/evidence/EXTERNAL-PROFILE-ARTIFACTS.json
date: 2026-08-01
model-scope: any campaign that dispositions search directions against a profile snapshot
preconditions: a campaign closes or skips directions using a headroom estimate derived from a profile; merged wins subsequently move the primary metric by a large factor
failure-modes: the ceiling is expressed as an absolute ms/frame figure and silently compared against a WIN bar that is a PERCENTAGE of a tip that has since shrunk 7x; or the estimate rests on a kernel-to-source-site mapping that the profile does not actually establish
supersedes:
transfer: composes with fixed-contract-vla-megagraph-ladder (measure the boundary, do not assume it) and with attn-backend-gputime-under-graph (measure the incumbent under the production execution mode). This recipe is the accounting-level version of the same rule: an estimate is a hypothesis with a shelf life, not a disposition. Re-verified on flux1-vae-sm100 at the accepted 24.293184 ms compiled tip: fresh attribution replaced the stale eager-era ranking and mapped all 23.461406 ms of production GPU activity. Re-verified repeatedly on APXInf Qwen3.8/RTX4090: after direct M8 a/b batching moved TTFT to 1.850118 s, a fresh trace measured the former 0.163989 s a/b family at 0.026747 s and moved the 5% floor to 0.092506 s before admitting residual-norm batching; after graph capture moved TTFT to 1.587710 s, node tracing measured first-1K gaps at only 0.030105 s and moved the floor to 0.079385 s, closing launch work and admitting exact-M8 attention batching from 0.223016 s of GPU time. Apple M4/MiniCPM5-2B 2026-10-05 HELD as source-bound accounting discipline after local/block/full-step admissions; fresh1603e11f profile bound all9 runtime blobs and real shapes/counters,while changed section barriers and missing physical traffic prevented stock/eager estimates from closing residual/attention/projection headroom. A bandwidth-memory item attached to the terminal profile was relinked to unresolved projection rather than treating a label as measured closure. Evidence runs/minicpm-final-profile and campaigns/minicpm5-m4-agent-18h/measurement-review/FINAL-PROFILE-REVIEW.md; no fixed positive effect floor or numeric roofline transferred.
---

A campaign that lands big wins invalidates its own planning documents. This is
obvious stated plainly and is nonetheless very easy to miss, because the stale
artifact is not the *profile* — everyone knows to re-profile — it is the
**disposition already written into the direction registry**, which nothing
re-opens automatically.

## Two failures on one campaign

**The GEMM ceiling went stale under a moving tip.** At the 214.49 ms/frame tip
the denoiser's GEMM bucket was 41.33 ms/frame over 198 launches/forward, all on
`nvjet_sm100_hsh_128x256_64x6_2x1_2cta` — NVIDIA's tuned 2-CTA path. The
direction was closed `skip_ceiling_below_bar` with a sound-sounding mechanism:
the incumbent is already optimal and any substitute reorders the K-accumulation,
which this feedback rollout has separately measured as fatal.

Three merged wins later the tip was 29.53 ms/frame — and the structure of the
work had changed, not just its size. The context-cache win made 9 of every 10
denoiser calls run at `T=1`, so the GEMMs no longer had 4608 rows; they had 144.
cuBLAS re-dispatched them to *degenerate* tiles:

| tile | ms/frame | launches/fwd |
|---|---:|---:|
| `nvjet_sm100_hsh_24x64_64x16_4x1_v_bz_bias_TNN` | 2.404 | 32 |
| `nvjet_sm100_hsh_64x80_64x16_2x2_2cta_h_bz_bias_TNT` | 1.526 | 32 |
| `nvjet_sm100_hsh_64x8_64x16_4x1_v_bz_bias_TNT` | 1.446 | 32 |
| `nvjet_sm100_hsh_64x48_64x16_2x1_2cta_v_bz_TNT` | 1.420 | 32 |
| `nvjet_sm100_hsh_64x16_64x16_2x1_2cta_v_bz_bias_TNT` | 1.252 | 32 |

**8.20 ms/frame, 27.9% of the budget**, and the largest group runs 5.3x off its
own weight-read roofline (12.58 MB at ~8 TB/s = 1.57 µs, measured 8.3 µs). The
sentence *"the incumbent is the tuned sm100 nvjet path"* had become false, and
the direction it justified was still closed.

**The SDPA ceiling was never sound at all.** It was closed on the reasoning that
the sm_80 kernel probably served the spatial site and was therefore already
efficient per FLOP. Nothing in the repo established the kernel-to-site mapping —
the source audit explicitly could not determine it. Requiring the mapping in the
*next* task's contract cost nothing and reversed the conclusion: sm_80 serves
the temporal site, at 208.2 µs/forward against sm_100's 106.6 µs for the much
larger spatial attention.

## The rule

1. **A ceiling estimate is a hypothesis with an expiry date**, and the date is
   the next merged win that moves the metric non-trivially. Re-derive every
   surviving skip against the new profile before treating the frontier as
   covered.
2. **A percentage WIN bar shrinks with the tip.** A lever worth 2.4 ms is 1.1%
   at 214 ms and 8.2% at 29.5 ms. Directions get *easier* to justify as the
   campaign succeeds; a skip recorded early is the most likely to be wrong late.
3. **Never close a direction on a mapping the evidence does not establish.**
   "Probably the spatial site" is a guess wearing a mechanism's clothes. Push the
   cheap measurement into the next task's contract instead — on this campaign
   that cost one paragraph and overturned the conclusion.
4. When re-opening, record *why the old closure was reasonable at the time*. The
   goal is a registry that shows its own reasoning moving, not one that quietly
   rewrites history.

## The accounting hazard that hides this

The same campaign scored **`memory=72/72` coverage while 21 recipes had never
been tested**, because the coverage gate treats a recipe labelled `relevant` and
bound to a *terminal direction* as closed
(`orchestrate/campaign/coverage.py:60-65`). A stale skip therefore closes not
just its own direction but every recipe hanging off it. The two effects compound:
an expired estimate silently disposes of the evidence that would have refuted it.

A disposition is a measured outcome with a number and an evidence path. A label
is not a disposition.

## Transfer: APXInf Qwen3.8 on RTX 4090

Successive accepted changes moved TTFT from 4.902977 to 4.231712, 2.323304,
2.002130, and 1.850118 s. Each promotion expired both the attribution map and
the absolute 5% bar. The last fresh trace measured the just-removed serial GDN
a/b family at only 0.026747 s versus 0.163989 s before promotion, while fused
residual-add plus RMSNorm became a 0.161278 s family over 16,376 visible calls.
That profile did not merely reorder a chart: source inspection named an
untried row-batching mechanism, and the new 0.092506 s floor became a frozen
33.618 us per-M64-group screen threshold. This is the intended loop:
measure the accepted tip, translate its current percentage bar into an
operator threshold, and expire the threshold again after the next win.

The later graph WIN repeated the same lesson at a different layer. Node-level
tracing showed first-1K gaps had fallen from 0.183949 to 0.030105 s, so another
host-launch task was no longer credible. The current 0.079385 s bar instead
exposed 0.223016 s of attention GPU time and a source-level exact-M8 batching
mechanism. The profile changed both the number and the kind of legal next task.
