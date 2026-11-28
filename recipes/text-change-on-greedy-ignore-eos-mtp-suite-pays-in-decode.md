---
id: text-change-on-greedy-ignore-eos-mtp-suite-pays-in-decode
op: campaign.method
technique: numerics-class-selection
bottleneck: numerics-acceptance
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: fixed 3-prompt greedy suite (e1k/e10k/e100k x o1024/o8192), ignore_eos, MTP on (DSpark depth 2); text-changing (non-bit-exact) changes to prefill or to the verify
verdict: ANTI
effect: a faithful sliding-window prefill kernel (2.39-2.54x op, error <= 1.00x the stock kernel's vs FP32, paired e100k TTFT -6.7 %) changed all three greedy texts within 7-18 tokens; tokens per cycle -5.4 / -10.2 / -4.2 %, o8192 TPOT +6.3 / +10.8 / +4.3 %, the e1k/o8192 text looped after its answer and tripped the garble check; projected suite +12.1 s against a -3.6 s TTFT gain. Earlier a non-exact MTP verify (suite 526.50 s, -12.6 %) was REJECTED for 3 garbled e1k/o8192 requests
evidence: independent: native judge full trial 22 REJECTED (3 garbled, e1k/o8192 in all repeats) with diagnosis in runs/native-mtp-verify-envelope-a/RESULT.md (t2/garble-diag.json). Local only (same engine path as the judge, no trial spent): rung B paired, identity, control and garble runs in runs/native-prefill-sliding-attention-a/RESULT.md (r3/paired-ab-all.json, r3/control.json, r3/garble.json); EXPERIENCE.md 2026-11-26 native-prefill-sliding-attention-a STOP
source: runs/native-prefill-sliding-attention-a (rung B withdrawn, HEAD == base 8b5661da); runs/native-mtp-verify-envelope-a (MTP default reverted OFF in bad939a0)
date: 2026-11-26
model-scope: any speculative or acceptance-sensitive decoder judged on a small fixed greedy prompt set with long ignore_eos outputs and a garble/degeneration filter
preconditions: the change is not bit-identical on the path that produces the sampled tokens; the suite is greedy over a few fixed prompts; decode cost depends on draft acceptance of the produced text; outputs run past the natural end of the answer (ignore_eos); admission rejects garbled output
failure-modes: reading a TTFT-only paired win as a suite win; treating a TPOT content allowance as calibrated without a null distribution of text perturbations; reading the garble flag as a kernel defect (the o1024 prefix was clean; the loop started after the answer ended); screening a non-identical speculative path on 128/256-token identity tables or a 1024-token fast tier; taking the base texts' acceptance as a fair centre; taking fast degenerate text as a speed win
---

## Mechanism

On a greedy MTP suite a cell's decode time is cycles x cycle cost. The number
of cycles depends on how well the draft predicts this particular text. Any
change that is not bit-exact flips the first near-tie and replaces the rest of
the text. A 1-ulp faithful prefill change did that within 7-18 tokens.

The new text's acceptance is a draw from the content distribution. The base
text is not a random draw: it survived earlier rounds whose rules rejected TPOT
regressions. Two independent text changes (the candidate and a half-precision
variant of the same kernel) both landed below the base on all three prompts,
6/6 (control -2.9 / -4.6 / -1.1 % tokens per cycle). That fits a
selection-favoured base, though three prompts cannot rule out chance.

ignore_eos amplifies this. Outputs run 8192 tokens, far past most answers:
- The non-exact verify left the MTP-off path at a near-tie (position 29, gap
  0.062), ended its answer at token 2234, then at a flat post-end choice
  (gap 0.82) picked `<|endoftext|>` and drifted into an unrelated document and
  a repeated directory tree (alpha-word fraction 0.48, distinct-4gram 0.56).
- The faithful prefill rung's e1k text answered in about 1200 tokens, then
  restarted and copied itself from position 1232 (distinct-4gram 0.341).

The judge admits only with 0 garbled requests, so a content property becomes a
rejection. It is not a state bug: teacher-forced, MTP-off agreed with 8140 of
8188 MTP-on tokens (median disagreement gap 0.073). Degenerate text is also
easy to draft: the garbled e1k/o8192 cell ran TPOT -29.17 % vs trial 19.

## What to do

- Prefer bit-exact changes on such a suite; they cannot move the text. The
  exact verify later ran the same cell with 0 garbled (trial 26).
- Before a judge request for a text-changing change, generate every cell at
  full production length with the switch on and off in one process (about
  9 minutes here). Compare tokens per cycle per cell and run the garble check.
- For long ignore_eos outputs, find where each text first emits an
  end-of-answer token and read what follows. That is where a near-tie turns
  into a rejection.
- A content allowance for text-changing changes needs a null distribution:
  several independent faithful perturbations, with per-cell TPOT and garble
  outcomes against the base. It is the suite owner's call, not a worker's
  (campaigns/inkling2-native-m5ultra/OWNER-DECISION-20261127-integration-rule-v2.md
  kept it unchanged).

## Where it does not hold

- MTP-off or TTFT-dominated workloads: a faster faithful prefill pays there
  (the kernel itself: `nax-banded-sliding-window-prefill-attention`).
- Suites with many prompts, natural EOS or sampling, where acceptance averages
  over content instead of re-drawing a few texts.
- Draft-only changes under an exact verify keep the text fixed; their
  acceptance risk is different (`draft-precision-acceptance-is-content-local`).

## Evidence

Trial 22 (independent) and the prefill rung B runs (local) are in the
frontmatter. Worker drafts:
runs/native-prefill-sliding-attention-a/evidence/recipes/ and
runs/native-mtp-verify-envelope-a/evidence/t2/recipes/ (local run archive,
untracked).

Implementation: none on the lane at dd4cfdf3 (method recipe; the withdrawn rung B kernel is archived as runs/native-prefill-sliding-attention-a/evidence/rungB-e3488149.patch in the local run archive, untracked).
