---
id: draft-precision-acceptance-is-content-local
op: decode.speculative-draft
technique: draft-only-precision
bottleneck: acceptance-rate
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: decode, B=1, greedy, DSpark depth 2 with an exact verify; draft layers q8 as loaded vs BF16 / q4; 256-token paired windows vs full-length e1k/e10k/e100k x o1024/o8192
verdict: ANTI
effect: BF16 draft layers passed the 256-token paired rule (e1k TPOT/256 +0.75 %, 5/5) on +1.5 % tokens per cycle in that window (1.832 -> 1.859), but at full length tokens per cycle moved -0.18..+0.35 % per cell while the cost stayed +0.11 ms (e1k) / +0.19 ms (e100k) per cycle; both full judge trials put every cell TPOT +0.50..+1.05 % above R. q4 layers saved 0.08 ms per cycle and cost acceptance (paired e1k -1.59 %, 0/5)
evidence: native judge full trials 56 (322.76 s) and 57 (323.04 s) ADMITTED but above R = trial 54 (320.57 s), TPOT worse in 18/18 records each, texts identical, integration rule failed -> STOP; local R0, R1 and identity numbers in runs/native-mtp-draft-cost-b/RESULT.md (r0/price.json, r1/summary.json, identity/summary.md, r2/glue/paired-ab.json)
source: runs/native-mtp-draft-cost-b (STOP, not integrated; candidate fc3693d1)
date: 2026-11-25
model-scope: speculative decoders with an exact verify, judged on a small fixed prompt set
preconditions: the change touches only draft numerics (outputs fixed by the exact verify); its only possible gain is acceptance; the screening protocol uses short windows of few prompts
failure-modes: trusting a 256-token paired window when the only gain is acceptance; reading fewer bytes as a cheaper draft when the draft layers are launch-bound (about 0.1 ms of launch and glue per half-layer); trusting a parameter inventory's dtype (packed uint32 q8 codes were read as FP32 when planning); expecting one-buffer launch savings in the draft to survive when the draft runs under the verify build
---

## Mechanism

With an exact verify, a draft-only precision change cannot change outputs. It
moves two terms:
- a **cost term**, paid on every cycle of every prompt;
- an **acceptance term**, which re-rolls which near-tie proposals win.

Over a few hundred tokens of one prompt the acceptance roll is not its mean.
BF16 draft layers raised e1k tokens per cycle by 1.5 % on the 256-token
screening window. At full length on six cells the change was -0.18..+0.35 %,
about zero on average. The cost (+0.11 ms of a 16.5 ms e1k cycle, +0.19 ms of
21.7 ms at e100k, i.e. +0.67 / +0.88 %) was paid everywhere. The judge saw only
the cost: TPOT +0.5..+1.0 % in every cell.

The draft's layer bytes were also not its price. Per layer, the attention half
took 0.143 ms at q8 although its 25 MB of weights stream in about 0.03 ms. The
MLP half took 0.116 / 0.148 / 0.091 ms at q8 / BF16 / q4 for 64 / 113 / 34 MB.
About 0.1 ms per half-layer is launch and glue. Halving bytes (q4) saved only
0.08 ms per cycle, and its acceptance loss outweighed that.

Exact draft glue fusion (array_equal on 260/260 probes) saved 0.04-0.06 ms in
a one-buffer probe and nothing in production (paired +0.010 %, 3/5). The
draft's GPU work runs while the host builds the verify, so it was hidden.

## What to do

- Price the cost term (ms per cycle, one-buffer and production phases) and the
  acceptance term separately.
- Require the acceptance term at full output length on every cell before
  trusting a short-window TPOT gain. An identity run gives tokens per cycle per
  cell at no extra cost.
- Watch the guard cell where acceptance does not move: its TPOT change is the
  honest forecast of the end-to-end result (here e100k/128 -0.84 %, which a
  1 % guard let through).
- Check how the draft is actually loaded before pricing precision levers. Here
  the checkpoint is BF16 and the loader quantizes the layers to q8 g64.

## Where it does not hold

- A draft change that raises acceptance at full length on all cells (a better
  draft, a structural change). Measure it the same way; it may pay.
- Byte-bound draft parts such as a large shared output head: there q4 saved
  about 0.6 ms per cycle (`draft-only-quantized-shared-head`).
- Large prompt sets, where short windows average over many contents.
- Text-changing changes under a non-exact path: see
  `text-change-on-greedy-ignore-eos-mtp-suite-pays-in-decode`.

## Evidence

Local paired screens (AB BA AB BA AB, one process) passed; both independent
judge trials disagreed in every cell (frontmatter). The second trial was a
disclosed worker deviation and could not change the verdict. Worker draft:
runs/native-mtp-draft-cost-b/evidence/recipes/ (local run archive, untracked).

Implementation: none on the lane at dd4cfdf3 (STOP); the rejected candidate is fc3693d1:enginetailor/models/inkling2/vendor/mtp_draft.py Inkling2DSparkModel.prepare_draft_layers, RUNTIME_D_LAYER_BITS.
