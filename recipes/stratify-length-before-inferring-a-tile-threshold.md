---
id: stratify-length-before-inferring-a-tile-threshold
op: campaign.method
technique: measurement-design
bottleneck: attribution-accounting
hardware: Apple M4, Clef-Flash 9B
regime: batch 1, input length and document domain vary, 128-token tiles
verdict: CONDITIONAL
effect: At 7, 8 and 15 tiles, measured request-time reductions were 3.17%, 4.80% and 13.06%. The long-input result did not establish a jump at 1,024 tokens.
evidence: Engine-native interleaved AB/BA comparisons. Gate not run; the 11-tile point completed only three of five blocks.
source: runs/clef-length-domain-suite-20261111; runs/clef-length-domain-abba-20261112; runs/clef-tile-probe-20261112
date: 2026-11-12
preconditions: The measured path depends on a discrete tile count, and cases can be matched across domains.
---

The original long prompts all came from one domain. Even after balancing the
domains, the 512–1023 and 1024–2047 bands contained actual lengths of 810–854
and 1832–1878. Their labels hid a large gap around the proposed boundary.

1. Record token counts after formatting. Cross length with domain, keeping
   comparable cases in each cell. Calibrate the noise floor per band.
2. Group by the actual scheduling variable, here `ceil(tokens / 128)`. Sample
   both sides of a suspected boundary rather than treating a band label as a
   measurement. The eight-tile probe measured 970–1018 tokens.
3. Alternate the baseline and candidate order and report incomplete blocks
   separately. Keep the measured trend distinct from a claim about its cause.

Recheck tile width, input distribution and memory pressure on a new target.
For the separate question of how much time a component can save, see
[component ceilings](measure-component-ceiling-before-optimizing.md).
