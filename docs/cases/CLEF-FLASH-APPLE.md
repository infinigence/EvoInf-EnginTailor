# Clef-Flash 9B on Apple silicon

Clef-Flash 9B is the qualified `mlx-community/clef-flash-4bit` checkpoint
(revision `b5adbe2c3a95200d4bf04a0727c8ec457157d5e1`) running on two Apple
chips: the M1 Pro (16 GB, M1 Pro MLP frontier) and the M4 (Mac mini, 16 GB,
M4 MLP frontier). The registered workload is typed decisions: 542 requests, 2386
decisions, hard input limit 4096 tokens, `truncate=False`, affine group-64
Q4 backbone weights, batch 1.

The engine keeps the original affine Q4 weights. On the M4 the joint head and
vision tower retain their supplied weights; image entries are absolute paths
or `data:image/...;base64,` URLs, and image tokens count against the 4096
limit. The M1 Pro qualification covers text only; image support and its
corpus do not extend that qualification without a separate source-bound image
receipt.

## GPU plus ANE column share

The M4 lane splits each MLP's neurons between GPU and Neural Engine columns.
The admitted default is **56.0%** ANE (`5632/1248`), with `78.1%`
(`8352`) admitted as opt-in. The opt-in share is held back because the
remaining headroom sits behind three unresolved gate gaps, not because the
column split fails: extending W1 to 78.125% reached **-7.2%** on the
production-weighted 2225.9 ms vs 2398.7 ms GPU-only comparison, and the
remaining paper ceiling is -12% to -17% at T >= 1024 but only -3% to -9%
under the production-weighted view, after -7.2% has already been realized.

## Length and domain grid

The `+` numbers below are gains over stock on the length x domain grid, each
stratum measured as a full ABBA round with four A/A calibration arms and five
`AB BA AB BA AB` blocks, one fresh subprocess per arm, against baseline
`03f17029`.

| Input length band | Median T (tokens) | Gain | A/A CV | Pairs | Gate |
|---:| ---: | ---: | ---: | ---: | --- |
| 512–1023 | 837 | **+3.17%** | 0.37% | 5/5 positive | all pass, worst -0.58% |
| 1024–2047 | 1856 | **+13.06%** | 0.48% | 5/5 positive | all pass, worst -7.31% |

The per-token marginal cost of the candidate falls as T grows while the
baseline does not. Only the two ends of a monotone curve were measured before
the first read; adding intermediate points turned the "step" reading into a
measured shape and a pre-registered prediction. See
[the measurement recipe](../../recipes/stratify-length-before-inferring-a-tile-threshold.md)
and [the probe report](../../runs/clef-tile-probe-20261112/RESULT.md) for the
tile probes (T = 970–1832) that falsified the smooth-cost model family and
the T approx 1024 step hypothesis.

## Remaining headroom

The M4 lane's three main levers are all stopped or saturated: MLP column
share (saturated at +3.31% on the short stratum), GDN (projected to 90.8% of
the machine's GEMM peak, STOP), and attention (ideal ceiling 1.79–2.04% of
wall clock, closed on paper). The four remaining GDN legs are all idealized
and sum to about 137 ms, 9.2% of wall clock. The remaining hard blocker on
the m4 data path is the missing `protocol_contract.DATA_ROOT(m4)`, verified
item by item rather than inferred.

## Where the evidence lives

The model package is `enginetailor/models/clef_flash/`. The M1 Pro target and
its evaluation suite are `targets/clef-flash9b-4bit-m1pro-text-b1-4k/`; the M4
target and its ecosystem intakes are `targets/clef-flash9b-4bit-m4-text-b1-4k-v1/`.
Campaign objectives and bootstrap records are under `campaigns/clef-flash9b-*`.
The [run index](../../runs/INDEX.md) lists results and metadata. The
[original probes](https://github.com/qhy991/EngineTailor/tree/26a9f6b1b8b4db3392460f5ed616a40695ced1b1/experiments)
and [transfer notes](https://github.com/qhy991/EngineTailor/blob/26a9f6b1b8b4db3392460f5ed616a40695ced1b1/reports/clef-metal-transfer-20261013/README.md)
remain available at the research revision. The transfer review checked archived
files and timings on CPU; it did not qualify a new device. A result at one
shape does not establish a win across the full workload.

The gate commands are:

```bash
python -m enginetailor.models.clef_flash.gate          # full 542-request gate, 90 min
python -m enginetailor.models.clef_flash.explore_gate  # request-capped screen, 30 min
python -m enginetailor.models.clef_flash.reassess_gate # request-capped screen, 30 min
```

Use MLX 0.32.3, MLX-LM 0.32.0 and MLX-VLM 0.7.4, plus `coremltools==9.0` for
the ANE share; see `environments/requirements-clef-mac.txt`.
