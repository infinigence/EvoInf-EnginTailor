# Qwen3.5-4B + DLite M4 calibration (2026-10-30)

Frozen on the Mac mini (Apple M4, 16 GB, macOS 27.0.1) from a detached checkout of main `2ff06ba6` plus
this target's package, MLX 0.32.3 and mlx-lm 0.32.0, every model process under both Metal locks.
`reference/freeze.log` is the run log (00:47-01:29 UTC).

| File | Content | sha256 prefix |
|---|---|---|
| `workload.json` | 26 cases, tokenized prompts, timing weights | `3f44660ad926b4a8` |
| `reference/originals.json` | stock mlx-lm greedy answers (18 EOS, 8 at 256 tokens) | `1bc152b072ff5811` |
| `reference/oracle.json` | FP32-activation teacher-forced argmax and margins | `0322d573b5adf2c5` |
| `reference/calibration.json` | known answers below | `b64dc3962090851a` |

## Known answers against the FP32 oracle

2983 answer positions; 2533 English, 450 Chinese; 2449 positions have an FP32 top-1/top-2 margin of at
least 1.0 ("confident").

| Arm | Agreement | zh | en | Confident | Rule (98 % overall and per language) |
|---|---:|---:|---:|---:|---|
| stock mlx-lm, single-row decode | 0.99195 | 0.98667 | 0.99289 | 2449/2449 | pass |
| engine, prefill + 8-row verification | 0.99128 | 0.98889 | 0.99171 | 2449/2449 | pass |
| engine, every argmax shifted by one id | 0 | 0 | 0 | 0/2449 | fail (control) |

- Every disagreement with FP32 is at a low-margin position; both BF16 paths agree on all confident ones.
- Chinese is the tightest population: stock sits 0.67 points above the 98 % bar and the 8-row path 0.89
  points above it. The bar allows 9 Chinese mismatches and the 8-row path has 5, so a candidate that adds 5
  more fails; that is the intended sensitivity for a 450-position population, not a margin to relax.
- The 8-row path is not bit-identical to single-row decode (it differs at 2 more English and 1 fewer
  Chinese positions); the rule judges both against FP32, not against each other.

## Memory

The BF16 engine peaked at 11.9 GB at 32K in the 10-29 workload sweep. The FP32 oracle peaked at 13.0 GB on
the two 32K cells (FP32 activations double the KV); swap rose by 0.37 GB and the stage completed. The
oracle is a one-time freeze that campaigns never rerun; candidate processes keep the 12 GB limit.

## Registered gate

`enginetailor.models.qwen35_dlite.gate_final` ran on the M4 from a local commit whose package, registry,
change policy and tests are byte-identical to this change (`reference/gate-receipt.log`,
`reference/control-receipt.log`), under both Metal locks, 01:34-02:06 UTC.

| Run | Teacher-forced vs FP32 | zh | en | Speculative self-consistency | Verdict |
|---|---:|---:|---:|---:|---|
| faithful | 2957/2983 (0.99128) | 445/450 | 2512/2533 | 2947/2958 (0.99628), lowest case documents-16K 0.988 | GATE PASS |
| `--negative-control` | 0/2983 | 0/450 | 0/2533 | not run | CONTROL PASS |

The faithful run took 24 minutes. Its process peak, `mx.get_peak_memory` over the whole run (two passes of
26 cases including both 32K cells), was 12.51 GB; swap stayed at 1.97 GB and no block paged out. The peak
is a whole-run maximum, so it does not name the case; a candidate's own peak stays reported per bench visit.
