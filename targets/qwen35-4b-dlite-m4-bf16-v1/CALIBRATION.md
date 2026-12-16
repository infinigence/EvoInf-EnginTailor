# Qwen3.5-4B + DLite M4 calibration (2026-12-16)

Frozen on the Mac mini (Apple M4, 16 GB, macOS 27.0.1) from this branch, MLX 0.32.3 and mlx-lm
0.32.0, every model process under both Metal locks. The 10 long-context cases read the public
corpus in `corpus/`, so this freeze replaces the ported one, whose prompts were assembled from
private checkouts.

The three records below carry `environment.source_commit c064d88`, the checkout they were measured
from. That commit belongs to the ported history this branch replaced, so the id does not resolve
here; the same field in the other lanes' records names their internal freeze commits. What
identifies these files is the sha256 chain: `gate_final.ORACLE_SHA256` pins `oracle.json`,
`oracle.originals_sha256` pins `originals.json`, and all three records pin `workload_sha256`.

| File | Content | sha256 prefix |
|---|---|---|
| `workload.json` | 26 cases, tokenized prompts, timing weights | `56e4b845511cf70d` |
| `reference/originals.json` | stock mlx-lm greedy answers (19 EOS, 7 at 256 tokens) | `f285a6db08109edc` |
| `reference/oracle.json` | FP32-activation teacher-forced argmax and margins | `660282d98d5a36f4` |
| `reference/calibration.json` | known answers below | `871d8762ff3c5183` |

## Known answers against the FP32 oracle

2835 answer positions; 2385 English, 450 Chinese; 2419 positions have an FP32 top-1/top-2 margin of
at least 1.0 ("confident").

| Arm | Agreement | zh | en | Confident | Rule (98 % overall and per language) |
|---|---:|---:|---:|---:|---|
| stock mlx-lm, single-row decode | 0.99153 | 0.98667 | 0.99245 | 2419/2419 | pass |
| engine, prefill + 8-row verification | 0.99330 | 0.98889 | 0.99413 | 2419/2419 | pass |
| engine, every argmax shifted by one id | 0 | 0 | 0 | 0/2419 | fail (control) |

- Every disagreement with FP32 is at a low-margin position; both BF16 paths agree on all confident
  ones.
- Chinese is the tightest population: stock sits 0.67 points above the 98 % bar and the 8-row path
  0.89 points above it. The bar allows 9 Chinese mismatches, the 8-row path has 5 and stock has 6,
  so a candidate that adds 4 more fails. That is the intended sensitivity for a 450-position
  population, not a margin to relax.
- The 8-row path is not bit-identical to single-row decode (it agrees at 4 more English and 1 more
  Chinese position); the rule judges both against FP32, not against each other.

## Memory

The stock BF16 path peaked at 10.6 GB on the two 32K cells and the FP32 oracle at 13.0 GB on the
same two (FP32 activations double the KV). The oracle is a one-time freeze that campaigns never
rerun; candidate processes keep the 12 GB limit.
