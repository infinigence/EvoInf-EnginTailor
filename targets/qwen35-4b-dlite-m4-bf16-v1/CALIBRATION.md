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

The two gate receipts carry `source_commit 4968dbad`, the commit the gate ran at, and that id is
pre-rebase too: this branch was later rebased onto `main`, which re-ids every commit while leaving
the lane's files byte-identical. What binds the receipts to this branch is therefore the run's own
inputs, and both carry the pins this branch ships — `workload_sha256 56e4b845` and
`oracle_sha256 660282d9` — against the `workload.json` and `reference/oracle.json` in this
directory.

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

## Registered gate

`reference/gate.receipt.json` and `reference/control.receipt.json` are the two runs. Both were
made at commit `4968dbad93d4cfd70ba1f8440787afb05376e0cb`, under both Metal locks, on the target device.

| | Value |
|---|---:|
| numeric agreement against the FP32 oracle | 0.99330 (2816/2835) |
| English | 0.99413 (2371/2385) |
| Chinese | 0.98889 (445/450) |
| confident positions | 2419/2419 at margin >= 1.0 |
| rule (98% overall and per language) | pass |
| speculative self-consistency | 1.00000 (2769/2769) |
| peak process memory | 12.64 GB |
| gate wall time | 170.5 minutes |

`GATE PASS`. The negative control shifts every oracle argmax by one id and agrees on
0 of 2835 positions, so the rule is tested by the run rather than
merely satisfied by it: `CONTROL PASS`.

The wall time is the 16 GB machine's, not the engine's: `qwen35_4b-documents-32768` took
5573 s and `qwen35_4b-agent-32768` 1551 s of the 170 minutes, because the
process works against swap at 32K context. No speed claim rests on this run. It exists to say
that the candidate this branch pins reproduces the FP32 oracle's answers on the corpus this
branch ships.

Both receipts are written from the run's `MEASUREMENT_JSON` by the same lever, so re-running
the gate and re-running it replaces them rather than adding a second copy.
