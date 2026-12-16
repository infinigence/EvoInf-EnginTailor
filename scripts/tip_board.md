# tip_board.sh — executable L1/L2/L3 metric ladder

Runs the campaign's **e2e metric ladder** (`docs/METRIC-CONTRACT.md` §1-§2) by
driving the canonical benches — it does **not** fork a competing bench:

| under the hood | canonical bench wrapped |
|---|---|
| B=1 PP / TG @ 4k/8k | `python -m enginetailor.models.qwen3.bench_pp_tg` |
| batched prefill B16/64 × len | `python scratch/bench_batched_prefill.py` |
| same-day SGLang anchor (L3) | `enginetailor.models.qwen3.bench_pp_tg --engine sglang` |

Output per run: `runs/tip-board/<ts>/{results.json, table.md, raw.log, *.json}`.

## Local prerequisites

Cells 1 and 2 use the tracked Qwen3 benchmark. Cell 3 and the FP8 fairness
script require a local `scratch/bench_batched_prefill.py`. Cell 4 requires
`scratch/bench_distinct_decode.py`. L3 needs both. The public repository
omits these helpers. The runner checks for them before starting any work.

## Environment

```bash
export ENGINETAILOR_MODEL_DIR=$DATA/models/Qwen3-4B
export TMPDIR=$HOME/enginetailor-data/tmp
source ~/miniconda3/etc/profile.d/conda.sh && conda activate sglang
```

On broker-managed hosts run the full benchmark inside an exclusive GPU lease.
The local file lock serializes competing runs of this script on one device.

## Cell map (METRIC-CONTRACT §2)

| cell | workload | L1 primary | L2 adds (guardrail) |
|---|---|---|---|
| 1 | decode B=1 | TG@4k + TG@8k **bf16** | PP@4k smoke |
| 2 | prefill B=1 | PP@4k + PP@8k (`--dtype`) | TG@4k bf16 within noise |
| 3 | batched prefill | **B16×512** (`--dtype`) | B=1 PP@4k not worse |
| 4 | batched decode | B16, in=512/out=128, distinct | B64 at the same shape |

`--dtype {bf16,fp8}` is **required** for the prefill cells (2, 3); cell 1's
decode primary is bf16 on tip. `fp8` sets `ENGINETAILOR_PREFILL_GEMM=fp8` for the prefill
GEMM path (implies `ENGINETAILOR_B1_FP8_DG_ROLES=down`).

Cell 4 runs `scratch/bench_distinct_decode.py`; every row receives a seeded,
different prompt and the result records both `prompts_distinct=true` and
`identical_batch=false`.

## Worked examples

```bash
# L1 — one primary number for a WIN/ENABLE/STOP claim
scripts/tip_board.sh --level L1 --cell 2 --dtype fp8      # PP@4k+8k fp8
scripts/tip_board.sh --level L1 --cell 3 --dtype fp8      # B16×512 fp8
scripts/tip_board.sh --level L1 --cell 1                  # TG@4k+8k bf16

# L2 — primary + guardrails (+ gate) before a default-ON merge
scripts/tip_board.sh --level L2 --cell 2 --dtype fp8 --gate
scripts/tip_board.sh --level L2 --cell 3 --dtype fp8 --gate

# L3 — full tip matrix (owner cadence / phase switch), optional SGLang anchor
scripts/tip_board.sh --level L3
scripts/tip_board.sh --level L3 --vs-sglang
```

Flags: `--repeats N` (default 5), `--warmup N` (default 2), `--arch qwen3`,
`--gate` (L2: run `python -m enginetailor.models.qwen3.gate`, record PASS/FAIL), `--vs-sglang` (L3).

## What "accept" means

- The op microbench / a single `table.md` **never** accepts a WIN on its own.
- A latency WIN needs a **same-session** L1 A/B vs tip clearing the TASK's WIN bar.
- A default-ON merge needs L2 (guardrails within noise) **and** `python -m enginetailor.models.qwen3.gate`
  → **GATE PASS** (top-1 ≥98%). `--gate` runs it inline; the gate is the authority.
- fp8 accuracy: also run `python -m enginetailor.models.qwen3.tip_agree --vs-tip` (candidate stage-1 ≥
  tip's). See `docs/METRIC-CONTRACT.md` §3 — the 98% bar is never lowered.

## RESULT wiring

Every performance RESULT front-matter should carry `cell`, `metric_level`,
`primary_metric`, `metric_before/after`, `gate`, `gate_stage1` — see
`orchestrate/campaign/templates/RESULT.schema.md`.
