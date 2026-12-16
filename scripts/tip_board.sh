#!/usr/bin/env bash
# tip_board.sh — executable L1/L2/L3 metric ladder for the Qwen3-4B / SM100
# campaign, per docs/METRIC-CONTRACT.md §1-§2.
#
# This is a THIN WRAPPER. It does not fork a competing bench: it drives the
# canonical `enginetailor.models.qwen3.bench_pp_tg` (B=1 PP/TG), batched prefill, and distinct-prompt
# batched decode runners with the exact cell → primary/guardrail plan from the
# contract, then writes JSON + a short markdown table under runs/tip-board/<ts>/.
#
# VERDICT (script): ENABLE — reuses tip benches; changes no tip default numerics.
#
# Usage:
#   scripts/tip_board.sh --level L1 --cell 2 --dtype fp8
#   scripts/tip_board.sh --level L2 --cell 2 --dtype fp8     # primary + guardrails
#   scripts/tip_board.sh --level L2 --cell 3 --dtype fp8 --gate
#   scripts/tip_board.sh --level L3 [--vs-sglang]            # full tip matrix
#
# Env (this box):
#   export ENGINETAILOR_MODEL_DIR=/path/to/Qwen3-4B
#   On a broker-managed host, run inside an exclusive GPU lease.
#   conda activate sglang
#
# See scripts/tip_board.md for the cell map and worked examples.
set -euo pipefail

# ---- defaults -------------------------------------------------------------
LEVEL=""
CELL=""
DTYPE=""            # bf16 | fp8 ; L1/L2 require it for prefill cells (2,3)
REPEATS=5
WARMUP=2
VS_SGLANG=0
RUN_GATE=0
ARCH="qwen3"

usage() {
  sed -n '2,26p' "$0"
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --level)     LEVEL="$2"; shift 2 ;;
    --cell)      CELL="$2"; shift 2 ;;
    --dtype)     DTYPE="$2"; shift 2 ;;
    --repeats)   REPEATS="$2"; shift 2 ;;
    --warmup)    WARMUP="$2"; shift 2 ;;
    --arch)      ARCH="$2"; shift 2 ;;
    --vs-sglang) VS_SGLANG=1; shift ;;
    --gate)      RUN_GATE=1; shift ;;
    -h|--help)   usage 0 ;;
    *) echo "unknown arg: $1" >&2; usage 1 ;;
  esac
done

[ -n "$LEVEL" ] || { echo "error: --level L1|L2|L3 required" >&2; usage 1; }

# ---- repo / output paths --------------------------------------------------
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
# Check local batched runners before beginning a partial board.
helpers=""
case "$LEVEL:$CELL" in
  L[12]:3) helpers=bench_batched_prefill.py ;;
  L[12]:4) helpers=bench_distinct_decode.py ;;
  L3:*) helpers="bench_batched_prefill.py bench_distinct_decode.py" ;;
esac
for helper in $helpers; do
  if [[ ! -f "scratch/$helper" ]]; then
    echo "Missing local scratch/$helper. Cells 1 and 2 run without batched helpers." >&2
    exit 2
  fi
done
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUTDIR="$REPO/runs/tip-board/$TS"
mkdir -p "$OUTDIR"
RESULTS_JSON="$OUTDIR/results.json"
TABLE_MD="$OUTDIR/table.md"
: > "$OUTDIR/raw.log"

GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"
LOCK="/tmp/enginetailor-sm100-gpu-${GPU_ID}.lock"

echo "tip_board: level=$LEVEL cell=${CELL:-all} dtype=${DTYPE:-n/a} repeats=$REPEATS -> $OUTDIR" >&2

# results.json is a JSON array of measurement objects, each:
#   {level, cell, role(primary|guardrail), metric, dtype, engine, depth/batch/len, ms, tok_s, json_file}
# We accumulate rows into a temp JSONL, then fold to an array + md at the end.
ROWS_JSONL="$OUTDIR/rows.jsonl"
: > "$ROWS_JSONL"

# run_ppg <role> <dtype> <mode:pp|tg> <depths_csv>
#   drives enginetailor.models.qwen3.bench_pp_tg; ENGINETAILOR_PREFILL_GEMM set from dtype for pp.
run_ppg() {
  local role="$1" dt="$2" mode="$3" depths="$4"
  local modeflag=""
  [ "$mode" = pp ] && modeflag="--pp-only"
  [ "$mode" = tg ] && modeflag="--tg-only"
  local jf="$OUTDIR/ppg_${mode}_${dt}_${depths//,/-}.json"
  echo ">>> bench_pp_tg $mode dtype=$dt depths=$depths" | tee -a "$OUTDIR/raw.log" >&2
  # dtype controls the prefill GEMM path; decode (tg) is bf16 on tip.
  local env_prefix=""
  [ "$mode" = pp ] && [ -n "$dt" ] && env_prefix="ENGINETAILOR_PREFILL_GEMM=$dt"
  flock "$LOCK" -c "$env_prefix ${PYTHON:-python3} -m enginetailor.models.qwen3.bench_pp_tg --arch $ARCH $modeflag \
      --depths $depths --n-gen 128 --repeats $REPEATS --warmup $WARMUP \
      --no-record --json" > "$jf" 2>>"$OUTDIR/raw.log" || {
        echo "  bench_pp_tg FAILED (see raw.log)" >&2; return 1; }
  ROLE="$role" DT="$dt" MODE="$mode" LEVEL="$LEVEL" CELL="$CELL" JF="$jf" \
    "${PYTHON:-python3}" "$REPO/scripts/_tip_board_fold.py" ppg >> "$ROWS_JSONL"
}

# run_batched <role> <dtype> <batch_csv> <len_csv>
run_batched() {
  local role="$1" dt="$2" batch="$3" plen="$4"
  local jf="$OUTDIR/batched_${dt}_b${batch//,/-}_l${plen//,/-}.json"
  echo ">>> bench_batched_prefill dtype=$dt batch=$batch len=$plen" | tee -a "$OUTDIR/raw.log" >&2
  flock "$LOCK" -c "${PYTHON:-python3} scratch/bench_batched_prefill.py --model $ENGINETAILOR_MODEL_DIR \
      --batch $batch --prefill-len $plen --repeats $REPEATS --warmup $WARMUP \
      --prefill-gemm $dt --json" > "$jf" 2>>"$OUTDIR/raw.log" || {
        echo "  bench_batched_prefill FAILED (see raw.log)" >&2; return 1; }
  ROLE="$role" DT="$dt" LEVEL="$LEVEL" CELL="$CELL" JF="$jf" \
    "${PYTHON:-python3}" "$REPO/scripts/_tip_board_fold.py" batched >> "$ROWS_JSONL"
}

# run_decode <role> <batch_csv> <input:output>
run_decode() {
  local role="$1" batch="$2" shape="$3"
  local jf="$OUTDIR/decode_b${batch//,/-}_${shape/:/-}.json"
  echo ">>> bench_distinct_decode batch=$batch shape=$shape" | tee -a "$OUTDIR/raw.log" >&2
  flock "$LOCK" -c "${PYTHON:-python3} scratch/bench_distinct_decode.py --model $ENGINETAILOR_MODEL_DIR \
      --batch $batch --shape $shape --repeats $REPEATS --warmup $WARMUP --json" \
      > "$jf" 2>>"$OUTDIR/raw.log" || {
        echo "  bench_distinct_decode FAILED (see raw.log)" >&2; return 1; }
  ROLE="$role" DT=bf16 LEVEL="$LEVEL" CELL="$CELL" JF="$jf" \
    "${PYTHON:-python3}" "$REPO/scripts/_tip_board_fold.py" decode >> "$ROWS_JSONL"
}

require_dtype() {
  [ -n "$DTYPE" ] || { echo "error: cell $CELL needs --dtype bf16|fp8" >&2; exit 1; }
}

# ---- level plans ----------------------------------------------------------
case "$LEVEL" in
  L1)
    [ -n "$CELL" ] || { echo "error: L1 needs --cell 1|2|3|4" >&2; exit 1; }
    case "$CELL" in
      1) run_ppg primary bf16 tg 4096,8192 ;;                 # decode B=1 TG@4k+8k bf16
      2) require_dtype; run_ppg primary "$DTYPE" pp 4096,8192 ;;  # prefill B=1 PP@4k+8k
      3) require_dtype; run_batched primary "$DTYPE" 16 512 ;;    # batched B16×512
      4) run_decode primary 16 512:128 ;;                          # distinct-prompt batched decode
      *) echo "error: unknown --cell $CELL" >&2; exit 1 ;;
    esac
    ;;
  L2)
    [ -n "$CELL" ] || { echo "error: L2 needs --cell 1|2|3|4" >&2; exit 1; }
    case "$CELL" in
      1) run_ppg primary bf16 tg 4096,8192
         run_ppg guardrail bf16 pp 4096 ;;                     # PP@4k smoke guardrail
      2) require_dtype
         run_ppg primary "$DTYPE" pp 4096,8192
         run_ppg guardrail bf16 tg 4096 ;;                     # TG@4k within noise
      3) require_dtype
         run_batched primary "$DTYPE" 16 512
         run_ppg guardrail "$DTYPE" pp 4096 ;;                 # B=1 PP@4k not worse
      4) run_decode primary 16 512:128
         run_decode guardrail 64 512:128 ;;
      *) echo "error: unknown --cell $CELL" >&2; exit 1 ;;
    esac
    if [ "$RUN_GATE" = 1 ]; then
      echo ">>> gate (L2 default-ON guardrail)" | tee -a "$OUTDIR/raw.log" >&2
      GATE_PREFIX=""
      [ "$DTYPE" = fp8 ] && GATE_PREFIX="ENGINETAILOR_PREFILL_GEMM=fp8"
      if flock "$LOCK" -c "$GATE_PREFIX ${PYTHON:-python3} -m enginetailor.models.qwen3.gate" >"$OUTDIR/gate.log" 2>&1; then
        GATE=PASS; else GATE=FAIL; fi
      grep -E "stage 1|GATE (PASS|FAIL)|top-1" "$OUTDIR/gate.log" | tail -20 >&2 || true
      echo "{\"level\":\"L2\",\"cell\":\"$CELL\",\"role\":\"gate\",\"metric\":\"gate\",\"gate\":\"$GATE\"}" >> "$ROWS_JSONL"
    fi
    ;;
  L3)
    # Full B=1 PP/TG @4k/8k × {bf16,fp8} + batched B16/64 × {128,512} × {bf16,fp8}.
    for dt in bf16 fp8; do
      run_ppg primary "$dt" pp 4096,8192 || true
    done
    run_ppg primary bf16 tg 4096,8192 || true                  # decode tip = bf16
    for dt in bf16 fp8; do
      run_batched primary "$dt" 16,64 128,512 || true
    done
    run_decode primary 16,64 512:128 || true
    if [ "$VS_SGLANG" = 1 ]; then
      echo ">>> same-day SGLang anchors (PP/TG bf16+fp8)" | tee -a "$OUTDIR/raw.log" >&2
      jf="$OUTDIR/sglang_ppg.json"
      flock "$LOCK" -c "${PYTHON:-python3} -m enginetailor.models.qwen3.bench_pp_tg --arch $ARCH --engine sglang \
          --depths 4096,8192 --n-gen 128 --repeats $REPEATS --warmup $WARMUP \
          --no-record --json" > "$jf" 2>>"$OUTDIR/raw.log" || \
        echo "  sglang anchor FAILED (see raw.log)" >&2
      [ -s "$jf" ] && ROLE=anchor DT=bf16 MODE=both LEVEL=L3 CELL=all JF="$jf" \
        "${PYTHON:-python3}" "$REPO/scripts/_tip_board_fold.py" ppg >> "$ROWS_JSONL" || true
    fi
    ;;
  *) echo "error: unknown --level $LEVEL (want L1|L2|L3)" >&2; exit 1 ;;
esac

# ---- fold rows -> results.json + table.md ---------------------------------
TS="$TS" GIT_SHA="$GIT_SHA" GPU_ID="$GPU_ID" LEVEL="$LEVEL" CELL="${CELL:-all}" \
  DTYPE="${DTYPE:-n/a}" ROWS_JSONL="$ROWS_JSONL" RESULTS_JSON="$RESULTS_JSON" \
  TABLE_MD="$TABLE_MD" \
  "${PYTHON:-python3}" "$REPO/scripts/_tip_board_fold.py" finalize

echo ""
echo "==== tip_board $LEVEL cell=${CELL:-all} ===="
cat "$TABLE_MD"
echo ""
echo "json  -> $RESULTS_JSON"
echo "table -> $TABLE_MD"
echo "raw   -> $OUTDIR/raw.log"
