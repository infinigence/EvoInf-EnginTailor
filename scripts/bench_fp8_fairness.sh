#!/usr/bin/env bash
# Dual scoreboard: enginetailor bf16/fp8 vs SGLang bf16/fp8 on the same prefill cells.
#
#   scripts/bench_fp8_fairness.sh
#   scripts/bench_fp8_fairness.sh --dry-run
#
# Env:
#   ENGINETAILOR_MODEL_DIR / ENGINETAILOR_PROGRESS_MODEL   default Qwen/Qwen3-4B
#   ENGINETAILOR_FAIR_BATCHES                       default 1,16,64
#   ENGINETAILOR_FAIR_PREFILL_LENS                  default 128,512,4096,8192
#   ENGINETAILOR_FAIR_REPEATS                       default 5 (SGLang outer repeats; enginetailor internal)
#   ENGINETAILOR_FAIR_WARMUP                        default 3
#   ENGINETAILOR_FAIR_MEM_FRACTION                  default 0.5
#   CUDA_VISIBLE_DEVICES                   pick GPU
#   ENGINETAILOR_CONDA_ENGINETAILOR                         default enginetailor (fallback: sglang, enginetailor-anchors)
#   ENGINETAILOR_CONDA_SGLANG                       default sglang (fallback enginetailor-anchors)
#
# Writes:
#   runs/fp8-fairness/<ts>/rows.jsonl
#   runs/fp8-fairness/<ts>/RESULT.md
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${ENGINETAILOR_MODEL_DIR:-${ENGINETAILOR_PROGRESS_MODEL:-Qwen/Qwen3-4B}}"
BATCHES="${ENGINETAILOR_FAIR_BATCHES:-1,16,64}"
PREFILL_LENS="${ENGINETAILOR_FAIR_PREFILL_LENS:-128,512,4096,8192}"
REPEATS="${ENGINETAILOR_FAIR_REPEATS:-5}"
WARMUP="${ENGINETAILOR_FAIR_WARMUP:-3}"
MEM_FRAC="${ENGINETAILOR_FAIR_MEM_FRACTION:-0.5}"
CONDA_ENGINETAILOR="${ENGINETAILOR_CONDA_ENGINETAILOR:-enginetailor}"
CONDA_SGLANG="${ENGINETAILOR_CONDA_SGLANG:-sglang}"
DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    -h|--help)
      sed -n '2,22p' "$0"
      exit 0
      ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

export TMPDIR="${TMPDIR:-/tmp}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
mkdir -p "$TMPDIR"

TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUTDIR="$REPO/runs/fp8-fairness/$TS"
JSONL="$OUTDIR/rows.jsonl"
mkdir -p "$OUTDIR"
: > "$JSONL"

GIT_SHA="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
DATE_UTC="$(date -u +%Y-%m-%d)"

_activate() {
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  local env_name="$1"
  if conda activate "$env_name" 2>/dev/null; then
    return 0
  fi
  if [[ "$env_name" == "enginetailor" ]]; then
    if conda activate sglang 2>/dev/null; then
      echo "WARN: conda env enginetailor not found; using sglang (run install_substrate.sh for enginetailor)" >&2
      return 0
    fi
    if conda activate enginetailor-anchors 2>/dev/null; then
      echo "WARN: conda env enginetailor not found; using enginetailor-anchors" >&2
      return 0
    fi
  fi
  if [[ "$env_name" == "sglang" ]] && conda activate enginetailor-anchors 2>/dev/null; then
    echo "WARN: using enginetailor-anchors instead of sglang" >&2
    return 0
  fi
  conda activate "$env_name"
}

_preflight_enginetailor() {
  echo "--- enginetailor preflight ---"
  if ! python3 "$REPO/scripts/check_fp8_env.py"; then
    echo "WARN: enginetailor fp8 preflight failed — fp8 rows may be invalid" >&2
    return 1
  fi
  return 0
}

_append_json() {
  python3 - "$JSONL" "$1" <<'PY'
import json, sys
path, obj_s = sys.argv[1], sys.argv[2]
obj = json.loads(obj_s)
with open(path, "a") as f:
    f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")
PY
}

_run_sglang_cell() {
  local quant="$1" batch="$2" tlen="$3" rep="$4"
  local log="$OUTDIR/sglang_${quant:-bf16}_B${batch}_T${tlen}_r${rep}.log"
  local extra=()
  if [[ -n "$quant" ]]; then
    extra=(--quantization "$quant")
  fi
  set +e
  python "$REPO/scripts/measure_sglang.py" \
    --model "$MODEL" \
    --batch "$batch" \
    --input-len "$tlen" \
    --output-len 8 \
    --dtype bfloat16 \
    --mem-fraction-static "$MEM_FRAC" \
    "${extra[@]}" \
    2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  set -e
  python3 - "$log" "$JSONL" <<'PY'
import json, sys
log_path, jsonl = sys.argv[1], sys.argv[2]
text = open(log_path).read()
for line in text.splitlines():
    if not line.startswith("RESULT_JSON "):
        continue
    row = json.loads(line.removeprefix("RESULT_JSON "))
    if row.get("metric") != "prefill_ms":
        continue
    row["repeat"] = int(log_path.rsplit("_r", 1)[-1].split(".", 1)[0])
    with open(jsonl, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
PY
  return "$rc"
}

_run_enginetailor() {
  local gemm="$1"
  local log="$OUTDIR/enginetailor_${gemm}.log"
  set +e
  env ENGINETAILOR_PREFILL_GEMM="$gemm" \
    python "$REPO/scratch/bench_batched_prefill.py" \
    --model "$MODEL" \
    --batch "$BATCHES" \
    --prefill-len "$PREFILL_LENS" \
    --repeats "$REPEATS" \
    --warmup "$WARMUP" \
    --prefill-gemm "$gemm" \
    --json \
    2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  set -e
  python3 - "$log" "$JSONL" <<'PY'
import json, sys
log_path, jsonl = sys.argv[1], sys.argv[2]
text = open(log_path).read()
start = text.rfind('{"rows"')
if start < 0:
    sys.exit(0)
payload = json.loads(text[start:])
for row in payload.get("rows", []):
    row["metric"] = "prefill_ms"
    with open(jsonl, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
PY
  return "$rc"
}

echo "=== bench_fp8_fairness $TS ==="
echo "repo=$REPO git=$GIT_SHA model=$MODEL"
echo "batches=$BATCHES prefill_lens=$PREFILL_LENS repeats=$REPEATS warmup=$WARMUP"
echo "out=$OUTDIR"
echo

if [[ "$DRY" -eq 1 ]]; then
  echo "(dry-run: would run enginetailor bf16/fp8 + SGLang bf16/fp8 on all cells)"
  exit 0
fi

SGLANG_VER="?"
_activate "$CONDA_SGLANG"
cd "$REPO"
if python -c 'import sglang' 2>/dev/null; then
  SGLANG_VER="$(python -c 'import sglang; print(getattr(sglang, "__version__", "?"))')"
fi

IFS=',' read -r -a _BATCH_ARR <<< "$BATCHES"
IFS=',' read -r -a _LEN_ARR <<< "$PREFILL_LENS"

echo "--- SGLang bf16 ---"
for tlen in "${_LEN_ARR[@]}"; do
  for batch in "${_BATCH_ARR[@]}"; do
    if [[ "$batch" -eq 1 && "$tlen" -lt 256 ]]; then
      continue
    fi
    if [[ "$batch" -gt 1 && "$tlen" -ge 4096 ]]; then
      continue
    fi
    for rep in $(seq 1 "$REPEATS"); do
      echo "sglang bf16 B=$batch T=$tlen rep=$rep"
      _run_sglang_cell "" "$batch" "$tlen" "$rep" || true
    done
  done
done

echo "--- SGLang fp8 ---"
for tlen in "${_LEN_ARR[@]}"; do
  for batch in "${_BATCH_ARR[@]}"; do
    if [[ "$batch" -eq 1 && "$tlen" -lt 256 ]]; then
      continue
    fi
    if [[ "$batch" -gt 1 && "$tlen" -ge 4096 ]]; then
      continue
    fi
    for rep in $(seq 1 "$REPEATS"); do
      echo "sglang fp8 B=$batch T=$tlen rep=$rep"
      _run_sglang_cell "fp8" "$batch" "$tlen" "$rep" || true
    done
  done
done

echo "--- enginetailor bf16 ---"
_activate "$CONDA_ENGINETAILOR"
cd "$REPO"
export ENGINETAILOR_MODEL_DIR="${ENGINETAILOR_MODEL_DIR:-$MODEL}"
_preflight_enginetailor || true
_run_enginetailor bf16 || true

echo "--- enginetailor fp8 ---"
_preflight_enginetailor || true
_run_enginetailor fp8 || true

RESULT="$OUTDIR/RESULT.md"
python3 "$REPO/scripts/render_fp8_fairness.py" "$JSONL" \
  --git "$GIT_SHA" \
  --sglang-ver "$SGLANG_VER" \
  --date "$DATE_UTC" \
  --out "$RESULT"

echo
echo "=== DONE ==="
echo "rows: $JSONL"
echo "report: $RESULT"
cat "$RESULT"
