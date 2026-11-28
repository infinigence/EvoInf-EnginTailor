#!/usr/bin/env bash
# Optimization progress ladder: enginetailor configs vs SGLang / vLLM.
#
#   scripts/bench_progress.sh                 # full ladder + record
#   scripts/bench_progress.sh --enginetailor-only     # substrate configs only
#   scripts/bench_progress.sh --anchors-only  # SGLang + vLLM only
#   scripts/bench_progress.sh --vllm-only     # vLLM anchor only
#   scripts/bench_progress.sh --sglang-only   # SGLang anchor only
#   scripts/bench_progress.sh --matrix        # multi-shape enginetailor + anchors
#   scripts/bench_progress.sh --prefill-only  # matrix mode: TTFT/prefill rows only
#   scripts/bench_progress.sh --decode-only   # matrix mode: decode rows only
#   scripts/bench_progress.sh --note "..."    # annotate the ledger row
#   scripts/bench_progress.sh --dry-run       # measure + print, do not append
#
# Env:
#   ENGINETAILOR_PROGRESS_MODEL   default Qwen/Qwen3-4B
#   ENGINETAILOR_PROGRESS_GATE_N  default 128
#   ENGINETAILOR_ANCHOR_IN/OUT    default 64 / 256
#   ENGINETAILOR_PROGRESS_BATCHES default 1,16,64 for --matrix
#   ENGINETAILOR_PROGRESS_SHAPES  default 64:256,2048:64 for --matrix decode
#   ENGINETAILOR_PREFILL_LENS     default 64,128,256,2048 for --matrix enginetailor prefill
#   ENGINETAILOR_PROGRESS_REPEATS default 5 for --matrix enginetailor/vLLM repeats (median)
#   ENGINETAILOR_PROGRESS_WARMUP  default 3 for --matrix enginetailor prefill warmup
#   ENGINETAILOR_SGLANG_EXTRA_ARGS optional extra args passed to scripts/measure_sglang.py
#   ENGINETAILOR_CONDA_ENGINETAILOR       default enginetailor
#   ENGINETAILOR_CONDA_ANCHORS    default enginetailor-anchors
#   ENGINETAILOR_CONDA_VLLM       default $ENGINETAILOR_CONDA_ANCHORS; override for split anchor envs
#   ENGINETAILOR_CONDA_SGLANG     default $ENGINETAILOR_CONDA_ANCHORS; override for split anchor envs
#
# One-time SGLang install (auto SM100/SM103 profile):
#   scripts/install_anchors.sh
#
# Writes:
#   docs/progress.jsonl   (append)
#   docs/PROGRESS.md      (regenerated)
#   $TMPDIR/enginetailor-progress/<ts>/  raw logs
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RECORD="$REPO/scripts/progress_record.py"
JSONL="$REPO/docs/progress.jsonl"
MD="$REPO/docs/PROGRESS.md"

MODEL="${ENGINETAILOR_PROGRESS_MODEL:-Qwen/Qwen3-4B}"
GATE_N="${ENGINETAILOR_PROGRESS_GATE_N:-128}"
IN_LEN="${ENGINETAILOR_ANCHOR_IN:-64}"
OUT_LEN="${ENGINETAILOR_ANCHOR_OUT:-256}"
BATCHES="${ENGINETAILOR_PROGRESS_BATCHES:-1,16,64}"
SHAPES="${ENGINETAILOR_PROGRESS_SHAPES:-64:256,2048:64}"
PREFILL_LENS="${ENGINETAILOR_PREFILL_LENS:-64,128,256,2048}"
REPEATS="${ENGINETAILOR_PROGRESS_REPEATS:-5}"
WARMUP="${ENGINETAILOR_PROGRESS_WARMUP:-3}"
SGLANG_EXTRA_ARGS="${ENGINETAILOR_SGLANG_EXTRA_ARGS:-}"
CONDA_ENGINETAILOR="${ENGINETAILOR_CONDA_ENGINETAILOR:-enginetailor}"
CONDA_ANCHORS="${ENGINETAILOR_CONDA_ANCHORS:-enginetailor-anchors}"
CONDA_VLLM="${ENGINETAILOR_CONDA_VLLM:-$CONDA_ANCHORS}"
CONDA_SGLANG="${ENGINETAILOR_CONDA_SGLANG:-$CONDA_ANCHORS}"

DO_ENGINETAILOR=1
DO_ANCHORS=1
DO_VLLM=1
DO_SGLANG=1
DRY=0
NOTE=""
MATRIX=0
MATRIX_DECODE=1
MATRIX_PREFILL=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --enginetailor-only) DO_ANCHORS=0; shift ;;
    --anchors-only) DO_ENGINETAILOR=0; shift ;;
    --vllm-only) DO_ENGINETAILOR=0; DO_ANCHORS=1; DO_VLLM=1; DO_SGLANG=0; shift ;;
    --sglang-only) DO_ENGINETAILOR=0; DO_ANCHORS=1; DO_VLLM=0; DO_SGLANG=1; shift ;;
    --matrix) MATRIX=1; shift ;;
    --decode-only) MATRIX_DECODE=1; MATRIX_PREFILL=0; shift ;;
    --prefill-only) MATRIX_DECODE=0; MATRIX_PREFILL=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --note) NOTE="${2:-}"; shift 2 ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

export TMPDIR="${TMPDIR:-/tmp}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export PATH="/usr/local/cuda/bin:${PATH:-}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
mkdir -p "$TMPDIR"

TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOGDIR="${TMPDIR}/enginetailor-progress/${TS}"
mkdir -p "$LOGDIR"

GIT_SHA="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
HW="unknown"
if command -v nvidia-smi >/dev/null 2>&1; then
  HW="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | sed 's/^ *//;s/ *$//')"
fi

ROWS_JSON='[]'

_append_row() {
  # $1 = json object string
  ROWS_JSON="$(python3 - "$ROWS_JSON" "$1" <<'PY'
import json, sys
rows = json.loads(sys.argv[1])
rows.append(json.loads(sys.argv[2]))
print(json.dumps(rows, ensure_ascii=False))
PY
)"
}

_append_rows() {
  # $1 = json array string, $2 = process exit code to stamp on each row
  ROWS_JSON="$(python3 - "$ROWS_JSON" "$1" "$2" <<'PY'
import json, sys
rows = json.loads(sys.argv[1])
new_rows = json.loads(sys.argv[2])
rc = int(sys.argv[3])
for row in new_rows:
    row["exit"] = rc
rows.extend(new_rows)
print(json.dumps(rows, ensure_ascii=False))
PY
)"
}

_append_matrix_skip_rows() {
  # $1 = stack name, $2 = status string
  ROWS_JSON="$(python3 - "$ROWS_JSON" "$1" "$2" "$BATCHES" "$SHAPES" <<'PY'
import json, sys
rows = json.loads(sys.argv[1])
stack, status, batches_s, shapes_s = sys.argv[2:6]
batches = [int(x) for x in batches_s.split(',') if x]
shapes = []
for item in shapes_s.split(','):
    if not item:
        continue
    a, b = item.split(':', 1)
    shapes.append((int(a), int(b)))
for input_len, output_len in shapes:
    for batch in batches:
        rows.append({
            "stack": stack,
            "config": "default",
            "gate": "n/a",
            "status": status,
            "metric": "decode_ms_step",
            "batch": batch,
            "input_len": input_len,
            "output_len": output_len,
        })
print(json.dumps(rows, ensure_ascii=False))
PY
)"
}

_activate() {
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  local env_name="$1"
  if conda activate "$env_name" 2>/dev/null; then
    return 0
  fi
  if [[ "$env_name" == "enginetailor-anchors" ]] && conda activate sglang 2>/dev/null; then
    echo "WARN: conda env enginetailor-anchors not found; using local fallback env sglang" >&2
    return 0
  fi
  conda activate "$env_name"
}

echo "=== bench_progress $TS ==="
echo "repo=$REPO git=$GIT_SHA hw=$HW"
echo "model=$MODEL gate_n=$GATE_N anchors in/out=$IN_LEN/$OUT_LEN"
if [[ "$MATRIX" -eq 1 ]]; then
  echo "matrix batches=$BATCHES shapes=$SHAPES prefill_lens=$PREFILL_LENS repeats=$REPEATS warmup=$WARMUP"
fi
echo "logs=$LOGDIR"
echo

# ---------- enginetailor configs ----------
if [[ "$DO_ENGINETAILOR" -eq 1 ]]; then
  _activate "$CONDA_ENGINETAILOR"
  cd "$REPO"

  run_enginetailor() {
    local cfg="$1"
    shift
    local logfile="$LOGDIR/enginetailor_${cfg}.log"
    echo "--- enginetailor config=$cfg ($*) ---"
    # Clear backend env then apply overrides via env KEY=VAL ...
    set +e
    env -u ENGINETAILOR_ATTN_BACKEND -u ENGINETAILOR_NORM_BACKEND "$@" \
      python -m enginetailor.models.qwen3.gate "$GATE_N" 2>&1 | tee "$logfile"
    local rc=${PIPESTATUS[0]}
    set -e
    local row
    row="$(python3 "$RECORD" parse-gate < "$logfile")"
    row="$(python3 -c 'import json,sys; o=json.load(sys.stdin); o["config"]=sys.argv[1]; o["exit"]=int(sys.argv[2]); print(json.dumps(o))' "$cfg" "$rc" <<<"$row")"
    _append_row "$row"
    echo "ROW $row"
    echo
  }

  if [[ "$MATRIX" -eq 1 ]]; then
    logfile="$LOGDIR/enginetailor_matrix.log"
    echo "--- enginetailor matrix ---"
    set +e
    _MATRIX_ARGS=(--model "$MODEL" --batch "$BATCHES" --shape "$SHAPES" \
      --prefill-len "$PREFILL_LENS" --repeats "$REPEATS" --warmup "$WARMUP" --json)
    if [[ "$MATRIX_DECODE" -eq 0 ]]; then _MATRIX_ARGS+=(--prefill-only); fi
    if [[ "$MATRIX_PREFILL" -eq 0 ]]; then _MATRIX_ARGS+=(--decode-only); fi
    python -m enginetailor.models.qwen3.bench_matrix "${_MATRIX_ARGS[@]}" 2>&1 | tee "$logfile"
    rc=${PIPESTATUS[0]}
    set -e
    rows="$(python3 "$RECORD" parse-matrix < "$logfile")"
    _append_rows "$rows" "$rc"
    echo "ROWS $rows"
    echo
  else
    # Default sdpa / reference path.
    run_enginetailor sdpa ENGINETAILOR_ATTN_BACKEND=sdpa ENGINETAILOR_NORM_BACKEND=reference
    # FlashInfer norm only (known SM103 win).
    run_enginetailor fi_norm ENGINETAILOR_ATTN_BACKEND=sdpa ENGINETAILOR_NORM_BACKEND=flashinfer
    # FlashInfer attn + norm.
    run_enginetailor fi_both ENGINETAILOR_ATTN_BACKEND=flashinfer ENGINETAILOR_NORM_BACKEND=flashinfer
  fi
fi

# ---------- external anchors ----------
if [[ "$DO_ANCHORS" -eq 1 ]]; then
  # --- vLLM ---
  if [[ "$DO_VLLM" -eq 1 ]]; then
    _activate "$CONDA_VLLM"
    cd "$REPO"
    if python -c 'import vllm' 2>/dev/null; then
      VER="$(python -c 'import vllm; print(getattr(vllm, "__version__", "?"))')"
      echo "--- vLLM $VER ---"
      set +e
      if [[ "$MATRIX" -eq 1 ]]; then
        : > "$LOGDIR/vllm.log"
        RC=0
        if [[ "$MATRIX_DECODE" -eq 1 ]]; then
          IFS=',' read -r -a _BATCH_ARR <<< "$BATCHES"
          IFS=',' read -r -a _SHAPE_ARR <<< "$SHAPES"
          for shape in "${_SHAPE_ARR[@]}"; do
            in_len="${shape%%:*}"
            out_len="${shape##*:}"
            for batch in "${_BATCH_ARR[@]}"; do
              python scripts/measure_vllm.py --model "$MODEL" --batch "$batch" \
                --input-len "$in_len" --output-len "$out_len" --repeats "$REPEATS" \
                2>&1 | tee -a "$LOGDIR/vllm.log"
              cmd_rc=${PIPESTATUS[0]}
              if [[ "$cmd_rc" -ne 0 ]]; then RC="$cmd_rc"; fi
            done
          done
        fi
        if [[ "$MATRIX_PREFILL" -eq 1 ]]; then
          IFS=',' read -r -a _PREFILL_ARR <<< "$PREFILL_LENS"
          for in_len in "${_PREFILL_ARR[@]}"; do
            python scripts/measure_vllm.py --model "$MODEL" --batch 1 \
              --input-len "$in_len" --output-len 1 --repeats "$REPEATS" --prefill-only \
              2>&1 | tee -a "$LOGDIR/vllm.log"
            cmd_rc=${PIPESTATUS[0]}
            if [[ "$cmd_rc" -ne 0 ]]; then RC="$cmd_rc"; fi
          done
        fi
      else
        python - <<PY 2>&1 | tee "$LOGDIR/vllm.log"
import time, torch
from vllm import LLM, SamplingParams
print("### vLLM $VER")
llm = LLM(model="$MODEL", dtype="bfloat16",
          max_model_len=$IN_LEN+$OUT_LEN+32,
          gpu_memory_utilization=0.45)
sp = SamplingParams(temperature=0.0, max_tokens=$OUT_LEN, ignore_eos=True)
prompt = ("Explain how a KV cache speeds up LLM decoding. ") * 4
llm.generate(["warmup"], SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True))
torch.cuda.synchronize(); t0 = time.perf_counter()
out = llm.generate([prompt], sp)
torch.cuda.synchronize(); dt = time.perf_counter() - t0
n = len(out[0].outputs[0].token_ids)
print(f"vLLM: {dt/n*1e3:.3f} ms/tok ({n/dt:.1f} tok/s) over {n} tokens")
PY
        RC=$?
      fi
      set -e
      if [[ "$MATRIX" -eq 1 ]]; then
        rows="$(python3 "$RECORD" parse-matrix < "$LOGDIR/vllm.log")"
        _append_rows "$rows" "$RC"
        echo "ROWS $rows"
      else
        row="$(python3 "$RECORD" parse-vllm < "$LOGDIR/vllm.log")"
        row="$(python3 -c 'import json,sys; o=json.load(sys.stdin); o["config"]="default"; o["version"]=sys.argv[1]; o["exit"]=int(sys.argv[2]); print(json.dumps(o))' "$VER" "$RC" <<<"$row")"
        _append_row "$row"
        echo "ROW $row"
      fi
      echo
    else
      echo "vLLM: SKIP (not importable in $CONDA_VLLM)"
      if [[ "$MATRIX" -eq 1 ]]; then
        _append_matrix_skip_rows vllm SKIP
      else
        _append_row '{"stack":"vllm","config":"default","gate":"n/a","status":"SKIP"}'
      fi
    fi
  fi

  # --- SGLang ---
  if [[ "$DO_SGLANG" -eq 1 ]]; then
    _activate "$CONDA_SGLANG"
    cd "$REPO"
    if python -c 'import sglang' 2>/dev/null; then
      VER="$(python -c 'import sglang; print(getattr(sglang, "__version__", "?"))')"
      echo "--- SGLang $VER ---"
      if python -c 'import sglang.benchmark.one_batch' 2>/dev/null; then
        BENCH_MOD=sglang.benchmark.one_batch
      else
        BENCH_MOD=sglang.bench_one_batch
      fi
      set +e
      if [[ "$MATRIX" -eq 1 ]]; then
        : > "$LOGDIR/sglang.log"
        RC=0
        if [[ "$MATRIX_DECODE" -eq 1 ]]; then
          IFS=',' read -r -a _BATCH_ARR <<< "$BATCHES"
          IFS=',' read -r -a _SHAPE_ARR <<< "$SHAPES"
          for shape in "${_SHAPE_ARR[@]}"; do
            in_len="${shape%%:*}"
            out_len="${shape##*:}"
            for batch in "${_BATCH_ARR[@]}"; do
              _SGLANG_EXTRA=()
              if [[ -n "$SGLANG_EXTRA_ARGS" ]]; then
                _SGLANG_EXTRA=(--extra-arg "$SGLANG_EXTRA_ARGS")
              fi
              python scripts/measure_sglang.py --model "$MODEL" --batch "$batch" \
                --input-len "$in_len" --output-len "$out_len" \
                "${_SGLANG_EXTRA[@]}" \
                2>&1 | tee -a "$LOGDIR/sglang.log"
              cmd_rc=${PIPESTATUS[0]}
              if [[ "$cmd_rc" -ne 0 ]]; then RC="$cmd_rc"; fi
            done
          done
        fi
      else
        python -m "$BENCH_MOD" --model-path "$MODEL" \
          --batch-size 1 --input-len "$IN_LEN" --output-len "$OUT_LEN" \
          --dtype bfloat16 --mem-fraction-static 0.5 \
          2>&1 | tee "$LOGDIR/sglang.log"
        RC=$?
      fi
      set -e
      if [[ "$MATRIX" -eq 1 ]]; then
        rows="$(python3 "$RECORD" parse-matrix < "$LOGDIR/sglang.log")"
        _append_rows "$rows" "$RC"
        echo "ROWS $rows"
      else
        # Prepend version line so the parser can see it.
        { echo "sglang $VER"; cat "$LOGDIR/sglang.log"; } > "$LOGDIR/sglang.parsed.log"
        row="$(python3 "$RECORD" parse-sglang < "$LOGDIR/sglang.parsed.log")"
        row="$(python3 -c 'import json,sys; o=json.load(sys.stdin); o["config"]="default"; o["version"]=sys.argv[1]; o["exit"]=int(sys.argv[2]); print(json.dumps(o))' "$VER" "$RC" <<<"$row")"
        _append_row "$row"
        echo "ROW $row"
      fi
      echo
    else
      echo "SGLang: SKIP (not importable in $CONDA_SGLANG)"
      if [[ "$MATRIX" -eq 1 ]]; then
        _append_matrix_skip_rows sglang SKIP
      else
        _append_row '{"stack":"sglang","config":"default","gate":"n/a","status":"SKIP"}'
      fi
    fi
  fi
fi

# ---------- record ----------
if [[ -z "$NOTE" ]]; then
  if [[ "$MATRIX" -eq 1 && "$DO_ENGINETAILOR" -eq 1 && "$DO_ANCHORS" -eq 1 ]]; then
    NOTE="matrix ladder"
  elif [[ "$MATRIX" -eq 1 && "$DO_ENGINETAILOR" -eq 1 ]]; then
    NOTE="matrix enginetailor only"
  elif [[ "$MATRIX" -eq 1 ]]; then
    NOTE="matrix anchors only"
  elif [[ "$DO_ENGINETAILOR" -eq 1 && "$DO_ANCHORS" -eq 1 ]]; then
    NOTE="full ladder"
  elif [[ "$DO_ENGINETAILOR" -eq 1 ]]; then
    NOTE="enginetailor only"
  else
    NOTE="anchors only"
  fi
fi

printf '%s\n' "$ROWS_JSON" > "$LOGDIR/rows.json"
export ENGINETAILOR_PROGRESS_NOTE="$NOTE"
RUN_JSON="$(
  ENGINETAILOR_PROGRESS_TS="$TS" \
  ENGINETAILOR_PROGRESS_GIT="$GIT_SHA" \
  ENGINETAILOR_PROGRESS_HW="$HW" \
  ENGINETAILOR_PROGRESS_MODEL="$MODEL" \
  ENGINETAILOR_PROGRESS_GATE_N="$GATE_N" \
  ENGINETAILOR_PROGRESS_IN="$IN_LEN" \
  ENGINETAILOR_PROGRESS_OUT="$OUT_LEN" \
  ENGINETAILOR_PROGRESS_MATRIX="$MATRIX" \
  ENGINETAILOR_PROGRESS_BATCHES="$BATCHES" \
  ENGINETAILOR_PROGRESS_SHAPES="$SHAPES" \
  ENGINETAILOR_PREFILL_LENS="$PREFILL_LENS" \
  ENGINETAILOR_PROGRESS_REPEATS="$REPEATS" \
  ENGINETAILOR_PROGRESS_WARMUP="$WARMUP" \
  ENGINETAILOR_PROGRESS_LOGDIR="$LOGDIR" \
  python3 - <<'PY'
import json, os
rows = json.load(open(os.environ["ENGINETAILOR_PROGRESS_LOGDIR"] + "/rows.json"))
print(json.dumps({
  "ts": os.environ["ENGINETAILOR_PROGRESS_TS"],
  "git": os.environ["ENGINETAILOR_PROGRESS_GIT"],
  "hw": os.environ["ENGINETAILOR_PROGRESS_HW"],
  "model": os.environ["ENGINETAILOR_PROGRESS_MODEL"],
  "shape": {
    "gate_n": int(os.environ["ENGINETAILOR_PROGRESS_GATE_N"]),
    "batch": 1,
    "anchor_in": int(os.environ["ENGINETAILOR_PROGRESS_IN"]),
    "anchor_out": int(os.environ["ENGINETAILOR_PROGRESS_OUT"]),
    "matrix": os.environ.get("ENGINETAILOR_PROGRESS_MATRIX") == "1",
    "batches": os.environ.get("ENGINETAILOR_PROGRESS_BATCHES", ""),
    "shapes": os.environ.get("ENGINETAILOR_PROGRESS_SHAPES", ""),
    "prefill_lens": os.environ.get("ENGINETAILOR_PREFILL_LENS", ""),
    "repeats": int(os.environ.get("ENGINETAILOR_PROGRESS_REPEATS", "0") or 0),
    "warmup": int(os.environ.get("ENGINETAILOR_PROGRESS_WARMUP", "0") or 0),
  },
  "note": os.environ.get("ENGINETAILOR_PROGRESS_NOTE", ""),
  "logdir": os.environ["ENGINETAILOR_PROGRESS_LOGDIR"],
  "rows": rows,
}, ensure_ascii=False))
PY
)"

echo "=== run summary ==="
echo "$RUN_JSON" | python3 -m json.tool

if [[ "$DRY" -eq 1 ]]; then
  echo "(dry-run: not appending to $JSONL)"
else
  printf '%s\n' "$RUN_JSON" | python3 "$RECORD" append --file "$JSONL"
  python3 "$RECORD" render --jsonl "$JSONL" --out "$MD"
  echo "updated $JSONL and $MD"
fi

echo "bench_progress: DONE"
