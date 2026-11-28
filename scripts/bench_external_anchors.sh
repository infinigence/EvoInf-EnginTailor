#!/usr/bin/env bash
# External production-engine anchors on the SAME box / model / shape.
#
#   scripts/bench_external_anchors.sh
#
# Prefer the dedicated conda env `enginetailor-anchors` (SGLang / optional vLLM live
# there so `enginetailor` stays a clean substrate stack). Writes markdown to stdout.
#
# One-time install (auto-detects SM100 vs SM103 via targets/*.env):
#   scripts/install_anchors.sh
#
# For the full optimization ladder (enginetailor configs + anchors + ledger):
#   scripts/bench_progress.sh
set -euo pipefail

MODEL="${ENGINETAILOR_ANCHOR_MODEL:-Qwen/Qwen3-4B}"
IN_LEN="${ENGINETAILOR_ANCHOR_IN:-64}"
OUT_LEN="${ENGINETAILOR_ANCHOR_OUT:-256}"
DATE_UTC="$(date -u +%Y-%m-%d)"

if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate enginetailor-anchors 2>/dev/null || true
fi

echo "## external anchors ($DATE_UTC)"
echo "model=$MODEL input_len=$IN_LEN output_len=$OUT_LEN batch=1"
echo "python=$("${PYTHON:-python3}" -c 'import sys; print(sys.executable)')"
echo

# --- vLLM ---
if "${PYTHON:-python3}" -c 'import vllm' 2>/dev/null; then
  VER="$("${PYTHON:-python3}" -c 'import vllm; print(getattr(vllm, "__version__", "?"))')"
  echo "### vLLM $VER"
  set +e
  OUT="$("${PYTHON:-python3}" - <<PY
import time, torch
from vllm import LLM, SamplingParams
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
)"
  RC=$?
  set -e
  echo "$OUT" | tail -20
  if [ $RC -ne 0 ]; then
    echo "vLLM: PENDING (bench failed, exit $RC)"
  fi
else
  echo "vLLM: PENDING — create env enginetailor-anchors and pip install vllm (+ conda-forge ffmpeg)"
fi
echo

# --- SGLang ---
if "${PYTHON:-python3}" -c 'import sglang' 2>/dev/null; then
  VER="$("${PYTHON:-python3}" -c 'import sglang; print(getattr(sglang, "__version__", "?"))')"
  echo "### SGLang $VER"
  set +e
  # Prefer new module path; fall back to deprecated alias.
  if "${PYTHON:-python3}" -c 'import sglang.benchmark.one_batch' 2>/dev/null; then
    BENCH_MOD=sglang.benchmark.one_batch
  else
    BENCH_MOD=sglang.bench_one_batch
  fi
  OUT="$("${PYTHON:-python3}" -m "$BENCH_MOD" --model-path "$MODEL" \
    --batch-size 1 --input-len "$IN_LEN" --output-len "$OUT_LEN" \
    --dtype bfloat16 --mem-fraction-static 0.5 2>&1)"
  RC=$?
  set -e
  echo "$OUT" | tail -40
  if [ $RC -ne 0 ]; then
    echo "SGLang: PENDING (bench failed, exit $RC)"
  fi
else
  echo "SGLang: PENDING — run scripts/install_anchors.sh (see environments/requirements-anchors.txt)"
fi
