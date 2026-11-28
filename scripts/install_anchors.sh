#!/usr/bin/env bash
# Install SGLang (and matching torch) into conda env enginetailor-anchors.
#
#   scripts/install_anchors.sh                 # auto-detect GPU → sm100|sm103
#   scripts/install_anchors.sh --target sm103
#   scripts/install_anchors.sh --target sm100
#   scripts/install_anchors.sh --target sm100-cu129   # legacy CUDA 12
#   ENGINETAILOR_TARGET=sm103 scripts/install_anchors.sh
#
# Profiles: targets/<name>.env  (CUDA index / torch pin — not hardcoded in this script)
# Package pin: environments/requirements-anchors.txt  (sglang==0.5.15)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_ARG="auto"
ENV_NAME="${ENGINETAILOR_ANCHORS_ENV:-enginetailor-anchors}"
PREFIX=""
SKIP_TORCH=0
DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET_ARG="${2:-}"; shift 2 ;;
    --env) ENV_NAME="${2:-}"; shift 2 ;;
    --prefix) PREFIX="${2:-}"; shift 2 ;;
    --skip-torch) SKIP_TORCH=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help)
      sed -n '2,16p' "$0"
      exit 0
      ;;
    *)
      echo "unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

detect_prefix() {
  if [[ -n "$PREFIX" ]]; then
    echo "$PREFIX"
    return
  fi
  if [[ -n "${ENGINETAILOR_PREFIX:-}" ]]; then
    echo "$ENGINETAILOR_PREFIX"
    return
  fi
  # Prefer a large data mount when present (set ENGINETAILOR_PREFIX to point at one).
  for cand in \
      "$HOME"; do
    if [[ -d "$cand" ]]; then
      echo "$cand"
      return
    fi
  done
  echo "$HOME"
}

PREFIX="$(detect_prefix)"
# Prefer $PREFIX/.tmp + .cache when writable; else $PREFIX/enginetailor-data/...
if mkdir -p "$PREFIX/.tmp" "$PREFIX/.cache/pip" 2>/dev/null; then
  export TMPDIR="${TMPDIR:-$PREFIX/.tmp}"
  export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PREFIX/.cache/pip}"
else
  mkdir -p "$PREFIX/enginetailor-data/tmp" "$PREFIX/enginetailor-data/cache/pip"
  export TMPDIR="${TMPDIR:-$PREFIX/enginetailor-data/tmp}"
  export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PREFIX/enginetailor-data/cache/pip}"
fi
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"


detect_target() {
  if [[ -n "${ENGINETAILOR_TARGET:-}" && "$TARGET_ARG" == "auto" ]]; then
    echo "$ENGINETAILOR_TARGET"
    return
  fi
  if [[ "$TARGET_ARG" != "auto" ]]; then
    echo "$TARGET_ARG"
    return
  fi
  local name cap
  name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr -d '\r' || true)"
  case "$name" in
    *SM103*|*SM103*) echo sm103; return ;;
    *SM100*|*SM100*) echo sm100; return ;;
  esac
  # Fallback: compute capability via python (if any torch is importable) or nvidia-smi.
  cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' \r' || true)"
  case "$cap" in
    10.3) echo sm103; return ;;   # sm_103
    10.0|10.1) echo sm100; return ;;
  esac
  echo "cannot auto-detect target (gpu='$name' cap='$cap'); pass --target sm100|sm103" >&2
  exit 1
}

TARGET="$(detect_target)"
PROFILE="$REPO/targets/${TARGET}.env"
COMMON="$REPO/targets/common.env"
REQ="$REPO/environments/requirements-anchors.txt"

[[ -f "$PROFILE" ]] || { echo "missing profile: $PROFILE" >&2; exit 1; }
[[ -f "$REQ" ]] || { echo "missing $REQ" >&2; exit 1; }

# shellcheck disable=SC1090
set -a
[[ -f "$COMMON" ]] && source "$COMMON"
# shellcheck disable=SC1090
source "$PROFILE"
set +a

ENV_NAME="${ENGINETAILOR_ANCHORS_ENV:-$ENV_NAME}"

echo "=== install_anchors ==="
echo "target=$ENGINETAILOR_TARGET  sm=$ENGINETAILOR_SM  cuda_tag=$ENGINETAILOR_CUDA_TAG"
echo "env=$ENV_NAME  prefix=$PREFIX"
echo "torch=$ENGINETAILOR_TORCH_VERSION ($ENGINETAILOR_TORCH_INDEX)"
echo "TMPDIR=$TMPDIR  PIP_CACHE_DIR=$PIP_CACHE_DIR"
echo "sglang pin: $(grep -E '^sglang==' "$REQ" || echo from $REQ)"
echo

if [[ "$DRY" -eq 1 ]]; then
  echo "(dry-run) would: conda activate $ENV_NAME; pip install torch==$ENGINETAILOR_TORCH_VERSION --index-url $ENGINETAILOR_TORCH_INDEX; pip install -r $REQ"
  exit 0
fi

# shellcheck disable=SC1091
source "$PREFIX/miniconda3/etc/profile.d/conda.sh" 2>/dev/null \
  || source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null \
  || source "$HOME/anaconda3/etc/profile.d/conda.sh" 2>/dev/null \
  || { echo "conda not found" >&2; exit 1; }

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "creating conda env $ENV_NAME (python ${ENGINETAILOR_PYTHON:-3.12})"
  conda create -y -n "$ENV_NAME" "python=${ENGINETAILOR_PYTHON:-3.12}" pip
  if [[ -n "${ENGINETAILOR_CONDA_EXTRAS:-}" ]]; then
    # shellcheck disable=SC2086
    conda install -y -n "$ENV_NAME" -c conda-forge $ENGINETAILOR_CONDA_EXTRAS || true
  fi
fi

conda activate "$ENV_NAME"

python -m pip install -U pip setuptools wheel

if [[ "$SKIP_TORCH" -eq 0 ]]; then
  echo "--- torch $ENGINETAILOR_TORCH_VERSION ($ENGINETAILOR_CUDA_TAG) ---"
  python -m pip install \
    "torch==${ENGINETAILOR_TORCH_VERSION}" torchvision torchaudio \
    --index-url "$ENGINETAILOR_TORCH_INDEX"
fi

echo "--- sglang from $REQ ---"
# shellcheck disable=SC2086
python -m pip install -r "$REQ" ${ENGINETAILOR_SGLANG_EXTRA:-}

if [[ -n "${ENGINETAILOR_SGL_KERNEL_INDEX:-}" ]]; then
  echo "--- force sglang-kernel / sgl-deep-gemm from $ENGINETAILOR_SGL_KERNEL_INDEX (CUDA 12 path) ---"
  python -m pip install --force-reinstall sglang-kernel \
    --index-url "$ENGINETAILOR_SGL_KERNEL_INDEX" || \
  python -m pip install --force-reinstall sgl-kernel \
    --index-url "$ENGINETAILOR_SGL_KERNEL_INDEX" || true
  python -m pip install --force-reinstall sgl-deep-gemm \
    --index-url "$ENGINETAILOR_SGL_KERNEL_INDEX" --no-deps || true
fi

echo "--- verify ---"
python - <<'PY'
import sglang, torch
print("sglang", getattr(sglang, "__version__", "?"))
print("torch", torch.__version__)
print("cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
    print("cc", ".".join(map(str, torch.cuda.get_device_capability(0))))
PY

echo
echo "install_anchors: DONE (target=$ENGINETAILOR_TARGET env=$ENV_NAME)"
echo "next: scripts/bench_progress.sh --anchors-only"
