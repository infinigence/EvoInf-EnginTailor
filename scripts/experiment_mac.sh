#!/usr/bin/env bash
# One command; an isolated environment is provisioned once, weights stay offline.
set -euo pipefail
cd "$(dirname "$0")/.."
python="${ENGINETAILOR_PYTHON:-}"
if [[ -z "$python" ]]; then
  command -v uv >/dev/null || { echo 'Install uv, or set ENGINETAILOR_PYTHON to the pinned environment.' >&2; exit 1; }
  pins=(environments/requirements-mac.lock environments/requirements-metalinfer.txt)
  digest="$(cat "${pins[@]}" | shasum -a 256 | cut -c1-16)"
  venv="${ENGINETAILOR_VENV:-$HOME/.cache/enginetailor/venvs/mac-$digest}"
  if [[ ! -x "$venv/bin/python" ]]; then
    uv venv --python 3.14 "$venv"
  fi
  uv pip sync --python "$venv/bin/python" "${pins[@]}"
  python="$venv/bin/python"
fi
# macOS 27 SDK stubs are incompatible with the linker on this test host.
# Keep an explicit user selection; use the installed, verified SDK otherwise.
if [[ -z "${SDKROOT:-}" && -d /Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk ]]; then
  export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk
fi
action=run
if [[ "${1:-}" == "--optimize" || "${1:-}" == "--optimize-check" ]]; then
  optimize_action=run
  [[ "$1" != "--optimize-check" ]] || optimize_action=check
  shift
  export ENGINETAILOR_VENV="$(cd "$(dirname "$python")/.." && pwd)"
  exec "$python" -m enginetailor reproduce "$optimize_action" targets/qwen3-06b-m4-bf16/optimization.json \
    --offline --detach --semantic-review \
    --intake targets/qwen3-06b-m4-bf16/ecosystem/intake.json "$@"
fi
if [[ "${1:-}" == "--qa" ]]; then
  action=qa
  shift
fi
exec "$python" -m enginetailor experiment "$action" "$@"
