#!/usr/bin/env bash
# Run the public pytest suite from any directory. Keep the historical entry
# point and the useful selectors without requiring private runner modules.
set -euo pipefail

python_bin=${PYTHON:-python3}
target=tests
options=()
while (( $# )); do
  case "$1" in
    --python) python_bin=${2:?--python requires an interpreter}; shift 2 ;;
    --python=*) python_bin=${1#*=}; shift ;;
    --tests) target=${2:?--tests requires a path}; shift 2 ;;
    --tests=*) target=${1#*=}; shift ;;
    --junit) options+=("--junitxml=${2:?--junit requires a path}"); shift 2 ;;
    --junit=*) options+=("--junitxml=${1#*=}"); shift ;;
    -h|--help)
      echo 'Usage: scripts/run-tests.sh [--python PATH] [--tests PATH] [--junit FILE] [-- PYTEST_ARGS...]'
      echo 'Runs CPU tests. Use python -m pytest directly for hardware tests on the target host.'
      exit 0 ;;
    --) shift; break ;;
    *) echo "Unsupported option: $1. See --help." >&2; exit 2 ;;
  esac
done

interpreter=$(command -v "$python_bin") || { echo "Interpreter not found: $python_bin" >&2; exit 2; }
bindir=$(cd "$(dirname "$interpreter")" && pwd)
export PATH="$bindir:$PATH"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "$bindir/$(basename "$interpreter")" -m pytest -q -m 'not device' "$target" ${options[@]+"${options[@]}"} "$@"
