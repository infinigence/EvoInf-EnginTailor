#!/usr/bin/env bash
# Run the repository's complete test suite with pytest, without pretending a
# missing collector or a known-broken tree is green.
#
# The CI workflow used to end with `python -m unittest discover -s tests`, which
# silently skips every module-level `def test_*` function (~1,600 tests).  This
# script runs pytest so those functions execute, and `--baseline` lets a
# repository with known failures gate only on NEW ones instead of hiding them.
#
# Usage:
#   scripts/run-tests.sh [options] [-- EXTRA_PYTEST_ARGS...]
#
# Options:
#   --python PATH          Interpreter to use (default: $PYTHON or python3).
#   --baseline FILE        Run, compare failures with FILE, exit non-zero only
#                          when a failure is NOT in the recorded set.
#   --write-baseline FILE  Run and record the current failure set in FILE.
#                          This is a record, not a pass.
#   --junit FILE           Keep the raw JUnit XML at FILE (default: temp file).
#   --device               Also run tests marked `device` (real Metal/MLX work
#                          and the shared accelerator lock).  Default: CPU only.
#                          If another lane holds the device, the device tests are
#                          skipped with the holder named, not waited on.
#   --timeout SECONDS      Per-test-phase bound (default: 300; 0 disables).
#                          A test that exceeds it fails instead of hanging.
#   --max-load LOAD        Soft device-lane load ceiling for --device (default:
#                          max(4, 2 x CPU count), or ENGINETAILOR_TEST_MAX_LOAD).
#   --tests PATH           What to collect (default: tests/).  A focused run
#                          keeps the same lane/preflight/timeout semantics.
#   -h, --help             Show this help.
#
# Device lane: a test is `device` only when marked `pytest.mark.device`.  The
# CPU-only default keeps a shared host safe while another lane measures; a CPU
# test that touches the shared device lock fails fast by design.
#
# Exit codes:
#   0  every test passed, or (with --baseline) no failure is new
#   1  a test failed, a module failed to import, or (with --baseline) a new
#      failure appeared
#   2  the script could not run pytest, pytest was interrupted, an option is
#      invalid, or the baseline was recorded on a different environment
#
# A baseline is environment-specific: record and compare it with the same
# interpreter, platform and pytest plugin set.  `scripts/test_inventory.py`
# stores that metadata with the failure set and `--baseline` refuses (exit 2)
# to compare across environments.  The script runs from the repository root, so
# FILE and --junit paths are relative to that root.

set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${PYTHON:-python3}
BASELINE=""
WRITE_BASELINE=""
JUNIT=""
DEVICE=0
TIMEOUT=300
MAX_LOAD=""
TEST_TARGET="tests/"
PYTEST_ARGS=()

usage() {
    sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

die() {
    printf 'run-tests: %s\n' "$*" >&2
    exit 2
}

require_value() {
    [[ $# -ge 2 && -n "$2" ]] || die "$1 needs a value"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --python)
            require_value "$@"
            PYTHON_BIN=$2
            shift 2
            ;;
        --python=*)
            PYTHON_BIN=${1#*=}
            shift
            ;;
        --baseline)
            require_value "$@"
            BASELINE=$2
            shift 2
            ;;
        --baseline=*)
            BASELINE=${1#*=}
            [[ -n "$BASELINE" ]] || die "--baseline needs a file"
            shift
            ;;
        --write-baseline)
            require_value "$@"
            WRITE_BASELINE=$2
            shift 2
            ;;
        --write-baseline=*)
            WRITE_BASELINE=${1#*=}
            [[ -n "$WRITE_BASELINE" ]] || die "--write-baseline needs a file"
            shift
            ;;
        --junit)
            require_value "$@"
            JUNIT=$2
            shift 2
            ;;
        --junit=*)
            JUNIT=${1#*=}
            shift
            ;;
        --device)
            DEVICE=1
            shift
            ;;
        --timeout)
            require_value "$@"
            TIMEOUT=$2
            shift 2
            ;;
        --timeout=*)
            TIMEOUT=${1#*=}
            shift
            ;;
        --max-load)
            require_value "$@"
            MAX_LOAD=$2
            shift 2
            ;;
        --max-load=*)
            MAX_LOAD=${1#*=}
            shift
            ;;
        --tests)
            require_value "$@"
            TEST_TARGET=$2
            shift 2
            ;;
        --tests=*)
            TEST_TARGET=${1#*=}
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            PYTEST_ARGS=("$@")
            break
            ;;
        *)
            die "unknown argument: $1 (put pytest arguments after --)"
            ;;
    esac
done

[[ -z "$BASELINE" || -z "$WRITE_BASELINE" ]] \
    || die "--baseline and --write-baseline are mutually exclusive"
[[ -n "$PYTHON_BIN" ]] || die "empty --python value"
[[ -f "$ROOT/scripts/test_inventory.py" ]] \
    || die "scripts/test_inventory.py is missing"
[[ -f "$ROOT/scripts/device_lane.py" ]] \
    || die "scripts/device_lane.py is missing"
[[ -n "$TEST_TARGET" ]] || die "--tests needs a path"
[[ "$TIMEOUT" =~ ^[0-9]+([.][0-9]+)?$ ]] \
    || die "--timeout needs a non-negative number of seconds, got: $TIMEOUT"
if [[ -n "$MAX_LOAD" ]]; then
    [[ "$MAX_LOAD" =~ ^[0-9]+([.][0-9]+)?$ ]] \
        || die "--max-load needs a non-negative number, got: $MAX_LOAD"
fi

# Tests start `python` (and archive helpers) as subprocesses.  Selecting an
# interpreter by path does not normally put its directory on PATH, so do it
# here: otherwise a correct test fails with "python: command not found" just
# because the caller did not activate the virtualenv.
RESOLVED_PYTHON=$(command -v "$PYTHON_BIN" 2>/dev/null || true)
[[ -n "$RESOLVED_PYTHON" ]] || die "interpreter not found: $PYTHON_BIN"
PYTHON_BIN=$RESOLVED_PYTHON
if [[ "$PYTHON_BIN" == */* ]]; then
    PYTHON_DIR=$(cd "$(dirname "$PYTHON_BIN")" && pwd)
    export PATH="$PYTHON_DIR:$PATH"
fi

cd "$ROOT" || die "cannot enter the repository root: $ROOT"

TMPDIR_ROOT=${TMPDIR:-/tmp}
TMP=$(mktemp -d "$TMPDIR_ROOT/enginetailor-tests.XXXXXX") \
    || die "cannot create a temporary directory"
cleanup() {
    rm -rf "$TMP"
}
trap cleanup EXIT

if ! PYTEST_VERSION=$("$PYTHON_BIN" -m pytest --version 2>&1); then
    cat >&2 <<EOF
run-tests: pytest is not available for this interpreter:
  $PYTHON_BIN

The suite uses pytest.  Install it in the interpreter you use for this
checkout, or select another interpreter:

  $PYTHON_BIN -m pip install pytest pytest-subtests
  scripts/run-tests.sh --python /path/to/python

Refusing to report a pass when no tests can be collected.
EOF
    exit 2
fi

if [[ -z "$JUNIT" ]]; then
    JUNIT="$TMP/junit.xml"
fi

printf 'run-tests: %s\n' "$PYTEST_VERSION"
printf 'run-tests: %s -m pytest %s --continue-on-collection-errors -q\n' \
    "$PYTHON_BIN" "$TEST_TARGET"

LANE_ARGS=(--test-timeout "$TIMEOUT")
if [[ "$DEVICE" -eq 1 ]]; then
    LANE_ARGS+=(--device)
    # Informational preflight; the pytest conftest takes (or refuses) the real
    # locks, so a race here cannot start device work on a held device.
    if [[ -n "$MAX_LOAD" ]]; then
        DEVICE_STATE=$("$PYTHON_BIN" "$ROOT/scripts/device_lane.py" --max-load "$MAX_LOAD" 2>&1) || true
    else
        DEVICE_STATE=$("$PYTHON_BIN" "$ROOT/scripts/device_lane.py" 2>&1) || true
    fi
    printf 'run-tests: device preflight: %s\n' "$DEVICE_STATE"
    if [[ -n "$MAX_LOAD" ]]; then
        # The conftest re-probes; make it judge by the same ceiling.
        export ENGINETAILOR_TEST_MAX_LOAD="$MAX_LOAD"
    fi
else
    printf 'run-tests: CPU-only lane (device tests skipped; pass --device to include them)\n'
fi

export ENGINETAILOR_TEST_RUNNER=run-tests.sh
set +e
"$PYTHON_BIN" -m pytest "$TEST_TARGET" \
    --continue-on-collection-errors \
    -q \
    --junitxml="$JUNIT" \
    ${LANE_ARGS[@]+"${LANE_ARGS[@]}"} \
    ${PYTEST_ARGS[@]+"${PYTEST_ARGS[@]}"}
RC=$?
set -e

if [[ ! -s "$JUNIT" ]]; then
    die "pytest produced no JUnit report (exit $RC); see the output above"
fi
if [[ "$RC" -ne 0 && "$RC" -ne 1 ]]; then
    die "pytest exited $RC (interrupted or usage error); refusing to interpret partial results"
fi

if [[ -n "$WRITE_BASELINE" ]]; then
    "$PYTHON_BIN" "$ROOT/scripts/test_inventory.py" baseline \
        --junit "$JUNIT" --write "$WRITE_BASELINE"
    printf 'run-tests: recorded the current failure set in %s (not a pass)\n' \
        "$WRITE_BASELINE"
    exit 0
fi

if [[ -n "$BASELINE" ]]; then
    set +e
    "$PYTHON_BIN" "$ROOT/scripts/test_inventory.py" baseline \
        --junit "$JUNIT" --check "$BASELINE"
    COMPARE_RC=$?
    set -e
    if [[ "$COMPARE_RC" -eq 0 ]]; then
        printf 'run-tests: no new failures beyond the recorded baseline\n'
    fi
    exit "$COMPARE_RC"
fi

if [[ "$RC" -eq 0 ]]; then
    printf 'run-tests: all collected tests passed\n'
else
    printf 'run-tests: pytest reported failures (exit %s)\n' "$RC" >&2
fi
exit "$RC"
