#!/usr/bin/env bash
# The ORCHESTRATOR's independent verification of a worker branch — the final
# authority before a merge decision. Don't take the worker's word for any of it.
#
#   orchestrate/verify.sh <slug>
#
# Order matters: the guard runs FIRST because a branch that edited the judges
# or the oracle makes every subsequent number meaningless (the teacher-forced
# gate compares graph-vs-eager INSIDE the worktree — an edited oracle passes
# its own gate self-consistently).
#
#   0. contract — TASK.md still matches its dispatch-time compiled brief [CPU]
#   1. guard    — judges + oracle untouched (committed AND uncommitted)   [CPU]
#   2. smoke    — structural floor in the worktree                        [CPU]
#   3. gate     — the acceptance authority, re-run with YOUR own eyes     [GPU]
#
# On a CPU-only machine steps 1-2 still run; step 3 fails with a clear message
# and must be re-run on the target hardware before any merge.
set -euo pipefail

SLUG="${1:?usage: verify.sh <slug>}"
[[ "$SLUG" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$SLUG" != *..* ]] || {
  echo "invalid slug: $SLUG" >&2
  exit 1
}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WT="$(cd "$REPO/.." && pwd)/enginetailor-$SLUG"
BRANCH="task/$SLUG"
PYTHON_BIN="${ENGINETAILOR_PYTHON:-python3}"
ACCELERATOR_LOCK="${ENGINETAILOR_ACCELERATOR_LOCK:-}"
# Scripts invoked by path (guard.py, acceptance_runner.py) need the repo root
# on PYTHONPATH so `import orchestrate` resolves outside `python -m`.
export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"

[ -d "$WT" ] || { echo "no worktree: $WT" >&2; exit 1; }

run_on_accelerator() {
  if [ -z "$ACCELERATOR_LOCK" ]; then
    "$@"
    return
  fi
  "$PYTHON_BIN" "$REPO/orchestrate/lock_run.py" --lock "$ACCELERATOR_LOCK" -- "$@"
}

# Gate config resolution (precision, fp8 attribute, gate module, environment)
# and the faithful/negative-control execution path live in
# orchestrate/acceptance_runner.py + verify_config.py — running them in Python
# keeps this script Bash-3.2-safe on macOS (no mapfile/readarray, no empty-array
# expansion under `set -u`) and identical across Mac and GPU boxes. The Mac
# accelerator (Metal) exclusivity is preserved by wrapping the runner in the
# portable POSIX lock runner above via ENGINETAILOR_ACCELERATOR_LOCK.

echo "=== verify $SLUG (branch $BRANCH) ==="
echo "--- 0/3 task contract integrity ---"
if [ -f "$WT/.task-contract.json" ]; then
  (
    cd "$REPO"
    "$PYTHON_BIN" -m orchestrate.task_contract "$WT/TASK.md" \
      --repo-root "$WT" \
      --check-compiled "$WT/.task-contract.json"
  )
else
  echo "task contract: LEGACY — no compiled brief (worktree predates contract v1)"
fi
echo "--- 1/3 oracle guard ---"
"$PYTHON_BIN" "$REPO/orchestrate/guard.py" "$BRANCH" --worktree "$WT" --warnings-as-errors

echo "--- 2/3 smoke (in worktree) ---"
SMOKE_MODULE="$("$PYTHON_BIN" -c 'from pathlib import Path; import sys; from orchestrate.verify_config import resolve; print(resolve(Path(sys.argv[1])).get("smoke_module", "enginetailor.smoke"))' "$WT")"
(cd "$WT" && "$PYTHON_BIN" -m "$SMOKE_MODULE" >/dev/null)
echo "smoke: PASS ($SMOKE_MODULE)"

if [ "${ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED:-0}" = "1" ]; then
  echo "--- semantic output comparison review ---"
  SEMANTIC_BASELINE="${ENGINETAILOR_SEMANTIC_BASELINE:-$(cat "$WT/.task-base")}"
  SEMANTIC_SCRIPT="$("$PYTHON_BIN" -c 'from pathlib import Path; import sys; from orchestrate.verify_config import resolve; from orchestrate.gate_registry import capability; module = capability(resolve(Path(sys.argv[1]))["gate_module"]).semantic_module; root = Path(sys.argv[2]); print(root.joinpath(*module.split(".")).with_suffix(".py") if module else root / "orchestrate/semantic_compare.py")' "$WT" "$REPO")"
  SEMANTIC_COMMAND=(
    env PYTHONSAFEPATH=1 "$PYTHON_BIN" "$SEMANTIC_SCRIPT" --check-review
    --candidate-worktree "$WT" --baseline "$SEMANTIC_BASELINE"
    --baseline-variant "${ENGINETAILOR_SEMANTIC_BASELINE_VARIANT:-public}"
    --candidate-variant "${ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT:-public}"
    --output "$WT/runs/$SLUG/semantic"
  )
  if [ -n "${ENGINETAILOR_MODEL_DIR:-}" ]; then
    SEMANTIC_COMMAND+=(--snapshot "$ENGINETAILOR_MODEL_DIR")
  fi
  if [ -n "${ENGINETAILOR_SEMANTIC_REFERENCE:-}" ]; then
    SEMANTIC_COMMAND+=(--reference "$ENGINETAILOR_SEMANTIC_REFERENCE")
  fi
  "${SEMANTIC_COMMAND[@]}"
fi

echo "--- 3/3 acceptance gate (in worktree) ---"
run_on_accelerator "$PYTHON_BIN" "$REPO/orchestrate/acceptance_runner.py" "$WT"

echo "--- bonus: negative control (gate must convict) ---"
run_on_accelerator "$PYTHON_BIN" "$REPO/orchestrate/acceptance_runner.py" "$WT" --negative-control

echo
echo "verify: ALL GREEN — eligible for a merge decision."
echo "next: EXPERIENCE.md line, orchestrate/archive.sh $SLUG, then merge or keep on branch."
echo "optional mixed-workload benches (not merge blockers):"
echo "  (cd $WT && python3 -m enginetailor.models.qwen3.bench_prefill 64 256 1024)"
echo "  (cd $WT && python3 -m enginetailor.models.qwen3.bench_batch)"
echo "  (cd $WT && python3 -m enginetailor.models.qwen3.bench_prefix)"
echo "progress ladder vs SGLang/vLLM (record after a latency claim):"
echo "  (cd $REPO && scripts/bench_progress.sh --enginetailor-only --note \"$SLUG\")"
echo "  # or full: scripts/bench_progress.sh --note \"$SLUG\""
echo "  # ledger: docs/PROGRESS.md  /  docs/progress.jsonl"
