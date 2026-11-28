#!/usr/bin/env bash
# Check a WORKER subagent: recent pane output + done-status + result.
#
#   orchestrate/watch.sh <slug>
#
# Done signal is file-based (robust): the worker writes RESULT.md and prints
# TASK-DONE <slug>. If RESULT.md exists, this prints it. Otherwise it shows the
# last lines of the worker's pane so you can see live progress.
set -euo pipefail

SLUG="${1:?usage: watch.sh <slug>}"
SESSION="enginetailor-$SLUG"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WT="$(cd "$REPO/.." && pwd)/enginetailor-$SLUG"

echo "=== worker $SLUG ==="
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "--- pane (last 30 lines) ---"
  tmux capture-pane -t "$SESSION" -p | tail -30
else
  echo "(no live tmux session $SESSION)"
fi
echo

# RESULT.md is the authoritative done signal. (The TASK-DONE line is only a
# human marker — it can't be used for detection because it echoes in the prompt.)
if [ -f "$WT/RESULT.md" ]; then
  echo "### DONE — $WT/RESULT.md ###"
  cat "$WT/RESULT.md"
else
  echo "status: RUNNING (no RESULT.md yet)"
fi
