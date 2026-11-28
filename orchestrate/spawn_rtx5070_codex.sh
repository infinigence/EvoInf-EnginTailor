#!/usr/bin/env bash
# Spawn a Codex /goal worker for an RTX 5070 ASSISTED edge task.
#   orchestrate/spawn_rtx5070_codex.sh <slug> [task-file]
set -euo pipefail

SLUG="${1:?usage: spawn_rtx5070_codex.sh <slug> [task-file]}"
TASKFILE="${2:-tasks/${SLUG}.md}"
MODEL="${ENGINETAILOR_MODEL:-gpt-5.5}"
EFFORT="${ENGINETAILOR_REASONING_EFFORT:-xhigh}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WT="$(cd "$REPO/.." && pwd)/enginetailor-$SLUG"
SESSION="enginetailor-$SLUG"

[ -f "$REPO/$TASKFILE" ] || { echo "no task file: $REPO/$TASKFILE" >&2; exit 1; }

if [ ! -d "$WT" ]; then
  git -C "$REPO" worktree add "$WT" -b "task/$SLUG"
fi
cp "$REPO/$TASKFILE" "$WT/TASK.md"
rsync -a --delete --exclude '__pycache__' --exclude '*.pyc' "$REPO/enginetailor/" "$WT/enginetailor/"
for rel in AGENTS.md README.md EXPERIENCE.md docs scripts environments orchestrate tasks recipes scratch; do
  if [ -e "$REPO/$rel" ]; then
    rsync -a "$REPO/$rel" "$WT/"
  fi
done
date -u +%Y-%m-%dT%H:%M:%SZ > "$WT/.task-started"

DIRECTIVE="Read TASK.md in this directory and carry it out fully and autonomously. Do not ask questions — decide and act. Package is enginetailor. ASSISTED RTX 5070 edge cell: conda activate enginetailor (NOT sglang/SM100). EVERY GPU command must run under flock /tmp/enginetailor-rtx5070-gpu.lock so the three parallel arms do not thrash 8GB VRAM. Acceptance: python -m enginetailor.models.qwen35.gate 128 GATE PASS (+ --negative-control after engine changes; gate 256 if lossy). Unload Ollama before enginetailor GPU work. Keep nvidia-cutlass-dsl==4.5.3. Never edit oracle forward/_full_attn/_gdn. When finished: commit, write RESULT.md, print TASK-DONE ${SLUG}"

GOAL_TEXT="Complete TASK.md for slug ${SLUG} on RTX 5070 Laptop WSL2. conda activate enginetailor. Use flock /tmp/enginetailor-rtx5070-gpu.lock for all GPU work. gate_qwen35 128. RESULT.md + TASK-DONE ${SLUG}."

printf '%s\n' "$DIRECTIVE" > "$WT/.worker-prompt.txt"
printf '%s\n' "$GOAL_TEXT" > "$WT/.worker-goal.txt"

tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" -x 220 -y 50 -c "$WT"
tmux send-keys -t "$SESSION" "source \"\$HOME/miniconda3/etc/profile.d/conda.sh\" && conda activate enginetailor && export OLLAMA_HOST=127.0.0.1:11434 CUDA_HOME=/usr/local/cuda && echo SHELL_READY" Enter
for _ in $(seq 1 40); do
  sleep 1
  pane="$(tmux capture-pane -t "$SESSION" -p)"
  printf '%s' "$pane" | grep -q SHELL_READY && break
done

tmux send-keys -t "$SESSION" "codex --yolo -m ${MODEL} -c model_reasoning_effort=\"${EFFORT}\"" Enter
ready=false
for _ in $(seq 1 90); do
  sleep 2
  pane="$(tmux capture-pane -t "$SESSION" -p)"
  if printf '%s' "$pane" | grep -qiE 'cannot be used multiple times|error: the argument'; then
    echo "Codex CLI error:" >&2
    printf '%s\n' "$pane" | tail -20 >&2
    exit 1
  fi
  if printf '%s' "$pane" | grep -qiE 'trust this|Do you trust'; then
    tmux send-keys -t "$SESSION" Enter
    continue
  fi
  if printf '%s' "$pane" | grep -qiE 'gpt-5\.5|OpenAI Codex|/goal|ask codex|sandbox:|danger-full-access|ctrl\+c'; then
    if ! printf '%s' "$pane" | grep -qiE 'Usage: codex|zsh:'; then
      ready=true; break
    fi
  fi
done
$ready || { echo "Codex TUI not ready; attach: tmux attach -t $SESSION" >&2; exit 1; }

sleep 1
tmux send-keys -t "$SESSION" -l "/goal ${GOAL_TEXT}"
sleep 0.4
tmux send-keys -t "$SESSION" Enter
sleep 2
tmux send-keys -t "$SESSION" -l "$DIRECTIVE"
sleep 0.4
tmux send-keys -t "$SESSION" Enter

echo "spawned Codex /goal"
echo "  slug    : $SLUG"
echo "  model   : $MODEL (reasoning_effort=$EFFORT)"
echo "  session : $SESSION"
echo "  worktree: $WT"
echo "  attach  : tmux attach -t $SESSION"
