#!/usr/bin/env bash
# Same pinned environment as measurements; governed ongoing source optimization.
set -euo pipefail
mode=--optimize
args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      cat <<'USAGE'
Usage: bash scripts/optimize_mac.sh [--check] [options]

Run the prepared Qwen3-0.6B BF16 / Apple M4 16 GiB / P512 O128 B1 target.
New model or hardware support requires its own reviewed target adaptation.

  --check             Check environment and local weights; do not start a campaign
  --name NAME         Independent campaign/ablation name (same name resumes)
  --snapshot PATH     Local checkpoint at the preset's pinned model revision
  --agent codex       Manager and worker agent
  --model MODEL       Agent model, not the inference model (default gpt-6.1-sol)
  --effort LEVEL      Agent reasoning effort (default xhigh)
  --codex-bin PATH    Exact Codex CLI executable
  --max-hours HOURS   Campaign wall budget (default 8)
  --max-tasks COUNT   Task budget (default 12)

Requires Git, tmux, authenticated Codex and local model weights. Set
ENGINETAILOR_PYTHON to a prepared pinned venv's bin/python, or install uv to
prepare the isolated environment automatically. --check may prepare that
environment, but never generates answers, initializes a campaign or starts tmux.
--help performs no setup. See README.md and docs/reproduction/MAC-OPTIMIZATION.md.
USAGE
      exit 0 ;;
    --check) mode=--optimize-check; shift ;;
    *) args+=("$1"); shift ;;
  esac
done
exec bash "$(dirname "$0")/experiment_mac.sh" "$mode" ${args[@]+"${args[@]}"}
