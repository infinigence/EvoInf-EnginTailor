#!/usr/bin/env bash
# The same entry point on every host; all target facts live in --config.
set -euo pipefail
for arg in "$@"; do
  if [[ "$arg" == --help || "$arg" == -h ]]; then
    cat <<'HELP'
Usage: bash scripts/optimize.sh --config targets/<target>/experiment.json [options]
  --check            Check environment, admitted hardware and weights; no campaign
  --status           Report the saved campaign; no environment provisioning
  --snapshot PATH    Local pinned inference weights (standard HF cache otherwise)
  --name NAME        Independent experiment / ablation
  --agent BACKEND    Manager backend: codex, claude, or agy
  --agent-profile P  Private role-profile JSON outside the repository
  --model MODEL      Agent model, not the inference model
  --effort EFFORT    Agent reasoning effort (default xhigh)
  --max-hours N --max-tasks N --codex-bin PATH
  --worker-timeout-hours N  Hard Supervisor worker wall limit
  --continue-from NAME      New campaign from a qualified promoted parent
  --bootstrap-receipt PATH  Reviewed initial implementation for an initialized base campaign
Environment: ENGINETAILOR_PYTHON selects an already prepared Python environment.
Otherwise uv provisions the config's Python, pinned requirements and dependencies.
Weights are offline; the command returns after the tmux manager becomes active.
NVIDIA broker hosts also require ENGINETAILOR_GPU_RUN, ENGINETAILOR_BROKER_SOCKET,
and ENGINETAILOR_BROKER_OWNER. The broker chooses the physical device.
A new model requires a reviewed reference/bootstrap before optimization. A bootstrap
receipt pins that initial source and evidence; it does not qualify an optimization.
HELP
    exit 0
  fi
done
cd "$(dirname "$0")/.."
exec python3 -m orchestrate.experiment_environment "$@"
