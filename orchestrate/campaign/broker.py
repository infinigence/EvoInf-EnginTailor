"""One broker-owned device phase for a CPU-shielded campaign worker or verifier."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
from typing import Mapping, Sequence


class BrokerConfigError(ValueError):
    pass


# gpu-run does not inherit the client shell. These are the target inputs and
# executable lookup needed by the same command in its broker-owned child.
_CHILD_ENV_KEYS = (
    "PATH", "ENGINETAILOR_PYTHON", "ENGINETAILOR_MODEL_DIR", "ENGINETAILOR_MODEL_REPO", "ENGINETAILOR_TARGET_SPEC", "PYTHONPATH",
    "TMPDIR", "XDG_CACHE_HOME", "ENGINETAILOR_SGL_JIT_ROOT",
    "ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED", "ENGINETAILOR_SEMANTIC_BASELINE", "ENGINETAILOR_SEMANTIC_BASELINE_VARIANT",
    "ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT", "ENGINETAILOR_SEMANTIC_REFERENCE",
    "ENGINETAILOR_SEMANTIC_RUNTIME", "ENGINETAILOR_SEMANTIC_SUITE",
)


def receipt(output: str) -> tuple[str, str, str, int] | None:
    """Extract the broker's accepted, started, and terminal markers."""
    accepted = re.search(r"\[gpu-run\] accepted job (gpuq-[0-9a-f]+)\b", output)
    started = re.search(r"\[gpu-run\] running on physical GPUs ([0-9,]+)\b", output)
    finished = re.search(r"\[gpu-run\] finished state=([a-z_]+) exit=(-?\d+)\b", output)
    if not (accepted and started and finished):
        return None
    return accepted.group(1), started.group(1), finished.group(1), int(finished.group(2))


def configuration(env: Mapping[str, str]) -> tuple[str, str, str]:
    executable = env.get("ENGINETAILOR_GPU_RUN", "").strip()
    socket = env.get("ENGINETAILOR_BROKER_SOCKET", "").strip()
    owner = env.get("ENGINETAILOR_BROKER_OWNER", "").strip()
    if not executable or not Path(executable).is_absolute() or not Path(executable).is_file():
        raise BrokerConfigError("ENGINETAILOR_GPU_RUN must name an existing absolute broker executable")
    if not socket or not Path(socket).is_absolute():
        raise BrokerConfigError("ENGINETAILOR_BROKER_SOCKET must be absolute")
    if not owner or any(char.isspace() for char in owner):
        raise BrokerConfigError("ENGINETAILOR_BROKER_OWNER must be one nonempty identifier")
    return executable, socket, owner


def command(
    env: Mapping[str, str], *, label: str, mode: str,
    queue_timeout: int, run_timeout: int, cwd: Path,
    argv: Sequence[str],
) -> list[str]:
    executable, socket, owner = configuration(env)
    if mode not in {"shared", "exclusive"}:
        raise BrokerConfigError("broker mode must be shared or exclusive")
    if not label or any(char.isspace() for char in label) or not argv:
        raise BrokerConfigError("broker label and command are required")
    if queue_timeout < 1 or run_timeout < 1:
        raise BrokerConfigError("broker timeouts must be positive")
    args = [
        executable, "--socket", socket, "--owner", owner,
        "--label", label, "--mode", mode, "--gpu-count", "1",
        "--estimate", "unknown", "--queue-timeout", str(queue_timeout),
        "--run-timeout", str(run_timeout), "--cwd", str(cwd.resolve()),
    ]
    for key in _CHILD_ENV_KEYS:
        if env.get(key):
            args.extend(("--env", f"{key}={env[key]}"))
    return [*args, "--", *argv]


def run(
    env: dict[str, str], *, label: str, mode: str,
    queue_timeout: int, run_timeout: int, cwd: Path,
    argv: Sequence[str],
) -> subprocess.CompletedProcess[str]:
    args = command(env, label=label, mode=mode,
                   queue_timeout=queue_timeout, run_timeout=run_timeout,
                   cwd=cwd, argv=argv)
    # The parent agent is CPU-only. gpu-run replaces this visibility with its
    # physical broker allocation inside the child (validated on a SM103 host).
    if env.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise BrokerConfigError("broker caller must be CPU-shielded")
    broker_env = dict(env)
    broker_env.pop("ENGINETAILOR_CAMPAIGN_GPUS", None)  # logical slot is not a physical id
    return subprocess.run(args, cwd=cwd, env=broker_env, capture_output=True, text=True)


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("shared", "exclusive"), required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--queue-timeout", type=int, default=3600)
    parser.add_argument("--run-timeout", type=int, default=3600)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    child = args.command[1:] if args.command[:1] == ["--"] else args.command
    completed = run(dict(os.environ), label=args.label, mode=args.mode,
                    queue_timeout=args.queue_timeout, run_timeout=args.run_timeout,
                    cwd=Path.cwd(), argv=child)
    print(completed.stdout, end="")
    print(completed.stderr, end="", file=__import__("sys").stderr)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
