"""Environment bootstrap for the portable optimization entry point (stdlib only)."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

from orchestrate.reproduce_campaign import REPO, ReproductionError, load_target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--status", action="store_true")
    args, rest = parser.parse_known_args(argv)
    target = load_target(args.config)
    if not target.experiment:
        raise ReproductionError("portable entry requires schema_version=2; existing schema-1 campaigns retain their recorded launcher")
    python = os.environ.get("ENGINETAILOR_PYTHON")
    if args.status:
        python = python or sys.executable
    elif not python:
        if not shutil.which("uv"):
            raise ReproductionError("install uv or select a prepared environment with ENGINETAILOR_PYTHON")
        version = target.experiment["python"]
        requirements = [target.environment_lock]
        if target.environment_lock == REPO / "environments/requirements-mac.lock":
            requirements.append(REPO / "environments/requirements-metalinfer.txt")
        digest = hashlib.sha256(version.encode() + b"".join(path.read_bytes() for path in requirements)).hexdigest()[:16]
        venv = Path(os.environ.get("ENGINETAILOR_VENV", Path.home() / ".cache/enginetailor/venvs" / digest)).expanduser().absolute()
        python = str(venv / "bin/python")
        if not Path(python).is_file():
            subprocess.run(["uv", "venv", "--python", version, str(venv)], check=True, cwd=REPO)
        # Never change an explicitly supplied interpreter. Automatic environments
        # have a content-addressed path; preflight checks installed pins every run.
        arguments = [arg for path in requirements for arg in ("-r", str(path))]
        subprocess.run(["uv", "pip", "install", "--python", python, *arguments], check=True, cwd=REPO)
    python = str(Path(python).expanduser().absolute())
    env = dict(os.environ, ENGINETAILOR_PYTHON=python,
               ENGINETAILOR_VENV=str(Path(python).parent.parent))
    action = "status" if args.status else "check" if args.check else "run"
    command = [python, "-m", "orchestrate.reproduce_campaign", action, str(args.config),
               "--offline", "--detach", "--semantic-review", *rest]
    os.chdir(REPO)
    os.execve(python, command, env)


if __name__ == "__main__":
    try:
        main()
    except (ReproductionError, ValueError, ImportError, OSError, subprocess.CalledProcessError) as exc:
        print(f"experiment: {exc}", file=sys.stderr)
        raise SystemExit(1)
