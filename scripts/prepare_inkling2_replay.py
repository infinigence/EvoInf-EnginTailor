"""Prepare the current Inkling-2 engine with its original, offline gate inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from enginetailor.models.inkling2 import contracts, gate


ROOT = Path(__file__).resolve().parents[1]
LANE = Path("enginetailor/models/inkling2")


def prepare(inputs: Path, output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new replay directory: {output}")
    manifest = (inputs / gate.REFERENCE_PATH.name).read_bytes()
    if hashlib.sha256(manifest).hexdigest() != gate.REFERENCE_SHA256:
        raise ValueError("unexpected reference manifest")
    if contracts.sha256_file(ROOT / LANE / "reference_scorer.py") != json.loads(manifest)["scorer"]["sha256"]:
        raise ValueError("reference scorer does not match the manifest")

    prompts = (inputs / contracts.PROMPTS_FILENAME).read_bytes()
    if hashlib.sha256(prompts).hexdigest() != contracts.PROMPTS_SHA256:
        raise ValueError("unexpected frozen prompt suite")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        workspace = Path(temporary) / "replay"
        lane = workspace / LANE
        shutil.copytree(ROOT / LANE, lane, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("enginetailor/__init__.py", "enginetailor/models/__init__.py",
                     "environments/requirements-metalinfer.txt", "scripts/check_inkling2_metalinfer.py"):
            (workspace / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, workspace / name)
        (lane / "testdata" / contracts.PROMPTS_FILENAME).write_bytes(prompts)
        (lane / "testdata" / gate.REFERENCE_PATH.name).write_bytes(manifest)
        subprocess.run(
            [sys.executable, "-B", "-c", "from enginetailor.models.inkling2 import gate; gate.load_oracle()"],
            cwd=workspace, check=True,
        )
        workspace.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs", type=Path, required=True, help="private directory with the frozen prompts and reference manifest")
    args = parser.parse_args()
    prepare(args.inputs, args.output)
    print(f"Prepared Inkling-2 replay in {args.output}")


if __name__ == "__main__":
    main()
