"""Prepare the current Inkling-2 engine with its original, offline gate inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from enginetailor.models.inkling2 import contracts, gate


ROOT = Path(__file__).resolve().parents[1]
LANE = Path("enginetailor/models/inkling2")


def prepare(history: Path, output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new replay directory: {output}")
    source = (ROOT / "docs/METAL-HISTORY.md").read_text()
    snapshot = re.search(r"^\[snapshot\]: .*/tree/([0-9a-f]{40})$", source, re.MULTILINE)
    if not snapshot:
        raise ValueError("missing research snapshot in docs/METAL-HISTORY.md")

    def read_blob(name):
        return subprocess.check_output(
            ["git", "-C", str(history), "cat-file", "blob", f"{snapshot[1]}:{LANE}/{name}"],
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        )

    prompts = read_blob(f"testdata/{contracts.PROMPTS_FILENAME}")
    manifest = read_blob(f"testdata/{gate.REFERENCE_PATH.name}")
    if hashlib.sha256(manifest).hexdigest() != gate.REFERENCE_SHA256:
        raise ValueError("unexpected reference manifest")
    if contracts.sha256_file(ROOT / LANE / "reference_scorer.py") != json.loads(manifest)["scorer"]["sha256"]:
        raise ValueError("reference scorer does not match the manifest")

    current = (ROOT / LANE / "contracts.py").read_bytes()
    restored = current.replace(
        contracts.PROMPTS_SHA256.encode(), hashlib.sha256(prompts).hexdigest().encode(), 1
    )
    if restored != read_blob("contracts.py"):
        raise ValueError("the historical prompt pin or another contract field differs")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        workspace = Path(temporary) / "replay"
        lane = workspace / LANE
        shutil.copytree(ROOT / LANE, lane, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("enginetailor/__init__.py", "enginetailor/models/__init__.py",
                     "environments/requirements-metalinfer.txt", "scripts/check_inkling2_metalinfer.py"):
            (workspace / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, workspace / name)
        (lane / "contracts.py").write_bytes(restored)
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
    parser.add_argument("--history", type=Path, default=ROOT, help="local Git repository with the research snapshot")
    args = parser.parse_args()
    prepare(args.history, args.output)
    print(f"Prepared Inkling-2 replay in {args.output}")


if __name__ == "__main__":
    main()
