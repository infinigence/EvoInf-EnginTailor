"""Every public launch preset and delivery manifest must work from tracked inputs."""
import json
from pathlib import Path
import subprocess

import pytest

from orchestrate.reproduce_campaign import load_target


ROOT = Path(__file__).resolve().parents[1]
TRACKED = set(subprocess.check_output(
    ["git", "ls-files", "-z"], cwd=ROOT, text=True
).rstrip("\0").split("\0"))


def _require_tracked(paths):
    missing = sorted(set(paths) - TRACKED)
    assert not missing, f"{len(missing)} missing tracked dependencies: {missing[:5]}"


@pytest.mark.parametrize("name", sorted(
    path for path in TRACKED if path.startswith("targets/") and path.endswith(".json")
    and Path(path).name.startswith(("experiment", "optimization"))
    and isinstance(json.loads((ROOT / path).read_text()).get("model"), dict)
))
def test_public_launch_preset(name):
    path = ROOT / name
    data = json.loads(path.read_text())
    paths = [data["objective"], data["environment_lock"]]
    if data["schema_version"] == 2:
        experiment = data["experiment"]
        paths.extend([experiment["semantic"]["suite"], experiment["intake"]])
    _require_tracked(paths)
    load_target(path)


@pytest.mark.parametrize("name", sorted(
    path for path in TRACKED if path.startswith("targets/") and Path(path).match("target-spec*.json")
))
def test_public_delivery_inputs(name):
    spec = json.loads((ROOT / name).read_text())
    _require_tracked(spec["common_runtime_files"] + spec["overlay_files"] + spec["delivery"]["tools"])
