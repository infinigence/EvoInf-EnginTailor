"""Check the MiniCPM launch and delivery inputs without loading a model."""
import hashlib
import json
from pathlib import Path

from orchestrate.campaign.target_publish import _validate_delivery
from orchestrate.reproduce_campaign import load_target


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "targets/minicpm5-2b-m4-bf16-agent-v1"


def test_agent_preset_and_dspark_delivery():
    preset = load_target(TARGET / "experiment.json")
    spec = json.loads((TARGET / "target-spec.dspark.json").read_text())
    _validate_delivery(spec)
    delivery = spec["delivery"]
    assert preset.revision == spec["model_revision"]
    assert preset.environment_lock.read_bytes() == (ROOT / delivery["requirements"]).read_bytes()
    for path in spec["common_runtime_files"] + spec["overlay_files"] + delivery["tools"]:
        assert (ROOT / path).is_file(), path

    reference = ROOT / delivery["semantic_reference"]
    receipt = (reference / "receipt.json").read_bytes()
    assert hashlib.sha256(receipt).hexdigest() == delivery["semantic_receipt_sha256"]
    for path, expected in json.loads(receipt)["artifacts"].items():
        assert hashlib.sha256((reference / path).read_bytes()).hexdigest() == expected, path


def test_dspark_notices_ship_with_the_declared_bytes():
    assets = TARGET / "dspark-license-assets"
    manifest = json.loads((assets / "manifest.json").read_text())
    spec = json.loads((TARGET / "target-spec.dspark.json").read_text())
    total = 0
    for entry in manifest["files"]:
        path = assets / entry["path"]
        assert path.relative_to(ROOT).as_posix() in spec["overlay_files"]
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], path
        assert len(data) == entry["size_bytes"]
        total += len(data)
    assert total == manifest["total_bytes"]
    assert len(manifest["files"]) == manifest["file_count"]
