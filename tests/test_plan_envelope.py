from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from enginetailor.artifacts import ExecutionPlanEnvelope, PlanEnvelopeError
from enginetailor.runtime import CURRENT_RUNTIME_ABI
from orchestrate.exporter.capsule import _descriptor_from_verified_bundle

# The capsule-admission fixture under
# runs/qwen35-122b-a10b-fp8-sm100-tp2-p0/capsule-admission-v1/ is not bundled in the public release.
_CAPSULE = Path(__file__).parents[1] / "runs/qwen35-122b-a10b-fp8-sm100-tp2-p0/capsule-admission-v1"
if not _CAPSULE.is_dir():
    import unittest as _ut
    raise _ut.SkipTest("capsule-admission-v1 fixture is not bundled")



def _canonical(value: object) -> bytes:
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode()


def _external_plan_bytes() -> bytes:
    return (
        Path(__file__).parents[1]
        / "runs/qwen35-122b-a10b-fp8-sm100-tp2-p0/"
        "capsule-admission-v1/execution-plan.json"
    ).read_bytes()


def test_external_plan_envelope_is_inspectable_before_codec_registration() -> None:
    raw = _external_plan_bytes()
    plan_path = (
        Path(__file__).parents[1]
        / "runs/qwen35-122b-a10b-fp8-sm100-tp2-p0/"
        "capsule-admission-v1/execution-plan.json"
    )
    script = (
        "from pathlib import Path; "
        "from enginetailor.artifacts import ExecutionPlanEnvelope; "
        "from enginetailor.engine_plan import ExecutionPlan,PlanError; "
        f"raw=Path({str(plan_path)!r}).read_bytes(); "
        "failed=False; "
        "\ntry: ExecutionPlan.from_json_bytes(raw)"
        "\nexcept PlanError: failed=True"
        "\nassert failed; "
        "assert ExecutionPlanEnvelope.from_json_bytes(raw).model_kind=='qwen35_moe'"
    )
    probe = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr

    envelope = ExecutionPlanEnvelope.from_json_bytes(raw)
    assert envelope.plan_hash == (
        "cd49ef7e3114edd7e5b54da70d2d6ff5b45b7e767dadbd212382756df197ab39"
    )
    assert envelope.model_kind == envelope.target.arch == "qwen35_moe"
    assert envelope.target.accelerator_count == 2
    assert envelope.provider.name == "sglang-qwen35-tp2"
    assert envelope.provider.tensor_parallel_size == 2


def test_external_plan_envelope_rejects_hash_schema_and_canonical_drift() -> None:
    raw = _external_plan_bytes()
    value = json.loads(raw)
    value["target_spec"]["capacity"] = 107
    with pytest.raises(PlanEnvelopeError, match="semantic hash differs"):
        ExecutionPlanEnvelope.from_json_bytes(_canonical(value))

    value["plan_hash"] = hashlib.sha256(
        _canonical({name: item for name, item in value.items() if name != "plan_hash"})
    ).hexdigest()
    value["model"]["kind"] = "different_arch"
    semantic = {name: item for name, item in value.items() if name != "plan_hash"}
    value["plan_hash"] = hashlib.sha256(_canonical(semantic)).hexdigest()
    with pytest.raises(PlanEnvelopeError, match="differs from target arch"):
        ExecutionPlanEnvelope.from_json_bytes(_canonical(value))

    with pytest.raises(PlanEnvelopeError, match="not canonical"):
        ExecutionPlanEnvelope.from_json_bytes(
            json.dumps(json.loads(raw), sort_keys=True).encode()
        )


def test_capsule_identity_derivation_does_not_execute_external_codec(
    tmp_path,
    monkeypatch,
) -> None:
    bundle = tmp_path / "bundle"
    config = bundle / "config"
    config.mkdir(parents=True)
    (config / "execution-plan.json").write_bytes(_external_plan_bytes())
    manifest = {
        "schema_version": 3,
        "name": "qwen35-provider",
        "bundle_id": "bundle-id",
        "source": {"qualification_receipt_sha256": "a" * 64},
        "target": {
            "model": "Qwen/Qwen3.5-122B-A10B-FP8",
            "hardware": "2x NVIDIA SM100",
            "workload": "TP2 decode B1/B8/B32/B108 and prefill 1K/8K/32767",
            "precision": "fp8",
            "served_model_name": "qwen35-122b-a10b-fp8",
        },
        "service": {"capacity": 108, "max_len": 32768},
        "runtime": {"arch": "qwen35_moe"},
        "runtime_abi": CURRENT_RUNTIME_ABI.to_dict(),
        "weights": {"mode": "external", "files": []},
    }
    (bundle / "manifest.json").write_bytes(_canonical(manifest))

    def forbidden(*_args, **_kwargs):
        raise AssertionError("external codec execution is forbidden")

    monkeypatch.setattr(
        "orchestrate.exporter.capsule.ExecutionPlan.from_json_bytes",
        forbidden,
    )
    descriptor = _descriptor_from_verified_bundle(bundle, manifest)
    assert descriptor.plan_hash == (
        "cd49ef7e3114edd7e5b54da70d2d6ff5b45b7e767dadbd212382756df197ab39"
    )
    assert descriptor.arch == "qwen35_moe"
    assert descriptor.revision == (
        "a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9"
    )
