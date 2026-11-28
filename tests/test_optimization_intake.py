from __future__ import annotations

import copy
from pathlib import Path

import pytest

from orchestrate.ecosystem_snapshot import (
    EcosystemSnapshot,
    default_queries,
    write_snapshot,
)
from orchestrate.optimization_intake import (
    ArtifactPin,
    OptimizationIntake,
    OptimizationIntakeError,
    canonical_intake_bytes,
    intake_sha256,
    load_intake,
    write_intake,
)


def _target() -> dict[str, object]:
    # Deliberately not CUDA/SGLang: the intake contract is runtime-neutral.
    return {
        "model": "acme/tiny-transformer",
        "model_revision": "model-v7",
        "runtime": "mlx",
        "runtime_revision": "1" * 40,
        "accelerator": "apple-m4-max",
        "accelerator_count": 1,
        "hardware_features": ["gpu-family=apple9", "unified-memory=128gb"],
        "software_stack": ["metal=3.2", "mlx=0.29"],
        "precision": "bf16",
        "workload": "interactive-p512-o128-c1",
        "architecture_features": ["mha", "gated-mlp"],
    }


def _snapshot_payload(*, fit_status: str = "plausible") -> dict[str, object]:
    return {
        "schema_version": 2,
        "kind": "enginetailor.ecosystem-snapshot",
        "generated_at": "2026-08-01T00:00:00Z",
        "expires_at": "2026-08-08T00:00:00Z",
        "coverage": "complete",
        "target": _target(),
        "queries": ["official MLX Metal inference kernel repository"],
        "candidates": [
            {
                "id": "metal-kernels",
                "name": "Metal Kernels",
                "repository": "https://github.com/example/metal-kernels",
                "revision": "2" * 40,
                "role": "kernel_library",
                "license_spdx": "MIT",
                "fit_status": fit_status,
                "mechanisms": ["fused-metal-attention"],
                "support_claims": ["M4 support requires a local trial"],
                "evidence_urls": ["https://github.com/example/metal-kernels"],
                "risks": ["shape coverage unknown"],
            }
        ],
    }


def _materials(tmp_path: Path, *, fit_status: str = "plausible") -> tuple[Path, Path]:
    snapshot_path = tmp_path / "ecosystem.json"
    write_snapshot(
        snapshot_path,
        EcosystemSnapshot.from_dict(_snapshot_payload(fit_status=fit_status)),
    )
    evidence = tmp_path / "review.md"
    evidence.write_text("Reviewed API, license, target support, and local trial plan.\n")
    return snapshot_path, evidence


def _intake_payload(snapshot_path: Path, evidence: Path) -> dict[str, object]:
    snapshot_pin = ArtifactPin.from_path(snapshot_path).to_dict()
    return {
        "schema_version": 1,
        "kind": "enginetailor.optimization-intake",
        "target": _target(),
        "snapshots": [{"stage": "broad", **snapshot_pin}],
        "reviewed_at": "2026-08-02T00:00:00Z",
        "decisions": [
            {
                "candidate_id": "metal-kernels",
                "status": "admitted_for_trial",
                "reason": "Primary evidence is plausible; bound a measured trial only.",
                "evidence": [ArtifactPin.from_path(evidence).to_dict()],
            }
        ],
    }


def test_generic_intake_round_trip_and_admission_are_content_pinned(
    tmp_path: Path,
) -> None:
    snapshot_path, evidence = _materials(tmp_path)
    intake = OptimizationIntake.from_dict(
        _intake_payload(snapshot_path, evidence),
        validate_artifacts=True,
    )
    path = tmp_path / "optimization-intake.json"
    digest = write_intake(path, intake)

    loaded = load_intake(path, expected_sha256=digest)
    assert loaded.target.runtime == "mlx"
    assert sorted(loaded.admitted) == ["metal-kernels"]
    queries = default_queries(loaded.target)
    assert any("apple-m4-max" in query and "metal=3.2" in query for query in queries)
    assert all("CUDA" not in query for query in queries)
    assert digest == intake_sha256(loaded)
    assert path.read_bytes() == canonical_intake_bytes(loaded)


def test_every_discovered_candidate_requires_an_explicit_decision(tmp_path: Path) -> None:
    snapshot_path, evidence = _materials(tmp_path)
    payload = _intake_payload(snapshot_path, evidence)
    payload["decisions"] = []

    with pytest.raises(OptimizationIntakeError, match="missing: metal-kernels"):
        OptimizationIntake.from_dict(payload, validate_artifacts=True)


def test_admission_policy_is_not_part_of_the_discovery_snapshot(tmp_path: Path) -> None:
    snapshot_path, evidence = _materials(tmp_path, fit_status="incompatible")
    payload = _intake_payload(snapshot_path, evidence)

    with pytest.raises(OptimizationIntakeError, match="cannot be admitted"):
        OptimizationIntake.from_dict(payload, validate_artifacts=True)

    payload["decisions"][0]["status"] = "rejected"
    payload["decisions"][0]["evidence"] = []
    assert OptimizationIntake.from_dict(
        payload, validate_artifacts=True
    ).admitted == {}


def test_review_must_be_fresh_and_pinned_evidence_cannot_drift(tmp_path: Path) -> None:
    snapshot_path, evidence = _materials(tmp_path)
    payload = _intake_payload(snapshot_path, evidence)
    payload["reviewed_at"] = "2026-08-09T00:00:00Z"
    with pytest.raises(OptimizationIntakeError, match="validity window"):
        OptimizationIntake.from_dict(payload, validate_artifacts=True)

    payload = _intake_payload(snapshot_path, evidence)
    evidence.write_text("changed after review\n")
    with pytest.raises(OptimizationIntakeError, match="SHA-256 mismatch"):
        OptimizationIntake.from_dict(payload, validate_artifacts=True)


def test_focused_search_may_refine_fit_but_not_immutable_identity(tmp_path: Path) -> None:
    broad_path, evidence = _materials(tmp_path)
    focused_payload = copy.deepcopy(_snapshot_payload())
    focused_payload["candidates"][0]["revision"] = "3" * 40
    focused_path = tmp_path / "focused.json"
    write_snapshot(focused_path, EcosystemSnapshot.from_dict(focused_payload))
    payload = _intake_payload(broad_path, evidence)
    payload["snapshots"].append(
        {"stage": "focused", **ArtifactPin.from_path(focused_path).to_dict()}
    )

    with pytest.raises(OptimizationIntakeError, match="conflicting immutable identity"):
        OptimizationIntake.from_dict(payload, validate_artifacts=True)
