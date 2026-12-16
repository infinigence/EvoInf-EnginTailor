from __future__ import annotations

import copy
from pathlib import Path

import pytest

from orchestrate.ecosystem_snapshot import (
    DiscoveryTarget,
    EcosystemSnapshot,
    EcosystemSnapshotError,
    canonical_snapshot_bytes,
    default_queries,
    load_snapshot,
    snapshot_sha256,
    write_snapshot,
)


def _target() -> dict[str, object]:
    return {
        "model": "acme/model",
        "model_revision": "model-rev",
        "runtime": "sglang",
        "runtime_revision": "1" * 40,
        "accelerator": "nvidia-sm100",
        "accelerator_count": 4,
        "hardware_features": ["compute-capability=sm100", "topology=nvlink"],
        "software_stack": ["cuda=13.0"],
        "precision": "bf16",
        "workload": "chat-p2048-o256-c32",
        "architecture_features": ["mla", "moe"],
    }


def _snapshot() -> dict[str, object]:
    return {
        "schema_version": 2,
        "kind": "enginetailor.ecosystem-snapshot",
        "generated_at": "2026-08-01T00:00:00Z",
        "expires_at": "2026-08-08T00:00:00Z",
        "coverage": "complete",
        "target": _target(),
        "queries": ["official kernel repository", "model hardware inference library"],
        "candidates": [
            {
                "id": "deepgemm",
                "name": "DeepGEMM",
                "repository": "https://github.com/deepseek-ai/DeepGEMM",
                "revision": "2" * 40,
                "role": "kernel_library",
                "license_spdx": "MIT",
                "fit_status": "plausible",
                "mechanisms": ["fp8-gemm"],
                "support_claims": ["Blackwell support requires local proof"],
                "evidence_urls": ["https://github.com/deepseek-ai/DeepGEMM"],
                "risks": ["shape coverage unknown"],
            }
        ],
    }


def test_snapshot_round_trip_is_canonical_and_content_pinned(tmp_path: Path) -> None:
    snapshot = EcosystemSnapshot.from_dict(_snapshot())
    path = tmp_path / "ecosystem.json"
    digest = write_snapshot(path, snapshot)

    assert digest == snapshot_sha256(snapshot)
    assert path.read_bytes() == canonical_snapshot_bytes(snapshot)
    assert load_snapshot(path, expected_sha256=digest) == snapshot
    with pytest.raises(EcosystemSnapshotError, match="refusing to overwrite"):
        write_snapshot(path, snapshot)
    with pytest.raises(EcosystemSnapshotError, match="SHA-256 mismatch"):
        load_snapshot(path, expected_sha256="0" * 64)


def test_discovery_requires_immutable_revision_but_does_not_make_admission() -> None:
    mutable = copy.deepcopy(_snapshot())
    mutable["candidates"][0]["revision"] = "main"
    with pytest.raises(EcosystemSnapshotError, match="immutable"):
        EcosystemSnapshot.from_dict(mutable)

    no_evidence = copy.deepcopy(_snapshot())
    no_evidence["candidates"][0]["evidence_urls"] = []
    assert EcosystemSnapshot.from_dict(no_evidence).candidates[0].evidence_urls == ()

    incompatible = copy.deepcopy(_snapshot())
    incompatible["candidates"][0]["fit_status"] = "incompatible"
    assert EcosystemSnapshot.from_dict(incompatible).candidates[0].fit_status == "incompatible"

    selection = copy.deepcopy(_snapshot())
    selection["candidates"][0]["review_status"] = "admitted_for_trial"
    with pytest.raises(EcosystemSnapshotError, match="unknown review_status"):
        EcosystemSnapshot.from_dict(selection)


def test_no_match_is_explicit_and_query_lanes_are_target_specific() -> None:
    payload = _snapshot()
    payload["coverage"] = "no_match"
    payload["candidates"] = []
    snapshot = EcosystemSnapshot.from_dict(payload)
    queries = default_queries(DiscoveryTarget.from_dict(_target()))

    assert snapshot.candidates == ()
    assert len(queries) == 3
    assert all("sglang" in query for query in queries)
    assert any("sm100" in query and "moe" in query for query in queries)


def test_unknown_fields_and_noncanonical_json_fail_closed(tmp_path: Path) -> None:
    payload = _snapshot()
    payload["selection"] = "deepgemm"
    with pytest.raises(EcosystemSnapshotError, match="unknown selection"):
        EcosystemSnapshot.from_dict(payload)

    snapshot = EcosystemSnapshot.from_dict(_snapshot())
    path = tmp_path / "pretty-but-different.json"
    path.write_text(__import__("json").dumps(snapshot.to_dict()))
    with pytest.raises(EcosystemSnapshotError, match="not canonical"):
        load_snapshot(path)


@pytest.mark.parametrize("operation", ["fsync", "replace"])
def test_write_failure_leaves_no_snapshot_or_partial_file(tmp_path, monkeypatch, operation):
    def fail(*args):
        raise OSError("simulated write failure")

    snapshot = EcosystemSnapshot.from_dict(_snapshot())
    with monkeypatch.context() as patch:
        patch.setattr("os." + operation, fail)
        with pytest.raises(OSError, match="simulated write failure"):
            write_snapshot(tmp_path / "snapshot.json", snapshot)
    assert list(tmp_path.iterdir()) == []
