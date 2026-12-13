from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from orchestrate.campaign import cleanup, cli, dispatch, ecosystem
from orchestrate.campaign.state import CampaignState
from orchestrate.ecosystem_snapshot import EcosystemSnapshot, write_snapshot
from orchestrate.optimization_intake import (
    ArtifactPin,
    OptimizationIntake,
    write_intake,
)
from orchestrate.task_contract import TaskContractError, compile_task_contract


def _target() -> dict[str, object]:
    return {
        "model": "acme/model",
        "model_revision": "model-revision",
        "runtime": "native",
        "runtime_revision": "1" * 40,
        "accelerator": "nvidia-sm100",
        "accelerator_count": 1,
        "hardware_features": ["compute-capability=sm100"],
        "software_stack": ["cuda=13.0"],
        "precision": "bf16",
        "workload": "decode-p128-o256-c8",
        "architecture_features": ["moe"],
    }


def _repo_with_intake(tmp_path: Path) -> tuple[Path, Path, str]:
    repo = tmp_path / "repo"
    target_dir = repo / "targets" / "demo"
    target_dir.mkdir(parents=True)
    (repo / "enginetailor" / "models" / "llama").mkdir(parents=True, exist_ok=True)
    (repo / "enginetailor" / "models" / "llama" / "gate.py").write_text("")
    snapshot_payload = {
        "schema_version": 2,
        "kind": "enginetailor.ecosystem-snapshot",
        "generated_at": "2026-08-01T00:00:00Z",
        "expires_at": "2026-08-08T00:00:00Z",
        "coverage": "complete",
        "target": _target(),
        "queries": ["native SM100 MoE official kernels"],
        "candidates": [
            {
                "id": "deepgemm",
                "name": "DeepGEMM",
                "repository": "https://github.com/deepseek-ai/DeepGEMM",
                "revision": "2" * 40,
                "role": "kernel_library",
                "license_spdx": "MIT",
                "fit_status": "plausible",
                "mechanisms": ["grouped-fp8-gemm"],
                "support_claims": ["local proof required"],
                "evidence_urls": ["https://github.com/deepseek-ai/DeepGEMM"],
                "risks": ["shape coverage"],
            }
        ],
    }
    snapshot_path = target_dir / "ecosystem.json"
    write_snapshot(snapshot_path, EcosystemSnapshot.from_dict(snapshot_payload))
    evidence_path = target_dir / "review.md"
    evidence_path.write_text("Reviewed source, license, API, and trial boundary.\n")
    intake_payload = {
        "schema_version": 1,
        "kind": "enginetailor.optimization-intake",
        "target": _target(),
        "snapshots": [
            {
                "stage": "broad",
                **ArtifactPin.from_path(
                    snapshot_path, relative_to=target_dir
                ).to_dict(),
            }
        ],
        "reviewed_at": "2026-08-02T00:00:00Z",
        "decisions": [
            {
                "candidate_id": "deepgemm",
                "status": "admitted_for_trial",
                "reason": "Bound to a measured candidate trial, not selected as winner.",
                "evidence": [
                    ArtifactPin.from_path(
                        evidence_path, relative_to=target_dir
                    ).to_dict()
                ],
            }
        ],
    }
    intake_path = target_dir / "optimization-intake.json"
    digest = write_intake(
        intake_path,
        OptimizationIntake.from_dict(
            intake_payload,
            base_dir=target_dir,
            validate_artifacts=True,
        ),
    )
    return repo, intake_path, digest


def _task(intake_digest: str) -> str:
    return f"""---
task_contract_version: 1
model: "acme/model"
hardware: "1x NVIDIA SM100"
workload: "decode p128 o256 c8"
primary_metric: latency_ms
metric_direction: lower
benchmark_command: "python -m enginetailor.bench"
benchmark_repeats: 5
win_bar: ">=5% e2e"
headroom_citation: targets/demo/profile.md
budget_limit: "2h / 2 candidates"
gate_module: enginetailor.models.llama.gate
gate_command: "python -m enginetailor.models.llama.gate"
precision: bf16
ecosystem_policy_version: 1
optimization_intake_path: targets/demo/optimization-intake.json
optimization_intake_sha256: {intake_digest}
ecosystem_candidate_ids: deepgemm
---
# TASK
"""


def test_campaign_registration_is_generic_pinned_and_state_round_trips(
    tmp_path: Path,
) -> None:
    repo, intake_path, digest = _repo_with_intake(tmp_path)
    state = CampaignState("generic")
    record = ecosystem.register(state, intake_path, repo_root=repo)

    assert state.ecosystem_policy_version == 1
    assert record["path"] == "targets/demo/optimization-intake.json"
    assert record["sha256"] == digest
    assert record["admitted_candidate_ids"] == ["deepgemm"]
    restored = CampaignState.from_dict(state.to_dict())
    assert ecosystem.verify(restored, repo_root=repo).target.runtime == "native"


def test_task_contract_embeds_only_candidates_admitted_by_registered_intake(
    tmp_path: Path,
) -> None:
    repo, _, digest = _repo_with_intake(tmp_path)
    task_path = repo / "task.md"
    task_path.write_text(_task(digest))

    contract = compile_task_contract(task_path, strict=True, repo_root=repo)
    assert contract["optimization_intake"]["selected_candidate_ids"] == ["deepgemm"]
    assert list(contract["optimization_intake"]["admitted_candidates"]) == ["deepgemm"]

    task_path.write_text(_task(digest).replace("deepgemm\n---", "unknown-kernel\n---"))
    with pytest.raises(TaskContractError, match="not admitted"):
        compile_task_contract(task_path, strict=True, repo_root=repo)


def test_campaign_verification_detects_intake_drift(tmp_path: Path) -> None:
    repo, intake_path, _ = _repo_with_intake(tmp_path)
    state = CampaignState("generic")
    ecosystem.register(state, intake_path, repo_root=repo)
    payload = json.loads(intake_path.read_text())
    intake_path.write_text(json.dumps(payload, indent=2))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ecosystem.verify(state, repo_root=repo)


def test_registered_intake_closure_materializes_into_task_worktree(
    tmp_path: Path,
) -> None:
    repo, intake_path, _ = _repo_with_intake(tmp_path)
    state = CampaignState("generic")
    ecosystem.register(state, intake_path, repo_root=repo)
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / "enginetailor" / "models" / "llama").mkdir(parents=True, exist_ok=True)
    (worktree / "enginetailor" / "models" / "llama" / "gate.py").write_text("")

    paths = ecosystem.materialize(state, worktree, repo_root=repo)

    assert paths == [
        "targets/demo/ecosystem.json",
        "targets/demo/optimization-intake.json",
        "targets/demo/review.md",
    ]
    for relative in paths:
        assert (worktree / relative).read_bytes() == (repo / relative).read_bytes()
    task_path = worktree / "task.md"
    task_path.write_text(_task(state.optimization_intake["sha256"]))
    contract = compile_task_contract(task_path, strict=True, repo_root=worktree)
    assert contract["optimization_intake"]["selected_candidate_ids"] == ["deepgemm"]


def test_materialize_refuses_different_existing_destination(tmp_path: Path) -> None:
    repo, intake_path, _ = _repo_with_intake(tmp_path)
    state = CampaignState("generic")
    ecosystem.register(state, intake_path, repo_root=repo)
    worktree = tmp_path / "worktree"
    conflicting = worktree / "targets" / "demo" / "optimization-intake.json"
    conflicting.parent.mkdir(parents=True)
    conflicting.write_text("not the registered intake\n")

    with pytest.raises(ValueError, match="differs from registered input"):
        ecosystem.materialize(state, worktree, repo_root=repo)


def test_cleanup_accepts_only_registered_ecosystem_material_paths() -> None:
    relative = "targets/demo/optimization-intake.json"
    assert cleanup._runtime_path(relative, "sample", {relative})
    assert not cleanup._runtime_path(relative, "sample")


def test_campaign_dispatch_accepts_exact_generic_binding(tmp_path: Path) -> None:
    repo, intake_path, digest = _repo_with_intake(tmp_path)
    recipes = repo / "recipes"
    recipes.mkdir()
    (recipes / "INDEX.md").write_text("# empty fixture index\n")
    state = CampaignState("generic")
    state.direction_policy_version = 1
    ecosystem.register(state, intake_path, repo_root=repo)
    state.set_direction(
        "ecosystem-trial",
        status="eligible",
        reason="Bounded trial of an admitted ecosystem candidate.",
        origin="ecosystem",
        hypothesis="Grouped GEMM reduces the measured MoE share.",
        falsifier="No end-to-end gain after the pinned candidate trial.",
        headroom_citation="targets/demo/profile.md",
    )
    campaign_fields = """campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: ecosystem-deepgemm
backlog_status: ELIGIBLE
floor_item: 0.1
recipe_ids: none
direction_id: ecosystem-trial
direction_policy_version: 1
"""
    task_path = repo / "task.md"
    task_path.write_text(_task(digest).replace("---\n# TASK", campaign_fields + "---\n# TASK"))

    with mock.patch.object(dispatch, "REPO", repo):
        front_matter = dispatch.validate_task_contract(state, task_path)

    assert front_matter["_ecosystem_candidate_ids"] == ["deepgemm"]


def test_new_campaign_cli_defaults_to_required_generic_intake() -> None:
    args = cli.build_parser().parse_args(
        ["init", "--name", "demo", "--objective", "OBJECTIVE.md"]
    )
    register = cli.build_parser().parse_args(
        [
            "register-intake",
            "--name",
            "demo",
            "--path",
            "targets/demo/ecosystem/intake.json",
        ]
    )

    assert args.ecosystem_policy == "required"
    assert register.path == "targets/demo/ecosystem/intake.json"


def test_campaign_rejects_ephemeral_nested_material_outside_repo(tmp_path: Path) -> None:
    repo, intake_path, _ = _repo_with_intake(tmp_path)
    payload = json.loads(intake_path.read_text())
    original_snapshot = intake_path.parent / payload["snapshots"][0]["path"]
    outside = tmp_path / "ephemeral-snapshot.json"
    outside.write_bytes(original_snapshot.read_bytes())
    payload["snapshots"][0] = {
        "stage": "broad",
        **ArtifactPin.from_path(outside).to_dict(),
    }
    intake_path.unlink()
    write_intake(
        intake_path,
        OptimizationIntake.from_dict(
            payload,
            base_dir=intake_path.parent,
            validate_artifacts=True,
        ),
    )

    with pytest.raises(ValueError, match="must live inside the repository"):
        ecosystem.register(CampaignState("generic"), intake_path, repo_root=repo)
