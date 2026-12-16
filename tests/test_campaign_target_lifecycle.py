from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
from pathlib import Path
from unittest import mock

import pytest

from orchestrate.campaign import (
    cleanup,
    handoff,
    lifecycle,
    merge,
    promotion,
    state,
    target_publish,
)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "tests@example.com")
    _git(repo, "config", "user.name", "Tests")
    (repo / "shared.py").write_text("VALUE = 1\n")
    (repo / "unrelated.py").write_text("UNRELATED = True\n")
    (repo / "base-manifest.exclude").write_text("unrelated.py\n")
    (repo / "base-manifest.paths").write_text(
        ".base-source.json\n"
        "base-manifest.exclude\n"
        "base-manifest.paths\n"
        "shared.py\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "main root")
    source_commit = _git(repo, "rev-parse", "main")
    source_tree = _git(repo, "rev-parse", "main^{tree}")
    exclude_manifest_blob = _git(repo, "hash-object", "base-manifest.exclude")
    path_manifest_blob = _git(repo, "hash-object", "base-manifest.paths")
    _git(repo, "switch", "-qc", "base")
    (repo / "unrelated.py").unlink()
    (repo / ".base-source.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "source_commit": source_commit,
                "source_tree": source_tree,
                "exclude_manifest_blob": exclude_manifest_blob,
                "path_manifest_blob": path_manifest_blob,
            }
        )
        + "\n"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "minimal base")
    _git(repo, "switch", "-q", "main")
    return repo


def test_base_presentation_copies_are_bound_and_preview_does_not_move_refs(tmp_path):
    repo = _repo(tmp_path)
    (repo / "scripts").mkdir()
    shutil.copy2(Path(__file__).resolve().parents[1] / "scripts/make_base.sh",
                 repo / "scripts/make_base.sh")
    (repo / "docs").mkdir()
    (repo / "environments").mkdir()
    (repo / "docs/SUBSTRATE.md").write_text("# Portable base guide\n")
    (repo / "environments/requirements-substrate.txt").write_text("torch==2.12.1\n")
    paths = sorted([".base-source.json", "README.md", "requirements.txt", "shared.py",
                    "base-manifest.exclude", "base-manifest.paths", "scripts/make_base.sh",
                    "docs/SUBSTRATE.md", "environments/requirements-substrate.txt"])
    (repo / "base-manifest.paths").write_text("\n".join(paths) + "\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "review portable base inputs")
    source, before = _git(repo, "rev-parse", "main"), _git(repo, "rev-parse", "base")
    result = subprocess.run(["bash", "scripts/make_base.sh", "--check", "--source-ref", "HEAD"],
                            cwd=repo, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + result.stdout
    archive = repo / "dist" / "core preview.tar.gz"
    (repo / "shared.py").write_text("uncommitted changes\n")
    command = ["bash", "scripts/make_base.sh", "--source-ref", "HEAD", "--archive", str(archive.relative_to(repo))]
    result = subprocess.run(command, cwd=repo, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + result.stdout
    with tarfile.open(archive) as bundle:
        assert {item.name for item in bundle if item.isfile()} == {f"EngineTailor-core/{path}" for path in paths}
        assert bundle.extractfile("EngineTailor-core/shared.py").read() == b"VALUE = 1\n"
        assert bundle.extractfile("EngineTailor-core/README.md").read() == b"# Portable base guide\n"
        assert json.load(bundle.extractfile("EngineTailor-core/.base-source.json"))["source_commit"] == source
    assert (repo / "shared.py").read_text() == "uncommitted changes\n"
    assert subprocess.run(command, cwd=repo, capture_output=True).returncode != 0
    assert _git(repo, "rev-parse", "base") == before
    assert _git(repo, "rev-parse", "main") == source
    result = subprocess.run(["bash", "scripts/make_base.sh"], cwd=repo,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + result.stdout
    base = _git(repo, "rev-parse", "base")
    receipt = lifecycle.verify_substrate(repo, base)
    assert set(receipt["generated_files"]) == {"README.md", "requirements.txt"}
    assert _git(repo, "show", "base:README.md") == "# Portable base guide"
    # A forged projected guide must not be accepted using the old receipt.
    _git(repo, "switch", "-q", "base")
    (repo / "README.md").write_text("# forged guide\n")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-qm", "forge guide")
    with pytest.raises(lifecycle.LifecycleError, match="does not match source"):
        lifecycle.verify_substrate(repo, "base")


def test_fresh_clone_extends_remote_generic_base(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", str(root))
    seed = _git(repo, "rev-parse", "base")
    _git(repo, "branch", "-D", "base")
    _git(repo, "update-ref", "refs/remotes/origin/base", seed)
    (repo / "shared.py").write_text("VALUE = 2\n")
    _git(repo, "commit", "-qam", "review shared change")
    subprocess.run(["bash", str(root / "scripts/make_base.sh")], cwd=repo, check=True)
    assert _git(repo, "rev-parse", "base^") == seed
    assert _git(repo, "show", "base:shared.py") == "VALUE = 2"
    assert _git(repo, "rev-parse", "origin/base") == seed


def test_metal_seed_preserves_history_and_rejects_source_drift(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", str(root))
    (repo / "scripts").mkdir()
    shutil.copy2(root / "scripts/make_base.sh", repo / "scripts/make_base.sh")
    (repo / "base-manifest.exclude").write_text("base-manifest.metal\nmetal.py\nunrelated.py\n")
    inventory = repo / "base-manifest.paths"
    names = inventory.read_text().splitlines() + ["scripts/make_base.sh"]
    inventory.write_text("\n".join(sorted(names)) + "\n")
    (repo / "base-manifest.metal").write_text("base-manifest.metal\nmetal.py\n")
    (repo / "metal.py").write_text("VALUE = 2\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "review Metal inventory")
    original = _git(repo, "rev-parse", "main")
    generic = _git(repo, "rev-parse", "base")
    build = ["bash", "scripts/make_base.sh", "--profile", "metal"]
    _git(repo, "update-ref", "refs/remotes/origin/base-metal", original)
    blocked = subprocess.run(build, cwd=repo, capture_output=True, text=True)
    assert blocked.returncode and "preserving refs/remotes/origin/base-metal" in blocked.stderr
    assert not _git(repo, "branch", "--list", "base-metal")
    assert _git(repo, "rev-parse", "origin/base-metal") == original
    subprocess.run([*build, "--check"], cwd=repo, check=True)
    _git(repo, "update-ref", "-d", "refs/remotes/origin/base-metal", original)
    subprocess.run(build, cwd=repo, check=True)
    seed = _git(repo, "rev-parse", "base-metal")
    assert _git(repo, "rev-parse", "base") == generic
    assert _git(repo, "rev-parse", "main") == original
    assert _git(repo, "show", "base-metal:metal.py") == "VALUE = 2"
    assert lifecycle.verify_substrate(repo, seed)["profile"] == "metal"
    campaign = state.CampaignState("metal-demo")
    lifecycle.configure(campaign, repo=repo, target_id="model-metal", substrate_ref="base-metal")
    assert campaign.substrate_commit == seed
    assert _git(repo, "rev-parse", "campaign/metal-demo") == seed
    _git(repo, "switch", "-q", "base-metal")
    (repo / "metal.py").write_text("VALUE = 3\n")
    _git(repo, "commit", "-qam", "unreviewed source")
    with pytest.raises(lifecycle.LifecycleError, match="preserve the source"):
        lifecycle.verify_substrate(repo, "base-metal")


def _configured(tmp_path: Path) -> tuple[Path, state.CampaignState]:
    repo = _repo(tmp_path)
    st = state.CampaignState("demo")
    lifecycle.configure(
        st,
        repo=repo,
        target_id="model-hw-load",
        integration_worktree=tmp_path / "integration",
    )
    return repo, st


def test_configure_pins_minimal_substrate_and_target_lane(tmp_path: Path) -> None:
    repo, st = _configured(tmp_path)

    assert st.lifecycle_policy_version == 1
    assert st.substrate_commit == _git(repo, "rev-parse", "base")
    assert st.integration_branch == "campaign/demo"
    assert st.target_branch == "target/model-hw-load"
    assert lifecycle.dispatch_ref(st, repo=repo) == "refs/heads/campaign/demo"
    assert _git(repo, "rev-parse", "campaign/demo") == st.substrate_commit

    destination = lifecycle.ensure_integration_worktree(st, repo=repo)
    assert destination.worktree == tmp_path / "integration"
    assert _git(destination.worktree, "branch", "--show-current") == "campaign/demo"
    _git(repo, "worktree", "remove", "--force", str(destination.worktree))


def test_target_tuple_binds_once_and_rejects_campaign_drift(tmp_path: Path) -> None:
    _repo_path, st = _configured(tmp_path)
    first = {"model": "M", "hardware": "H", "workload": "W"}
    assert lifecycle.bind_task_target(st, first)["model"] == "M"

    with pytest.raises(lifecycle.LifecycleError, match="differs"):
        lifecycle.bind_task_target(
            st,
            {"model": "OTHER", "hardware": "H", "workload": "W"},
        )


def test_existing_integration_requires_explicit_resume(tmp_path: Path) -> None:
    repo, st = _configured(tmp_path)
    another = state.CampaignState("demo")
    with pytest.raises(lifecycle.LifecycleError, match="already exists"):
        lifecycle.configure(
            another,
            repo=repo,
            target_id="model-hw-load",
            integration_worktree=tmp_path / "other",
        )
    lifecycle.configure(
        another,
        repo=repo,
        target_id="model-hw-load",
        integration_worktree=tmp_path / "other",
        allow_existing=True,
    )
    assert another.integration_head == st.integration_head


def test_lifecycle_branches_stay_in_owned_namespaces(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    st = state.CampaignState("demo")
    with pytest.raises(lifecycle.LifecycleError, match="campaign/"):
        lifecycle.configure(
            st,
            repo=repo,
            target_id="model-hw-load",
            integration_branch="feature/demo",
        )
    with pytest.raises(lifecycle.LifecycleError, match="target/"):
        lifecycle.configure(
            st,
            repo=repo,
            target_id="model-hw-load",
            target_branch="release/model-hw-load",
        )


def test_make_base_records_exact_main_source_even_for_excluded_changes(
    tmp_path: Path,
) -> None:
    repo = _repo(tmp_path)
    (repo / "scripts").mkdir()
    shutil.copy2(
        Path(__file__).resolve().parents[1] / "scripts" / "make_base.sh",
        repo / "scripts" / "make_base.sh",
    )
    (repo / "base-manifest.exclude").write_text("unrelated.py\nruns\n")
    (repo / "base-manifest.paths").write_text(
        ".base-source.json\n"
        "base-manifest.exclude\n"
        "base-manifest.paths\n"
        "scripts/make_base.sh\n"
        "shared.py\n"
    )
    _git(
        repo,
        "add",
        "scripts/make_base.sh",
        "base-manifest.exclude",
        "base-manifest.paths",
    )
    _git(repo, "commit", "-qm", "add base projection")

    first = subprocess.run(
        ["bash", "scripts/make_base.sh"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert first.returncode == 0, first.stderr
    first_receipt = json.loads(_git(repo, "show", "base:.base-source.json"))
    assert first_receipt["source_commit"] == _git(repo, "rev-parse", "main")
    assert subprocess.run(
        ["git", "-C", str(repo), "cat-file", "-e", "base:unrelated.py"],
        capture_output=True,
    ).returncode != 0

    (repo / "runs").mkdir()
    (repo / "runs" / "evidence.txt").write_text("knowledge-only change\n")
    _git(repo, "add", "runs/evidence.txt")
    _git(repo, "commit", "-qm", "record excluded evidence")
    second = subprocess.run(
        ["bash", "scripts/make_base.sh"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert second.returncode == 0, second.stderr
    second_receipt = json.loads(_git(repo, "show", "base:.base-source.json"))
    assert second_receipt["source_commit"] == _git(repo, "rev-parse", "main")
    assert second_receipt["source_commit"] != first_receipt["source_commit"]

    base_before_unclassified_file = _git(repo, "rev-parse", "base")
    (repo / "new_unclassified.py").write_text("SHOULD_NOT_LEAK = True\n")
    _git(repo, "add", "new_unclassified.py")
    _git(repo, "commit", "-qm", "add unclassified target source")
    rejected = subprocess.run(
        ["bash", "scripts/make_base.sh"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rejected.returncode != 0
    assert "projection inventory changed" in rejected.stderr
    assert _git(repo, "rev-parse", "base") == base_before_unclassified_file


def test_verified_source_squashes_to_integration_not_main(tmp_path: Path) -> None:
    repo, st = _configured(tmp_path)
    destination = lifecycle.ensure_integration_worktree(st, repo=repo)
    task_wt = tmp_path / "task"
    _git(repo, "worktree", "add", "-qb", "task/sample", str(task_wt), st.integration_branch)
    (task_wt / "shared.py").write_text("VALUE = 2\n")
    _git(task_wt, "add", "shared.py")
    _git(task_wt, "commit", "-qm", "candidate")

    ready, reason = merge._integration_ready(
        destination.worktree,
        expected_branch=st.integration_branch,
        task_base=st.substrate_commit,
    )
    assert ready, reason
    with mock.patch.object(merge, "REPO", repo):
        merged, detail = merge._squash_worker_source(
            "task/sample",
            "integrate candidate",
            cwd=destination.worktree,
            destination_label=st.integration_branch,
        )
    assert merged, detail
    assert (destination.worktree / "shared.py").read_text() == "VALUE = 2\n"
    assert (repo / "shared.py").read_text() == "VALUE = 1\n"

    _git(repo, "worktree", "remove", "--force", str(task_wt))
    _git(repo, "worktree", "remove", "--force", str(destination.worktree))


def test_full_merge_routes_verified_source_to_campaign_lane(tmp_path: Path) -> None:
    repo, st = _configured(tmp_path)
    task_wt = tmp_path / "task-full-merge"
    _git(repo, "worktree", "add", "-qb", "task/sample", str(task_wt), st.integration_branch)
    (task_wt / "shared.py").write_text("VALUE = 3\n")
    _git(task_wt, "add", "shared.py")
    _git(task_wt, "commit", "-qm", "candidate")
    candidate = _git(task_wt, "rev-parse", "HEAD")
    (task_wt / ".task-base").write_text(st.substrate_commit + "\n")
    (task_wt / "RESULT.md").write_text("TASK-DONE sample\n")
    st.tasks["sample"] = {
        "worktree": str(task_wt),
        "base_commit": st.substrate_commit,
        "candidate_commit": candidate,
        "task_material": {},
        "verify": {"green": True, "candidate_commit": candidate},
        "change_class": "candidate",
        "source_change_paths": ["shared.py"],
        "integration_policy": "automated",
        "session": "",
        "gpu": None,
    }
    summary = {
        "present": True,
        "task_done": True,
        "verdict": "WIN",
        "gate": "PASS",
        "default_on": True,
        "win_bar_met": True,
        "metric_level": "L2",
        "has_regression": False,
        "metric_delta": {
            "name": "latency_ms",
            "before": 100.0,
            "after": 90.0,
            "direction": "lower",
        },
        "summary": "verified target win",
    }
    campaigns = tmp_path / "campaigns"
    try:
        with (
            mock.patch.object(state, "CAMPAIGNS_DIR", campaigns),
            mock.patch.object(state, "REPO", repo),
            mock.patch.object(merge, "REPO", repo),
                mock.patch.object(merge.sys, "executable", shutil.which("true")),
            mock.patch("orchestrate.campaign.collect.collect", return_value=summary),
            mock.patch.object(
                merge.commit_pin,
                "validate_task_material",
                return_value=(True, "ok"),
            ),
            mock.patch.object(
                merge.commit_pin,
                "validate_candidate",
                return_value=(candidate, ""),
            ),
            mock.patch.object(merge, "_archive", return_value=(True, "archived")),
            mock.patch.object(merge, "_copy_archive", return_value=(True, "copied")),
            mock.patch.object(
                cleanup,
                "archive_receipt",
                return_value={"META.md": "digest"},
            ),
            mock.patch.object(merge, "_finish_worker"),
            mock.patch.object(
                merge,
                "_attempt_safe_cleanup",
                return_value={"status": "cleaned"},
            ),
        ):
            state.save(st)
            main_before = _git(repo, "rev-parse", "main")
            result = merge.merge("demo", "sample", verify_green=True)

        assert result["destination"] == "campaign/demo"
        assert _git(repo, "rev-parse", "main") == main_before
        assert _git(repo, "show", "campaign/demo:shared.py") == "VALUE = 3"
    finally:
        for worktree in (task_wt, tmp_path / "integration"):
            subprocess.run(
                ["git", "-C", str(repo), "worktree", "remove", "--force", str(worktree)],
                capture_output=True,
            )


def test_change_scope_enforces_candidate_paths_and_read_only_measurements(
    tmp_path: Path,
) -> None:
    repo = _repo(tmp_path)
    task_wt = tmp_path / "task-scope"
    _git(repo, "worktree", "add", "-qb", "task/scope", str(task_wt), "main")
    base = _git(task_wt, "rev-parse", "HEAD")
    (task_wt / "shared.py").write_text("VALUE = 2\n")
    _git(task_wt, "add", "shared.py")
    _git(task_wt, "commit", "-qm", "candidate")
    candidate = _git(task_wt, "rev-parse", "HEAD")

    clean, _reason = handoff.change_scope_clean(
        task_wt,
        base,
        candidate,
        change_class="candidate",
        source_change_paths=["shared.py"],
    )
    assert clean
    clean, reason = handoff.change_scope_clean(
        task_wt,
        base,
        candidate,
        change_class="candidate",
        source_change_paths=["other.py"],
    )
    assert not clean and "shared.py" in reason
    clean, reason = handoff.change_scope_clean(
        task_wt,
        base,
        candidate,
        change_class="measurement",
        source_change_paths=[],
    )
    assert not clean and "read-only" in reason
    _git(repo, "worktree", "remove", "--force", str(task_wt))


def test_archive_only_policy_cannot_integrate_a_reported_win() -> None:
    decision = {"action": "merge", "reason": "verified win"}
    adjusted = merge._respect_integration_policy(
        decision,
        {"integration_policy": "archive_only"},
    )
    assert adjusted["action"] == "archive"
    assert decision["action"] == "merge"


def _cleanup_fixture(tmp_path: Path) -> tuple[Path, state.CampaignState, Path, str]:
    repo = _repo(tmp_path)
    task_wt = tmp_path / "task-cleanup"
    _git(repo, "worktree", "add", "-qb", "task/sample", str(task_wt), "main")
    candidate = _git(task_wt, "rev-parse", "HEAD")
    (task_wt / "RESULT.md").write_text("TASK-DONE sample\n")
    archive = repo / "runs" / "sample"
    archive.mkdir(parents=True)
    (archive / "META.md").write_text(
        f"# run: sample\n- branch:      task/sample\n- head:        {candidate}\n"
    )
    (archive / "RESULT.md").write_text("TASK-DONE sample\n")
    (archive / "TASK.md").write_text("sample")
    (archive / ".task-contract.json").write_text("{}")
    (archive / "diff.patch").write_text("")
    st = state.CampaignState("demo")
    st.lifecycle_policy_version = 1
    st.cleanup_policy = "safe"
    st.tasks["sample"] = {
        "worktree": str(task_wt),
        "candidate_commit": candidate,
        "merge": {"archived": True, "archive_sha256": cleanup.archive_receipt(archive, candidate)},
    }
    return repo, st, task_wt, candidate


def test_safe_cleanup_deletes_only_runtime_residue_and_exact_ref(tmp_path: Path) -> None:
    repo, st, task_wt, candidate = _cleanup_fixture(tmp_path)
    result = cleanup.cleanup_task(st, "sample", repo=repo)

    assert result["status"] == "cleaned"
    assert result["candidate_commit"] == candidate
    assert not task_wt.exists()
    assert subprocess.run(
        ["git", "-C", str(repo), "show-ref", "--verify", "refs/heads/task/sample"],
        capture_output=True,
    ).returncode != 0


@pytest.mark.parametrize("filename", ["META.md"])
def test_changed_local_archive_retains_worker(tmp_path: Path, filename: str) -> None:
    repo, st, task_wt, candidate = _cleanup_fixture(tmp_path)
    archive = repo / "runs" / "sample"
    with (archive / filename).open("a") as output:
        output.write("changed\n")
    result = cleanup.cleanup_task(st, "sample", repo=repo)
    assert result["status"] == "blocked"
    assert task_wt.exists()
    assert _git(repo, "rev-parse", "task/sample") == candidate


def test_safe_cleanup_blocks_unarchived_source_like_file(tmp_path: Path) -> None:
    repo, st, task_wt, _candidate = _cleanup_fixture(tmp_path)
    (task_wt / "new_kernel.py").write_text("unsafe = True\n")

    result = cleanup.cleanup_task(st, "sample", repo=repo)

    assert result["status"] == "blocked"
    assert "new_kernel.py" in result["reason"]
    assert task_wt.exists()
    _git(repo, "worktree", "remove", "--force", str(task_wt))


def _promotion_state(tmp_path: Path) -> tuple[Path, state.CampaignState, str]:
    repo, st = _configured(tmp_path)
    integration = lifecycle.ensure_integration_worktree(st, repo=repo)
    (integration.worktree / "shared.py").write_text("VALUE = 9\n")
    (integration.worktree / "target_only.py").write_text("TARGET = True\n")
    _git(integration.worktree, "add", ".")
    _git(integration.worktree, "commit", "-qm", "qualified target delta")
    head = _git(integration.worktree, "rev-parse", "HEAD")
    st.integration_head = head
    st.target_identity.update({"model": "M", "hardware": "H", "workload": "W"})
    st.status = "complete"
    st.tasks["final-check"] = {
        "status": "archived",
        "change_class": "measurement",
        "integration_policy": "archive_only",
        "base_commit": head,
        "candidate_commit": head,
        "verify": {"green": True, "candidate_commit": head},
        "result": {"gate": "PASS"},
        "merge": {"archived": True, "action": "archive"},
    }
    _git(repo, "worktree", "remove", "--force", str(integration.worktree))
    return repo, st, head


def test_promotion_requires_final_measurement_at_exact_integration_tip(tmp_path: Path) -> None:
    repo, st, head = _promotion_state(tmp_path)
    plan = promotion.validate(st, "final-check", repo=repo)
    assert plan["integration_commit"] == head
    assert set(plan["changed_paths"]) == {"shared.py", "target_only.py"}

    st.tasks["final-check"]["base_commit"] = st.substrate_commit
    with pytest.raises(promotion.PromotionError, match="current integration tip"):
        promotion.validate(st, "final-check", repo=repo)

    st.tasks["final-check"]["base_commit"] = head
    st.tasks["final-check"]["candidate_commit"] = st.substrate_commit
    st.tasks["final-check"]["verify"]["candidate_commit"] = st.substrate_commit
    with pytest.raises(promotion.PromotionError, match="exact integration tip"):
        promotion.validate(st, "final-check", repo=repo)


def test_promotion_applies_only_post_base_delta_and_keeps_main_breadth(tmp_path: Path) -> None:
    repo, st, _head = _promotion_state(tmp_path)
    plan = promotion.validate(st, "final-check", repo=repo)
    with mock.patch.object(merge, "REPO", repo):
        commit = promotion._apply_delta(repo, plan, "demo")

    assert commit == _git(repo, "rev-parse", "HEAD")
    assert (repo / "shared.py").read_text() == "VALUE = 9\n"
    assert (repo / "target_only.py").is_file()
    assert (repo / "unrelated.py").is_file()


def test_promotion_modifies_source_file_excluded_from_substrate(tmp_path: Path) -> None:
    repo, st = _configured(tmp_path)
    integration = lifecycle.ensure_integration_worktree(st, repo=repo)
    (integration.worktree / "unrelated.py").write_text("UNRELATED = 'TARGET'\n")
    _git(integration.worktree, "add", "unrelated.py")
    _git(integration.worktree, "commit", "-qm", "optimize excluded target source")
    head = _git(integration.worktree, "rev-parse", "HEAD")
    st.integration_head = head
    st.target_identity.update({"model": "M", "hardware": "H", "workload": "W"})
    st.status = "complete"
    st.tasks["final-check"] = {
        "status": "archived",
        "change_class": "measurement",
        "integration_policy": "archive_only",
        "base_commit": head,
        "candidate_commit": head,
        "verify": {"green": True, "candidate_commit": head},
        "result": {"gate": "PASS"},
        "merge": {"archived": True, "action": "archive"},
    }
    _git(repo, "worktree", "remove", "--force", str(integration.worktree))

    plan = promotion.validate(st, "final-check", repo=repo)
    assert plan["changed_paths"] == ["unrelated.py"]
    with mock.patch.object(merge, "REPO", repo):
        promotion._apply_delta(repo, plan, "demo")

    assert (repo / "unrelated.py").read_text() == "UNRELATED = 'TARGET'\n"


def test_promotion_treats_qualified_filenames_as_literal_paths(tmp_path: Path) -> None:
    repo, st = _configured(tmp_path)
    integration = lifecycle.ensure_integration_worktree(st, repo=repo)
    magic_path = "target[1].py"
    (integration.worktree / magic_path).write_text("TARGET = 'LITERAL'\n")
    _git(integration.worktree, "add", magic_path)
    _git(integration.worktree, "commit", "-qm", "add literal magic filename")
    head = _git(integration.worktree, "rev-parse", "HEAD")
    st.integration_head = head
    st.target_identity.update({"model": "M", "hardware": "H", "workload": "W"})
    st.status = "complete"
    st.tasks["final-check"] = {
        "status": "archived",
        "change_class": "measurement",
        "integration_policy": "archive_only",
        "base_commit": head,
        "candidate_commit": head,
        "verify": {"green": True, "candidate_commit": head},
        "result": {"gate": "PASS"},
        "merge": {"archived": True, "action": "archive"},
    }
    _git(repo, "worktree", "remove", "--force", str(integration.worktree))

    plan = promotion.validate(st, "final-check", repo=repo)
    assert plan["changed_paths"] == [magic_path]
    with mock.patch.object(merge, "REPO", repo):
        promotion._apply_delta(repo, plan, "demo")

    assert (repo / magic_path).read_text() == "TARGET = 'LITERAL'\n"


def test_promotion_rejects_committed_main_drift_on_target_paths(tmp_path: Path) -> None:
    repo, st, _head = _promotion_state(tmp_path)
    (repo / "shared.py").write_text("VALUE = 7\n")
    _git(repo, "add", "shared.py")
    _git(repo, "commit", "-qm", "concurrent main change")

    with pytest.raises(promotion.PromotionError, match="rebase and requalify"):
        promotion.validate(st, "final-check", repo=repo)


def test_strict_target_publication_is_orphan_and_manifest_bounded(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "enginetailor").mkdir()
    (repo / "enginetailor" / "__init__.py").write_text("")
    (repo / "enginetailor" / "smoke.py").write_text("print('SMOKE PASS')\n")
    (repo / "target_impl.py").write_text("TARGET = 1\n")
    (repo / "orchestrate").mkdir()
    (repo / "orchestrate/__init__.py").write_text("")
    (repo / "orchestrate/fake_delivery.py").write_text("print('CHECK PASS')\n")
    root = Path(__file__).resolve().parents[1]
    for name in ("target_entry.py", "lock_run.py"):
        shutil.copyfile(root / "orchestrate" / name, repo / "orchestrate" / name)
    (repo / "requirements.lock").write_text("")
    (repo / "LICENSE").write_text("Test fixture license\n")
    (repo / "CONTRIBUTING.md").write_text("Open an issue before work. Record Blocks and Blocked by.\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "promoted target")
    source = _git(repo, "rev-parse", "HEAD")
    base_commit = _git(repo, "rev-parse", "base")

    campaigns = tmp_path / "campaigns"
    st = state.CampaignState("publish-demo")
    st.lifecycle_policy_version = 1
    st.target_identity = {
        "id": "model-hw-load",
        "model": "M",
        "hardware": "H",
        "workload": "W",
    }
    st.substrate_ref = "base"
    st.substrate_commit = base_commit
    st.integration_branch = "campaign/publish-demo"
    _git(repo, "branch", st.integration_branch, base_commit)
    st.integration_worktree = str(tmp_path / "integration-publish")
    st.integration_head = base_commit
    st.target_branch = "target/model-hw-load"
    st.cleanup_policy = "safe"
    st.promotion = {
        "status": "promoted",
        "main_commit": source,
        "base_commit": base_commit,
    }
    spec_path = tmp_path / "target-spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "branch": st.target_branch,
                "selected_variant": "fusion",
                "selection_argument": "--candidate-variant",
                "gate_command": "python target_impl.py --candidate-variant=fusion",
                "control_command": "python target_impl.py --candidate-variant=fusion --negative-control",
                "benchmark_command": "python target_impl.py --candidate-variant=fusion",
                "delivery": {
                    "schema_version": 1, "python": "3.14", "requirements": "requirements.lock",
                    "tools": ["orchestrate/fake_delivery.py"],
                    "commands": {"check": ["{python}", "-m", "orchestrate.fake_delivery"], "infer": ["{python}", "-m", "orchestrate.fake_delivery"]},
                    "resource": {"kind": "lock", "lock": str(tmp_path / "device.lock")},
                    "hardware": {}, "checkpoint": {}, "generation": {}, "semantic_reference": "campaigns/demo/original-output",
                    "semantic_receipt_sha256": "a" * 64,
                    "validators": {"check": "CHECK PASS", "gate": "GATE PASS", "control": "CONTROL PASS", "bench": "BENCHMARK_JSON "},
                    "example_prompt": "What is two plus two?",
                },
                "common_runtime_files": [
                    "enginetailor/__init__.py",
                    "enginetailor/smoke.py",
                    "shared.py",
                    "orchestrate/__init__.py", "orchestrate/lock_run.py", "requirements.lock",
                ],
                "overlay_files": ["target_impl.py", "LICENSE"],
                "generated_source_overrides": [
                    "README.md",
                    "TARGET.md",
                    "target-spec.json",
                ],
            }
        )
    )
    with (
        mock.patch.object(state, "CAMPAIGNS_DIR", campaigns),
        mock.patch.object(state, "REPO", repo),
    ):
        state.save(st)
        result = target_publish.publish(
            "publish-demo",
            repo=repo,
            spec_path=spec_path,
        )
        st.target_identity["model"] = "OTHER"
        state.save(st)
        with pytest.raises(target_publish.PublishError, match="binds model"):
            target_publish.publish(
                "publish-demo",
                repo=repo,
                spec_path=spec_path,
            )

    target_commit = result["target_commit"]
    assert _git(repo, "show", "-s", "--format=%P", target_commit) == ""
    files = set(_git(repo, "ls-tree", "-r", "--name-only", target_commit).splitlines())
    assert "unrelated.py" not in files
    assert "target_impl.py" in files
    assert "target-manifest.json" in files
    projected = json.loads(_git(repo, "show", f"{target_commit}:target-spec.json"))
    assert projected["source_commit"] == source
    assert "qualification notes" in projected["qualification"]
    assert "run.py" in files
    assert projected["delivery_source_commit"] == source
