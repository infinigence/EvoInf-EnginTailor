"""Promotion of an existing trusted target uses its exact main seed."""

from __future__ import annotations

import json
import hashlib
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from orchestrate.campaign import lifecycle, merge, promotion, state


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _qualify(campaign: state.CampaignState, head: str) -> None:
    campaign.integration_head = head
    campaign.tasks["final-check"] = {
        "status": "archived",
        "change_class": "measurement",
        "integration_policy": "archive_only",
        "base_commit": head,
        "candidate_commit": head,
        "verify": {"green": True, "candidate_commit": head},
        "result": {"gate": "PASS"},
        "merge": {"archived": True, "action": "archive"},
    }


@pytest.fixture
def existing_target(tmp_path: Path) -> tuple[Path, state.CampaignState, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "tests@example.invalid")
    _git(repo, "config", "user.name", "Tests")
    (repo / "engine.py").write_text("TARGET = 1\n")
    (repo / "unrelated.py").write_text("UNRELATED = True\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "trusted existing target")
    seed = _git(repo, "rev-parse", "HEAD")
    campaign = state.CampaignState("existing-target")
    lifecycle.configure(
        campaign,
        repo=repo,
        target_id="model-hw-load",
        substrate_ref=seed,
        substrate_kind="existing_target",
        integration_worktree=tmp_path / "integration",
    )
    _git(repo, "switch", "-q", campaign.integration_branch)
    (repo / "engine.py").write_text("TARGET = 9\n")
    (repo / "target_only.py").write_text("SELECTED = True\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "qualified target delta")
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "switch", "-q", "main")
    campaign.target_identity.update({"model": "M", "hardware": "H", "workload": "W"})
    campaign.status = "complete"
    _qualify(campaign, head)
    return repo, campaign, head


def test_existing_target_promotion_uses_seed_without_projection_receipt(existing_target):
    repo, campaign, head = existing_target
    assert not (repo / ".base-source.json").exists()
    with mock.patch.object(
        lifecycle, "verify_substrate", wraps=lifecycle.verify_substrate
    ) as verify:
        plan = promotion.validate(campaign, "final-check", repo=repo)
    verify.assert_not_called()

    assert plan["substrate_source_commit"] == campaign.substrate_commit
    assert plan["integration_commit"] == head
    assert set(plan["changed_paths"]) == {"engine.py", "target_only.py"}


def test_budget_stopped_tip_can_be_delivered_without_claiming_search_completion(existing_target):
    repo, campaign, head = existing_target
    campaign.status = "stopped_incomplete"
    campaign.directions["unexplored"] = {"status": "active"}
    plan = promotion.validate(campaign, "final-check", repo=repo)
    assert plan["integration_commit"] == head
    assert plan["search_outcome"] == campaign.status == "stopped_incomplete"
    campaign.tasks["final-check"]["verify"]["green"] = False
    with pytest.raises(promotion.PromotionError, match="independent green"):
        promotion.validate(campaign, "final-check", repo=repo)


@pytest.mark.parametrize("status", ["running", "escalated", "replan_required"])
def test_live_or_faulted_campaign_cannot_be_promoted(existing_target, status):
    repo, campaign, _ = existing_target
    campaign.status = status
    with pytest.raises(promotion.PromotionError, match="terminal"):
        promotion.validate(campaign, "final-check", repo=repo)


def test_existing_target_promotion_applies_only_seed_delta(existing_target):
    repo, campaign, head = existing_target
    (repo / "unrelated.py").write_text("UNRELATED = 'updated on main'\n")
    (repo / "main_only.py").write_text("MAIN = True\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "unrelated main drift")
    main_before = _git(repo, "rev-parse", "main")

    plan = promotion.validate(campaign, "final-check", repo=repo)
    assert plan["substrate_source_commit"] == campaign.substrate_commit
    assert plan["substrate_source_commit"] != main_before
    with mock.patch.object(merge, "REPO", repo):
        promoted = promotion._apply_delta(repo, plan, campaign.name)

    assert promoted == _git(repo, "rev-parse", "main")
    assert _git(repo, "rev-parse", "main^") == main_before
    assert set(_git(repo, "diff", "--name-only", "main^", "main").splitlines()) == {
        "engine.py",
        "target_only.py",
    }
    for path in plan["changed_paths"]:
        assert _git(repo, "rev-parse", f"main:{path}") == _git(
            repo, "rev-parse", f"{head}:{path}"
        )
    assert (repo / "unrelated.py").read_text() == "UNRELATED = 'updated on main'\n"
    assert (repo / "main_only.py").read_text() == "MAIN = True\n"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("change_class", "candidate", "read-only measurement"),
        ("integration_policy", "squash_win", "archive_only"),
        ("base_commit", None, "current integration tip"),
        ("candidate_commit", None, "exact integration tip"),
        ("verify.green", False, "independent green verification"),
        ("verify.candidate_commit", None, "bind its candidate"),
        ("result.gate", "FAIL", "gate PASS"),
        ("merge.archived", False, "durable archive"),
    ],
)
def test_existing_target_still_requires_exact_archived_qualification(
    existing_target, field, value, message
):
    repo, campaign, _head = existing_target
    record = campaign.tasks["final-check"]
    parts = field.split(".")
    for key in parts[:-1]:
        record = record[key]
    record[parts[-1]] = value

    with pytest.raises(promotion.PromotionError, match=message):
        promotion.validate(campaign, "final-check", repo=repo)


def test_existing_target_rejects_integration_tip_moved_after_qualification(existing_target):
    repo, campaign, _head = existing_target
    _git(repo, "switch", "-q", campaign.integration_branch)
    (repo / "engine.py").write_text("TARGET = 10\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "unqualified follow-up")
    _git(repo, "switch", "-q", "main")

    with pytest.raises(promotion.PromotionError, match="current integration tip"):
        promotion.validate(campaign, "final-check", repo=repo)


@pytest.mark.parametrize(
    ("branch", "message"),
    [
        ("main", "no longer reachable from main"),
        ("campaign", "no longer descends from pinned substrate"),
    ],
)
def test_existing_target_rejects_untrusted_or_unrelated_ancestry(
    existing_target, branch, message
):
    repo, campaign, _head = existing_target
    unrelated_root = _git(
        repo,
        "commit-tree",
        f"{campaign.substrate_commit}^{{tree}}",
        "-m",
        "unrelated root",
    )
    ref = "main" if branch == "main" else campaign.integration_branch
    _git(repo, "update-ref", f"refs/heads/{ref}", unrelated_root)

    with pytest.raises(lifecycle.LifecycleError, match=message):
        promotion.validate(campaign, "final-check", repo=repo)


def test_existing_target_rejects_committed_main_overlap(existing_target):
    repo, campaign, _head = existing_target
    (repo / "engine.py").write_text("TARGET = 'owner change'\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "main target drift")

    with pytest.raises(promotion.PromotionError, match="rebase and requalify"):
        promotion.validate(campaign, "final-check", repo=repo)


@pytest.mark.parametrize(
    "path",
    [
        "RESULT.md",
        "EXPERIENCE.md",
        "campaigns/plan.md",
        "runs/result.md",
        "evidence/gate.txt",
    ],
)
def test_existing_target_rejects_control_and_evidence_delta(existing_target, path):
    repo, campaign, _head = existing_target
    _git(repo, "switch", "-q", campaign.integration_branch)
    artifact = repo / path
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("unpromotable artifact\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "control artifact in target lane")
    _qualify(campaign, _git(repo, "rev-parse", "HEAD"))
    _git(repo, "switch", "-q", "main")

    with pytest.raises(promotion.PromotionError, match="control/evidence paths"):
        promotion.validate(campaign, "final-check", repo=repo)


@pytest.mark.parametrize("owner_change", ["overlap", "staged"])
def test_existing_target_preserves_main_owner_write_guards(existing_target, owner_change):
    repo, campaign, _head = existing_target
    plan = promotion.validate(campaign, "final-check", repo=repo)
    before = _git(repo, "rev-parse", "main")
    path = "engine.py" if owner_change == "overlap" else "unrelated.py"
    content = "OWNER = True\n"
    (repo / path).write_text(content)
    if owner_change == "staged":
        _git(repo, "add", path)
    message = "owner changes overlap" if owner_change == "overlap" else "clean index"

    with mock.patch.object(merge, "REPO", repo):
        with pytest.raises(promotion.PromotionError, match=message):
            promotion._apply_delta(repo, plan, campaign.name)

    assert _git(repo, "rev-parse", "main") == before
    assert (repo / path).read_text() == content
    assert not (repo / "target_only.py").exists()


@pytest.fixture
def failed_base_promotion(existing_target):
    """Real ordinary projection failure, then committed inventory classification."""
    repo, campaign, head = existing_target
    source = Path(__file__).resolve().parents[1]
    for relative in ("scripts/make_base.sh", "orchestrate/campaign/promotion.py",
                     "orchestrate/campaign/cli.py", "orchestrate/campaign/events.py"):
        dest = repo / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((source / relative).read_bytes())
    (repo / "review.md").write_text("CPU fixture inventory preparation\n")
    (repo / "base-manifest.exclude").write_text("engine.py\nreview.md\ncampaigns/**\n")
    (repo / "base-manifest.paths").touch()
    _git(repo, "add", ".")
    inventory = set(_git(repo, "ls-files").splitlines()) - {"engine.py", "review.md"}
    inventory.add(".base-source.json")
    (repo / "base-manifest.paths").write_text("\n".join(sorted(inventory)) + "\n")
    _git(repo, "add", "base-manifest.paths")
    _git(repo, "commit", "-qm", "reviewed minimal fixture projection")
    campaign.status = "stopped_incomplete"
    real_run = subprocess.run

    def run_fixture(argv, **kwargs):
        # This minimal Git fixture has no model/runtime package. Only its
        # post-apply CPU import smoke is simulated; the base shell/Git are real.
        if len(argv) == 3 and argv[1:] == ["-m", "enginetailor.smoke"]:
            return subprocess.CompletedProcess(argv, 0, "fixture smoke\n", "")
        return real_run(argv, **kwargs)

    with mock.patch.object(state, "REPO", repo), mock.patch.object(state, "CAMPAIGNS_DIR", repo / "campaigns"), \
         mock.patch.object(merge, "REPO", repo), \
         mock.patch.object(promotion.subprocess, "run", side_effect=run_fixture):
        state.save(campaign)
        with pytest.raises(promotion.PromotionError, match="base refresh failed"):
            promotion.promote(campaign.name, "final-check", repo=repo)
        failed = state.load(campaign.name)
        assert failed.promotion["status"] == "promoted_base_refresh_failed"
        source_commit = failed.promotion["main_commit"]
        assert _git(repo, "show", "main:engine.py") == "TARGET = 9"
        # target_only.py is target runtime in this fixture, so classify it out
        # after seeing the real inventory failure, without changing its bytes.
        with (repo / "base-manifest.exclude").open("a") as stream:
            stream.write("target_only.py\n")
        (repo / "review.md").write_text("Post-promotion target_only.py exclusion reviewed; qualified source unchanged.\n")
        _git(repo, "add", "base-manifest.exclude", "review.md")
        _git(repo, "commit", "-qm", "classify actual promoted target path")
        yield repo, failed, head, source_commit


def test_failed_base_refresh_has_supported_source_preserving_recovery(failed_base_promotion):
    repo, failed, head, promoted = failed_base_promotion
    main = _git(repo, "rev-parse", "main")
    before = state.load(failed.name).to_dict()
    plan = promotion.recover_base(failed.name, ["review.md"], repo=repo, dry_run=True)
    assert plan["base_refresh_called"] is False
    assert state.load(failed.name).to_dict() == before
    result = promotion.recover_base(failed.name, ["review.md"], repo=repo)
    after = state.load(failed.name)
    assert after.promotion["status"] == "promoted"
    assert after.promotion["main_commit"] == promoted
    assert after.promotion["integration_commit"] == head
    assert after.promotion["publication_status"] == "pending"
    assert after.status == "stopped_incomplete"
    assert after.counters == failed.counters
    assert after.wall_window() == failed.wall_window()
    assert _git(repo, "rev-parse", "main") == main
    assert result["prior_failed_promotion"] == failed.promotion
    assert json.loads((repo / result["receipt"]).read_text())["public_hardware_qualification"] is False
    receipt = lifecycle.verify_substrate(repo, after.promotion["base_commit"])
    assert receipt["source_commit"] == main
    assert _git(repo, "show", "main:target_only.py") == "SELECTED = True"
    assert "target_only.py" not in _git(repo, "ls-tree", "-r", "--name-only", "base").splitlines()
    assert not result["source_reapplied"]
    event = json.loads((repo / "campaigns" / failed.name / "events.jsonl").read_text().splitlines()[-1])
    assert event["type"] == "promotion_base_recovered"
    with pytest.raises(promotion.PromotionError, match="promoted_base_refresh_failed"):
        promotion.recover_base(failed.name, ["review.md"], repo=repo)


@pytest.mark.parametrize("bad", ["live", "active", "unarchived", "red", "tip", "target", "source", "mode", "review", "staged"])
def test_base_recovery_refuses_broken_authority_before_builder(failed_base_promotion, bad):
    repo, campaign, _head, _promoted = failed_base_promotion
    if bad == "live":
        campaign.status = "running"
    elif bad == "active":
        campaign.tasks["other"] = {"status": "running", "merge": {"archived": True}}
    elif bad == "unarchived":
        campaign.tasks["final-check"]["merge"]["archived"] = False
    elif bad == "red":
        campaign.tasks["final-check"]["verify"]["green"] = False
    elif bad == "tip":
        campaign.promotion["integration_commit"] = "0" * 40
    elif bad == "target":
        campaign.promotion["target_branch"] = "target/changed"
    elif bad == "source":
        (repo / "engine.py").write_text("TARGET = 'unqualified'\n")
        _git(repo, "add", "engine.py")
        _git(repo, "commit", "-qm", "unqualified source drift")
    elif bad == "mode":
        _git(repo, "update-index", "--chmod=+x", "engine.py")
        _git(repo, "commit", "-qm", "unqualified mode drift with identical bytes")
    elif bad == "review":
        (repo / "review.md").write_text("uncommitted review\n")
    elif bad == "staged":
        (repo / "unrelated.py").write_text("STAGED = True\n")
        _git(repo, "add", "unrelated.py")
    state.save(campaign)
    before = state.load(campaign.name).to_dict()
    with mock.patch.object(promotion, "_refresh_base") as builder:
        with pytest.raises(promotion.PromotionError):
            promotion.recover_base(campaign.name, ["review.md"], repo=repo)
        builder.assert_not_called()
    assert state.load(campaign.name).to_dict() == before


def test_repeated_base_failure_or_invalid_receipt_cannot_upgrade_state(failed_base_promotion):
    repo, campaign, _head, promoted = failed_base_promotion
    before = state.load(campaign.name).to_dict()
    with mock.patch.object(promotion, "_refresh_base", side_effect=promotion.PromotionError("still unclassified")):
        with pytest.raises(promotion.PromotionError, match="still unclassified"):
            promotion.recover_base(campaign.name, ["review.md"], repo=repo)
    assert state.load(campaign.name).to_dict() == before
    with mock.patch.object(promotion, "_refresh_base", return_value=promoted):
        with pytest.raises(lifecycle.LifecycleError, match="lacks .base-source"):
            promotion.recover_base(campaign.name, ["review.md"], repo=repo)
    assert state.load(campaign.name).to_dict() == before


@pytest.fixture
def qualified_resumption(existing_target):
    repo, campaign, old_head = existing_target
    plan = promotion.validate(campaign, "final-check", repo=repo)
    with mock.patch.object(merge, "REPO", repo):
        promoted = promotion._apply_delta(repo, plan, campaign.name)
    campaign.tasks["prior-check"] = campaign.tasks.pop("final-check")
    target = _git(repo, "commit-tree", f"{promoted}^{{tree}}", "-m", "public target")
    _git(repo, "update-ref", "refs/heads/" + campaign.target_branch, target)
    folder = repo / "campaigns" / campaign.name / "qualified-public"
    folder.mkdir(parents=True)
    raw = folder / "gate.log"
    raw.write_text("GATE PASS\n")
    receipt = folder / "receipt.json"
    receipt.write_text(json.dumps({"schema": "enginetailor.target_delivery_qualification.v1",
        "status": "PASS", "source_commit": promoted,
        "target_commit": target, "target_branch": campaign.target_branch,
        "commands": {action: {"returncode": 0} for action in ("check", "gate", "control", "infer", "bench")},
        "artifacts": {"gate.log": hashlib.sha256(raw.read_bytes()).hexdigest()}}))
    note = {"status": "hardware_qualified", "source_commit": promoted, "target_commit": target,
            "receipt": receipt.relative_to(repo).as_posix(),
            "receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()}
    note_file = repo / "note.json"
    note_file.write_text(json.dumps(note))
    _git(repo, "notes", "--ref=enginetailor-target-qualification", "add", "-F", str(note_file), target)
    note_file.unlink()
    _git(repo, "add", "campaigns")
    _git(repo, "commit", "-qm", "retain public receipt and raw output")
    campaign.promotion = {"status": "promoted", "publication_status": "hardware_qualified",
        "main_commit": promoted, "integration_commit": old_head, "qualification_task": "prior-check",
        "target_branch": campaign.target_branch, "target_commit": target, "hardware_qualification": note}
    _git(repo, "switch", "-q", campaign.integration_branch)
    (repo / "engine.py").write_text("TARGET = 10\n")
    _git(repo, "add", "engine.py")
    _git(repo, "commit", "-qm", "new independently qualified source")
    _qualify(campaign, _git(repo, "rev-parse", "HEAD"))
    _git(repo, "switch", "-q", "main")
    return repo, campaign, old_head, receipt, raw


def test_same_window_qualified_resumption_preserves_seed_and_applies_only_new_delta(qualified_resumption):
    repo, campaign, old_head, _receipt, _raw = qualified_resumption
    before = campaign.to_dict()
    plan = promotion.validate(campaign, "final-check", repo=repo)
    assert plan["substrate_source_commit"] == campaign.substrate_commit
    assert plan["delta_base_commit"] == old_head
    assert plan["qualified_previous_promotion"]["target_commit"] == campaign.promotion["target_commit"]
    assert campaign.to_dict() == before
    with mock.patch.object(merge, "REPO", repo):
        promotion._apply_delta(repo, plan, campaign.name)
    assert _git(repo, "diff", "--name-only", "main^", "main") == "engine.py"
    assert _git(repo, "show", "main:engine.py") == "TARGET = 10"


@pytest.mark.parametrize("bad", ["source", "mode", "foreign-overlap", "note", "ref", "receipt",
                                      "untracked-raw", "raw", "symlink", "prior-red", "new-red", "not-qualified",
                                      "ancestry", "incomplete", "traversal", "mode-scope"])
def test_qualified_resumption_fails_closed(qualified_resumption, bad):
    repo, campaign, _old_head, receipt, raw = qualified_resumption
    if bad in {"source", "mode", "foreign-overlap"}:
        path = "target_only.py" if bad == "foreign-overlap" else "engine.py"
        if bad == "mode":
            _git(repo, "update-index", "--chmod=+x", path)
        else:
            (repo / path).write_text("FOREIGN = True\n")
            _git(repo, "add", path)
        _git(repo, "commit", "-qm", "foreign main drift")
    elif bad == "note":
        _git(repo, "notes", "--ref=enginetailor-target-qualification", "remove", campaign.promotion["target_commit"])
    elif bad == "ref":
        _git(repo, "update-ref", "refs/heads/" + campaign.target_branch, campaign.substrate_commit)
    elif bad == "receipt":
        receipt.write_text("{}")
    elif bad == "untracked-raw":
        _git(repo, "rm", "--cached", raw.relative_to(repo).as_posix())
        _git(repo, "commit", "-qm", "drop retained raw stream from Git")
        assert raw.read_text() == "GATE PASS\n"
    elif bad == "raw":
        raw.write_text("GATE FAIL\n")
    elif bad == "symlink":
        copy = repo / "outside.log"
        copy.write_bytes(raw.read_bytes())
        raw.unlink()
        raw.symlink_to(copy)
    elif bad == "prior-red":
        campaign.tasks["prior-check"]["verify"]["green"] = False
    elif bad == "new-red":
        campaign.tasks["final-check"]["verify"]["green"] = False
    elif bad == "not-qualified":
        campaign.promotion["publication_status"] = "pending"
    elif bad == "ancestry":
        campaign.promotion["integration_commit"] = campaign.substrate_commit
    else:
        payload = json.loads(receipt.read_text())
        if bad == "incomplete":
            payload["commands"].pop("control")
        elif bad == "traversal":
            payload["artifacts"]["../qualified-public/gate.log"] = payload["artifacts"]["gate.log"]
        else:
            payload["modes"] = {"required": ["changed-mode"]}
        receipt.write_text(json.dumps(payload))
        note = campaign.promotion["hardware_qualification"]
        note["receipt_sha256"] = hashlib.sha256(receipt.read_bytes()).hexdigest()
        note_file = repo / "note.json"
        note_file.write_text(json.dumps(note))
        _git(repo, "notes", "--ref=enginetailor-target-qualification", "add", "-f", "-F", str(note_file), campaign.promotion["target_commit"])
        note_file.unlink()
        _git(repo, "add", receipt.relative_to(repo).as_posix())
        _git(repo, "commit", "-qm", "bind deliberately invalid public receipt")
    before = campaign.to_dict()
    with pytest.raises(promotion.PromotionError):
        promotion.validate(campaign, "final-check", repo=repo)
    assert campaign.to_dict() == before


def test_new_promotion_retains_prior_qualified_delivery_history(qualified_resumption):
    repo, campaign, _old_head, _receipt, _raw = qualified_resumption
    prior = dict(campaign.promotion)
    with mock.patch.object(state, "REPO", repo), mock.patch.object(state, "CAMPAIGNS_DIR", repo / "campaigns"), \
         mock.patch.object(merge, "REPO", repo), mock.patch.object(promotion, "_refresh_base", return_value="fixture-base"):
        state.save(campaign)
        real_run = subprocess.run
        def run_fixture(argv, **kwargs):
            if len(argv) == 3 and argv[1:] == ["-m", "enginetailor.smoke"]:
                return subprocess.CompletedProcess(argv, 0, "fixture smoke\n", "")
            return real_run(argv, **kwargs)
        with mock.patch.object(promotion.subprocess, "run", side_effect=run_fixture):
            promotion.promote(campaign.name, "final-check", repo=repo)
        after = state.load(campaign.name)
    assert after.promotion["previous_promotions"] == [prior]
    assert after.promotion["publication_status"] == "pending"
    assert after.substrate_commit == campaign.substrate_commit
    assert after.wall_window() == campaign.wall_window()
    assert after.counters == campaign.counters


def test_new_promotion_base_failure_retains_prior_qualified_delivery(qualified_resumption):
    repo, campaign, _old_head, _receipt, _raw = qualified_resumption
    prior = dict(campaign.promotion)
    with mock.patch.object(state, "REPO", repo), mock.patch.object(state, "CAMPAIGNS_DIR", repo / "campaigns"), \
         mock.patch.object(merge, "REPO", repo), \
         mock.patch.object(promotion, "_refresh_base", side_effect=promotion.PromotionError("fixture base failure")):
        state.save(campaign)
        real_run = subprocess.run
        def run_fixture(argv, **kwargs):
            if len(argv) == 3 and argv[1:] == ["-m", "enginetailor.smoke"]:
                return subprocess.CompletedProcess(argv, 0, "fixture smoke\n", "")
            return real_run(argv, **kwargs)
        with mock.patch.object(promotion.subprocess, "run", side_effect=run_fixture):
            with pytest.raises(promotion.PromotionError, match="fixture base failure"):
                promotion.promote(campaign.name, "final-check", repo=repo)
        after = state.load(campaign.name)
    assert after.promotion["previous_promotions"] == [prior]
    assert after.promotion["status"] == "promoted_base_refresh_failed"
    assert _git(repo, "rev-parse", campaign.target_branch) == prior["target_commit"]
