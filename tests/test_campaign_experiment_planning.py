"""CPU-only controls for advisory plans; none of these fixtures qualify hardware."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

from orchestrate.campaign import cli, experiment_planning as planning, iteration, state


@pytest.fixture
def campaign(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = tmp_path.resolve() / "repo"
    repo.mkdir()
    monkeypatch.setattr(state, "REPO", repo)
    monkeypatch.setattr(state, "CAMPAIGNS_DIR", repo / "campaigns")
    monkeypatch.setattr(cli, "REPO", repo)
    evidence = repo / "reports/profile.txt"
    evidence.parent.mkdir()
    evidence.write_text("CPU fixture: measured host dispatch share; no hardware claim.\n")
    st = state.CampaignState("planning-test", integration_head="a" * 40)
    st.target_identity = {"target_id": "fixture-metal"}
    st.set_direction("host-work", status="todo", reason="fixture",
                     hypothesis="Repeated host preparation costs latency",
                     falsifier="Paired timing shows no improvement",
                     headroom_citation="reports/profile.txt")
    return repo, st


def plan_document(st: state.CampaignState, slug: str = "trial") -> dict:
    return {
        "schema_version": 1, "task_slug": slug, "direction_id": "host-work",
        "base_commit": st.integration_head, "purpose": "optimization",
        "hypothesis": "Avoid repeated host preparation",
        "measurement_boundary": "Request entry through materialized final output",
        "state_protocol": "Fresh request state; immutable weights reused",
        "metric_name": "request_latency_ms", "expected_gain_percent": [0.5, 2.0],
        "cost_minutes": {"worker": 15, "verification": 20},
        "falsifier": "Unchanged preparation count or nonpositive paired gain",
        "selection_reason": "Profile bounds the recoverable host work",
        "alternatives": [{"option": "Change attention kernel",
                          "reason_not_selected": "Current profile does not implicate attention"}],
        "evidence_paths": ["reports/profile.txt"],
    }


def finish_task(st: state.CampaignState, record: dict) -> dict:
    document = record["plan"]
    task = {
        "status": "archived", "base_commit": document["base_commit"],
        "candidate_commit": "b" * 40, "direction_id": document["direction_id"],
        "direction_snapshot_sha256": record["direction_snapshot_sha256"],
        "task_material": {"contract_sha256": "c" * 64},
        "dispatched_utc": "2026-10-09T01:00:00Z",
        "result": {"verdict": "STOP", "gate": "PASS",
                   "collected_utc": "2026-10-09T01:10:00Z"},
        "merge": {"action": "archive", "archived": True},
    }
    st.tasks[document["task_slug"]] = task
    return task


def review_document(record: dict, task: dict) -> dict:
    return {
        "schema_version": 1, "task_slug": record["plan"]["task_slug"],
        "plan_sha256": record["record_sha256"],
        "candidate_commit": task["candidate_commit"], "conclusion": "falsified",
        "reason": "Guardrail regression outweighs the aggregate saving",
        "next_action": "Measure state preparation separately before another proposal",
        "recipe_disposition": "Keep bounded rejection in the run archive",
        "observed_gain_percent": 1.0, "evidence_paths": ["reports/profile.txt"],
    }


def receipt(repo: Path, st: state.CampaignState, task: dict, slug: str = "trial") -> Path:
    path = repo / f"campaigns/{st.name}/independent-verification/{slug}/receipt.json"
    path.parent.mkdir(parents=True)
    body = {
        "kind": "independent_verification", "status": "complete", "slug": slug,
        "candidate_commit": task["candidate_commit"], "base_commit": task["base_commit"],
        "task_material": task["task_material"], "green": True,
        "raw_output": [{"path": "stdout.log", "sha256": "d" * 64}],
    }
    path.write_text(json.dumps(body))
    task["verify"] = {
        "green": True, "candidate_commit": task["candidate_commit"],
        "utc": "2026-10-09T01:30:00Z",
        "evidence": {"path": str(path.relative_to(repo)),
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
    }
    return path


def test_prospective_record_cannot_be_overwritten_or_added_after_dispatch(campaign):
    repo, st = campaign
    before = copy.deepcopy(st.to_dict())
    document = plan_document(st)
    recorded = planning.record_plan(st, document, repo=repo)
    path = repo / f"campaigns/{st.name}/planning/plans/trial.json"
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        planning.record_plan(st, {**document, "expected_gain_percent": [20, 30]}, repo=repo)
    assert path.read_bytes() == original
    assert st.to_dict() == before
    assert recorded["plan"]["expected_gain_percent"] == [0.5, 2.0]

    st.tasks["already-running"] = {"status": "running"}
    with pytest.raises(ValueError, match="after task dispatch"):
        planning.record_plan(st, plan_document(st, "already-running"), repo=repo)
    assert not path.with_name("already-running.json").exists()


@pytest.mark.parametrize("closed", ["stopped_incomplete", "complete", "replan_required", "expired"])
def test_new_forecast_never_reopens_campaign_or_extends_clock(campaign, closed):
    repo, st = campaign
    if closed == "expired":
        st.created_utc = "2000-01-01T00:00:00Z"
    else:
        st.status = closed
    before = copy.deepcopy(st.to_dict())
    with pytest.raises(ValueError, match="running campaign within its budget"):
        planning.record_plan(st, plan_document(st), repo=repo)
    assert st.to_dict() == before
    assert not (repo / f"campaigns/{st.name}/planning").exists()


def test_forecast_requires_current_base_and_active_direction(campaign):
    repo, st = campaign
    for change in ({"base_commit": "e" * 40}, {"direction_id": "unknown"}):
        with pytest.raises(ValueError):
            planning.record_plan(st, {**plan_document(st), **change}, repo=repo)
    st.directions["host-work"]["status"] = "tested_stop"
    with pytest.raises(ValueError, match="active registered direction"):
        planning.record_plan(st, plan_document(st), repo=repo)


@pytest.mark.parametrize("change", ["base", "hypothesis"])
def test_stale_undispatched_plan_is_visible_but_cannot_be_rebound(campaign, change):
    repo, st = campaign
    planning.record_plan(st, plan_document(st), repo=repo)
    if change == "base":
        st.integration_head = "e" * 40
    else:
        st.set_direction("host-work", status="todo", reason="revised assumption",
                         hypothesis="A different mechanism")
    report = planning.feedback(st, repo=repo)
    assert report["records"][0]["plan_binding"] == "stale"
    assert planning.compact(st, repo=repo)["stale_plans"] == ["trial"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), True])
@pytest.mark.parametrize("field", ["gain", "cost", "review"])
def test_nonfinite_or_boolean_measurements_cannot_enter_records(campaign, field, value):
    repo, st = campaign
    document = plan_document(st)
    if field == "review":
        record = planning.record_plan(st, document, repo=repo)
        task = finish_task(st, record)
        with pytest.raises(ValueError, match="finite number"):
            planning.record_review(st, {**review_document(record, task),
                                       "observed_gain_percent": value}, repo=repo)
    else:
        if field == "gain":
            document["expected_gain_percent"] = [0, value]
        else:
            document["cost_minutes"]["verification"] = value
        with pytest.raises(ValueError, match="finite number"):
            planning.record_plan(st, document, repo=repo)


@pytest.mark.parametrize("kind", ["traversal", "absolute", "file_symlink", "directory_symlink"])
def test_evidence_cannot_escape_or_follow_symbolic_links(campaign, kind):
    repo, st = campaign
    if kind == "traversal":
        raw = "reports/../reports/profile.txt"
    elif kind == "absolute":
        raw = str(repo / "reports/profile.txt")
    elif kind == "file_symlink":
        (repo / "reports/link.txt").symlink_to(repo / "reports/profile.txt")
        raw = "reports/link.txt"
    else:
        (repo / "linked-reports").symlink_to(repo / "reports", target_is_directory=True)
        raw = "linked-reports/profile.txt"
    with pytest.raises(ValueError, match="path|symbolic"):
        planning.record_plan(st, {**plan_document(st), "evidence_paths": [raw]}, repo=repo)


@pytest.mark.parametrize("changed", ["plan_sha256", "candidate_commit", "base_commit",
                                    "direction_id", "direction_snapshot_sha256"])
def test_review_is_bound_to_exact_prospective_plan_and_dispatched_source(campaign, changed):
    repo, st = campaign
    record = planning.record_plan(st, plan_document(st), repo=repo)
    task = finish_task(st, record)
    document = review_document(record, task)
    if changed in document:
        document[changed] = "f" * 40
    else:
        task[changed] = "different"
    with pytest.raises(ValueError, match="binding mismatch"):
        planning.record_review(st, document, repo=repo)


def test_claim_verification_and_manager_interpretation_remain_separate(campaign):
    repo, st = campaign
    record = planning.record_plan(st, plan_document(st), repo=repo)
    task = finish_task(st, record)
    receipt(repo, st, task)
    review = review_document(record, task)
    planning.record_review(st, review, repo=repo)
    events = [{"type": "task_done", "slug": "trial", "metric_delta": {
        "name": "request_latency_ms", "before": 100, "after": 90, "direction": "lower"}}]
    before = copy.deepcopy(st.to_dict())
    row = planning.feedback(st, repo=repo, events=events)["records"][0]
    assert row["worker_metric_claim"]["after"] == 90
    assert row["verification"]["controller_recorded_green"] is True
    assert row["verification"]["independent_metric"] is None
    assert row["manager_interpretation"]["observed_gain_percent"] == 1.0
    assert row["forecast_comparison"] == {
        "within_predicted_interval": True, "authority": "manager interpretation only"}
    assert row["controller_recorded_merge"]["action"] == "archive"
    assert row["observed_cost"]["worker_elapsed"] == 10
    assert row["observed_cost"]["post_worker_elapsed"] == 20
    assert row["observed_cost"]["verification_elapsed"] is None
    assert row["observed_cost"]["measurement_completion"] == "unknown"
    assert row["cost_comparison"] == {
        "worker_overrun_minutes": -5, "verification_overrun_minutes": None,
        "verification_basis": "post-worker elapsed; compared only after a complete measurement"}
    assert st.to_dict() == before
    with pytest.raises(FileExistsError):
        planning.record_review(st, {**review, "conclusion": "supported"}, repo=repo)


def test_review_requires_terminal_task_and_cannot_survive_candidate_replacement(campaign):
    repo, st = campaign
    record = planning.record_plan(st, plan_document(st), repo=repo)
    task = finish_task(st, record)
    review = review_document(record, task)
    task["status"] = "running"
    with pytest.raises(ValueError, match="terminal task"):
        planning.record_review(st, review, repo=repo)
    task["status"] = "archived"
    planning.record_review(st, review, repo=repo)
    task["candidate_commit"] = "e" * 40
    report = planning.feedback(st, repo=repo)
    assert report["records"][0]["manager_interpretation"] is None
    assert report["records"][0]["forecast_comparison"] is None
    assert any("stale" in error["error"] for error in report["errors"])


def test_historical_receipt_binding_does_not_require_deleted_worker_or_raw_logs(campaign):
    repo, st = campaign
    record = planning.record_plan(st, plan_document(st), repo=repo)
    task = finish_task(st, record)
    task["worktree"] = str(repo / "deleted-worker")
    path = receipt(repo, st, task)
    assert not Path(task["worktree"]).exists()
    assert not path.with_name("stdout.log").exists()
    row = planning.feedback(st, repo=repo)["records"][0]
    assert row["verification"]["receipt_binding"] == "intact_historical_record"
    assert row["verification"]["independent_metric"] is None


def test_compact_status_does_not_read_historical_receipts(campaign, monkeypatch):
    repo, st = campaign
    record = planning.record_plan(st, plan_document(st), repo=repo)
    finish_task(st, record)

    def unexpected_receipt_read(*args, **kwargs):
        pytest.fail("ordinary status must not scan historical receipts")

    monkeypatch.setattr(planning, "_receipt", unexpected_receipt_read)
    summary = planning.compact(st, repo=repo)
    assert summary["planned"] == 1
    assert summary["unreviewed_terminal"] == ["trial"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX FIFO")
def test_special_sidecar_cannot_block_manager_status(campaign, monkeypatch):
    repo, st = campaign
    directory = repo / f"campaigns/{st.name}/planning/plans"
    directory.mkdir(parents=True)
    fifo = directory / "trial.json"
    os.mkfifo(fifo)
    original_read = Path.read_text

    def refuse_blocking_read(path, *args, **kwargs):
        if path == fifo:
            pytest.fail("must reject FIFO before attempting a blocking read")
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", refuse_blocking_read)
    summary = planning.compact(st, repo=repo)
    assert summary["error_count"] == 1
    assert summary["planned"] == 0


@pytest.mark.parametrize("corruption", ["hash", "slug", "base", "candidate", "material"])
def test_receipt_tampering_and_wrong_task_are_reported_without_reverification(campaign, corruption):
    repo, st = campaign
    record = planning.record_plan(st, plan_document(st), repo=repo)
    task = finish_task(st, record)
    path = receipt(repo, st, task)
    body = json.loads(path.read_text())
    key = {"slug": "slug", "base": "base_commit", "candidate": "candidate_commit",
           "material": "task_material", "hash": "green"}[corruption]
    body[key] = "tampered"
    path.write_text(json.dumps(body))
    if corruption != "hash":
        task["verify"]["evidence"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    before = copy.deepcopy(st.to_dict())
    verification = planning.feedback(st, repo=repo)["records"][0]["verification"]
    assert verification["receipt_binding"] == "invalid"
    assert verification["independent_metric"] is None
    assert st.to_dict() == before


def test_unplanned_historical_task_is_not_given_a_retrospective_forecast(campaign):
    repo, st = campaign
    st.tasks["legacy"] = {"status": "stopped", "result": {"verdict": "STOP"}}
    report = planning.feedback(st, repo=repo)
    row = report["records"][0]
    assert row["purpose"] == "unclassified_legacy"
    assert row["plan_binding"] == "no_prospective_plan"
    assert row["plan"] is None and row["forecast_comparison"] is None
    assert row["verification"]["independent_metric"] is None
    assert report["counts_by_task_status"] == {"stopped": 1}


def test_cli_review_and_feedback_preserve_terminal_state_and_direction_contract(campaign, capsys):
    repo, st = campaign
    state.save(st)
    state_path = state.state_path(st.name)
    original = state_path.read_bytes()
    document = repo / "plan-input.json"
    document.write_text(json.dumps(plan_document(st)))
    assert cli.main(["record-experiment-plan", "--name", st.name, "--path", str(document)]) == 0
    record = json.loads(capsys.readouterr().out)
    assert state_path.read_bytes() == original

    task = finish_task(st, record)
    st.status = "stopped_incomplete"
    st.created_utc = "2000-01-01T00:00:00Z"
    st.counters["dispatched"] = 12
    state.save(st)
    original = state_path.read_bytes()
    direction_hash = st.direction_snapshot_sha256("host-work")
    document = repo / "review-input.json"
    document.write_text(json.dumps(review_document(record, task)))
    assert cli.main(["record-experiment-review", "--name", st.name, "--path", str(document)]) == 0
    capsys.readouterr()
    assert cli.main(["experiment-feedback", "--name", st.name]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["terminal"] is True and report["campaign_status"] == "stopped_incomplete"
    assert state_path.read_bytes() == original
    assert state.load(st.name).direction_snapshot_sha256("host-work") == direction_hash
    view = iteration.manager_view(st, repo_root=repo, gpus_free=3)
    assert view["required_actions"] == ["terminal"]
    assert view["dispatch"]["allowed"] is False
    assert view["experiment_planning"]["reviewed"] == 1


@pytest.mark.parametrize("corruption", ["invalid_json", "digest_mismatch", "directory_symlink"])
def test_corrupt_advice_never_blocks_manager_lifecycle(campaign, corruption):
    repo, st = campaign
    planning.record_plan(st, plan_document(st), repo=repo)
    directory = repo / f"campaigns/{st.name}/planning/plans"
    path = directory / "trial.json"
    if corruption == "invalid_json":
        path.write_text("not JSON")
    elif corruption == "digest_mismatch":
        body = json.loads(path.read_text())
        body["plan"]["expected_gain_percent"] = [70, 90]
        path.write_text(json.dumps(body))
    else:
        path.unlink()
        directory.rmdir()
        directory.symlink_to(repo / "reports", target_is_directory=True)
    before = copy.deepcopy(st.to_dict())
    view = iteration.manager_view(st, repo_root=repo, gpus_free=1)
    assert view["dispatch"]["allowed"] is True
    assert "dispatch" in view["required_actions"]
    advisory = view["experiment_planning"]
    assert advisory.get("error") or advisory.get("error_count", 0) > 0
    assert st.to_dict() == before


def test_same_direction_hash_does_not_hide_a_different_dispatched_direction(campaign):
    repo, st = campaign
    record = planning.record_plan(st, plan_document(st), repo=repo)
    task = finish_task(st, record)
    # Two directions may intentionally have identical material but different identities.
    st.directions["different-direction"] = copy.deepcopy(st.directions["host-work"])
    assert st.direction_snapshot_sha256("different-direction") == record["direction_snapshot_sha256"]
    task["direction_id"] = "different-direction"
    assert planning.feedback(st, repo=repo)["records"][0]["plan_binding"] == "stale"
