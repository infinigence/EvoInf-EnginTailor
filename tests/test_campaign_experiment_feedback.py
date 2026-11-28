"""CPU-only feedback regressions using original TASK and receipt fixtures."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json

import pytest

from orchestrate.campaign import experiment_files, experiment_planning as planning
from orchestrate.campaign import experiment_protocol as protocols
from test_campaign_experiment_planning import campaign, finish_task, plan_document, review_document


# The generated base strips the Qwen3-M4 target package whose gate protocols
# these cases bind to; the full source tree runs every case.
needs_target_gates = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None
        for name in ("enginetailor.models.mlx",)),
    reason="target gate packages are not part of the generated base",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bound_plan(repo, st, *, gate=protocols.REALQA_GATE):
    task_path = repo / "tasks/proposed.md"
    task_path.parent.mkdir()
    task_path.write_text(f'''---
task_contract_version: 1
model: "CPU fixture, no weights"
hardware: "CPU protocol reader"
workload: "one fixed request"
primary_metric: {protocols.REALQA_METRIC}
metric_direction: lower
benchmark_command: "python -m {gate}"
benchmark_repeats: 10
noise_budget: "fixed prospective repetitions"
win_bar: "stable paired positive improvement"
headroom_citation: reports/profile.txt
budget_limit: "one experiment"
gate_module: {gate}
gate_command: "python -m {gate}"
precision: bf16
---
This fixture tests records. It must never launch a model.
''')
    document = {**plan_document(st), "schema_version": 2,
                "task_path": "tasks/proposed.md", "metric_name": protocols.REALQA_METRIC}
    if gate == protocols.REALQA_GATE:
        declaration = protocols.protocol_for({"acceptance": {"gate_module": gate}})
        document.update(measurement_boundary=declaration["measurement_boundary"],
                        state_protocol=declaration["state_protocol"])
    return document


def unsupported_gate(repo):
    """A registered gate that declares no measurement protocol."""
    module = "enginetailor.models.llama.gate"
    path = repo / (module.replace(".", "/") + ".py")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# registered fixture\n")
    return module


def dispatch_snapshot(repo, st, record):
    task = finish_task(st, record)
    directory = repo / f"campaigns/{st.name}/dispatch-snapshots/trial"
    directory.mkdir(parents=True)
    source = directory / "TASK.md"
    source.write_bytes((repo / record["plan"]["task_path"]).read_bytes())
    compiled = directory / "task-contract.json"
    compiled.write_text(json.dumps(record["task_snapshot"]["contract"]))
    task["task_material"] = {"task_snapshot": str(source), "task_sha256": sha(source),
                             "contract_snapshot": str(compiled), "contract_sha256": sha(compiled)}
    return task


def measured_receipt(repo, st, task):
    directory = repo / f"campaigns/{st.name}/independent-verification/trial/draw"
    directory.mkdir(parents=True)
    declaration = protocols.protocol_for({"acceptance": {"gate_module": protocols.REALQA_GATE}})
    protocol = declaration["protocol"]
    protocol_sha = hashlib.sha256(json.dumps(protocol, ensure_ascii=False,
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    gate_sha = "e" * 64
    measured = {"schema": "enginetailor.realqa_gate.v1", "mode": "gain", "corrupt": False,
                "trusted_gate_sha256": gate_sha, "source_commit": task["candidate_commit"],
                "paired": {"base_commit": task["base_commit"], "candidate_commit": task["candidate_commit"],
                           "protocol": protocol, "protocol_sha256": protocol_sha,
                           "primary_values_ms": {"base": 100.0, "candidate": 99.0},
                           "quartets": [{"quartet": index, "order": order,
                                         "scores_ms": {"base": [100.0, 100.0], "candidate": [99.0, 99.0]}}
                                        for index, order in enumerate(protocol["quartets"])],
                           "candidate_base_ratio": 0.99},
                "metric": {"name": protocols.REALQA_METRIC, "direction": "lower",
                           "base_ms": 100.0, "candidate_ms": 99.0, "candidate_base_ratio": 0.99}}
    body = {"schema_version": 1, "kind": "independent_verification", "status": "complete",
            "slug": "trial", "candidate_commit": task["candidate_commit"], "base_commit": task["base_commit"],
            "task_material": task["task_material"], "green": False, "returncode": 1,
            "started_utc": "2026-10-09T01:15:00Z", "ended_utc": "2026-10-09T01:25:00Z",
            "selected_gate": protocols.REALQA_GATE, "source_tools_unchanged": True,
            "tools_before": [{"path": "enginetailor/models/mlx/gate_realqa.py", "sha256": gate_sha}],
            "source_before": [{"path": "runtime.py", "sha256": "f" * 64}], "inputs_before": []}
    for prefix in ("tools", "source", "inputs"):
        body[prefix + "_after"] = copy.deepcopy(body[prefix + "_before"])
    return directory, body, measured


def publish_receipt(repo, task, directory, body, measured):
    (directory / "stdout.log").write_text("MEASUREMENT_JSON " + json.dumps(measured) + "\n")
    (directory / "stderr.log").write_text("")
    body["raw_output"] = [{"path": name, "sha256": sha(directory / name),
                           "size_bytes": (directory / name).stat().st_size}
                          for name in ("stdout.log", "stderr.log")]
    receipt = directory / "receipt.json"
    receipt.write_text(json.dumps(body))
    task["verify"] = {"candidate_commit": task["candidate_commit"], "green": body["green"],
                      "utc": "2026-10-09T01:30:00Z",
                      "evidence": {"path": str(receipt.relative_to(repo)), "sha256": sha(receipt)}}


@pytest.mark.parametrize("mutation", ["changed", "missing", "symlink"])
def test_full_feedback_rechecks_evidence_without_relabeling_the_plan(campaign, mutation):
    repo, st = campaign
    record = planning.record_plan(st, plan_document(st), repo=repo)
    task = finish_task(st, record)
    planning.record_review(st, review_document(record, task), repo=repo)
    evidence = repo / "reports/profile.txt"
    if mutation == "changed":
        evidence.write_text("new evidence does not rewrite the historical forecast")
    else:
        evidence.unlink()
        if mutation == "symlink":
            evidence.symlink_to(repo / "missing-target")
    report = planning.feedback(st, repo=repo)
    row = report["records"][0]
    assert row["plan_binding"] == "current"
    assert row["evidence_binding"]["plan"]["status"] == "invalid"
    assert row["evidence_binding"]["review"]["status"] == "invalid"
    assert row["forecast_comparison"] is None
    assert row["independent_forecast_comparison"] is None
    assert len(report["errors"]) == 2


@needs_target_gates
def test_compact_reads_no_evidence_contracts_or_receipts(campaign, monkeypatch):
    repo, st = campaign
    record = planning.record_plan(st, bound_plan(repo, st), repo=repo)
    dispatch_snapshot(repo, st, record)
    monkeypatch.setattr(experiment_files, "file_sha", lambda *a: pytest.fail("external evidence read"))
    assert planning.compact(st, repo=repo)["planned"] == 1
    row = planning.feedback(st, repo=repo, read_receipts=False)["records"][0]
    assert row["evidence_binding"]["plan"]["status"] == "not_checked"
    assert row["protocol_binding"]["status"] == "not_checked"


def test_orphan_review_evidence_is_still_checked(campaign):
    repo, st = campaign
    record = planning.record_plan(st, plan_document(st), repo=repo)
    task = finish_task(st, record)
    planning.record_review(st, review_document(record, task), repo=repo)
    (repo / f"campaigns/{st.name}/planning/plans/trial.json").unlink()
    (repo / "reports/profile.txt").unlink()
    st.tasks.clear()
    row = planning.feedback(st, repo=repo)["records"][0]
    assert row["status"] == "orphan_review"
    assert row["manager_interpretation"] is None
    assert row["evidence_binding"]["review"]["status"] == "invalid"


@needs_target_gates
def test_v2_matches_dispatched_contract_and_refuses_a_different_task(campaign):
    repo, st = campaign
    record = planning.record_plan(st, bound_plan(repo, st), repo=repo)
    assert planning.feedback(st, repo=repo)["records"][0]["protocol_binding"]["status"] == "prospective"
    task = dispatch_snapshot(repo, st, record)
    assert planning.feedback(st, repo=repo)["records"][0]["protocol_binding"]["status"] == "matched"
    planning.record_review(st, review_document(record, task), repo=repo)
    path = repo / task["task_material"]["contract_snapshot"]
    compiled = json.loads(path.read_text())
    compiled["benchmark"]["repeats"] = 3
    path.write_text(json.dumps(compiled))
    task["task_material"]["contract_sha256"] = sha(path)
    row = planning.feedback(st, repo=repo)["records"][0]
    assert row["plan_binding"] == "current"
    assert row["protocol_binding"]["status"] == "invalid"
    assert row["cost_comparison"] is None
    assert row["manager_interpretation"]["observed_gain_percent"] == 1.0
    assert row["forecast_comparison"] is None
    assert row["observed_cost"]["worker_elapsed"] == 10


@needs_target_gates
@pytest.mark.parametrize("field", ["metric_name", "measurement_boundary", "state_protocol"])
def test_v2_rejects_known_protocol_mismatch(campaign, field):
    repo, st = campaign
    document = bound_plan(repo, st)
    document[field] = "a different measurement"
    with pytest.raises(ValueError, match="differs"):
        planning.record_plan(st, document, repo=repo)


@needs_target_gates
def test_v1_and_unsupported_gate_do_not_claim_protocol_success(campaign):
    repo, st = campaign
    planning.record_plan(st, plan_document(st, "legacy"), repo=repo)
    document = bound_plan(repo, st, gate=unsupported_gate(repo))
    planning.record_plan(st, document, repo=repo)
    rows = {row["task_slug"]: row for row in planning.feedback(st, repo=repo)["records"]}
    assert rows["legacy"]["protocol_binding"]["status"] == "unbound_legacy"
    assert rows["trial"]["protocol_binding"]["status"] == "unsupported"


@needs_target_gates
def test_unsupported_protocol_can_compare_same_task_manager_interpretation(campaign):
    repo, st = campaign
    document = bound_plan(repo, st, gate=unsupported_gate(repo))
    record = planning.record_plan(st, document, repo=repo)
    task = dispatch_snapshot(repo, st, record)
    planning.record_review(st, review_document(record, task), repo=repo)
    row = planning.feedback(st, repo=repo)["records"][0]
    assert row["protocol_binding"]["task_contract"] == "matched"
    assert row["forecast_comparison"] == {"within_predicted_interval": True,
        "authority": "manager interpretation only", "scope": "same TASK only; no supported measurement protocol"}
    assert row["cost_comparison"]["worker_overrun_minutes"] == -5
    assert row["independent_forecast_comparison"] is None


@needs_target_gates
def test_independent_draw_keeps_failed_gate_and_manager_gain_separate(campaign):
    repo, st = campaign
    record = planning.record_plan(st, bound_plan(repo, st), repo=repo)
    task = dispatch_snapshot(repo, st, record)
    directory, body, measured = measured_receipt(repo, st, task)
    publish_receipt(repo, task, directory, body, measured)
    review = {**review_document(record, task), "observed_gain_percent": 80.0}
    planning.record_review(st, review, repo=repo)
    row = planning.feedback(st, repo=repo)["records"][0]
    assert row["verification"]["controller_recorded_green"] is False
    assert row["verification"]["independent_metric"]["gain_percent"] == pytest.approx(1)
    assert row["independent_forecast_comparison"]["within_predicted_interval"] is True
    assert row["forecast_comparison"]["within_predicted_interval"] is False
    assert row["observed_cost"]["verification_elapsed"] == 10
    assert row["observed_cost"]["post_worker_elapsed"] == 20
    assert row["observed_cost"]["measurement_completion"] == "complete"
    assert row["cost_comparison"]["verification_overrun_minutes"] == 0


@needs_target_gates
@pytest.mark.parametrize("change", ["source_pair", "boundary", "metric", "mode", "gate", "ratio", "raw", "task", "incomplete", "scores"])
def test_unbound_numbers_never_become_independent_metrics(campaign, change):
    repo, st = campaign
    record = planning.record_plan(st, bound_plan(repo, st), repo=repo)
    task = dispatch_snapshot(repo, st, record)
    directory, body, measured = measured_receipt(repo, st, task)
    if change == "source_pair":
        measured["paired"]["base_commit"] = "9" * 40
    elif change == "boundary":
        measured["paired"]["protocol"]["primary"] = "GPU kernel only"
    elif change == "metric":
        measured["metric"]["name"] = "kernel_latency_ms"
    elif change == "mode":
        measured["mode"] = "qualify"
    elif change == "gate":
        body["selected_gate"] = "enginetailor.models.qwen3.gate"
    elif change == "ratio":
        measured["metric"]["candidate_base_ratio"] = True
    elif change == "incomplete":
        measured["paired"]["quartets"].pop()
    elif change == "scores":
        measured["paired"]["quartets"][0]["scores_ms"]["candidate"][0] = 80
    publish_receipt(repo, task, directory, body, measured)
    if change == "raw":
        (directory / "stdout.log").write_text("modified after the controller receipt")
    elif change == "task":
        (repo / task["task_material"]["task_snapshot"]).write_text("changed dispatched TASK")
    row = planning.feedback(st, repo=repo)["records"][0]
    assert row["verification"]["receipt_binding"] == "intact_historical_record"
    assert row["verification"]["metric_binding"]["status"] == "invalid"
    assert row["verification"]["independent_metric"] is None
    assert row["independent_forecast_comparison"] is None
    assert row["cost_comparison"] is None or row["cost_comparison"]["verification_overrun_minutes"] is None


@needs_target_gates
def test_preverification_exit_and_unreached_measurement_have_distinct_costs(campaign):
    repo, st = campaign
    record = planning.record_plan(st, bound_plan(repo, st), repo=repo)
    task = dispatch_snapshot(repo, st, record)
    task["verify"] = {"green": False, "log": "verify refused: task has no retained GPU lease",
                      "utc": "2026-10-09T01:12:00Z"}
    cost = planning.feedback(st, repo=repo)["records"][0]["observed_cost"]
    assert cost["verification_execution"] == "not_started"
    assert cost["verification_elapsed"] is None
    assert cost["measurement_completion"] == "unknown"
    directory, body, measured = measured_receipt(repo, st, task)
    measured["paired"] = None
    publish_receipt(repo, task, directory, body, measured)
    row = planning.feedback(st, repo=repo)["records"][0]
    assert row["observed_cost"]["verification_execution"] == "finished"
    assert row["observed_cost"]["measurement_completion"] == "not_reached"
    assert row["cost_comparison"]["verification_overrun_minutes"] is None


@needs_target_gates
def test_same_source_qualification_has_no_source_gain_forecast(campaign):
    repo, st = campaign
    document = bound_plan(repo, st)
    source = repo / document["task_path"]
    source.write_text(source.read_text().replace(
        f'gate_command: "python -m {protocols.REALQA_GATE}"',
        f'gate_command: "python -m {protocols.REALQA_GATE} --mode=qualify"'))
    record = planning.record_plan(st, document, repo=repo)
    task = dispatch_snapshot(repo, st, record)
    directory, body, measured = measured_receipt(repo, st, task)
    measured["mode"] = "qualify"
    measured["paired"]["base_commit"] = task["candidate_commit"]
    publish_receipt(repo, task, directory, body, measured)
    row = planning.feedback(st, repo=repo)["records"][0]
    metric = row["verification"]["independent_metric"]
    assert metric["base_commit"] == metric["candidate_commit"]
    assert metric["gain_percent"] is None
    assert row["independent_forecast_comparison"] is None
