"""Prospective experiment decisions and attributed feedback, never acceptance.

The CLI cannot overwrite plans or reviews. Campaign state, direction snapshots,
dispatch, verification, and merge remain the existing authorities. In particular,
a manager's interpretation of a number is not an independent measurement.
"""
from __future__ import annotations

from collections import Counter
import datetime as dt
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from . import coverage, state
from .experiment_files import (contained_path as _path, digest as _digest,
                               evidence_binding, file_sha as _file_sha,
                               read_json as _json)

PURPOSES = {"optimization", "diagnostic", "calibration", "qualification", "recovery"}
CONCLUSIONS = {"supported", "falsified", "inconclusive", "not_tested"}
PLAN_FIELDS = {
    "schema_version", "task_slug", "direction_id", "base_commit", "purpose",
    "hypothesis", "measurement_boundary", "state_protocol", "metric_name",
    "expected_gain_percent", "cost_minutes", "falsifier", "selection_reason",
    "alternatives", "evidence_paths",
}
REVIEW_FIELDS = {
    "schema_version", "task_slug", "plan_sha256", "candidate_commit",
    "conclusion", "reason", "next_action", "recipe_disposition",
    "observed_gain_percent", "evidence_paths",
}


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 4000:
        raise ValueError(f"{label} requires nonempty text of at most 4000 characters")
    return value.strip()


def _number(value: Any, label: str, *, nonnegative: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} requires a finite number")
    if nonnegative and value < 0:
        raise ValueError(f"{label} must be nonnegative")
    return float(value)


def _fields(value: dict, expected: set[str], *, versions=(1,)) -> None:
    if set(value) != expected or type(value.get("schema_version")) is not int or value["schema_version"] not in versions:
        raise ValueError(f"invalid schema; missing={sorted(expected - set(value))}, "
                         f"unknown={sorted(set(value) - expected)}")


def _evidence(repo: Path, values: Any) -> list[dict]:
    if not isinstance(values, list) or not 1 <= len(values) <= 24:
        raise ValueError("evidence_paths requires 1..24 repository files")
    if any(not isinstance(v, str) for v in values) or len(set(values)) != len(values):
        raise ValueError("evidence_paths must be distinct strings")
    result = []
    for raw in values:
        path = _path(repo, raw)
        if not path.is_file():
            raise ValueError(f"missing evidence: {raw}")
        result.append({"path": raw, "sha256": _file_sha(path)})
    return result


def _location(st: state.CampaignState, repo: Path, kind: str, slug: str) -> Path:
    state.validate_name(st.name, "campaign name")
    state.validate_name(slug, "task slug")
    return _path(repo, f"campaigns/{st.name}/planning/{kind}/{slug}.json")


def _create(path: Path, payload: dict) -> dict:
    """Publish a complete record atomically, without a replace/overwrite path."""
    payload = {**payload, "record_sha256": _digest(payload)}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".planning-")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # EEXIST preserves the first prospective decision.
    finally:
        os.unlink(temporary)
    return payload


def _load(path: Path) -> dict:
    record = _json(path)
    digest = record.pop("record_sha256", None)
    if digest != _digest(record):
        raise ValueError("planning record digest mismatch")
    record["record_sha256"] = digest
    return record


def record_plan(st: state.CampaignState, document: dict, *, repo: Path) -> dict:
    """Called under the campaign lock, before a slug is dispatched."""
    from .iteration import campaign_stop_condition

    from . import experiment_protocol

    version = document.get("schema_version")
    fields = PLAN_FIELDS | {"task_path"} if version == 2 else PLAN_FIELDS
    _fields(document, fields, versions=(1, 2))
    slug = state.validate_name(document["task_slug"], "task slug")
    if st.status != "running" or campaign_stop_condition(st) is not None:
        raise ValueError("prospective plans require a running campaign within its budget")
    if slug in st.tasks:
        raise ValueError("cannot record a prospective plan after task dispatch")
    direction_id = document["direction_id"]
    direction = st.directions.get(direction_id)
    if not direction or direction.get("status") not in state.ACTIVE_DIRECTION_STATUSES:
        raise ValueError("plan requires an active registered direction")
    if not st.integration_head or document["base_commit"] != st.integration_head:
        raise ValueError("plan base_commit must equal the current integration_head")
    if document["purpose"] not in PURPOSES:
        raise ValueError("unknown experiment purpose")
    for key in ("hypothesis", "measurement_boundary", "state_protocol", "metric_name",
                "falsifier", "selection_reason"):
        _text(document[key], key)
    gain = document["expected_gain_percent"]
    if gain is None:
        if document["purpose"] == "optimization":
            raise ValueError("optimization needs a predicted gain interval")
    else:
        if not isinstance(gain, list) or len(gain) != 2:
            raise ValueError("expected_gain_percent must be [low, high] or null")
        low, high = [_number(v, "expected_gain_percent") for v in gain]
        if low > high:
            raise ValueError("predicted gain interval is reversed")
    costs = document["cost_minutes"]
    if not isinstance(costs, dict) or set(costs) != {"worker", "verification"}:
        raise ValueError("cost_minutes requires worker and verification estimates")
    if sum(_number(v, "cost_minutes", nonnegative=True) for v in costs.values()) <= 0:
        raise ValueError("estimated total cost must be positive")
    alternatives = document["alternatives"]
    if not isinstance(alternatives, list) or not 1 <= len(alternatives) <= 8:
        raise ValueError("alternatives requires 1..8 considered alternatives")
    for alternative in alternatives:
        if not isinstance(alternative, dict) or set(alternative) != {"option", "reason_not_selected"}:
            raise ValueError("each alternative needs option and reason_not_selected")
        for key, value in alternative.items():
            _text(value, key)
    task_snapshot = experiment_protocol.capture_plan(repo, document) if version == 2 else None
    bindings = _evidence(repo, document["evidence_paths"])
    if task_snapshot and document["task_path"] not in document["evidence_paths"]:
        bindings.append({"path": task_snapshot["path"], "sha256": task_snapshot["sha256"]})
    return _create(_location(st, repo, "plans", slug), {
        "kind": "prospective_experiment_plan", "campaign": st.name,
        "recorded_utc": state.utcnow(), "plan": document,
        "direction_snapshot_sha256": st.direction_snapshot_sha256(direction_id),
        "target_identity": st.target_identity, "evidence": bindings,
        **({"task_snapshot": task_snapshot} if task_snapshot else {}),
    })


def record_review(st: state.CampaignState, document: dict, *, repo: Path) -> dict:
    """Keep a manager interpretation separate from controller verification."""
    _fields(document, REVIEW_FIELDS)
    slug = state.validate_name(document["task_slug"], "task slug")
    plan = _load(_location(st, repo, "plans", slug))
    task = st.tasks.get(slug)
    if not task or task.get("status") not in state.TERMINAL_STATES:
        raise ValueError("experiment review requires a terminal task")
    if (document["plan_sha256"] != plan["record_sha256"]
            or document["candidate_commit"] != task.get("candidate_commit")
            or plan["plan"]["base_commit"] != task.get("base_commit")
            or plan["plan"]["direction_id"] != task.get("direction_id")
            or plan["direction_snapshot_sha256"] != task.get("direction_snapshot_sha256")):
        raise ValueError("review plan/task/source binding mismatch")
    if document["conclusion"] not in CONCLUSIONS:
        raise ValueError("unknown mechanism conclusion")
    for key in ("reason", "next_action", "recipe_disposition"):
        _text(document[key], key)
    observed = document["observed_gain_percent"]
    if observed is not None:
        _number(observed, "observed_gain_percent")
        if document["conclusion"] == "not_tested":
            raise ValueError("an untested hypothesis has no observed gain")
    bindings = _evidence(repo, document["evidence_paths"])
    return _create(_location(st, repo, "reviews", slug), {
        "kind": "manager_experiment_interpretation", "campaign": st.name,
        "recorded_utc": state.utcnow(), "review": document, "evidence": bindings,
        "authority": "advisory; cannot accept source, change a gate, or close a direction",
    })


def _receipt(task: dict, slug: str, repo: Path) -> dict:
    from . import experiment_protocol

    verification = task.get("verify") or {}
    evidence = verification.get("evidence")
    result = {"controller_recorded_green": verification.get("green"),
              "receipt_binding": "unavailable", "evidence": evidence,
              "independent_metric": None, "metric_binding": {"status": "unavailable"},
              "measurement_completion": "unknown", "execution": "unknown",
              "started_utc": None, "ended_utc": None}
    if not evidence:
        log = verification.get("log", "")
        if verification.get("green") is False and (
                log in {"verify.sh missing", "verify refused: task has no retained GPU lease"}
                or log.startswith("verification evidence initialization failed:")):
            result["execution"] = "not_started"
        return result
    try:
        path = _path(repo, evidence["path"])
        receipt = _json(path)
        if (_file_sha(path) != evidence["sha256"]
                or receipt.get("kind") != "independent_verification"
                or receipt.get("status") != "complete"
                or receipt.get("slug") != slug
                or receipt.get("candidate_commit") != task.get("candidate_commit")
                or verification.get("candidate_commit") != task.get("candidate_commit")
                or receipt.get("base_commit") != task.get("base_commit")
                or receipt.get("task_material") != task.get("task_material")
                or receipt.get("green") is not verification.get("green")):
            raise ValueError("receipt hash/task/source binding mismatch")
        result["receipt_binding"] = "intact_historical_record"
        result.update(started_utc=receipt.get("started_utc"), ended_utc=receipt.get("ended_utc"))
        if type(receipt.get("returncode")) is int:
            result["execution"] = "finished"
        elif any(receipt.get("reason", "").startswith(prefix) for prefix in (
                "task material changed at lock boundary:", "candidate moved at lock boundary:",
                "worktree changed at lock boundary:", "campaign wall deadline reached before broker verification")):
            result["execution"] = "not_started"
        metric = experiment_protocol.measurement(repo, task, path, receipt)
        result.update(independent_metric=metric["metric"],
                      metric_binding={key: value for key, value in metric.items()
                                      if key not in {"metric", "measurement_completion"}},
                      measurement_completion=metric["measurement_completion"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result.update(receipt_binding="invalid", error=str(exc))
    return result


def _minutes(start: Any, end: Any) -> float | None:
    if not start or not end:
        return None
    try:
        delta = dt.datetime.fromisoformat(end.replace("Z", "+00:00")) - dt.datetime.fromisoformat(start.replace("Z", "+00:00"))
        return delta.total_seconds() / 60 if delta.total_seconds() >= 0 else None
    except (ValueError, TypeError, AttributeError):
        return None


def feedback(st: state.CampaignState, *, repo: Path, events=(), read_receipts: bool = True) -> dict:
    """Read all outcomes, including losses and unplanned legacy tasks. No writes."""
    from . import experiment_protocol

    errors = []
    plans, reviews = {}, {}
    for kind, records in (("plans", plans), ("reviews", reviews)):
        directory = _location(st, repo, kind, "placeholder").parent
        for path in sorted(directory.glob("*.json")):
            try:
                record = _load(_path(repo, str(path.relative_to(repo.resolve()))))
                payload = record["plan" if kind == "plans" else "review"]
                if payload["task_slug"] != path.stem or record["campaign"] != st.name:
                    raise ValueError("planning record identity mismatch")
                records[path.stem] = record
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append({"path": str(path.relative_to(repo.resolve())), "error": str(exc)})
    claims = {event["slug"]: event.get("metric_delta") for event in events
              if event.get("type") == "task_done"}
    rows = []
    for slug in sorted(set(st.tasks) | set(plans) | set(reviews)):
        task = st.tasks.get(slug, {})
        plan_record = plans.get(slug)
        plan = plan_record["plan"] if plan_record else None
        review_record = reviews.get(slug)
        review = review_record["review"] if review_record else None
        binding = "no_prospective_plan"
        if plan:
            direction_hash = task.get("direction_snapshot_sha256") if task else (
                st.direction_snapshot_sha256(plan["direction_id"])
                if plan["direction_id"] in st.directions else None)
            base = task.get("base_commit") if task else st.integration_head
            binding = "current" if (base == plan["base_commit"] and
                (not task or task.get("direction_id") == plan["direction_id"]) and
                direction_hash == plan_record["direction_snapshot_sha256"]) else "stale"
        if review and (not plan_record or review["plan_sha256"] != plan_record["record_sha256"]
                       or review["candidate_commit"] != task.get("candidate_commit") or binding != "current"):
            errors.append({"task_slug": slug, "error": "review binding is stale"})
            review = None
        evidence = {"plan": evidence_binding(repo, plan_record, check=read_receipts),
                    "review": evidence_binding(repo, review_record, check=read_receipts)}
        for role, checked in evidence.items():
            errors.extend({"task_slug": slug, "record": role, **error} for error in checked["errors"])
        protocol = experiment_protocol.plan_binding(repo, plan_record, task, check=read_receipts)
        if protocol["status"] == "invalid":
            errors.append({"task_slug": slug, "record": "protocol", "error": protocol["error"]})
        verification = task.get("verify") or {}
        receipt = _receipt(task, slug, repo) if read_receipts else None
        if receipt:
            for label, checked in (("receipt", receipt), ("metric", receipt["metric_binding"])):
                if "error" in checked:
                    errors.append({"task_slug": slug, "record": label, "error": checked["error"]})
        worker_end = task.get("worker_stopped_utc") or (task.get("result") or {}).get("collected_utc")
        cost = {"worker_elapsed": _minutes(task.get("dispatched_utc"), worker_end),
                "post_worker_elapsed": _minutes(worker_end, verification.get("utc")),
                "verification_elapsed": _minutes((receipt or {}).get("started_utc"), (receipt or {}).get("ended_utc")),
                "verification_execution": (receipt or {}).get("execution", "not_checked"),
                "measurement_completion": (receipt or {}).get("measurement_completion", "not_checked"),
                "unit": "minutes; elapsed includes queue/overhead, not accelerator occupancy"}
        predicted = plan.get("expected_gain_percent") if plan else None
        observed = review.get("observed_gain_percent") if review else None
        task_advice_bound = binding == "current" and (
            protocol["status"] in {"matched", "unbound_legacy"}
            or protocol["status"] == "unsupported" and protocol.get("task_contract") == "matched")
        comparison = None
        if (predicted is not None and observed is not None and task_advice_bound
                and all(item["status"] == "intact" for item in evidence.values())):
            comparison = {"within_predicted_interval": predicted[0] <= observed <= predicted[1],
                          "authority": "manager interpretation only"}
            if protocol["status"] == "unsupported":
                comparison["scope"] = "same TASK only; no supported measurement protocol"
        cost_comparison = None
        if plan and task_advice_bound and evidence["plan"]["status"] == "intact":
            cost_comparison = {
                "worker_overrun_minutes": (cost["worker_elapsed"] - plan["cost_minutes"]["worker"]
                    if cost["worker_elapsed"] is not None else None),
                "verification_overrun_minutes": (cost["post_worker_elapsed"] - plan["cost_minutes"]["verification"]
                    if cost["post_worker_elapsed"] is not None and cost["measurement_completion"] == "complete" else None),
                "verification_basis": "post-worker elapsed; compared only after a complete measurement",
            }
        independent_comparison = None
        metric = (receipt or {}).get("independent_metric")
        if (predicted is not None and metric and metric["gain_percent"] is not None
                and binding == "current" and protocol["status"] == "matched"
                and evidence["plan"]["status"] == "intact"):
            independent_comparison = {
                "within_predicted_interval": predicted[0] <= metric["gain_percent"] <= predicted[1],
                "observed_gain_percent": metric["gain_percent"],
                "authority": "controller-bound historical measurement; not acceptance"}
        rows.append({
            "task_slug": slug, "status": task.get("status", "planned" if plan else "orphan_review"),
            "purpose": plan["purpose"] if plan else "unclassified_legacy",
            "base_commit": task.get("base_commit") or (plan or {}).get("base_commit"),
            "candidate_commit": task.get("candidate_commit"), "plan_binding": binding,
            "evidence_binding": evidence, "protocol_binding": protocol,
            "plan": plan_record, "worker_metric_claim": claims.get(slug),
            "verification": receipt,
            "controller_recorded_merge": {key: (task.get("merge") or {}).get(key)
                for key in ("action", "archived", "integration_commit")},
            "observed_cost": cost, "manager_interpretation": review,
            "forecast_comparison": comparison,
            "independent_forecast_comparison": independent_comparison,
            "cost_comparison": cost_comparison,
        })
    return {"schema_version": 2, "campaign": st.name, "advisory": True,
            "campaign_status": st.status, "terminal": st.status in coverage.TERMINAL_CAMPAIGN_STATUSES,
            "counts_by_purpose": dict(Counter(row["purpose"] for row in rows)),
            "counts_by_task_status": dict(Counter(row["status"] for row in rows)),
            "records": rows, "errors": errors,
            "limits": ["No automatic ranking, dispatch, acceptance, or budget extension.",
                       "Only registered RealQA and text-agent adapters expose independent numbers; other schemas stay unsupported.",
                       "Evidence hashes are checked only by full feedback, not compact status.",
                       "Historical receipt binding is not a new hardware verification.",
                       "Do not add parallel elapsed times or compose gains across different source pairs."]}


def compact(st: state.CampaignState, *, repo: Path) -> dict:
    """Bounded best-effort manager read model; invalid advice cannot block status."""
    try:
        # Ordinary manager turns need compact counts, not a scan/hash of all
        # historical verification receipts. The explicit feedback command does that.
        report = feedback(st, repo=repo, read_receipts=False)
        return {"advisory": True, "planned": sum(row["plan"] is not None for row in report["records"]),
                "reviewed": sum(row["manager_interpretation"] is not None for row in report["records"]),
                "stale_plans": [row["task_slug"] for row in report["records"] if row["plan_binding"] == "stale"][:8],
                "unreviewed_terminal": [row["task_slug"] for row in report["records"]
                    if row["plan"] and not row["manager_interpretation"] and row["status"] in state.TERMINAL_STATES][:8],
                "counts_by_purpose": report["counts_by_purpose"],
                "error_count": len(report["errors"]),
                "read_command": f"python -m enginetailor campaign experiment-feedback --name {st.name}"}
    except Exception as exc:
        # Planning advice must not disable the deterministic status Interface.
        return {"advisory": True, "error": str(exc)}
