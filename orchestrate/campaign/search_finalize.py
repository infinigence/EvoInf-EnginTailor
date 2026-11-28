"""End an authorized continuation's source budget while preserving delivery time.

The default authority is the committed source cutoff. An explicitly reviewed
delivery-reserve spec can exhaust the research allocation earlier within a
bound original minimum-reserve window, without changing its clocks.
A fresh exact-tip read-only
qualification must already be independently green and archived. This records
stopped_incomplete, never scientific closure or hardware-qualified delivery.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path

from . import collect, continuation, coverage, events, lifecycle, merge, promotion, state


class SearchFinalizeError(ValueError):
    pass


_RESERVE_FIELDS = {"schema_version", "purpose", "campaign", "target_id", "reviewer",
    "window_authority", "authorization_excerpt", "integration_commit",
    "qualification_task", "earliest_finalize_utc", "remaining_operations_minutes",
    "scheduling_evidence"}
_OPERATIONS = {"promotion_projection", "public_inference_semantic_review",
    "public_mode_checks_gate_control", "joint_public_benchmark",
    "benchmark_review_receipt", "recovery"}
_MINIMUM_RESERVE_AUTHORIZATION = ("Reserve at least the final two hours for final source "
    "qualification, full comparison/review, archive, promotion and public hardware qualification.")
_TEXT_STAGE04 = "qwen3-m4-text-agent-12h-20261010-s04"
_TEXT_STAGE04_AUTHORIZATION = ("Reserve the last two hours and at least one task for final "
    "exact-tip qualification, full212 evaluation, archive and delivery.")
_TEXT_STAGE04_REVIEW_SHA256 = "0039ad50acd61101ef801795605e7e067312b6ec171b3473df369f54310f207e"


def _regular_committed(repo, raw, expected=None):
    relative = continuation._path(str(raw))
    path = repo.resolve() / relative
    if path.resolve(strict=True) != path or not path.is_file():
        raise SearchFinalizeError("reserve input must be a canonical regular repository file")
    data = continuation._committed(repo, "main", relative, expected)
    if path.read_bytes() != data:
        raise SearchFinalizeError("reserve input must be committed unchanged on main")
    return data


def _positive_minutes(value):
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and value > 0
    except OverflowError:
        valid = False
    if not valid:
        raise SearchFinalizeError("reserve allocations must be positive finite minutes")
    return value


def _require_digest(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)):
        raise SearchFinalizeError("reserve binding requires an exact SHA256 digest")
    return value


def _reserve_authority(st, spec, owner, *, repo):
    normalize = lambda value: " ".join(value.split())
    excerpt = spec["authorization_excerpt"]
    if (excerpt == _MINIMUM_RESERVE_AUTHORIZATION
            and normalize(excerpt) in normalize(owner.decode())):
        return
    expected_window = {
        "stage": "original",
        "start_utc": "2026-10-10T14:02:29Z",
        "source_search_cutoff_utc": "2026-10-11T00:02:29Z",
        "deadline_utc": "2026-10-11T02:02:29Z",
        "authorization_path": f"campaigns/{_TEXT_STAGE04}/OBJECTIVE.md",
        "authorization_sha256": "a931cad018302ef103fb21a2c8cb3c7538a182eeb42cedb1cbff4744bd34c271",
    }
    if (st.name != _TEXT_STAGE04
            or st.target_identity.get("id") != "qwen3-06b-m4-bf16-text-agent32-v1"
            or any(st.original_window.get(key) != value for key, value in expected_window.items())
            or excerpt != _TEXT_STAGE04_AUTHORIZATION
            or normalize(excerpt) not in normalize(owner.decode())
            or hashlib.sha256(owner).hexdigest() != expected_window["authorization_sha256"]):
        raise SearchFinalizeError("owner authorization lacks explicit minimum delivery reserve")
    _regular_committed(repo,
        f"campaigns/{_TEXT_STAGE04}/preparation/ROOT-TEXT-DELIVERY-REVIEW.json",
        _TEXT_STAGE04_REVIEW_SHA256)


def _delivery_reserve(st, slug, raw, head, task, *, repo, now, cutoff, end):
    """Validate additive planning authority; all final qualification checks remain."""
    if st.substrate_kind != "existing_target" or st.continuations or not st.original_window:
        raise SearchFinalizeError("earlier reserve requires a bound original existing-target window")
    data = _regular_committed(repo, raw)
    spec = json.loads(data)
    if (not isinstance(spec, dict) or set(spec) != _RESERVE_FIELDS or type(spec["schema_version"]) is not int
            or spec["schema_version"] != 1 or spec["purpose"] != "final_delivery_reserve"
            or spec["campaign"] != st.name or spec["target_id"] != st.target_identity["id"]
            or not isinstance(spec["reviewer"], str) or not spec["reviewer"].strip()
            or spec["integration_commit"] != head or spec["qualification_task"] != slug):
        raise SearchFinalizeError("delivery reserve spec does not bind this campaign/task/source")
    window = st.original_window
    authority = {key: window[key] for key in ("spec_path", "spec_sha256", "review_commit")}
    if spec["window_authority"] != authority:
        raise SearchFinalizeError("delivery reserve differs from original window authority")
    owner = _regular_committed(repo, window["authorization_path"], window["authorization_sha256"])
    _reserve_authority(st, spec, owner, repo=repo)
    if not isinstance(spec["earliest_finalize_utc"], str):
        raise SearchFinalizeError("delivery reserve time must be an exact UTC timestamp")
    earliest = continuation._parse(spec["earliest_finalize_utc"])
    start, _ = st.wall_window()
    if not start < earliest < cutoff or not earliest <= now < end:
        raise SearchFinalizeError("delivery reserve is early, expired or outside the original window")
    operations = spec["remaining_operations_minutes"]
    if not isinstance(operations, dict) or set(operations) != _OPERATIONS:
        raise SearchFinalizeError("delivery reserve must cover every remaining operation")
    total = sum(_positive_minutes(value) for value in operations.values())
    if not (end-cutoff).total_seconds()/60 < total <= (end-now).total_seconds()/60:
        raise SearchFinalizeError("remaining delivery budget is insufficient or no longer fits")
    timing = spec["scheduling_evidence"]
    if not isinstance(timing, dict) or set(timing) != {"path", "sha256"}:
        raise SearchFinalizeError("delivery reserve lacks exact scheduling evidence")
    measured = json.loads(_regular_committed(repo, timing["path"], _require_digest(timing["sha256"])))
    if not isinstance(measured, dict) or measured.get("runtime_commit") != head:
        raise SearchFinalizeError("scheduling evidence has a stale runtime commit")
    collection_minutes = _positive_minutes(measured.get("recorded_request_and_preparation_minutes"))
    if operations["joint_public_benchmark"] < collection_minutes:
        raise SearchFinalizeError("benchmark allocation omits recorded full collection cost")
    from .verification_evidence import validate_record
    verification = task["verify"].get("evidence")
    if not isinstance(verification, dict):
        raise SearchFinalizeError("earlier reserve requires durable independent raw verification")
    # Safe cleanup can remove the final measurement worker. Revalidate retained
    # raw logs/tools/inputs and the same exact source in the clean integration.
    destination = Path(st.integration_worktree).resolve(strict=True)
    if (lifecycle.resolve_commit(destination, "HEAD") != head
            or continuation._git(destination, "status", "--porcelain").strip()):
        raise SearchFinalizeError("delivery reserve integration worktree must be clean at exact tip")
    validate_record(repo.resolve(), verification, {**task, "worktree": str(destination)}, head)
    receipt = json.loads(_regular_committed(repo, verification["path"], verification["sha256"]))
    receipt_folder = Path(verification["path"]).parent
    for binding in receipt["raw_output"]:
        _regular_committed(repo, (receipt_folder / binding["path"]).as_posix(), binding["sha256"])
    for binding in receipt["tools_after"]:
        _regular_committed(repo, binding["path"], binding["sha256"])
    bindings = {binding["path"]: binding["sha256"] for binding in receipt["source_after"]}
    if not bindings or measured.get("runtime_sha256") != bindings:
        raise SearchFinalizeError("scheduling evidence does not bind the complete verified runtime")
    artifacts = measured.get("artifact_sha256")
    if not isinstance(artifacts, dict) or not artifacts:
        raise SearchFinalizeError("scheduling evidence requires retained cost artifacts")
    for path, digest in artifacts.items():
        _regular_committed(repo, path, _require_digest(digest))
    return {"path": continuation._path(str(raw)), "sha256": hashlib.sha256(data).hexdigest(),
        "earliest_finalize_utc": spec["earliest_finalize_utc"],
        "remaining_operations_minutes": operations, "total_remaining_minutes": total,
        "scheduling_evidence": timing, "independent_verification": verification,
        "original_window_authority": authority}


def validate(st, qualification_slug, evidence_paths, *, repo, now=None, reserve_spec=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    if not ((st.substrate_kind == "qualified_continuation" and st.continuations)
            or (st.substrate_kind == "existing_target" and st.original_window)):
        raise SearchFinalizeError("source reserve requires a committed owner-authorized window")
    lifecycle.validate_state(st, repo=repo)
    epoch = st.continuations[-1] if st.continuations else st.original_window
    cutoff = continuation._parse(epoch["source_search_cutoff_utc"])
    start, end = st.wall_window()
    if not start < cutoff < end or (end - cutoff).total_seconds() < 90 * 60:
        raise SearchFinalizeError("committed source cutoff lacks the required final reserve")
    if not now < end or (reserve_spec is None and now < cutoff):
        raise SearchFinalizeError("source cutoff has not arrived or the hard deadline expired")
    if st.status not in {"running", "replan_required"} or st.running_tasks():
        raise SearchFinalizeError("source finalization requires a live quiescent campaign")
    if any(not task.get("merge", {}).get("archived") for task in st.tasks.values()):
        raise SearchFinalizeError("every task must be durably archived before source finalization")
    head = promotion._integration_head(st, repo)
    task = promotion._qualification_task(st, qualification_slug, head)
    archive = continuation._path(f"runs/{qualification_slug}")
    archived_result = continuation._committed(repo, "main", archive + "/RESULT.md")
    report_path = repo / archive / "RESULT.md"
    if report_path.is_symlink() or report_path.read_bytes() != archived_result:
        raise SearchFinalizeError("qualification report must be committed unchanged on main")
    # supervisor persists a compact result, not collect's front_matter object.
    # The immutable main archive owns the explicit qualification marker; bind
    # its parsed result back to all compact result fields and verified exact tip.
    report = collect.collect(report_path)
    front_matter = report["front_matter"]
    if collect._to_bool(front_matter.get("successful_source_qualification", "")) is not True:
        raise SearchFinalizeError("task must explicitly record successful final source qualification")
    compact = task["result"]
    if (front_matter.get("slug") != qualification_slug
            or front_matter.get("candidate_commit") != head
            or compact.get("candidate_commit") != head
            or report["gate"] != compact.get("gate") or report["gate"] != "PASS"
            or report["verdict"] != compact.get("verdict") or report["verdict"] != "STOP"
            or report["default_on"] is not False
            or report["task_done_slug"] != qualification_slug):
        raise SearchFinalizeError("committed qualification report does not bind compact result, final marker and exact tip")
    # base == head in the committed META proves the archive carries no source
    # delta; the diff itself stays in the local run archive (docs/ARCHIVE.md).
    meta = continuation._committed(repo, "main", archive + "/META.md")
    if f"- base:        {head}" not in meta.decode() or f"- head:        {head}" not in meta.decode():
        raise SearchFinalizeError("committed qualification archive does not bind exact source")
    reserve = (_delivery_reserve(st, qualification_slug, reserve_spec, head, task,
        repo=repo, now=now, cutoff=cutoff, end=end) if reserve_spec is not None else None)
    if not evidence_paths:
        raise SearchFinalizeError("committed manager closeout evidence is required")
    evidence = {}
    for raw in evidence_paths:
        path = (repo / raw).resolve()
        if not path.is_relative_to(repo.resolve()) or not path.is_file() or path.is_symlink():
            raise SearchFinalizeError("closeout evidence must be a repository file")
        relative = path.relative_to(repo.resolve()).as_posix()
        if continuation._committed(repo, "main", relative) != path.read_bytes():
            raise SearchFinalizeError("closeout evidence must be committed unchanged on main")
        evidence[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary = coverage.summarize(st)
    return {"schema_version": 1, "campaign": st.name, "stage": epoch["stage"],
        "source_search_cutoff_utc": epoch["source_search_cutoff_utc"],
        "hard_deadline_utc": epoch["deadline_utc"],
        "finalized_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prior_status": st.status, "status": "stopped_incomplete",
        "integration_commit": head, "qualification_task": qualification_slug,
        "qualification_report_sha256": hashlib.sha256(archived_result).hexdigest(),
        "qualification_archive_meta_sha256": hashlib.sha256(meta).hexdigest(),
        "counters": dict(st.counters), "manager_evidence_sha256": evidence,
        "directions_unresolved": summary["directions_unresolved"],
        "memory_unresolved": summary["memory_unresolved"],
        "scientific_completion": False, "public_delivery_qualified": False,
        "clock_source_defaults_and_search_dispositions_changed": False,
        "trigger": "committed_delivery_reserve" if reserve else "owner_source_cutoff",
        "delivery_reserve": reserve}


def _receipt_target(folder, plan, repo):
    """An owner-reopened unchanged tip gets another receipt, never an overwrite."""
    stem = plan["stage"] + "-" + plan["integration_commit"][:12]
    previous = []
    for path in folder.glob(stem + "*.json"):
        relative = path.relative_to(repo.resolve()).as_posix()
        raw = _regular_committed(repo, relative)
        record = json.loads(raw)
        pins = ("campaign", "stage", "integration_commit", "source_search_cutoff_utc",
                "hard_deadline_utc", "qualification_task")
        if (not isinstance(record, dict) or record.get("schema_version") != 1
                or any(record.get(k) != plan[k] for k in pins)
                or record.get("status") != "stopped_incomplete"
                or record.get("scientific_completion") is not False
                or not isinstance(record.get("finalized_utc"), str)
                or continuation._parse(record["finalized_utc"]) >= continuation._parse(plan["finalized_utc"])):
            raise SearchFinalizeError("prior closeout does not bind an earlier unchanged qualified window")
        previous.append((record["finalized_utc"], relative, hashlib.sha256(raw).hexdigest()))
    if not previous:
        return folder / (stem + ".json")
    _, relative, digest = max(previous)
    plan["previous_closeout"] = {"path": relative, "sha256": digest}
    stamp = continuation._parse(plan["finalized_utc"]).strftime("%Y%m%dT%H%M%SZ")
    return folder / (stem + "-" + stamp + ".json")


def finalize(name, qualification_slug, evidence_paths, *, repo, dry_run=False, now=None, reserve_spec=None):
    with state.campaign_lock(name), merge._merge_lock():
        st = state.load(name)
        plan = validate(st, qualification_slug, evidence_paths, repo=repo, now=now, reserve_spec=reserve_spec)
        folder = state.campaign_dir(name) / "source-search-closeout"
        output = _receipt_target(folder, plan, repo)
        if dry_run:
            return {**plan, "dry_run": True}
        folder.mkdir(exist_ok=True)
        with output.open("x") as stream:
            json.dump(plan, stream, sort_keys=True, indent=2)
            stream.write("\n")
        st.status = "stopped_incomplete"
        state.save(st)
        relative = output.relative_to(repo.resolve()).as_posix()
        events.append(name, events.make_event(type="stopped", slug="-", verdict="UNKNOWN",
            summary=("Committed delivery reserve started; " if plan["delivery_reserve"] else
                     "Committed source-search cutoff reached; ") +
                    "fresh exact-tip qualification green and all tasks archived. Search stopped_incomplete; original clock, counters and unresolved coverage preserved. Public delivery remains required within the hard deadline.",
            artifacts=[relative, *plan["manager_evidence_sha256"],
                *([plan["delivery_reserve"]["path"]] if plan["delivery_reserve"] else [])]))
        return {**plan, "receipt": relative, "receipt_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
