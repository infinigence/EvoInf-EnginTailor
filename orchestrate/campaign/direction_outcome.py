"""Validate and apply verified worker direction outcomes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import state as _state
from .collect import parse_front_matter

WORKER_OUTCOMES = {
    "TESTED_WIN",
    "TESTED_STOP",
    "TESTED_FAIL",
    "PARKED",
    "BLOCKED",
}


def _split_paths(raw: str) -> list[str]:
    return [
        value.strip()
        for value in raw.replace(";", ",").split(",")
        if value.strip()
    ]


def validate_result(
    worktree: Path,
    result_text: str,
    *,
    direction_id: str,
    policy_version: int,
) -> tuple[bool, str]:
    """Fail closed on v1 structured direction outcome fields."""
    if policy_version < 1:
        return True, "legacy direction outcome policy"
    fm = parse_front_matter(result_text)
    required = (
        "direction_id",
        "direction_outcome",
        "direction_reason_code",
        "direction_reason",
        "direction_evidence",
    )
    missing = [key for key in required if not fm.get(key)]
    if missing:
        return False, "RESULT direction outcome missing: " + ", ".join(missing)
    if fm["direction_id"] != direction_id:
        return (
            False,
            (
                f"RESULT direction_id {fm['direction_id']!r} does not match "
                f"TASK direction_id {direction_id!r}"
            ),
        )
    outcome = fm["direction_outcome"].strip().upper()
    if outcome not in WORKER_OUTCOMES:
        return False, "invalid direction_outcome: " + outcome
    reason_code = fm["direction_reason_code"].strip().upper()
    if reason_code not in _state.DIRECTION_REASON_CODES:
        return False, "invalid direction_reason_code: " + reason_code
    allowed_codes = {
        "TESTED_WIN": {"MEASURED_WIN", "INTEGRATED_EXTERNAL"},
        "TESTED_STOP": {"MEASURED_STOP", "CEILING_BELOW_BAR"},
        "TESTED_FAIL": {"CORRECTNESS_FAIL", "VERIFIER_REJECTED"},
        "PARKED": {"IMPLEMENTATION_BLOCKED", "DEPENDENCY_UNAVAILABLE"},
        "BLOCKED": {"IMPLEMENTATION_BLOCKED", "DEPENDENCY_UNAVAILABLE"},
    }[outcome]
    if reason_code not in allowed_codes:
        return (
            False,
            f"{outcome} requires direction_reason_code in "
            + ", ".join(sorted(allowed_codes)),
        )
    if outcome in {"PARKED", "BLOCKED"} and not fm.get(
        "direction_reopen_trigger", ""
    ).strip():
        return False, f"{outcome} requires direction_reopen_trigger"
    evidence = _split_paths(fm["direction_evidence"])
    if not evidence:
        return False, "direction_evidence must name at least one artifact"
    root = worktree.resolve()
    missing_paths = []
    for raw in evidence:
        if raw != "RESULT.md" and not raw.startswith("runs/"):
            return (
                False,
                "direction evidence must be RESULT.md or an untracked runs/** "
                f"artifact so archive preserves it: {raw}",
            )
        candidate = (root / raw).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return False, f"direction evidence escapes worktree: {raw}"
        if not candidate.is_file():
            missing_paths.append(raw)
    if missing_paths:
        return False, "direction evidence is missing: " + ", ".join(missing_paths)
    return True, f"direction {direction_id} outcome={outcome}"


def extract(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "direction_id": summary.get("direction_id"),
        "outcome": str(summary.get("direction_outcome") or "").upper(),
        "reason_code": str(summary.get("direction_reason_code") or "").upper(),
        "reason": summary.get("direction_reason") or "",
        "evidence": list(summary.get("direction_evidence") or []),
        "reopen_trigger": summary.get("direction_reopen_trigger") or "",
    }


def _archived_evidence(slug: str, raw_paths: list[str]) -> list[str]:
    paths = [f"runs/{slug}/RESULT.md"]
    prefix = f"runs/{slug}/"
    for raw in raw_paths:
        if raw == "RESULT.md":
            continue
        if raw.startswith(prefix):
            relative = raw[len(prefix) :]
            paths.append(f"runs/{slug}/evidence/{relative}")
    return list(dict.fromkeys(paths))


def apply_archived(
    st: _state.CampaignState,
    slug: str,
    summary: dict[str, Any],
    *,
    verify_green: bool,
    merge_action: str,
) -> dict[str, Any] | None:
    """Apply an outcome only after independent verify and archive."""
    task = st.tasks.get(slug, {})
    if int(task.get("direction_policy_version", 0)) < 1:
        return None
    direction_id = task.get("direction_id")
    if not direction_id or direction_id not in st.directions:
        raise ValueError(f"task {slug!r} has no registered direction")
    pinned = task.get("direction_snapshot_sha256")
    if pinned != st.direction_snapshot_sha256(direction_id):
        raise ValueError(
            f"direction {direction_id!r} changed after dispatch; "
            "refuse to apply a stale worker conclusion"
        )

    requested = extract(summary)
    outcome = requested["outcome"].lower()
    reason_code = requested["reason_code"]
    if not verify_green:
        outcome = "tested_fail"
        reason_code = "VERIFIER_REJECTED"
    elif merge_action not in {"merge", "archive"}:
        return None
    elif merge_action == "archive" and outcome == "tested_win":
        is_external_win = (
            str(task.get("integration_policy", "")) == "external_commit"
            or (
                bool(st.external_target)
                and str(summary.get("verdict") or "").upper() in {"WIN", "ENABLE"}
            )
        )
        if is_external_win:
            if not reason_code or reason_code == "MEASURED_WIN":
                reason_code = "INTEGRATED_EXTERNAL"
        else:
            outcome = "tested_stop"
            reason_code = "MEASURED_STOP"

    evidence = _archived_evidence(slug, requested["evidence"])
    evidence = [
        path for path in evidence if (_state.REPO / path).is_file()
    ]
    if not evidence:
        raise ValueError(f"archived direction evidence is missing for {slug}")

    task_slugs = list(st.directions[direction_id].get("task_slugs", []))
    if slug not in task_slugs:
        task_slugs.append(slug)
    record = st.set_direction(
        direction_id,
        status=outcome,
        reason=requested["reason"] or f"verified task {slug}: {outcome}",
        reason_code=reason_code,
        evidence_paths=evidence,
        evaluated_against_commit=task.get("candidate_commit", ""),
        reopen_trigger=requested["reopen_trigger"],
    )
    record["task_slugs"] = task_slugs
    return record
