"""Deterministic direction coverage and campaign completion semantics."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from . import state as _state

TERMINAL_CAMPAIGN_STATUSES = {
    "done",  # legacy
    "complete",
    "complete_with_skips",
    "stopped_incomplete",
    "escalated",
}


def manifest_sha256(st: _state.CampaignState) -> str:
    """Hash the exact coverage set and its target-specific dispositions."""
    material = {
        "policy_version": st.direction_policy_version,
        "revision": st.direction_manifest_revision,
        "memory_snapshot_sha256": st.memory_snapshot_sha256,
        "memory_inventory": st.memory_inventory,
        "directions": st.directions,
    }
    raw = json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def summarize(st: _state.CampaignState) -> dict[str, Any]:
    directions = st.directions
    tested = skips = legacy_done = 0
    terminal = set()
    origins: dict[str, int] = {}
    novel_total = novel_terminal = 0
    for direction_id, record in directions.items():
        status = record.get("status")
        if status in _state.TESTED_DIRECTION_STATUSES:
            tested += 1
            terminal.add(direction_id)
        elif status in _state.JUSTIFIED_SKIP_DIRECTION_STATUSES or status == "abandoned":
            skips += 1
            terminal.add(direction_id)
        elif status == "done":
            legacy_done += 1
            if st.direction_policy_version == 0:
                terminal.add(direction_id)

        origin = str(record.get("origin") or "legacy_manual")
        origins[origin] = origins.get(origin, 0) + 1
        if origin in _state.AUTONOMOUS_DIRECTION_ORIGINS:
            novel_total += 1
            if direction_id in terminal:
                novel_terminal += 1

    memory_unassessed = []
    for recipe_id, record in st.memory_inventory.items():
        status = record.get("status", "unassessed")
        if status in {"not_applicable", "subsumed"}:
            continue
        if status == "relevant" and record.get("direction_id") in terminal:
            continue
        memory_unassessed.append(recipe_id)

    total = len(directions)
    memory_total = len(st.memory_inventory)
    memory_closed = memory_total - len(memory_unassessed)
    closed = len(terminal)
    digest = manifest_sha256(st)
    return {
        "policy_version": st.direction_policy_version,
        "manifest_revision": st.direction_manifest_revision,
        "manifest_sha256": digest,
        "directions_total": total,
        "directions_tested": tested,
        "directions_justified_skip": skips,
        "directions_legacy_done": legacy_done,
        "directions_closed": closed,
        "directions_unresolved": sorted(directions.keys() - terminal),
        "direction_coverage": (closed / total) if total else 0.0,
        "experimental_coverage": (tested / total) if total else 0.0,
        "origins": origins,
        "novel_directions": novel_total,
        "novel_directions_closed": novel_terminal,
        "memory_total": memory_total,
        "memory_closed": memory_closed,
        "memory_unresolved": sorted(memory_unassessed),
        "memory_coverage": (
            memory_closed / memory_total if memory_total else 1.0
        ),
        "active_tasks": st.running_tasks(),
        "frontier_closed": _frontier_matches(st, digest),
    }


def frontier_is_current(st: _state.CampaignState) -> bool:
    return bool(st.frontier_closure) and _frontier_matches(st, manifest_sha256(st))


def _frontier_matches(st: _state.CampaignState, digest: str) -> bool:
    closure = st.frontier_closure
    return bool(
        closure
        and closure.get("manifest_revision") == st.direction_manifest_revision
        and closure.get("manifest_sha256") == digest
        and closure.get("evidence_paths")
    )


@dataclass(frozen=True)
class Assessment:
    """Coverage for one read of campaign state. Recompute after any mutation."""

    state: _state.CampaignState
    summary: dict[str, Any]
    blockers: list[str]
    ready_to_close: bool


def assess(st: _state.CampaignState) -> Assessment:
    summary = summarize(st)
    blockers = []
    if st.status == "escalated":
        blockers.append("campaign is escalated")
    if not st.directions:
        blockers.append("no registered directions")
    if summary["active_tasks"]:
        blockers.append("active tasks: " + ", ".join(summary["active_tasks"]))
    if summary["directions_unresolved"]:
        blockers.append(
            "unresolved directions: "
            + ", ".join(summary["directions_unresolved"])
        )
    if summary["memory_unresolved"]:
        blockers.append(
            "unassessed/relevant-open memory: "
            + ", ".join(summary["memory_unresolved"])
        )
    ready_to_close = not blockers
    if not summary["frontier_closed"]:
        blockers.append("frontier closure certificate is missing or stale")
    return Assessment(st, summary, blockers, ready_to_close)


def completion_blockers(st: _state.CampaignState) -> list[str]:
    return assess(st).blockers


def close_frontier(
    st: _state.CampaignState,
    *,
    summary: str,
    evidence_paths: list[str],
) -> dict[str, Any]:
    """Create a current closure certificate after every direction is disposed."""
    if not summary.strip():
        raise ValueError("frontier closure requires a synthesis summary")
    if not evidence_paths:
        raise ValueError("frontier closure requires repository evidence")
    current = summarize(st)
    blockers = []
    if st.status == "escalated":
        blockers.append("campaign is escalated")
    if current["active_tasks"]:
        blockers.append("active tasks")
    if current["directions_unresolved"]:
        blockers.append("unresolved directions")
    if current["memory_unresolved"]:
        blockers.append("unresolved memory inventory")
    if not st.directions:
        blockers.append("no registered directions")
    if blockers:
        raise ValueError("cannot close frontier: " + ", ".join(blockers))

    certificate = {
        "manifest_revision": st.direction_manifest_revision,
        "manifest_sha256": current["manifest_sha256"],
        "summary": summary.strip(),
        "evidence_paths": list(evidence_paths),
        "closed_utc": _state.utcnow(),
    }
    st.frontier_closure = certificate
    return certificate


def mark_complete_if_covered(st: _state.CampaignState) -> str | None:
    """Set a scientific completion status only when the coverage gate passes."""
    if st.direction_policy_version < 1 or st.status == "escalated":
        return None
    assessment = assess(st)
    if assessment.blockers:
        return None
    summary = assessment.summary
    memory_has_skips = any(
        record.get("status") in {"not_applicable", "subsumed"}
        for record in st.memory_inventory.values()
    )
    st.status = (
        "complete_with_skips"
        if summary["directions_justified_skip"]
        or memory_has_skips
        else "complete"
    )
    return st.status
