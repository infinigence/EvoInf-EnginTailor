"""Snapshot and classify the historical recipe memory for one campaign.

The inventory is deliberately separate from ``memory_hook``.  Hooks are
advisory context; this module provides the deterministic accounting surface
that prevents a manager from silently omitting target-relevant experience.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from . import state as _state

_INDEX_ROW = re.compile(
    r"^\|\s*\[([A-Za-z0-9][A-Za-z0-9._-]*)\]\(([^)]+\.md)\)\s*\|"
)


def indexed_recipes(repo_root: Path | None = None) -> dict[str, dict[str, str]]:
    """Return the current recipes/INDEX.md entries keyed by stable recipe id."""
    root = (repo_root or _state.REPO).resolve()
    index = root / "recipes" / "INDEX.md"
    if not index.is_file():
        return {}
    entries: dict[str, dict[str, str]] = {}
    for raw in index.read_text(errors="replace").splitlines():
        match = _INDEX_ROW.match(raw)
        if not match:
            continue
        recipe_id, filename = match.groups()
        source = Path("recipes") / filename
        source_path = root / source
        source_sha = (
            hashlib.sha256(source_path.read_bytes()).hexdigest()
            if source_path.is_file()
            else ""
        )
        entries[recipe_id] = {
            "source_path": str(source),
            "source_sha256": source_sha,
        }
    return entries


def _snapshot_sha256(entries: dict[str, dict[str, str]]) -> str:
    raw = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def sync(st: _state.CampaignState, repo_root: Path | None = None) -> dict[str, Any]:
    """Refresh the memory snapshot without erasing prior classifications."""
    indexed = indexed_recipes(repo_root)
    previous = st.memory_inventory
    inventory: dict[str, Any] = {}
    added = []
    changed = []
    for recipe_id, source in indexed.items():
        old = previous.get(recipe_id, {})
        record = {
            "status": old.get("status", "unassessed"),
            "reason_code": old.get("reason_code"),
            "reason": old.get("reason"),
            "direction_id": old.get("direction_id"),
            "subsumed_by": old.get("subsumed_by"),
            "evidence_paths": list(old.get("evidence_paths", [])),
            "source_path": source["source_path"],
            "source_sha256": source["source_sha256"],
            "updated_utc": old.get("updated_utc") or _state.utcnow(),
        }
        inventory[recipe_id] = record
        if not old:
            added.append(recipe_id)
        elif old.get("source_sha256") != source["source_sha256"]:
            # A changed recipe must be reassessed against the target.
            record.update(
                status="unassessed",
                reason_code=None,
                reason="recipe changed since the prior campaign snapshot",
                direction_id=None,
                subsumed_by=None,
                evidence_paths=[],
                updated_utc=_state.utcnow(),
            )
            changed.append(recipe_id)

    removed = sorted(set(previous) - set(indexed))
    for recipe_id in removed:
        old = previous[recipe_id]
        if old.get("source_missing"):
            inventory[recipe_id] = old
            continue
        inventory[recipe_id] = {
            **old,
            "status": "unassessed",
            "reason_code": None,
            "reason": "recipe disappeared from the current index; reassess explicitly",
            "direction_id": None,
            "subsumed_by": None,
            "evidence_paths": [],
            "source_missing": True,
            "updated_utc": _state.utcnow(),
        }
    st.memory_inventory = inventory
    new_snapshot = _snapshot_sha256(indexed)
    material_changed = (
        new_snapshot != st.memory_snapshot_sha256
        or inventory != previous
    )
    st.memory_snapshot_sha256 = new_snapshot
    if material_changed:
        st.invalidate_frontier()
    return {
        "total": len(inventory),
        "added": sorted(added),
        "changed": sorted(changed),
        "removed": removed,
        "snapshot_sha256": new_snapshot,
    }


def classify(
    st: _state.CampaignState,
    recipe_id: str,
    *,
    status: str,
    reason_code: str,
    reason: str,
    evidence_paths: list[str],
    direction_id: str = "",
    subsumed_by: str = "",
) -> dict[str, Any]:
    """Give one memory item an auditable target-specific disposition."""
    if recipe_id not in st.memory_inventory:
        raise ValueError(
            f"recipe {recipe_id!r} is not in the campaign memory snapshot; "
            "run sync-memory"
        )
    normalized = status.strip().lower()
    if normalized not in _state.MEMORY_STATUSES - {"unassessed"}:
        raise ValueError("memory status must be relevant, not_applicable, or subsumed")
    if not reason.strip():
        raise ValueError("memory classification requires a reason")
    code = reason_code.strip().upper()
    if code not in _state.DIRECTION_REASON_CODES:
        raise ValueError(
            "memory reason code must be one of "
            + ", ".join(sorted(_state.DIRECTION_REASON_CODES))
        )
    if not evidence_paths:
        raise ValueError("memory classification requires repository evidence")
    allowed_codes = {
        "relevant": {
            "PRECONDITION_MATCH",
            "PROFILE_HYPOTHESIS",
            "SOURCE_HYPOTHESIS",
        },
        "not_applicable": {
            "TARGET_MISMATCH",
            "PRECONDITION_FALSE",
            "CEILING_BELOW_BAR",
            "CONTRACT_FORBIDDEN",
            "DEFERRED_OUT_OF_SCOPE",
        },
        "subsumed": {"SUBSUMED", "DUPLICATE"},
    }[normalized]
    if code not in allowed_codes:
        raise ValueError(
            f"memory status {normalized} requires reason code in "
            + ", ".join(sorted(allowed_codes))
        )
    linked_direction = direction_id.strip()
    linked_subsuming = subsumed_by.strip()
    if normalized == "relevant":
        if not linked_direction:
            raise ValueError("relevant memory requires --direction-id")
        if linked_direction not in st.directions:
            raise ValueError(f"unknown linked direction {linked_direction!r}")
    if normalized == "subsumed":
        if not linked_subsuming:
            raise ValueError("subsumed memory requires --subsumed-by")
        if linked_subsuming not in st.directions:
            raise ValueError(f"unknown subsuming direction {linked_subsuming!r}")

    old = st.memory_inventory[recipe_id]
    record = {
        **old,
        "status": normalized,
        "reason_code": code,
        "reason": reason.strip(),
        "direction_id": linked_direction or None,
        "subsumed_by": linked_subsuming or None,
        "evidence_paths": list(evidence_paths),
        "updated_utc": _state.utcnow(),
    }
    st.memory_inventory[recipe_id] = record
    st.invalidate_frontier()
    return record
