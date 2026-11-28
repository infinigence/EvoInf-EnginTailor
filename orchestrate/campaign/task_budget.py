"""Prospective worker clocks bound to an immutable compiled task.

Absent an explicit worker_wall_minutes field, historical timeout behavior and
serialized contracts are unchanged. An override never extends the active epoch
or consumes a continuation's reserved source-qualification window.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

UTC = dt.timezone.utc


def parse_utc(value: str) -> dt.datetime:
    return dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def plan(st, minutes: int | None, *, change_class: str, source_sha256: str,
         now: dt.datetime | None = None) -> dict | None:
    if minutes is None:
        return None
    if type(minutes) is not int or minutes <= 0:
        raise ValueError("worker_wall_minutes must be a positive integer")
    start = (now or dt.datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)
    window_start, ceiling = st.wall_window()
    if start < window_start:
        raise ValueError("worker budget cannot start before active campaign window")
    if change_class == "candidate":
        cutoff = st.source_search_cutoff()
        if cutoff:
            ceiling = min(ceiling, parse_utc(cutoff))
    # Compare first: even an arbitrarily large integer cannot overflow timedelta.
    if minutes * 60 > (ceiling - start).total_seconds():
        raise ValueError("complete worker budget does not fit before campaign/source cutoff")
    end = start + dt.timedelta(minutes=minutes)
    fmt = lambda value: value.strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"schema_version": 1, "wall_minutes": minutes,
            "started_utc": fmt(start), "deadline_utc": fmt(end),
            "ceiling_utc": fmt(ceiling), "task_sha256": source_sha256}


def verify(st, task: dict) -> tuple[dict | None, str]:
    """Read only the trusted contract snapshot; workers cannot extend clocks."""
    budget = task.get("worker_budget")
    if budget is None:
        return None, ""
    try:
        if not isinstance(budget, dict) or budget.get("schema_version") != 1:
            raise ValueError("malformed worker budget")
        minutes = budget["wall_minutes"]
        if type(minutes) is not int or minutes <= 0:
            raise ValueError("invalid worker wall minutes")
        start, end = parse_utc(budget["started_utc"]), parse_utc(budget["deadline_utc"])
        if (end - start).total_seconds() != minutes * 60:
            raise ValueError("worker deadline differs from pinned duration")
        expected = plan(st, minutes, change_class=task.get("change_class", ""),
                        source_sha256=budget["task_sha256"], now=start)
        if expected != budget:
            raise ValueError("worker budget differs from the active window/cutoff")
        if start > parse_utc(task["dispatched_utc"]):
            raise ValueError("worker clock starts after canonical dispatch")
        # Queued tasks have a controller-owned prospective pin while spawn is
        # still producing the worktree. Running tasks require the immutable copy.
        material = task.get("task_material")
        if task.get("status") == "queued" and material is None:
            return budget, ""
        if not isinstance(material, dict) or material.get("task_sha256") != budget["task_sha256"]:
            raise ValueError("worker clock has no matching dispatch task pin")
        raw = Path(material["contract_snapshot"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != material["contract_sha256"]:
            raise ValueError("worker clock contract snapshot hash mismatch")
        compiled = json.loads(raw)
        if (compiled.get("source_sha256") != budget["task_sha256"] or
                compiled.get("policy", {}).get("worker_wall_minutes") != minutes):
            raise ValueError("worker clock differs from immutable compiled contract")
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        return None, str(exc)
    return budget, ""
