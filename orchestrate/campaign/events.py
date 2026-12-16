"""Compact event log — the manager's ONLY window into worker outcomes.

The manager must never be fed full worker panes (TASK §3, §4.11).
Instead the supervisor writes one tiny immutable event per state change:

  * ``campaigns/<name>/events/<id>.json`` is the canonical event, and
  * ``campaigns/<name>/events.jsonl`` is an atomically rebuilt projection.

``notify.py`` renders one of these into a one-line tmux message for the
manager.  Keep events small: verdict, gate, one metric delta, 1-3 sentence
summary, artifact paths — never transcripts.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from . import state as _state

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore

# Event ``type`` vocabulary (see TASK §3 compact-event block).
EVENT_TYPES = {
    "window_bound",
    "environment_bound",
    "dispatched",
    "task_done",
    "verify_pass",
    "verify_fail",
    "merged",
    "merge_reverted",
    "archived",
    "integration_head_resynced",
    "worker_timeout",
    "worker_hard_blocked",
    "budget_hit",
    "replan_required",
    "frontier_closed",
    "campaign_complete",
    "memory_classified",
    "direction_updated",
    "direction_policy_migrated",
    "optimization_intake_registered",
    "bootstrap_reviewed",
    "owner_reopen",
    "owner_continuation",
    "promotion_base_recovered",
    "workload_binding_recovered",
    "escalated",
    "stopped",
}

VERDICTS = {"WIN", "ENABLE", "STOP", "FAIL", "UNKNOWN"}
GATES = {"PASS", "FAIL", "n/a"}
EVENT_FIELDS = (
    "id",
    "ts",
    "type",
    "slug",
    "verdict",
    "default_on",
    "gate",
    "metric_delta",
    "strategic_value",
    "summary",
    "artifacts",
    "memory_note",
)
EVENT_KEYS = frozenset(EVENT_FIELDS)
METRIC_DELTA_KEYS = {"name", "before", "after", "direction"}


class EventContractError(ValueError):
    """A new event violates the compact-event Interface."""


@contextlib.contextmanager
def _event_lock(name: str):
    """Serialize id allocation and projection rebuild across event writers."""
    campaign = _state.campaign_dir(name)
    campaign.mkdir(parents=True, exist_ok=True)
    handle = (campaign / ".events.lock").open("a+")
    try:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        if fcntl is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def _event_paths(name: str) -> list[Path]:
    directory = _state.events_dir(name)
    if not directory.exists():
        return []
    candidates = list(directory.glob("*.json"))
    invalid = sorted(path.name for path in candidates if not path.stem.isdigit())
    if invalid:
        raise EventContractError(
            "canonical event filenames must be numeric: " + ", ".join(invalid)
        )
    return sorted(
        candidates,
        key=lambda path: int(path.stem),
    )


def _next_id(name: str) -> int:
    paths = _event_paths(name)
    return int(paths[-1].stem) + 1 if paths else 1


def validate_event(event: dict[str, Any], *, require_id: bool) -> None:
    """Validate a newly constructed event against the runtime vocabulary."""
    if not isinstance(event, dict):
        raise EventContractError("event must be an object")
    unknown = sorted(set(event) - EVENT_KEYS)
    if unknown:
        raise EventContractError("event has unknown fields: " + ", ".join(unknown))
    required = {"ts", "type", "slug", "verdict", "gate", "summary", "artifacts"}
    if require_id:
        required.add("id")
    missing = sorted(required - set(event))
    if missing:
        raise EventContractError("event is missing fields: " + ", ".join(missing))
    if "id" in event and (
        isinstance(event["id"], bool)
        or not isinstance(event["id"], int)
        or event["id"] < 1
    ):
        raise EventContractError("event id must be an integer >= 1")
    if event.get("type") not in EVENT_TYPES:
        raise EventContractError(f"unknown event type: {event.get('type')!r}")
    if event.get("verdict") not in VERDICTS:
        raise EventContractError(f"unknown event verdict: {event.get('verdict')!r}")
    if event.get("gate") not in GATES:
        raise EventContractError(f"unknown event gate: {event.get('gate')!r}")
    for field in ("ts", "slug", "summary"):
        if not isinstance(event.get(field), str):
            raise EventContractError(f"event {field} must be a string")
    artifacts = event.get("artifacts")
    if not isinstance(artifacts, list) or any(
        not isinstance(value, str) for value in artifacts
    ):
        raise EventContractError("event artifacts must be a list of strings")
    if "default_on" in event and not isinstance(event["default_on"], bool):
        raise EventContractError("event default_on must be a boolean")
    if "metric_delta" in event:
        metric = event["metric_delta"]
        if not isinstance(metric, dict):
            raise EventContractError("event metric_delta must be an object")
        unknown_metric = sorted(set(metric) - METRIC_DELTA_KEYS)
        if unknown_metric:
            raise EventContractError(
                "event metric_delta has unknown fields: "
                + ", ".join(unknown_metric)
            )
        missing_metric = sorted({"name", "before", "after"} - set(metric))
        if missing_metric:
            raise EventContractError(
                "event metric_delta is missing fields: "
                + ", ".join(missing_metric)
            )
        if not isinstance(metric["name"], str):
            raise EventContractError("event metric_delta name must be a string")
        for field in ("before", "after"):
            value = metric[field]
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                raise EventContractError(
                    f"event metric_delta {field} must be a number or null"
                )
            if value is not None and not math.isfinite(float(value)):
                raise EventContractError(
                    f"event metric_delta {field} must be finite"
                )
        if "direction" in metric and metric["direction"] not in {"lower", "higher"}:
            raise EventContractError(
                "event metric_delta direction must be lower or higher"
            )
    for field in ("strategic_value", "memory_note"):
        if field in event and not isinstance(event[field], str):
            raise EventContractError(f"event {field} must be a string")


def make_event(
    *,
    type: str,
    slug: str,
    verdict: str = "UNKNOWN",
    default_on: bool | None = None,
    gate: str = "n/a",
    metric_delta: dict[str, Any] | None = None,
    strategic_value: str | None = None,
    summary: str = "",
    artifacts: list[str] | None = None,
) -> dict[str, Any]:
    """Build a compact event dict (does not write it)."""
    ev: dict[str, Any] = {
        "ts": _state.utcnow(),
        "type": type,
        "slug": slug,
        "verdict": verdict,
        "gate": gate,
        "summary": summary,
        "artifacts": artifacts or [],
    }
    if default_on is not None:
        ev["default_on"] = default_on
    if metric_delta:
        ev["metric_delta"] = metric_delta
    if strategic_value:
        ev["strategic_value"] = strategic_value
    validate_event(ev, require_id=False)
    return ev


def _durable_temporary(path: Path, payload: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "w") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise
    return temporary


def _atomic_write(path: Path, payload: str) -> None:
    temporary = _durable_temporary(path, payload)
    try:
        os.replace(temporary, path)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temporary)


def _atomic_create(path: Path, payload: str) -> None:
    """Durably publish a new file without ever replacing an existing event."""
    temporary = _durable_temporary(path, payload)
    try:
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise EventContractError(
                f"refusing to overwrite canonical event {path}"
            ) from exc
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temporary)


def _read_event_path(path: Path) -> dict[str, Any]:
    try:
        event = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise EventContractError(f"invalid canonical event {path}: {exc}") from exc
    if not isinstance(event, dict):
        raise EventContractError(f"canonical event {path} must be an object")
    expected_id = int(path.stem)
    if event.get("id") != expected_id:
        raise EventContractError(
            f"canonical event id mismatch at {path}: "
            f"{event.get('id')!r} != {expected_id}"
        )
    return event


def _write_projection(name: str, canonical_events: list[dict[str, Any]]) -> Path:
    """Atomically replace the JSONL cache from canonical immutable events."""
    jsonl = _state.campaign_dir(name) / "events.jsonl"
    payload = "".join(json.dumps(event) + "\n" for event in canonical_events)
    _atomic_write(jsonl, payload)
    return jsonl


def append(name: str, event: dict[str, Any]) -> Path:
    """Commit one canonical event, then best-effort rebuild its JSONL view."""
    if "id" in event:
        raise EventContractError("append assigns the event id; caller must omit it")
    validate_event(event, require_id=False)
    with _event_lock(name):
        eid = _next_id(name)
        committed = {"id": eid, **event}
        validate_event(committed, require_id=True)
        jpath = _state.events_dir(name) / f"{eid}.json"
        _atomic_create(jpath, json.dumps(committed, indent=2) + "\n")
        try:
            _write_projection(name, read_all(name))
        except Exception as exc:  # projection failure cannot revoke commit
            # The immutable event is already committed and remains readable.
            # A later append or explicit rebuild repairs this derived cache.
            print(
                f"[events] WARN: events.jsonl projection is stale: {exc}",
                file=sys.stderr,
            )
    return jpath


def read_all(name: str) -> list[dict[str, Any]]:
    """Read canonical per-event JSON; never treat JSONL as authority."""
    return [_read_event_path(path) for path in _event_paths(name)]


def rebuild_projection(name: str) -> Path:
    """Repair the derived JSONL view from canonical per-event JSON."""
    with _event_lock(name):
        return _write_projection(name, read_all(name))


def latest(name: str, n: int = 5) -> list[dict[str, Any]]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("latest event count must be an integer >= 0")
    if n == 0:
        return []
    return [_read_event_path(path) for path in _event_paths(name)[-n:]]


def manager_event(event: dict[str, Any]) -> dict[str, Any]:
    """Project one historical/canonical event onto the trusted manager shape."""
    return {key: event[key] for key in EVENT_FIELDS if key in event}


def one_line(event: dict[str, Any]) -> str:
    """Render an event as a single short line for the manager (notify.py)."""
    md = event.get("metric_delta")
    delta = ""
    if md and md.get("before") is not None and md.get("after") is not None:
        try:
            delta = f" {md['name']} {float(md['before']):.2f}->{float(md['after']):.2f}"
        except (TypeError, ValueError):
            delta = f" {md.get('name', '?')} {md.get('before')}->{md.get('after')}"
    default = ""
    if "default_on" in event:
        default = " default_ON" if event["default_on"] else " default_OFF"
    memory = ""
    if event.get("memory_note"):
        memory = f" memory={event['memory_note']}"
    return (
        f"[{event.get('type')}] {event.get('slug')} "
        f"verdict={event.get('verdict')} gate={event.get('gate')}"
        f"{default}{delta}{memory} :: {event.get('summary', '')}".strip()
    )
