"""Compact deterministic read model for one campaign-manager turn.

``CampaignState`` remains the source of truth.  This module projects the facts
the manager needs to choose the next experiment without rereading the entire
state schema or duplicating dispatch/dependency rules in a prompt.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any

from . import coverage, ecosystem, events
from . import state as _state


def campaign_stop_condition(
    st: _state.CampaignState,
    *,
    now_utc: _dt.datetime | None = None,
) -> dict[str, str] | None:
    """Return the budget transition the supervisor must apply, if any."""
    created, deadline = st.wall_window()
    now = now_utc or _dt.datetime.now(_dt.timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now_utc must be timezone-aware")
    max_wall_hours = (deadline - created).total_seconds() / 3600.0
    if now >= deadline:
        return {
            "kind": "budget",
            "reason": f"max_wall_hours={max_wall_hours:g} exceeded",
        }

    # An exhausted wall budget cannot be postponed by repeated replanning.
    consecutive_stops = int(st.counters.get("consecutive_stops", 0))
    max_stops = int(st.budget.get("max_consecutive_stops", 3))
    if consecutive_stops >= max_stops:
        return {"kind": "replan", "reason": f"max_consecutive_stops={max_stops} hit"}

    max_tasks = int(st.budget.get("max_tasks", 20))
    if int(st.counters.get("dispatched", 0)) >= max_tasks and not st.running_tasks():
        return {
            "kind": "budget",
            "reason": f"max_tasks={max_tasks} dispatched and none running",
        }
    return None


def campaign_dispatch_blockers(
    st: _state.CampaignState,
    *,
    task_count: int = 1,
) -> list[str]:
    """Return the campaign-level reasons a dispatch of ``task_count`` cannot run."""
    if isinstance(task_count, bool) or not isinstance(task_count, int) or task_count < 1:
        raise ValueError("task_count must be an integer >= 1")
    blockers: list[str] = []
    if st.status != "running":
        blockers.append(f"campaign status is {st.status!r}, not 'running'")
    active = st.active_worker_count()
    max_parallel = int(st.budget.get("max_parallel_workers", 2))
    if active + task_count > max_parallel:
        blockers.append(
            f"worker slots exhausted: active={active}, requested={task_count}, "
            f"max_parallel_workers={max_parallel}"
        )
    dispatched = int(st.counters.get("dispatched", 0))
    max_tasks = int(st.budget.get("max_tasks", 20))
    if dispatched + task_count > max_tasks:
        blockers.append(
            f"task budget exhausted: dispatched={dispatched}, requested={task_count}, "
            f"max_tasks={max_tasks}"
        )
    stop_condition = None
    try:
        stop_condition = campaign_stop_condition(st)
    except (TypeError, ValueError):
        blockers.append(f"invalid campaign created_utc: {st.created_utc!r}")
    if stop_condition is not None:
        stop_blocker = (
            f"campaign {stop_condition['kind']} transition pending: "
            f"{stop_condition['reason']}"
        )
        if stop_condition["reason"].startswith("max_tasks="):
            if not any(item.startswith("task budget exhausted") for item in blockers):
                blockers.append(stop_blocker)
        else:
            blockers.append(stop_blocker)
    return blockers


def direction_dependency_blockers(
    st: _state.CampaignState,
    direction_id: str,
) -> list[str]:
    """Return unfinished dependency ids for one registered direction."""
    record = st.directions.get(direction_id)
    if record is None:
        return [f"unknown direction {direction_id!r}"]
    satisfied = set(_state.TERMINAL_DIRECTION_STATUSES) | {"done"}
    return [
        dependency
        for dependency in record.get("dependencies", [])
        if st.directions[dependency].get("status") not in satisfied
    ]


def direction_dispatch_blockers(
    st: _state.CampaignState,
    direction_id: str,
) -> list[str]:
    """Return direction-level dispatch blockers using the state contract."""
    record = st.directions.get(direction_id)
    if record is None:
        return [f"unknown direction {direction_id!r}"]
    blockers: list[str] = []
    status = record.get("status")
    if status not in _state.ACTIVE_DIRECTION_STATUSES:
        blockers.append(
            f"direction status is {status!r}; expected one of "
            + ", ".join(sorted(_state.ACTIVE_DIRECTION_STATUSES))
        )
    active = sorted(
        slug
        for slug, task in st.tasks.items()
        if task.get("direction_id") == direction_id
        and task.get("status") not in _state.TERMINAL_STATES
    )
    if active:
        blockers.append("active task already owns direction: " + ", ".join(active))
    dependencies = direction_dependency_blockers(st, direction_id)
    if dependencies:
        blockers.append("unfinished dependencies: " + ", ".join(dependencies))
    return blockers


def require_dispatchable(
    st: _state.CampaignState,
    direction_ids: list[str] | tuple[str, ...],
) -> None:
    """Fail closed on the rules shared by manager projection and dispatch."""
    if not direction_ids:
        raise RuntimeError("dispatch requires at least one direction")
    if len(set(direction_ids)) != len(direction_ids):
        raise RuntimeError("dispatch contains duplicate direction ids")
    blockers = campaign_dispatch_blockers(st, task_count=len(direction_ids))
    for direction_id in direction_ids:
        blockers.extend(
            f"{direction_id}: {reason}"
            for reason in direction_dispatch_blockers(st, direction_id)
        )
    if blockers:
        raise RuntimeError("dispatch blocked: " + "; ".join(blockers))


def ecosystem_status(
    st: _state.CampaignState,
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Return the one validated intake status used by status projections."""
    result: dict[str, Any] = {
        "policy_version": st.ecosystem_policy_version,
        "registered": bool(st.optimization_intake),
        "valid": st.ecosystem_policy_version < 1,
        "error": None,
        "admitted_candidate_ids": [],
    }
    if st.ecosystem_policy_version < 1:
        return result
    try:
        intake = ecosystem.verify(st, repo_root=repo_root)
    except ValueError as exc:
        result["error"] = str(exc)
        return result
    result["valid"] = True
    result["admitted_candidate_ids"] = sorted(
        intake.admitted if intake is not None else {}
    )
    return result


def manager_view(
    st: _state.CampaignState,
    *,
    repo_root: Path,
    gpus_free: int,
    recent_events: list[dict[str, Any]] | None = None,
    queue_mediated: bool = False,
) -> dict[str, Any]:
    """Build the compact, non-mutating Interface for one manager iteration."""
    from . import advisory, experiment_planning
    coverage_summary = coverage.summarize(st)
    intake = ecosystem_status(st, repo_root=repo_root)
    campaign_blockers = campaign_dispatch_blockers(st)
    try:
        stop_condition = campaign_stop_condition(st)
    except (TypeError, ValueError):
        stop_condition = None
    missing_floor = st.missing_floor_prerequisites()

    ready_directions: list[str] = []
    blocked_directions: dict[str, list[str]] = {}
    dependency_blocked_directions: list[str] = []
    for direction_id, record in sorted(st.directions.items()):
        if record.get("status") not in _state.ACTIVE_DIRECTION_STATUSES:
            continue
        blockers = direction_dispatch_blockers(st, direction_id)
        if blockers:
            blocked_directions[direction_id] = blockers
            if direction_dependency_blockers(st, direction_id):
                dependency_blocked_directions.append(direction_id)
        else:
            ready_directions.append(direction_id)

    max_parallel = int(st.budget.get("max_parallel_workers", 2))
    max_tasks = int(st.budget.get("max_tasks", 20))
    worker_slots = max(0, max_parallel - st.active_worker_count())
    task_slots = max(0, max_tasks - int(st.counters.get("dispatched", 0)))
    dispatch_blockers = list(campaign_blockers)
    if not intake["valid"]:
        dispatch_blockers.append(
            "optimization intake is missing or invalid: "
            + str(intake["error"] or "not registered")
        )
    if missing_floor:
        dispatch_blockers.append(
            "floor prerequisites lack evidence: " + ", ".join(missing_floor)
        )
    if not ready_directions:
        dispatch_blockers.append("no dependency-ready active direction")
    if gpus_free < 1 and not queue_mediated:
        dispatch_blockers.append("no free accelerator lease")

    terminal = st.status in coverage.TERMINAL_CAMPAIGN_STATUSES
    active_direction_ids = set(ready_directions) | set(blocked_directions)
    inactive_unresolved_directions = sorted(
        set(coverage_summary["directions_unresolved"]) - active_direction_ids
    )
    actions: list[str] = []
    if terminal:
        actions.append("terminal")
    elif st.status == "replan_required":
        actions.append("resume_replan")
    else:
        if not intake["valid"]:
            actions.append("register_intake")
        if missing_floor:
            actions.append("record_floor")
        if coverage_summary["memory_unresolved"]:
            actions.append("classify_memory")
        if ready_directions and not dispatch_blockers:
            actions.append("dispatch")
        elif ready_directions and stop_condition is not None:
            actions.append("await_supervisor_state_transition")
        elif ready_directions and (
            gpus_free < 1 and not queue_mediated
            or any(
                blocker.startswith("worker slots exhausted")
                for blocker in campaign_blockers
            )
        ):
            actions.append("wait_for_capacity")
        if dependency_blocked_directions:
            actions.append("resolve_direction_dependencies")
        if inactive_unresolved_directions:
            actions.append("resolve_direction_dispositions")
        if coverage_summary["active_tasks"]:
            actions.append("observe_active_tasks")
        if not st.directions:
            actions.append("register_direction")
        completion_without_certificate = [
            item
            for item in coverage.completion_blockers(st)
            if item != "frontier closure certificate is missing or stale"
        ]
        if not completion_without_certificate and not coverage_summary["frontier_closed"]:
            actions.append("close_frontier")
        if not actions:
            actions.append("inspect_frontier")

    return {
        "schema_version": 1,
        "campaign": st.name,
        "status": st.status,
        "terminal": terminal,
        "active_window": {
            "start_utc": st.wall_window()[0].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "deadline_utc": st.wall_window()[1].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "stage": st.continuations[-1]["stage"] if st.continuations else "original",
            "source_search_cutoff_utc": st.source_search_cutoff(),
        },
        "pending_stop_transition": stop_condition,
        "phase": {
            "current": st.current_phase(),
            "index": st.phase_index,
            "count": len(st.phases),
            "missing_prerequisites": missing_floor,
        },
        "required_actions": actions,
        "dispatch": {
            "allowed": not dispatch_blockers,
            "blockers": dispatch_blockers,
            "ready_directions": ready_directions,
            "blocked_directions": blocked_directions,
            "capacity": {
                "worker_slots": worker_slots,
                "task_slots": task_slots,
                "gpus_free_approx": int(gpus_free),
                **({"device_access": "queue"} if queue_mediated else {}),
                "max_single_gpu_dispatches_now": min(
                    worker_slots,
                    task_slots,
                    worker_slots if queue_mediated else max(0, int(gpus_free)),
                ),
            },
        },
        "coverage": {
            "directions_closed": coverage_summary["directions_closed"],
            "directions_total": coverage_summary["directions_total"],
            "directions_unresolved": coverage_summary["directions_unresolved"],
            "directions_inactive_unresolved": inactive_unresolved_directions,
            "memory_closed": coverage_summary["memory_closed"],
            "memory_total": coverage_summary["memory_total"],
            "memory_unresolved_count": len(
                coverage_summary["memory_unresolved"]
            ),
            "memory_unresolved_preview": coverage_summary[
                "memory_unresolved"
            ][:12],
            "memory_unresolved_truncated": (
                len(coverage_summary["memory_unresolved"]) > 12
            ),
            "frontier_current": coverage_summary["frontier_closed"],
            "completion_blocker_count": len(coverage.completion_blockers(st)),
        },
        "ecosystem": intake,
        "experiment_planning": experiment_planning.compact(st, repo=repo_root),
        "advisory": advisory.compact_summary(st.name),
        "agent_pool": agent_pool(),
        **({"external_target": st.external_target} if st.external_target else {}),
        "active_tasks": coverage_summary["active_tasks"],
        "recent_events": [
            events.manager_event(event) for event in (recent_events or [])
        ],
    }


def agent_pool() -> dict[str, Any]:
    """The selectable members of the active agent profile, without secrets.

    A manager reads this to match a task's difficulty to a model. It is empty
    when no profile is configured, because then there is nothing to choose.
    """
    try:
        from .agent_profile import load_profile
        profile = load_profile()
    except (OSError, ValueError):
        return {"configured": False, "members": {}, "selection": None}
    if profile is None:
        return {"configured": False, "members": {}, "selection": None}
    pool = profile.pool()
    return {
        "configured": True,
        "members": pool["members"],
        "roles": pool["roles"],
        "selection": {
            "dispatch_flag": "--member <name>",
            "dispatch_many_flag": "--member <slug>=<name> | --member <name>",
            "role_env": "ENGINETAILOR_WORKER_MEMBER / ENGINETAILOR_MANAGER_MEMBER",
            "default_worker_member": profile.roles.get("worker"),
        },
    }


__all__ = [
    "agent_pool",
    "campaign_dispatch_blockers",
    "campaign_stop_condition",
    "direction_dependency_blockers",
    "direction_dispatch_blockers",
    "ecosystem_status",
    "manager_view",
    "require_dispatchable",
]
