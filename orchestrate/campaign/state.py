"""Campaign state: load/save ``campaigns/<name>/campaign_state.json``.

The state file is the single source of truth for the supervisor and the CLI;
the direction manifest is a derived audit view. The manager reads state via
``status`` but never hand-edits it — all mutations go through this module so
writes stay atomic and schema-stable.

Layout on disk::

    campaigns/<name>/
      campaign_state.json      # this module
      direction_manifest.json  # derived direction/memory audit view
      PLAN.md                  # manager-authored plan (free markdown)
      OBJECTIVE.md             # copied from --objective at init
      tasks/<slug>.md          # TASK.md drafts written by the manager
      events/<id>.json         # canonical immutable compact events (events.py)
      events.jsonl             # atomically rebuilt event projection (events.py)
      memory-hooks/*.md        # advisory evidence/reflection reminders

Nothing secret lives here (non-negotiable §7): only slugs, paths, verdicts,
counters and metric deltas.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore

# Repo root = three levels up from this file (orchestrate/campaign/state.py).
REPO = Path(__file__).resolve().parents[2]
CAMPAIGNS_DIR = REPO / "campaigns"

# Default phase order mirrors docs/OPTIMIZATION-FLOOR-checklist.md.
DEFAULT_PHASES = [
    "correctness_baseline",
    "path_bringup",
    "tpot",
    "ttft",
    "batched",
    "quant",
    "saturation",
]

# Stage-8 post-migration serving-engine optimization phases
# (skills/enginetailor-e2e-pipeline/references/post-migration-serving-stage.md).
SERVING_PHASES = [
    "migrate",
    "serving_audit",
    "serving_opt",
    "serving_qualify",
]

PHASE_PROFILES: dict[str, list[str]] = {
    "default": DEFAULT_PHASES,
    "serving": SERVING_PHASES,
}

FLOOR_ITEM_PREFIX = {
    "correctness_baseline": "0",
    "path_bringup": "1",
    "tpot": "2",
    "ttft": "3",
    "batched": "4",
    "quant": "5",
    "saturation": "6",
    "migrate": "8.1",
    "serving_audit": "8.2",
    "serving_opt": "8.3",
    "serving_qualify": "8.4",
}

GPU_SHARING_MODES = ("exclusive", "lock-queued")

# Dual-track Stage-8.1 sub-gates:
# - 8.1a_short_ref_parity unlocks verbatim porting of proven bit-exact
#   EngineTailor decode/layer kernels without stalling on orthogonal
#   long-context sparse-prefill defects.
# - 8.1b_full_matrix_parity gates decision-changing/quantized opt-in lanes
#   and final serving qualification.
SERVING_MIGRATE_SUBGATES = (
    "8.1a_short_ref_parity",
    "8.1b_full_matrix_parity",
)

PORT_MANIFEST_EQUIVALENCE_CLASSES = ("bit_exact", "reordered", "quantized")
PORT_MANIFEST_STATUSES = ("pending", "ported", "verified", "skipped")


def validate_port_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate a Stage-8 batch-port manifest describing known mechanisms."""
    if not isinstance(manifest, dict):
        raise ValueError("port_manifest must be a JSON object")
    mechanisms = manifest.get("mechanisms")
    if not isinstance(mechanisms, list) or not mechanisms:
        raise ValueError("port_manifest requires a non-empty 'mechanisms' list")
    seen_ids: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(mechanisms):
        if not isinstance(item, dict):
            raise ValueError(f"port_manifest.mechanisms[{idx}] must be an object")
        mid = str(item.get("id") or "").strip()
        if not mid:
            raise ValueError(f"port_manifest.mechanisms[{idx}] missing non-empty 'id'")
        if mid in seen_ids:
            raise ValueError(f"duplicate mechanism id in port_manifest: {mid!r}")
        seen_ids.add(mid)
        eq = str(item.get("equivalence_class") or "").strip().lower()
        if eq not in PORT_MANIFEST_EQUIVALENCE_CLASSES:
            raise ValueError(
                f"mechanism {mid!r} equivalence_class must be one of "
                f"{PORT_MANIFEST_EQUIVALENCE_CLASSES}, got {eq!r}"
            )
        status = str(item.get("status") or "pending").strip().lower()
        if status not in PORT_MANIFEST_STATUSES:
            raise ValueError(
                f"mechanism {mid!r} status must be one of "
                f"{PORT_MANIFEST_STATUSES}, got {status!r}"
            )
        entry = dict(item)
        entry["id"] = mid
        entry["equivalence_class"] = eq
        entry["status"] = status
        normalized.append(entry)
    out = dict(manifest)
    out.setdefault("schema_version", 1)
    out["mechanisms"] = normalized
    return out

DIRECTION_STATUSES = {
    "unassessed",
    "eligible",
    "todo",
    "queued",
    "in_progress",
    "running",
    "tested_win",
    "tested_stop",
    "tested_fail",
    "skip_not_applicable",
    "skip_ceiling_below_bar",
    "skip_contract_forbidden",
    "subsumed",
    "deferred_out_of_scope",
    "done",
    "parked",
    "blocked",
    "abandoned",
}

ACTIVE_DIRECTION_STATUSES = {
    "eligible",
    "todo",
    "queued",
    "in_progress",
    "running",
}

TESTED_DIRECTION_STATUSES = {
    "tested_win",
    "tested_stop",
    "tested_fail",
}

JUSTIFIED_SKIP_DIRECTION_STATUSES = {
    "skip_not_applicable",
    "skip_ceiling_below_bar",
    "skip_contract_forbidden",
    "subsumed",
    "deferred_out_of_scope",
}

TERMINAL_DIRECTION_STATUSES = (
    TESTED_DIRECTION_STATUSES
    | JUSTIFIED_SKIP_DIRECTION_STATUSES
    | {"abandoned"}
)

DIRECTION_ORIGINS = {
    "recipe",
    "ecosystem",
    "variant",
    "backlog",
    "experience",
    "manager_profile_hypothesis",
    "manager_source_hypothesis",
    "manager_composition",
    "worker_discovery",
    "supervisor_anomaly",
    "legacy_manual",
}

AUTONOMOUS_DIRECTION_ORIGINS = {
    "ecosystem",
    "manager_profile_hypothesis",
    "manager_source_hypothesis",
    "manager_composition",
    "worker_discovery",
    "supervisor_anomaly",
}

DIRECTION_REASON_CODES = {
    "MEASURED_WIN",
    "INTEGRATED_EXTERNAL",
    "MEASURED_STOP",
    "CORRECTNESS_FAIL",
    "TARGET_MISMATCH",
    "PRECONDITION_MATCH",
    "PRECONDITION_FALSE",
    "PROFILE_HYPOTHESIS",
    "SOURCE_HYPOTHESIS",
    "CEILING_BELOW_BAR",
    "CONTRACT_FORBIDDEN",
    "DUPLICATE",
    "SUBSUMED",
    "DEFERRED_OUT_OF_SCOPE",
    "DEPENDENCY_UNAVAILABLE",
    "IMPLEMENTATION_BLOCKED",
    "VERIFIER_REJECTED",
}

MEMORY_STATUSES = {
    "unassessed",
    "relevant",
    "not_applicable",
    "subsumed",
}

DEFAULT_BUDGET = {
    "max_parallel_workers": 2,
    "max_tasks": 20,
    "max_wall_hours": 48,
    "min_e2e_gain": 0.05,
    "max_consecutive_stops": 3,
    "auto_merge": True,
}

# Terminal task states the supervisor will not re-collect / re-dispatch.
TERMINAL_STATES = {"done", "failed", "stopped", "archived", "verified"}
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def validate_name(value: str, label: str = "name") -> str:
    if not _SAFE_NAME.fullmatch(value) or ".." in value:
        raise ValueError(f"invalid {label} {value!r}")
    return value


def utcnow() -> str:
    """UTC timestamp, second resolution, ``...Z`` — matches spawn.sh stamps."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def campaign_dir(name: str) -> Path:
    return CAMPAIGNS_DIR / validate_name(name, "campaign name")


def state_path(name: str) -> Path:
    return campaign_dir(name) / "campaign_state.json"


def events_dir(name: str) -> Path:
    return campaign_dir(name) / "events"


def tasks_dir(name: str) -> Path:
    return campaign_dir(name) / "tasks"


def memory_hooks_dir(name: str) -> Path:
    return campaign_dir(name) / "memory-hooks"


@contextlib.contextmanager
def campaign_lock(name: str):
    """Serialize supervisor, dispatch, and manual merge mutations per campaign."""
    d = campaign_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    f = (d / ".state.lock").open("a+")
    try:
        if fcntl is not None:
            fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        if fcntl is not None:
            with contextlib.suppress(Exception):
                fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


@dataclass
class CampaignState:
    """In-memory mirror of ``campaign_state.json`` (see module docstring)."""

    name: str
    objective_path: str = ""
    floor_path: str = "docs/OPTIMIZATION-FLOOR-checklist.md"
    created_utc: str = field(default_factory=utcnow)
    status: str = "running"
    # Version 0 is the legacy "registered directions + budget=done" behavior.
    # ``cli init`` explicitly enables version 1 for new campaigns.
    direction_policy_version: int = 0
    direction_manifest_revision: int = 0
    # Version 0 keeps historical campaigns readable. Version 1 requires one
    # validated, generic optimization-intake binding before dispatch.
    ecosystem_policy_version: int = 0
    optimization_intake: dict[str, Any] = field(default_factory=dict)
    # Version 0 is the historical main-based lane. Version 1 binds the campaign
    # to one immutable minimal substrate and one target integration branch.
    lifecycle_policy_version: int = 0
    target_identity: dict[str, str] = field(default_factory=dict)
    substrate_ref: str = ""
    substrate_commit: str = ""
    substrate_kind: str = "projection"
    integration_branch: str = ""
    integration_worktree: str = ""
    integration_head: str = ""
    target_branch: str = ""
    external_target: dict[str, Any] = field(default_factory=dict)
    port_manifest: dict[str, Any] = field(default_factory=dict)
    gpu_sharing: str = "exclusive"
    cleanup_policy: str = "manual"
    promotion: dict[str, Any] = field(default_factory=dict)
    # Append-only owner-authorized stages; the original clock/pins/counters stay
    # in the before-state artifact. Only the supported continuation CLI adds one.
    continuations: list[dict[str, Any]] = field(default_factory=list)
    # A committed owner clock may only shorten the initial existing-target
    # window. Keep init time and every historical task/counter unchanged.
    original_window: dict[str, Any] = field(default_factory=dict)
    memory_inventory: dict[str, Any] = field(default_factory=dict)
    memory_snapshot_sha256: str = ""
    frontier_closure: dict[str, Any] = field(default_factory=dict)
    budget: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_BUDGET))
    phases: list[str] = field(default_factory=lambda: list(DEFAULT_PHASES))
    phase_index: int = 0
    floor_progress: dict[str, Any] = field(default_factory=dict)
    directions: dict[str, Any] = field(default_factory=dict)
    tasks: dict[str, Any] = field(default_factory=dict)
    counters: dict[str, int] = field(
        default_factory=lambda: {
            "dispatched": 0,
            "wins": 0,
            "enables": 0,
            "stops": 0,
            "consecutive_stops": 0,
        }
    )

    # ---- serialization -------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "created_utc": self.created_utc,
            "objective_path": self.objective_path,
            "floor_path": self.floor_path,
            "status": self.status,
            "direction_policy_version": self.direction_policy_version,
            "direction_manifest_revision": self.direction_manifest_revision,
            "ecosystem_policy_version": self.ecosystem_policy_version,
            "optimization_intake": self.optimization_intake,
            "lifecycle_policy_version": self.lifecycle_policy_version,
            "target_identity": self.target_identity,
            "substrate_ref": self.substrate_ref,
            "substrate_commit": self.substrate_commit,
            "substrate_kind": self.substrate_kind,
            "integration_branch": self.integration_branch,
            "integration_worktree": self.integration_worktree,
            "integration_head": self.integration_head,
            "target_branch": self.target_branch,
            **({"external_target": self.external_target} if self.external_target else {}),
            **({"port_manifest": self.port_manifest} if self.port_manifest else {}),
            **({"gpu_sharing": self.gpu_sharing} if self.gpu_sharing != "exclusive" else {}),
            "cleanup_policy": self.cleanup_policy,
            "promotion": self.promotion,
            "continuations": self.continuations,
            "original_window": self.original_window,
            "memory_inventory": self.memory_inventory,
            "memory_snapshot_sha256": self.memory_snapshot_sha256,
            "frontier_closure": self.frontier_closure,
            "budget": self.budget,
            "phases": self.phases,
            "phase_index": self.phase_index,
            "floor_progress": self.floor_progress,
            "directions": self.directions,
            "tasks": self.tasks,
            "counters": self.counters,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CampaignState":
        st = cls(name=d["name"])
        st.created_utc = d.get("created_utc", st.created_utc)
        st.objective_path = d.get("objective_path", "")
        st.floor_path = d.get("floor_path", st.floor_path)
        st.status = d.get("status", "running")
        # Missing means a pre-coverage campaign. It stays readable and can
        # finish under the historical semantics until explicitly migrated.
        st.direction_policy_version = int(d.get("direction_policy_version", 0))
        st.direction_manifest_revision = int(
            d.get("direction_manifest_revision", 0)
        )
        st.ecosystem_policy_version = int(d.get("ecosystem_policy_version", 0))
        if st.ecosystem_policy_version not in {0, 1}:
            raise ValueError("ecosystem_policy_version must be 0 or 1")
        st.optimization_intake = d.get("optimization_intake", {})
        if not isinstance(st.optimization_intake, dict):
            raise ValueError("optimization_intake campaign state must be an object")
        st.lifecycle_policy_version = int(d.get("lifecycle_policy_version", 0))
        st.target_identity = d.get("target_identity", {})
        st.substrate_ref = d.get("substrate_ref", "")
        st.substrate_commit = d.get("substrate_commit", "")
        st.substrate_kind = d.get("substrate_kind", "projection")
        st.integration_branch = d.get("integration_branch", "")
        st.integration_worktree = d.get("integration_worktree", "")
        st.integration_head = d.get("integration_head", "")
        st.target_branch = d.get("target_branch", "")
        st.external_target = d.get("external_target", {})
        if not isinstance(st.external_target, dict):
            raise ValueError("external_target campaign state must be an object")
        st.port_manifest = d.get("port_manifest", {})
        if not isinstance(st.port_manifest, dict):
            raise ValueError("port_manifest campaign state must be an object")
        gpu_sharing = str(d.get("gpu_sharing", "exclusive") or "exclusive").strip()
        if gpu_sharing not in GPU_SHARING_MODES:
            raise ValueError(
                f"gpu_sharing must be one of {GPU_SHARING_MODES}, got {gpu_sharing!r}"
            )
        st.gpu_sharing = gpu_sharing
        st.cleanup_policy = d.get("cleanup_policy", "manual")
        st.promotion = d.get("promotion", {})
        st.continuations = d.get("continuations", [])
        st.original_window = d.get("original_window", {})
        if not isinstance(st.original_window, dict):
            raise ValueError("original_window must be an object")
        if not isinstance(st.continuations, list):
            raise ValueError("continuations must be a list")
        if not isinstance(st.promotion, dict):
            raise ValueError("promotion campaign state must be an object")
        try:
            from . import lifecycle as _lifecycle

            _lifecycle.validate_state(st)
        except (TypeError, _lifecycle.LifecycleError) as exc:
            raise ValueError(f"invalid campaign lifecycle state: {exc}") from exc
        st.memory_inventory = d.get("memory_inventory", {})
        st.memory_snapshot_sha256 = d.get("memory_snapshot_sha256", "")
        st.frontier_closure = d.get("frontier_closure", {})
        st.budget = {**DEFAULT_BUDGET, **d.get("budget", {})}
        st.phases = d.get("phases", list(DEFAULT_PHASES))
        st.phase_index = d.get("phase_index", 0)
        st.floor_progress = d.get("floor_progress", {})
        st.directions = d.get("directions", {})
        if not isinstance(st.directions, dict):
            raise ValueError("directions campaign state must be an object")
        st.validate_direction_graph(st.directions)
        st.tasks = d.get("tasks", {})
        st.counters = {
            "dispatched": 0,
            "wins": 0,
            "enables": 0,
            "stops": 0,
            "consecutive_stops": 0,
            **d.get("counters", {}),
        }
        if st.original_window:
            st.wall_window()
        return st

    # ---- optimization-floor helpers -----------------------------------
    def wall_window(self) -> tuple[_dt.datetime, _dt.datetime]:
        """Active authorized window, without rewriting the original clock."""
        parse = lambda value: _dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc)
        if self.continuations:
            epoch = self.continuations[-1]
            start, end = parse(epoch["start_utc"]), parse(epoch["deadline_utc"])
            if end <= start:
                raise ValueError("continuation deadline must follow its start")
            return start, end
        start = parse(self.created_utc)
        end = start + _dt.timedelta(hours=float(self.budget.get("max_wall_hours", 48)))
        if self.original_window:
            window = self.original_window
            owner_start, owner_end = parse(window["start_utc"]), parse(window["deadline_utc"])
            cutoff = parse(window["source_search_cutoff_utc"])
            if (self.substrate_kind not in {"projection", "existing_target"} or window.get("stage") != "original"
                    or owner_start > start or owner_end > end or owner_end <= owner_start
                    or owner_end - owner_start > end - start or not owner_start < cutoff < owner_end
                    or (owner_end - cutoff).total_seconds() < 90 * 60):
                raise ValueError("bound original window must only shorten the initial clock and preserve reserve")
            return owner_start, owner_end
        return start, end

    def source_search_cutoff(self) -> str | None:
        window = self.continuations[-1] if self.continuations else self.original_window
        return window.get("source_search_cutoff_utc") if window else None

    def current_phase(self) -> str:
        if not self.phases:
            return ""
        if self.phase_index < 0 or self.phase_index >= len(self.phases):
            return ""
        return self.phases[self.phase_index]

    def is_serving_profile(self) -> bool:
        return list(self.phases) == list(SERVING_PHASES)

    def exact_kernel_port_unlocked(self) -> bool:
        """True once short/medium-window ref parity (8.1a) or full migrate (8.1) is complete."""
        for key in ("migrate", "8.1a_short_ref_parity"):
            if self.floor_progress.get(key, {}).get("status") == "complete":
                return True
        return False

    def full_matrix_parity_complete(self) -> bool:
        """True once full-matrix ref parity (8.1b) or full migrate (8.1) is complete."""
        for key in ("migrate", "8.1b_full_matrix_parity"):
            if self.floor_progress.get(key, {}).get("status") == "complete":
                return True
        return False

    def missing_floor_prerequisites(self) -> list[str]:
        """Return earlier phases lacking a recorded complete/measured-skip."""
        missing = []
        for phase in self.phases[: self.phase_index]:
            record = self.floor_progress.get(phase, {})
            if record.get("status") not in {"complete", "skipped"}:
                missing.append(phase)
        return missing

    def record_floor(
        self,
        phase: str,
        *,
        status: str,
        evidence_paths: list[str],
        note: str = "",
        mechanism: str = "",
    ) -> dict[str, Any]:
        """Record the evidence that permits a floor phase to be left."""
        is_migrate_subgate = (
            self.is_serving_profile()
            and phase in SERVING_MIGRATE_SUBGATES
            and "migrate" in self.phases
        )
        if not is_migrate_subgate:
            if phase not in self.phases:
                raise ValueError(f"unknown campaign phase {phase!r}")
            if self.phases.index(phase) > self.phase_index:
                raise ValueError(
                    f"cannot record future phase {phase!r} while current phase is "
                    f"{self.current_phase()!r}"
                )
        normalized_status = status.strip().lower()
        if normalized_status not in {"complete", "skipped"}:
            raise ValueError("floor status must be complete or skipped")
        if not evidence_paths:
            raise ValueError(
                "floor evidence requires at least one repository artifact"
            )
        if normalized_status == "skipped" and not mechanism.strip():
            raise ValueError(
                "a skipped floor phase requires an incompatibility mechanism"
            )
        record = {
            "status": normalized_status,
            "evidence_paths": list(evidence_paths),
            "note": note.strip(),
            "mechanism": mechanism.strip() or None,
            "recorded_utc": utcnow(),
        }
        self.floor_progress[phase] = record
        return record

    # ---- direction-lifecycle helpers ---------------------------------
    def set_direction(
        self,
        direction_id: str,
        *,
        status: str,
        reason: str,
        evidence_paths: list[str] | None = None,
        mechanism: str = "",
        reopen_trigger: str = "",
        origin: str = "",
        source_refs: list[str] | None = None,
        hypothesis: str = "",
        falsifier: str = "",
        headroom_citation: str = "",
        evaluated_against_commit: str = "",
        reason_code: str = "",
        dependencies: list[str] | None = None,
        subsumed_by: str = "",
    ) -> dict[str, Any]:
        """Update one search direction and preserve its auditable history."""
        validate_name(direction_id, "direction id")
        normalized_status = status.strip().lower()
        if normalized_status not in DIRECTION_STATUSES:
            raise ValueError(
                "direction status must be one of "
                + ", ".join(sorted(DIRECTION_STATUSES))
            )
        if not reason.strip():
            raise ValueError("direction status requires a reason")
        if self.direction_policy_version >= 1 and normalized_status == "done":
            raise ValueError(
                "v1 directions cannot use ambiguous status=done; use a "
                "tested_*, skip_*, subsumed, parked, or blocked disposition"
            )

        paths = list(evidence_paths or [])
        previous = self.directions.get(direction_id, {})
        previous_status = previous.get("status")
        if (
            self.direction_policy_version >= 1
            and not previous
            and not origin.strip()
        ):
            raise ValueError("new v1 direction requires an explicit origin")
        normalized_origin = (
            origin.strip().lower()
            or previous.get("origin")
            or ("legacy_manual" if self.direction_policy_version == 0 else "experience")
        )
        if normalized_origin not in DIRECTION_ORIGINS:
            raise ValueError(
                "direction origin must be one of "
                + ", ".join(sorted(DIRECTION_ORIGINS))
            )
        normalized_reason_code = (
            reason_code.strip().upper()
            or str(previous.get("reason_code") or "").upper()
        )
        if (
            normalized_reason_code
            and normalized_reason_code not in DIRECTION_REASON_CODES
        ):
            raise ValueError(
                "direction reason code must be one of "
                + ", ".join(sorted(DIRECTION_REASON_CODES))
            )
        normalized_hypothesis = (
            hypothesis.strip() or str(previous.get("hypothesis") or "")
        )
        normalized_falsifier = (
            falsifier.strip() or str(previous.get("falsifier") or "")
        )
        normalized_headroom = (
            headroom_citation.strip()
            or str(previous.get("headroom_citation") or "")
        )
        if (
            self.direction_policy_version >= 1
            and normalized_origin in AUTONOMOUS_DIRECTION_ORIGINS
        ):
            missing = [
                label
                for label, value in (
                    ("hypothesis", normalized_hypothesis),
                    ("falsifier", normalized_falsifier),
                    ("headroom citation", normalized_headroom),
                )
                if not value
            ]
            if missing:
                raise ValueError(
                    "autonomous direction requires " + ", ".join(missing)
                )
        if normalized_status in {"parked", "blocked"} and not reopen_trigger.strip():
            raise ValueError(
                f"{normalized_status} requires a concrete reopen trigger or "
                "debugging hypothesis"
            )
        if normalized_status == "abandoned":
            if not mechanism.strip():
                raise ValueError(
                    "abandoned requires a code- or hardware-level mechanism"
                )
            if not paths:
                raise ValueError(
                    "abandoned requires a repository evidence artifact for its mechanism"
                )
        if normalized_status in TERMINAL_DIRECTION_STATUSES:
            if self.direction_policy_version >= 1 and not normalized_reason_code:
                raise ValueError("terminal direction requires a reason code")
            if not paths:
                raise ValueError(
                    "terminal direction requires repository evidence"
                )
        if self.direction_policy_version >= 1:
            allowed_codes = {
                "tested_win": {"MEASURED_WIN", "INTEGRATED_EXTERNAL"},
                "tested_stop": {"MEASURED_STOP", "CEILING_BELOW_BAR"},
                "tested_fail": {"CORRECTNESS_FAIL", "VERIFIER_REJECTED"},
                "skip_not_applicable": {
                    "TARGET_MISMATCH",
                    "PRECONDITION_FALSE",
                },
                "skip_ceiling_below_bar": {"CEILING_BELOW_BAR"},
                "skip_contract_forbidden": {"CONTRACT_FORBIDDEN"},
                "subsumed": {"SUBSUMED", "DUPLICATE"},
                "deferred_out_of_scope": {"DEFERRED_OUT_OF_SCOPE"},
                "abandoned": {
                    "TARGET_MISMATCH",
                    "PRECONDITION_FALSE",
                    "CEILING_BELOW_BAR",
                    "CONTRACT_FORBIDDEN",
                    "SUBSUMED",
                    "DUPLICATE",
                },
            }.get(normalized_status)
            if allowed_codes and normalized_reason_code not in allowed_codes:
                raise ValueError(
                    f"{normalized_status} requires reason code in "
                    + ", ".join(sorted(allowed_codes))
                )
        if normalized_status == "subsumed":
            candidate = subsumed_by.strip() or str(previous.get("subsumed_by") or "")
            if not candidate:
                raise ValueError("subsumed direction requires --subsumed-by")
            validate_name(candidate, "subsuming direction id")
        if (
            previous_status in {"parked", "blocked", "abandoned"}
            and normalized_status in ACTIVE_DIRECTION_STATUSES
            and (not reopen_trigger.strip() or not paths)
        ):
            raise ValueError(
                f"reopening {previous_status} requires a trigger and new evidence"
            )

        history = list(previous.get("history", []))
        if previous:
            history.append(
                {
                    key: value
                    for key, value in previous.items()
                    if key != "history"
                }
            )
        normalized_dependencies = list(
            previous.get("dependencies", [])
            if dependencies is None
            else dependencies
        )
        record = {
            "status": normalized_status,
            "origin": normalized_origin,
            "source_refs": list(source_refs or previous.get("source_refs", [])),
            "hypothesis": normalized_hypothesis or None,
            "falsifier": normalized_falsifier or None,
            "headroom_citation": normalized_headroom or None,
            "evaluated_against_commit": (
                evaluated_against_commit.strip()
                or previous.get("evaluated_against_commit")
                or None
            ),
            "reason_code": normalized_reason_code or None,
            "reason": reason.strip(),
            "mechanism": mechanism.strip() or None,
            "reopen_trigger": reopen_trigger.strip() or None,
            "evidence_paths": paths,
            "dependencies": normalized_dependencies,
            "subsumed_by": (
                subsumed_by.strip() or previous.get("subsumed_by") or None
            ),
            "task_slugs": list(previous.get("task_slugs", [])),
            "history": history,
            "updated_utc": utcnow(),
        }
        candidate_directions = {**self.directions, direction_id: record}
        self.validate_direction_graph(candidate_directions)
        self.directions[direction_id] = record
        self.invalidate_frontier()
        return record

    @staticmethod
    def validate_direction_graph(directions: dict[str, Any]) -> None:
        """Validate registered dependency ids and reject cycles."""
        graph: dict[str, list[str]] = {}
        for direction_id, record in directions.items():
            validate_name(direction_id, "direction id")
            if not isinstance(record, dict):
                raise ValueError(
                    f"direction {direction_id!r} record must be an object"
                )
            dependencies = record.get("dependencies", [])
            if not isinstance(dependencies, list) or any(
                not isinstance(value, str) for value in dependencies
            ):
                raise ValueError(
                    f"direction {direction_id!r} dependencies must be a list of ids"
                )
            if len(set(dependencies)) != len(dependencies):
                raise ValueError(
                    f"direction {direction_id!r} has duplicate dependencies"
                )
            for dependency in dependencies:
                validate_name(dependency, "direction dependency")
                if dependency == direction_id:
                    raise ValueError(
                        f"direction {direction_id!r} cannot depend on itself"
                    )
                if dependency not in directions:
                    raise ValueError(
                        f"direction {direction_id!r} has unknown dependency "
                        f"{dependency!r}"
                    )
            graph[direction_id] = dependencies

        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(direction_id: str) -> None:
            if direction_id in visited:
                return
            if direction_id in visiting:
                raise ValueError(
                    f"direction dependency cycle contains {direction_id!r}"
                )
            visiting.add(direction_id)
            for dependency in graph[direction_id]:
                visit(dependency)
            visiting.remove(direction_id)
            visited.add(direction_id)

        for direction_id in graph:
            visit(direction_id)

    def invalidate_frontier(self) -> None:
        """Invalidate any closure certificate after the search set changes."""
        self.direction_manifest_revision += 1
        self.frontier_closure = {}

    def direction_snapshot_sha256(self, direction_id: str) -> str:
        """Hash the material direction contract bound to a dispatched task."""
        record = self.directions.get(direction_id)
        if record is None:
            raise ValueError(f"unknown direction {direction_id!r}")
        material = {
            key: record.get(key)
            for key in (
                "origin",
                "source_refs",
                "hypothesis",
                "falsifier",
                "headroom_citation",
                "dependencies",
            )
        }
        raw = json.dumps(
            material, sort_keys=True, separators=(",", ":")
        ).encode()
        return hashlib.sha256(raw).hexdigest()

    # ---- task helpers --------------------------------------------------
    def new_task(
        self,
        slug: str,
        gpu: int | None,
        session: str,
        worktree: str,
        *,
        gpus: list[int] | tuple[int, ...] | None = None,
    ) -> dict:
        lease = [int(index) for index in (gpus or (() if gpu is None else (gpu,)))]
        rec = {
            "status": "queued",
            # ``gpu`` remains the rank-0 compatibility field. ``gpus`` is the
            # complete ordered physical lease for multi-accelerator tasks.
            "gpu": lease[0] if lease else None,
            "gpus": lease,
            "session": session,
            "worktree": worktree,
            "dispatched_utc": utcnow(),
            "result": None,
            "verify": None,
            "merge": None,
        }
        self.tasks[slug] = rec
        return rec

    def running_tasks(self) -> list[str]:
        return [
            s
            for s, t in self.tasks.items()
            if t.get("status") not in TERMINAL_STATES
        ]

    def active_worker_count(self) -> int:
        """Tasks holding a worker session (queued..merging), for max_parallel."""
        active = {"queued", "running", "collecting", "verify", "merging"}
        return sum(1 for t in self.tasks.values() if t.get("status") in active)


def load(name: str) -> CampaignState:
    p = state_path(name)
    if not p.exists():
        raise FileNotFoundError(
            f"campaign '{name}' not found ({p}); run `cli init --name {name} ...` first"
        )
    with p.open() as f:
        return CampaignState.from_dict(json.load(f))


def save(st: CampaignState) -> Path:
    """Atomic write (tmp + os.replace) so a crashed writer never truncates."""
    st.validate_direction_graph(st.directions)
    d = campaign_dir(st.name)
    d.mkdir(parents=True, exist_ok=True)
    events_dir(st.name).mkdir(parents=True, exist_ok=True)
    tasks_dir(st.name).mkdir(parents=True, exist_ok=True)
    memory_hooks_dir(st.name).mkdir(parents=True, exist_ok=True)
    p = state_path(st.name)
    fd, tmp = tempfile.mkstemp(dir=str(d), prefix=".campaign_state.", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(st.to_dict(), f, indent=2, sort_keys=False)
            f.write("\n")
        os.replace(tmp, p)
        manifest = d / "direction_manifest.json"
        manifest_payload = {
            "policy_version": st.direction_policy_version,
            "revision": st.direction_manifest_revision,
            "memory_snapshot_sha256": st.memory_snapshot_sha256,
            "memory_inventory": st.memory_inventory,
            "directions": st.directions,
            "frontier_closure": st.frontier_closure,
        }
        mfd, mtmp = tempfile.mkstemp(
            dir=str(d), prefix=".direction_manifest.", suffix=".json"
        )
        try:
            with os.fdopen(mfd, "w") as f:
                json.dump(manifest_payload, f, indent=2, sort_keys=False)
                f.write("\n")
            os.replace(mtmp, manifest)
        finally:
            if os.path.exists(mtmp):
                os.unlink(mtmp)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return p


def exists(name: str) -> bool:
    return state_path(name).exists()
