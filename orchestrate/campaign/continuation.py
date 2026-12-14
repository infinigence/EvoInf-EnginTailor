"""Owner-authorized epoch continuation with a byte-preserving qualified seed.

This is a provenance migration, not candidate admission. It preserves the old
lane and complete state, creates a new campaign lane on reviewed main, and
copies only explicitly inventoried runtime blobs from an archived independent
qualification. New-tip qualification remains mandatory before promotion.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
from typing import Any

from orchestrate.change_policy import is_whole_file_protected
from . import cleanup, events, lifecycle, state


class ContinuationError(ValueError):
    pass


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def _git(repo: Path, *args: str, data: bytes | None = None, env=None) -> bytes:
    result = subprocess.run(["git", "-C", str(repo), *args], input=data,
                            capture_output=True, env=env, check=False)
    if result.returncode:
        raise ContinuationError(result.stderr.decode(errors="replace")[:350])
    return result.stdout


def _path(value: str) -> str:
    p = PurePosixPath(value)
    if not value or p.is_absolute() or ".." in p.parts or str(p) != value:
        raise ContinuationError(f"unsafe repository path: {value!r}")
    return value


def _committed(repo: Path, revision: str, path: str, expected: str | None = None) -> bytes:
    data = _git(repo, "show", f"{revision}:{_path(path)}")
    if expected is not None and _digest(data) != expected:
        raise ContinuationError(f"committed input hash differs: {path}")
    return data


def _parse(value: str) -> dt.datetime:
    return dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


_ORIGINAL_WINDOW_FIELDS = {"schema_version", "campaign", "created_utc", "max_wall_hours",
    "authorization_path", "authorization_sha256", "start_utc", "deadline_utc", "source_search_cutoff_utc"}


def verify_original_window(st, *, repo):
    """A state record cannot replace its committed owner-clock authority."""
    record = st.original_window
    if not lifecycle._COMMIT_RE.fullmatch(str(record.get("review_commit", ""))):
        raise ContinuationError("original window requires an exact committed review")
    spec = json.loads(_committed(repo, record["review_commit"], record["spec_path"], record["spec_sha256"]))
    if (set(spec) != _ORIGINAL_WINDOW_FIELDS or spec["schema_version"] != 1 or spec["campaign"] != st.name
            or spec["created_utc"] != st.created_utc or spec["max_wall_hours"] != st.budget["max_wall_hours"]
            or spec["authorization_path"] != st.objective_path or record.get("stage") != "original"
            or any(record.get(key) != spec[key] for key in
                   ("start_utc", "deadline_utc", "source_search_cutoff_utc", "authorization_path", "authorization_sha256"))):
        raise ContinuationError("original window differs from its committed owner authority")
    _committed(repo, record["review_commit"], spec["authorization_path"], spec["authorization_sha256"])
    _git(repo, "merge-base", "--is-ancestor", record["review_commit"], "main")
    st.wall_window()


def bind_original_window(name, spec_path, *, repo, dry_run=False, now=None):
    """Shorten the original lifecycle-v1 clock; never reseed or extend it."""
    with state.campaign_lock(name):
        st = state.load(name)
        if (st.lifecycle_policy_version != 1 or st.substrate_kind not in {"projection", "existing_target"}
                or st.continuations or st.original_window or st.promotion
                or st.status not in {"running", "replan_required"}):
            raise ContinuationError("original clock binding requires an unbound live projection or existing-target campaign")
        if st.running_tasks() or any(task.get("status") not in state.TERMINAL_STATES
                                    or task.get("merge", {}).get("archived") is not True for task in st.tasks.values()):
            raise ContinuationError("original clock binding requires all tasks terminal and archived")
        lifecycle.validate_state(st, repo=repo)
        relative = _path(str(spec_path))
        review = _git(repo, "rev-parse", "main").decode().strip()
        raw = _committed(repo, review, relative)
        if (repo / relative).is_symlink() or (repo / relative).read_bytes() != raw:
            raise ContinuationError("original window spec must be committed unchanged on main")
        spec = json.loads(raw)
        if set(spec) != _ORIGINAL_WINDOW_FIELDS:
            raise ContinuationError("original window spec has undocumented fields")
        before = state.state_path(name).read_bytes()
        record = {"stage": "original", "review_commit": review, "spec_path": relative,
                  "spec_sha256": _digest(raw), "before_state_sha256": _digest(before),
                  "bound_utc": (now or dt.datetime.now(dt.timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  **{key: spec[key] for key in ("start_utc", "deadline_utc", "source_search_cutoff_utc",
                                              "authorization_path", "authorization_sha256")}}
        st.original_window = record
        verify_original_window(st, repo=repo)
        start, end = st.wall_window()
        current = now or dt.datetime.now(dt.timezone.utc)
        if not start <= current < _parse(record["source_search_cutoff_utc"]) < end:
            raise ContinuationError("original clock binding requires remaining source and delivery time")
        if dry_run:
            return {**record, "dry_run": True}
        event = events.make_event(type="window_bound", slug="-", verdict="UNKNOWN",
            summary=f"Committed earlier original owner clock {record['start_utc']}..{record['deadline_utc']}; source cutoff {record['source_search_cutoff_utc']}; init time, counters, source and task history preserved.",
            artifacts=[relative, f"campaigns/{name}/original-window-binding/receipt.json"])
        folder = state.campaign_dir(name) / "original-window-binding"
        folder.mkdir(exist_ok=True)
        (folder / "before-state.json").write_bytes(before)
        (folder / "receipt.json").write_bytes(_json_bytes(record))
        state.save(st)
        events.append(name, event)
        return record


def validate_plan(st, spec: dict, *, repo: Path, review_commit: str,
                  now: dt.datetime | None = None) -> dict:
    """Read-only preflight; every scope and clock comes from committed review."""
    if spec.get("schema_version") != 1 or spec.get("campaign") != st.name:
        raise ContinuationError("continuation spec schema/campaign mismatch")
    stage = state.validate_name(spec["stage"], "continuation stage")
    if any(item["stage"] == stage for item in st.continuations):
        raise ContinuationError("continuation stage already exists")
    if st.status not in {"escalated", "stopped_incomplete", "complete", "complete_with_skips"}:
        raise ContinuationError("continuation requires a terminal campaign")
    if st.running_tasks() or any(t.get("status") not in state.TERMINAL_STATES for t in st.tasks.values()):
        raise ContinuationError("continuation requires no active tasks")
    if any(t.get("merge", {}).get("archived") is not True for t in st.tasks.values()):
        raise ContinuationError("continuation requires every prior task durably archived")
    if st.promotion:
        raise ContinuationError("delivered/promoted campaigns require existing-target initialization")
    lifecycle.validate_state(st, repo=repo)
    if _digest(_json_bytes(st.to_dict())) != spec["before_state_sha256"]:
        raise ContinuationError("campaign changed after continuation review")
    _committed(repo, review_commit, spec["authorization_path"], spec["authorization_sha256"])
    budget = json.loads(_committed(repo, review_commit, spec["budget_path"], spec["budget_sha256"]))
    start, end = _parse(budget["start_utc"]), _parse(budget["deadline_utc"])
    cutoff = _parse(budget["source_search_cutoff_utc"])
    current = now or dt.datetime.now(dt.timezone.utc)
    if not start <= current < cutoff < end:
        raise ContinuationError("continuation clock is future, expired, or lacks search time")
    if (end - start).total_seconds() != float(budget["additional_wall_hours"]) * 3600:
        raise ContinuationError("continuation duration differs from authorized hours")
    if (end - cutoff).total_seconds() < 90 * 60:
        raise ContinuationError("continuation requires at least 90 minutes final reserve")
    if budget["parent_campaign"] != st.name or budget["original_stage_start_utc"] != st.created_utc:
        raise ContinuationError("continuation parent/original clock mismatch")
    original_end = _parse(st.created_utc) + dt.timedelta(hours=float(st.budget["max_wall_hours"]))
    if _parse(budget["original_stage_deadline_utc"]) != original_end:
        raise ContinuationError("original deadline differs from recorded campaign budget")
    if budget["max_parallel_metal_workers"] != 1 or st.budget["max_parallel_workers"] != 1:
        raise ContinuationError("continuation requires exactly one worker")
    if budget.get("historical_contracts_unchanged") is not True or budget.get("original_frozen_answers_preserved") is not True:
        raise ContinuationError("historical/frozen-original preservation is required")
    if st.counters["dispatched"] >= st.budget["max_tasks"]:
        raise ContinuationError("cumulative task budget already exhausted")
    if st.counters["consecutive_stops"] >= st.budget["max_consecutive_stops"]:
        raise ContinuationError("STOP streak requires a distinct replan; continuation cannot reset counters")
    source = lifecycle.resolve_commit(repo, f"refs/heads/{st.integration_branch}")
    if source != spec["qualified_source_commit"] or source != budget["qualified_starting_source"]:
        raise ContinuationError("qualified source moved or differs from owner budget")
    # Same exact authority as final promotion: read-only, current tip, gate,
    # independent green verification and durable archive. Status is not faked.
    from .promotion import _qualification_task
    task = _qualification_task(st, spec["qualification_task"], source)
    archive = repo / "runs" / spec["qualification_task"]
    try:
        receipt = cleanup.archive_receipt(archive, source)
        meta = (archive / "META.md").read_text()
        delta = (archive / "diff.patch").read_bytes()
    except (ValueError, OSError) as exc:
        raise ContinuationError(f"invalid qualification archive: {exc}") from exc
    if receipt != task["merge"].get("archive_sha256"):
        raise ContinuationError("qualification archive differs from the reviewed campaign state")
    if f"- base:        {source}" not in meta:
        raise ContinuationError("archive does not bind exact qualified source")
    if delta.strip():
        raise ContinuationError("read-only qualification archive has a source delta")
    seed = lifecycle.resolve_commit(repo, spec["main_seed_commit"])
    _git(repo, "merge-base", "--is-ancestor", seed, "main")
    branch = lifecycle.validate_branch(repo, spec["integration_branch"], label="continuation", namespace="campaign")
    existing = subprocess.run(["git", "-C", str(repo), "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"])
    if existing.returncode == 0:
        raise ContinuationError("continuation branch already exists")
    if Path(spec["integration_worktree"]).exists():
        raise ContinuationError("continuation worktree already exists")
    runtime = spec["runtime_paths"]
    bindings = spec["source_bindings"]
    if not isinstance(runtime, list) or not runtime or len(runtime) != len(set(runtime)) or not set(runtime) <= set(bindings):
        raise ContinuationError("invalid runtime/closure inventory")
    for path in bindings:
        _path(path)
        if not path.startswith("enginetailor/models/") or not path.endswith(".py"):
            raise ContinuationError("source closure must contain target Python files")
        if _digest(_committed(repo, source, path)) != bindings[path]:
            raise ContinuationError(f"qualified closure hash mismatch: {path}")
        if path not in runtime and _committed(repo, seed, path) != _committed(repo, source, path):
            raise ContinuationError(f"trusted main closure differs from qualification: {path}")
    for path in runtime:
        if is_whole_file_protected(path):
            raise ContinuationError(f"cannot re-seed protected infrastructure: {path}")
        entry = _git(repo, "ls-tree", source, "--", path).decode().strip().split()
        if len(entry) < 4 or entry[:2] != ["100644", "blob"]:
            raise ContinuationError(f"runtime path must be a regular Git blob: {path}")
    for path, expected in spec["preserved_inputs"].items():
        _committed(repo, review_commit, path, expected)
        if _digest((repo / path).read_bytes()) != expected:
            raise ContinuationError(f"working frozen input changed: {path}")
    return {
        "stage": stage, "start_utc": budget["start_utc"],
        "deadline_utc": budget["deadline_utc"],
        "source_search_cutoff_utc": budget["source_search_cutoff_utc"],
        "review_commit": review_commit, "main_seed_commit": seed,
        "qualified_source_commit": source,
        "qualification_task": spec["qualification_task"],
        "prior_qualification_sha256": _digest(_json_bytes(task)),
        "integration_branch": branch,
        "integration_worktree": str(Path(spec["integration_worktree"]).resolve()),
        "authorization_path": spec["authorization_path"],
        "authorization_sha256": spec["authorization_sha256"],
        "budget_path": spec["budget_path"], "budget_sha256": spec["budget_sha256"],
        "runtime_paths": runtime, "source_bindings": bindings,
        "preserved_inputs": spec["preserved_inputs"],
        "before_state_sha256": spec["before_state_sha256"],
        "previous_lifecycle": {key: getattr(st, key) for key in (
            "substrate_ref", "substrate_commit", "substrate_kind", "integration_branch",
            "integration_worktree", "integration_head", "status")},
    }


def verify_seed(st, *, repo: Path) -> None:
    """Recheck immutable source/owner edges for dispatch and promotion."""
    if not st.continuations:
        raise lifecycle.LifecycleError("qualified continuation lacks an epoch receipt")
    record = st.continuations[-1]
    try:
        review = record["review_commit"]
        _git(repo, "merge-base", "--is-ancestor", review, "main")
        _git(repo, "merge-base", "--is-ancestor", st.substrate_commit, "main")
        spec = json.loads(_committed(repo, review, record["spec_path"], record["spec_sha256"]))
        for key in ("qualified_source_commit", "main_seed_commit", "qualification_task",
                    "source_bindings", "runtime_paths", "before_state_sha256",
                    "authorization_path", "authorization_sha256", "budget_path", "budget_sha256",
                    "integration_branch", "integration_worktree", "preserved_inputs"):
            if record[key] != spec[key]:
                raise ContinuationError(f"continuation receipt differs from committed spec: {key}")
        if st.substrate_commit != record["main_seed_commit"] or st.integration_branch != record["integration_branch"]:
            raise ContinuationError("continuation current seed/lane differs from receipt")
        if _digest((repo / _path(record["before_state_path"])).read_bytes()) != record["before_state_sha256"]:
            raise ContinuationError("historical before-state artifact changed")
        _committed(repo, review, record["authorization_path"], record["authorization_sha256"])
        budget = json.loads(_committed(repo, review, record["budget_path"], record["budget_sha256"]))
        for key in ("stage", "start_utc", "deadline_utc", "source_search_cutoff_utc"):
            if record[key] != (spec["stage"] if key == "stage" else budget[key]):
                raise ContinuationError("continuation clock/stage differs from committed review")
        if _digest(_json_bytes(st.tasks[record["qualification_task"]])) != record["prior_qualification_sha256"]:
            raise ContinuationError("historical qualification record changed")
        migrated = record["seed_commit"]
        _git(repo, "merge-base", "--is-ancestor", migrated, f"refs/heads/{st.integration_branch}")
        changed = set(_git(repo, "diff", "--name-only", st.substrate_commit, migrated).decode().splitlines())
        if not changed <= set(record["runtime_paths"]):
            raise ContinuationError("seed migration changed non-runtime paths")
        for path, expected in record["source_bindings"].items():
            if _digest(_committed(repo, migrated, path)) != expected or _digest(_committed(repo, record["qualified_source_commit"], path)) != expected:
                raise ContinuationError(f"seed runtime differs from qualified source: {path}")
        for path, expected in record["preserved_inputs"].items():
            _committed(repo, review, path, expected)
    except (KeyError, ValueError, RuntimeError) as exc:
        raise lifecycle.LifecycleError(f"invalid qualified continuation: {exc}") from exc


def continue_campaign(name: str, spec_path: str, *, repo: Path, dry_run=False) -> dict:
    from . import merge
    with state.campaign_lock(name), merge._merge_lock():
        st = state.load(name)
        if _git(repo, "branch", "--show-current").decode().strip() != "main":
            raise ContinuationError("continuation tooling must run on trusted main")
        _git(repo, "diff", "--quiet")
        _git(repo, "diff", "--cached", "--quiet")
        review = lifecycle.resolve_commit(repo, "main")
        spec_path = _path(spec_path)
        data = _committed(repo, review, spec_path)
        if (repo / spec_path).read_bytes() != data:
            raise ContinuationError("continuation spec must be committed unchanged")
        spec = json.loads(data)
        record = validate_plan(st, spec, repo=repo, review_commit=review)
        record.update(spec_path=spec_path, spec_sha256=_digest(data))
        if dry_run:
            return {**record, "dry_run": True}
        before = _json_bytes(st.to_dict())
        history_path = str(PurePosixPath(spec_path).parent / f"{record['stage']}-before-state.json")
        with (repo / history_path).open("xb") as stream:
            stream.write(before)
        record["before_state_path"] = history_path
        # Separate index: the main index/tree and the old campaign ref are never
        # touched. No arbitrary patch, commit ancestry, control data, or base
        # projection deletion is replayed onto the new lane.
        with tempfile.TemporaryDirectory(prefix="enginetailor-continuation-") as directory:
            env = dict(os.environ, GIT_INDEX_FILE=str(Path(directory) / "index"))
            _git(repo, "read-tree", record["main_seed_commit"], env=env)
            for path in record["runtime_paths"]:
                fields = _git(repo, "ls-tree", record["qualified_source_commit"], "--", path).decode().split()
                _git(repo, "update-index", "--add", "--cacheinfo", f"100644,{fields[2]},{path}", env=env)
            tree = _git(repo, "write-tree", env=env).decode().strip()
            commit = _git(repo, "commit-tree", tree, "-p", record["main_seed_commit"],
                data=(f"continuation({name}): preserve qualified {record['qualified_source_commit']}\n\n"
                      f"Owner spec {spec_path} sha256={record['spec_sha256']}\n"
                      "No new optimization or hardware qualification claim.\n").encode()).decode().strip()
        record["seed_commit"] = commit
        record["recorded_utc"] = state.utcnow()
        reference = f"refs/heads/{record['integration_branch']}"
        _git(repo, "update-ref", reference, commit, "")
        migrated = copy.deepcopy(st)
        migrated.continuations.append(record)
        migrated.substrate_kind = "qualified_continuation"
        migrated.substrate_ref = record["main_seed_commit"]
        migrated.substrate_commit = record["main_seed_commit"]
        migrated.integration_branch = record["integration_branch"]
        migrated.integration_worktree = record["integration_worktree"]
        migrated.integration_head = commit
        migrated.status = "running"
        migrated.invalidate_frontier()
        try:
            lifecycle.ensure_integration_worktree(migrated, repo=repo)
            state.save(migrated)
        except Exception:
            # Preserve a created worktree for diagnosis; never force-remove it.
            # State is unchanged if worktree/validation failed before save.
            raise
        event = events.make_event(type="owner_continuation", slug="-", verdict="UNKNOWN",
            summary=(f"owner-authorized stage={record['stage']} {record['start_utc']}..{record['deadline_utc']}; "
                     f"qualified byte-preserving seed {record['qualified_source_commit'][:8]}->{commit[:8]}; "
                     "original clock, counters, task archives and originals preserved; fresh-tip qualification required"),
            artifacts=[spec_path, history_path, record["authorization_path"], record["budget_path"]])
        events.append(name, event)
        return {**record, "event_id": event.get("id"), "status": "running", "dry_run": False}
