"""Campaign CLI — ``python -m orchestrate.campaign.cli <cmd> ...``.

Subcommands:

  init        create a campaign from OBJECTIVE + floor checklist
  register-intake bind reviewed, runtime-neutral ecosystem discovery material
  status      print campaign state + recent events (manager reads this)
  advise      read-only CONTINUE / PIVOT / DIAGNOSE / STOP advisory brief
  stop-early  end a quiescent campaign before its wall as stopped_incomplete
  rebuild-events repair the derived JSONL view from canonical event files
  dispatch    lease GPU + spawn a worker (wraps spawn.sh); --dry-run supported
  dispatch-many atomically reserve + concurrently spawn several workers
  collect     RESULT.md -> compact summary (debug / manual)
  supervisor  run the deterministic poll loop
  notify      inject a one-line message into the manager tmux
  merge       apply the §3b auto-merge policy for one task
  sync-memory snapshot every recipe for explicit target disposition
  triage-memory conservatively pre-classify backend/modality-mismatched recipes
  classify-memory link or evidence-close one memory item
  close-frontier certify coverage and scientific completion
  resume-replan resume after an evidence-backed STOP replan
  migrate-direction-policy audit a quiescent legacy campaign into v1
  owner-reopen recover a falsely terminal campaign with audited counters

Scripts enforce GPU locks, worktrees, the gate, the merge flock, git hygiene;
Claude only decides *what to try next*.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import shutil
import sys
import time
import copy
from pathlib import Path

from . import advisory as _advisory
from . import cleanup as _cleanup
from . import collect as _collect
from . import commit_pin as _commit_pin
from . import continuation as _continuation
from . import coverage as _coverage
from . import dispatch as _dispatch
from . import ecosystem as _ecosystem
from . import direction_inventory as _direction_inventory
from . import direction_outcome as _direction_outcome
from . import events as _events
from . import experiment_planning as _experiment_planning
from . import gpu as _gpu
from . import iteration as _iteration
from . import lifecycle as _lifecycle
from . import merge as _merge
from . import notify as _notify
from . import promotion as _promotion
from . import search_finalize as _search_finalize
from . import state as _state
from . import supervisor as _supervisor
from . import target_publish as _target_publish

REPO = _state.REPO


def cmd_record_experiment(args) -> int:
    """Write advisory evidence without mutating a campaign's control state."""
    try:
        document = json.loads(Path(args.path).read_text())
        with _state.campaign_lock(args.name):
            st = _state.load(args.name)
            writer = (_experiment_planning.record_review if args.review
                      else _experiment_planning.record_plan)
            record = writer(st, document, repo=REPO)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"experiment record error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


def cmd_experiment_feedback(args) -> int:
    try:
        st = _state.load(args.name)
        report = _experiment_planning.feedback(
            st, repo=REPO, events=_events.read_all(args.name))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"experiment feedback error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


# ------------------------------------------------------------------- init
def cmd_continue(args) -> int:
    """Apply a committed owner-authorized epoch and qualified source re-seed."""
    try:
        record = _continuation.continue_campaign(args.name, args.spec, repo=REPO, dry_run=args.dry_run)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"continue error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


def cmd_finalize_source_search(args) -> int:
    try:
        result = _search_finalize.finalize(args.name, args.qualification_task,
            args.evidence_path, repo=REPO, dry_run=args.dry_run,
            reserve_spec=getattr(args, "reserve_spec", None))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"finalize-source-search error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def cmd_bind_original_window(args) -> int:
    try:
        record = _continuation.bind_original_window(args.name, args.spec,
            repo=REPO, dry_run=args.dry_run)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"bind-original-window error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


def cmd_init(args) -> int:
    name = args.name
    if _state.exists(name) and not args.force:
        print(f"campaign '{name}' already exists (use --force to overwrite state)", file=sys.stderr)
        return 1

    obj = Path(args.objective)
    floor = Path(args.floor)
    if not obj.exists():
        print(f"objective not found: {obj}", file=sys.stderr)
        return 1
    if not floor.exists():
        print(f"floor checklist not found: {floor}", file=sys.stderr)
        return 1

    st = _state.CampaignState(name=name)
    st.direction_policy_version = 1
    st.ecosystem_policy_version = 1 if args.ecosystem_policy == "required" else 0
    st.objective_path = str(obj)
    phase_profile = getattr(args, "phase_profile", "default") or "default"
    if phase_profile not in _state.PHASE_PROFILES:
        print(f"unknown phase profile: {phase_profile!r}", file=sys.stderr)
        return 1
    st.phases = list(_state.PHASE_PROFILES[phase_profile])
    ext_repo = getattr(args, "external_target_repo", None)
    ext_engine = getattr(args, "external_target_engine", None)
    ext_branch = getattr(args, "external_target_branch", None)
    ext_src = getattr(args, "external_source_commit", None)
    ext_isolation = getattr(args, "external_worktree_isolation", None)
    if any((ext_repo, ext_engine, ext_branch, ext_src)):
        if not ext_repo:
            print("external target flags require --external-target-repo", file=sys.stderr)
            return 1
        repo_path = Path(ext_repo).expanduser().resolve()
        if not repo_path.is_dir() or not (repo_path / ".git").exists():
            print(f"external target repo is not a git worktree: {repo_path}", file=sys.stderr)
            return 1
        st.external_target = {
            "engine": ext_engine or "external",
            "repo_path": str(repo_path),
            "branch": ext_branch or "",
            "source_commit": ext_src or "",
            **({"worktree_isolation": ext_isolation} if ext_isolation and ext_isolation != "auto" else {}),
        }
    gpu_sharing = (
        getattr(args, "gpu_sharing", None)
        or os.environ.get("ENGINETAILOR_GPU_SHARING", "exclusive").strip()
        or "exclusive"
    )
    if gpu_sharing not in _state.GPU_SHARING_MODES:
        print(f"invalid --gpu-sharing {gpu_sharing!r}; expected {_state.GPU_SHARING_MODES}", file=sys.stderr)
        return 1
    st.gpu_sharing = gpu_sharing
    port_manifest_path = getattr(args, "port_manifest", None)
    if port_manifest_path:
        mp = Path(port_manifest_path).expanduser()
        if not mp.is_file():
            print(f"port manifest not found: {mp}", file=sys.stderr)
            return 1
        try:
            st.port_manifest = _state.validate_port_manifest(json.loads(mp.read_text()))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"invalid port manifest: {exc}", file=sys.stderr)
            return 1
    # Store the floor path repo-relative when possible (state carries the path,
    # not a copy — floor is an INPUT, not a deliverable).
    try:
        st.floor_path = str(floor.resolve().relative_to(REPO))
    except ValueError:
        st.floor_path = str(floor)

    # Budget overrides from flags.
    for k in ("max_parallel_workers", "max_tasks", "max_wall_hours",
              "min_e2e_gain", "max_consecutive_stops", "worker_timeout_hours"):
        v = getattr(args, k, None)
        if v is not None:
            st.budget[k] = v
    if args.no_auto_merge:
        st.budget["auto_merge"] = False

    if args.optimization_intake:
        try:
            _ecosystem.register(
                st,
                args.optimization_intake,
                repo_root=REPO,
            )
        except (OSError, ValueError) as exc:
            print(f"invalid optimization intake: {exc}", file=sys.stderr)
            return 1

    if args.lifecycle_policy == "target":
        try:
            _lifecycle.configure(
                st,
                repo=REPO,
                target_id=args.target_id or name,
                substrate_ref=args.existing_target_ref or args.substrate_ref,
                substrate_kind="existing_target" if args.existing_target_ref else "projection",
                integration_branch=args.integration_branch,
                target_branch=args.target_branch,
                integration_worktree=args.integration_worktree,
                allow_existing=args.resume_integration,
            )
        except _lifecycle.LifecycleError as exc:
            print(f"invalid target lifecycle: {exc}", file=sys.stderr)
            return 1

    memory_sync = _direction_inventory.sync(st)
    _state.save(st)
    # Copy OBJECTIVE into the campaign dir so the manager reads a stable copy.
    cdir = _state.campaign_dir(name)
    objective_copy = cdir / "OBJECTIVE.md"
    if obj.resolve() != objective_copy.resolve():
        shutil.copy(obj, objective_copy)
    # Seed an empty PLAN.md for the manager to fill.
    plan = cdir / "PLAN.md"
    if not plan.exists():
        plan.write_text(
            f"# Campaign PLAN — {name}\n\n"
            f"Objective: `{st.objective_path}`\n"
            f"Floor: `{st.floor_path}`\n\n"
            "_Manager fills this in: phases, first 1-3 TASK drafts, "
            "which floor item each attacks, and registered direction ids._\n"
        )

    print(f"initialized campaign '{name}' -> {_state.state_path(name)}")
    print(f"  objective : {st.objective_path}")
    print(f"  floor     : {st.floor_path}")
    print(f"  phases    : {', '.join(st.phases)}")
    if st.external_target:
        print(f"  external  : {json.dumps(st.external_target)}")
    if st.gpu_sharing != "exclusive":
        print(f"  gpu_share : {st.gpu_sharing}")
    print(f"  budget    : {json.dumps(st.budget)}")
    if st.lifecycle_policy_version >= 1:
        print(
            "  lifecycle : "
            f"{st.substrate_ref}@{st.substrate_commit[:12]} -> "
            f"{st.integration_branch} -> {st.target_branch}"
        )
    else:
        print("  lifecycle : legacy main-based lane")
    print(
        "  memory    : "
        f"{memory_sync['total']} recipes, snapshot "
        f"{memory_sync['snapshot_sha256'][:12]}"
    )
    if st.ecosystem_policy_version >= 1:
        if st.optimization_intake:
            print(
                "  ecosystem : "
                f"{st.optimization_intake['path']} "
                f"sha256={st.optimization_intake['sha256'][:12]} "
                f"admitted={len(st.optimization_intake['admitted_candidate_ids'])}"
            )
        else:
            print("  ecosystem : REQUIRED; register-intake before dispatch")
    else:
        print("  ecosystem : optional legacy mode")
    print(f"next: orchestrate/campaign/loop_start.sh {name}")
    print("      # starts the supervisor and a Codex /goal manager together")
    return 0


def cmd_register_intake(args) -> int:
    """Bind a reviewed generic intake to a quiescent campaign."""
    try:
        with _state.campaign_lock(args.name):
            st = _state.load(args.name)
            record = _ecosystem.register(
                st,
                args.path,
                repo_root=REPO,
                expected_sha256=args.sha256,
                replace=args.replace,
            )
            _state.save(st)
            event = _events.make_event(
                type="optimization_intake_registered",
                slug="-",
                verdict="UNKNOWN",
                summary=(
                    f"intake={record['path']} sha256={record['sha256'][:12]} "
                    f"admitted={len(record['admitted_candidate_ids'])}"
                ),
                artifacts=[record["path"]],
            )
            _events.append(args.name, event)
    except (OSError, ValueError) as exc:
        print(f"register-intake error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


# ----------------------------------------------------------------- status
def cmd_status(args) -> int:
    st = _state.load(args.name)
    recent_events = _events.latest(args.name, args.events)
    gpus_free = _gpu.free_count(st)
    from orchestrate.experiment_target import queued_target
    queue_mediated = queued_target(st, repository=REPO) is not None
    manager = _iteration.manager_view(
        st,
        repo_root=REPO,
        gpus_free=gpus_free,
        recent_events=recent_events,
        queue_mediated=queue_mediated,
    )
    if getattr(args, "manager_json", False):
        print(json.dumps(manager, indent=2))
        return 0
    coverage = _coverage.summarize(st)
    ecosystem_status = manager["ecosystem"]
    if args.json:
        out = st.to_dict()
        out["coverage"] = coverage
        out["ecosystem_status"] = ecosystem_status
        out["recent_events"] = recent_events
        out["gpus_free"] = gpus_free
        print(json.dumps(out, indent=2))
        return 0
    print(f"campaign {st.name}  status={st.status}  created={st.created_utc}")
    print(f"  phase {st.phase_index}/{len(st.phases)}: {st.phases[st.phase_index] if st.phases else '-'}")
    print(f"  budget: {json.dumps(st.budget)}")
    print(f"  counters: {json.dumps(st.counters)}")
    if st.external_target:
        print(f"  external_target: {json.dumps(st.external_target)}")
    if st.gpu_sharing != "exclusive":
        print(f"  gpu_sharing: {st.gpu_sharing}")
    print(
        "  ecosystem: "
        f"policy=v{st.ecosystem_policy_version} "
        f"registered={ecosystem_status['registered']} "
        f"valid={ecosystem_status['valid']}"
    )
    if ecosystem_status["error"]:
        print(f"  dispatch blocked: {ecosystem_status['error']}")
    print(
        "  coverage: "
        f"directions={coverage['directions_closed']}/"
        f"{coverage['directions_total']} "
        f"(tested={coverage['directions_tested']}, "
        f"skips={coverage['directions_justified_skip']}), "
        f"memory={coverage['memory_closed']}/{coverage['memory_total']}, "
        f"frontier_current={coverage['frontier_closed']}"
    )
    if coverage["directions_unresolved"]:
        print(
            "  unresolved directions: "
            + ", ".join(coverage["directions_unresolved"])
        )
    if coverage["memory_unresolved"]:
        print(
            "  unresolved memory: "
            + ", ".join(coverage["memory_unresolved"][:20])
            + (" ..." if len(coverage["memory_unresolved"]) > 20 else "")
        )
    if st.floor_progress:
        floor_summary = {
            phase: record.get("status", "?")
            for phase, record in st.floor_progress.items()
        }
        print(f"  floor: {json.dumps(floor_summary)}")
    if st.directions:
        direction_summary = {
            direction_id: record.get("status", "?")
            for direction_id, record in st.directions.items()
        }
        print(f"  directions: {json.dumps(direction_summary)}")
    missing_floor = st.missing_floor_prerequisites()
    if missing_floor:
        print(
            "  dispatch blocked: backfill floor evidence for "
            + ", ".join(missing_floor)
        )
    if not st.directions:
        print("  dispatch blocked: register a direction with set-direction")
    print("  manager actions: " + ", ".join(manager["required_actions"]))
    if manager["dispatch"]["blockers"]:
        print(
            "  dispatch blockers: "
            + "; ".join(manager["dispatch"]["blockers"])
        )
    print(f"  GPUs free (approx): {gpus_free}  active workers: {st.active_worker_count()}")
    if st.tasks:
        print("  tasks:")
        for slug, t in st.tasks.items():
            md = (t.get("result") or {})
            print(f"    - {slug:40s} {t.get('status'):11s} gpus={list(_gpu.task_gpus(t))} "
                  f"worker={t.get('worker','-')}/{t.get('model','-')}/{t.get('effort','-')} "
                  f"verdict={md.get('verdict','-')} gate={md.get('gate','-')}")
            if t.get("waiting_reason"):
                print(
                    f"      waiting since {t.get('waiting_since_utc', '-')}: "
                    f"{t['waiting_reason']}"
                )
    if recent_events:
        print(f"  recent events (last {len(recent_events)}):")
        for e in recent_events:
            print("    *", _events.one_line(e))
    return 0


def cmd_rebuild_events(args) -> int:
    try:
        path = _events.rebuild_projection(args.name)
        count = len(_events.read_all(args.name))
    except (OSError, ValueError) as exc:
        print(f"rebuild-events error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"events": count, "projection": str(path)}, indent=2))
    return 0


# --------------------------------------------------------------- dispatch
def cmd_dispatch(args) -> int:
    try:
        out = _dispatch.dispatch(
            args.name, args.slug,
            task_src=args.task,
            gpu_prefer=args.gpu,
            worker=args.worker,
            model=args.model,
            effort=args.effort,
            member=args.member,
            dry_run=args.dry_run,
        )
    except Exception as e:  # noqa: BLE001 — CLI surface
        print(f"dispatch error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


def _batch_members(values: list[str] | None, slugs: list[str]) -> list[str | None]:
    """Expand ``--member`` into one entry per slug.

    A bare name applies to the whole batch; ``slug=name`` binds one slug and
    overrides the batch default for that slug.
    """
    if not values:
        return [None] * len(slugs)
    batch = [value for value in values if "=" not in value]
    per_slug = dict(value.split("=", 1) for value in values if "=" in value)
    if len(batch) > 1:
        raise ValueError("dispatch-many takes at most one batch --member")
    unknown = sorted(set(per_slug) - set(slugs))
    if unknown:
        raise ValueError(f"--member names slugs outside this batch: {', '.join(unknown)}")
    only = batch[0] if batch else None
    return [per_slug.get(slug, only) for slug in slugs]


def cmd_dispatch_many(args) -> int:
    try:
        members = _batch_members(args.member, args.slug)
    except ValueError as exc:
        print(f"dispatch-many error: {exc}", file=sys.stderr)
        return 1
    requests = [{"slug": slug, **({"member": member} if member else {})}
                for slug, member in zip(args.slug, members)]
    try:
        out = _dispatch.dispatch_many(
            args.name,
            requests,
            worker=args.worker,
            model=args.model,
            effort=args.effort,
            dry_run=args.dry_run,
        )
    except Exception as e:  # noqa: BLE001 — CLI surface
        print(f"dispatch-many error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 1 if out["failed"] else 0


# ---------------------------------------------------------------- collect
def cmd_collect(args) -> int:
    if args.slug:
        wt = _dispatch.worktree_path(args.slug)
        path = wt / "RESULT.md"
    else:
        path = Path(args.path)
    print(json.dumps(_collect.collect(path), indent=2, default=str))
    return 0


# ------------------------------------------------------------- supervisor
def cmd_supervisor(args) -> int:
    _supervisor.run(
        args.name, interval=args.interval, once=args.once, max_ticks=args.max_ticks
    )
    return 0


# ------------------------------------------------------------------ notify
def cmd_notify(args) -> int:
    ok = _notify.notify(args.name, args.message)
    return 0 if ok else 3


# ------------------------------------------------------------------- merge
def cmd_reverify(args) -> int:
    """Fresh bounded independent verification without rewriting the dispatch."""
    if not 1 <= args.wall_minutes <= 120 or not args.reason.strip():
        print("reverify requires wall-minutes within 1..120 and a reason", file=sys.stderr)
        return 1
    leases = ()
    try:
        with _state.campaign_lock(args.name):
            st = _state.load(args.name)
            task = st.tasks.get(args.slug)
            if st.status != "running":
                raise ValueError("reverify requires an active running campaign")
            if not isinstance(task, dict) or task.get("status") != "failed":
                raise ValueError("reverify requires a retained failed/escalated task")
            if st.running_tasks():
                raise ValueError("reverify requires no active campaign task")
            if not task.get("worker_stopped_utc"):
                raise ValueError("reverify requires controller-confirmed worker shutdown")
            material_ok, error = _supervisor.commit_pin.validate_task_material(task)
            if not material_ok:
                raise ValueError(error)
            candidate, error = _supervisor.commit_pin.validate_candidate(task, args.slug)
            if candidate is None:
                raise ValueError(error)
            clean, error = _supervisor.worktree_clean(task)
            if not clean:
                raise ValueError(error)
            pinned_env, error = _supervisor.trusted_verify_env(task)
            if pinned_env is None:
                raise ValueError(error)
            deadline = min(st.wall_window()[1].timestamp(), time.time() + args.wall_minutes * 60)
            if deadline <= time.time():
                raise ValueError("campaign hard deadline has elapsed")
            count = int(task.get("accelerator_count", 1))
            allowlist = pinned_env.get("ENGINETAILOR_CAMPAIGN_GPUS")
            devices = tuple(int(x) for x in allowlist.split(",")) if allowlist else None
            leases = () if task.get("measurement_queue") else _gpu.lease_many(st, count=count, gpus=devices)
            reverify_lock_queued = _gpu.is_lock_queued(st)
            recovery_task = copy.deepcopy(task)
            recovery_task.update(gpu=leases[0] if leases else None, gpus=list(leases), verification_deadline_unix=deadline)
            if task.get("measurement_queue"):
                recovery_task["verification_request_id"] = "recovery-" + str(time.time_ns())
            recovery = {"status": "running", "started_utc": _state.utcnow(),
                        "candidate_commit": candidate, "deadline_unix": deadline,
                        "leased_gpus": list(leases), "reason": args.reason}
            task.setdefault("verification_recovery_history", []).append(recovery)
            _state.save(st)
            try:
                green, log = _supervisor.run_verify(args.slug, recovery_task,
                    evidence_root=_state.campaign_dir(args.name) / "independent-verification" / args.slug)
            except (OSError, RuntimeError, ValueError) as exc:
                green, log = False, f"verification infrastructure failed: {exc}"
            old = task.get("verify")
            if old is not None:
                task.setdefault("verify_history", []).append(copy.deepcopy(old))
            task["verify"] = {"green": green, "log": log, "utc": _state.utcnow(),
                              "candidate_commit": candidate,
                              "evidence": recovery_task.get("verify_evidence")}
            recovery.update(status="complete", ended_utc=_state.utcnow(), green=green,
                            evidence=recovery_task.get("verify_evidence"))
            _state.save(st)
            evidence = recovery_task.get("verify_evidence")
            evidence_path = evidence.get("path") if isinstance(evidence, dict) else None
            prefix = f"campaigns/{args.name}/independent-verification/"
            artifacts = [evidence_path] if isinstance(evidence_path, str) and evidence_path.startswith(prefix) else []
            event = _events.make_event(type="verify_pass" if green else "verify_fail", slug=args.slug,
                verdict=task.get("result", {}).get("verdict", "UNKNOWN"),
                gate="PASS" if green else "FAIL",
                summary="bounded independent reverify: " + ("ALL GREEN" if green else log[-160:]),
                artifacts=artifacts)
            _events.append(args.name, event)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"reverify error: {exc}", file=sys.stderr)
        return 1
    finally:
        if leases and not locals().get("reverify_lock_queued", False):
            _gpu.release_many(leases, owner=args.name)
    print(json.dumps(task["verify"], indent=2))
    return 0 if green else 2


def cmd_merge(args) -> int:
    try:
        with _state.campaign_lock(args.name):
            out = _merge.merge(
                args.name,
                args.slug,
                verify_green=not args.assume_red,
                dry_run=args.dry_run,
            )
            if not args.dry_run and out.get("action") in {"merge", "archive"}:
                st = _state.load(args.name)
                task = st.tasks.get(args.slug, {})
                result_path = Path(task["worktree"]) / "RESULT.md"
                if not result_path.is_file():
                    result_path = REPO / "runs" / args.slug / "RESULT.md"
                summary = _collect.collect(result_path)
                _direction_outcome.apply_archived(
                    st,
                    args.slug,
                    summary,
                    verify_green=not args.assume_red,
                    merge_action=out["action"],
                )
                _state.save(st)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"merge error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


def cmd_cleanup_task(args) -> int:
    try:
        with _state.campaign_lock(args.name):
            st = _state.load(args.name)
            out = _cleanup.cleanup_task(st, args.slug, repo=REPO)
            out["attempted_utc"] = _state.utcnow()
            task = st.tasks.get(args.slug)
            if isinstance(task, dict):
                task["cleanup"] = out
            _state.save(st)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"cleanup error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0 if out.get("status") in {"cleaned", "skipped"} else 2


def cmd_promote_target(args) -> int:
    try:
        out = _promotion.promote(
            args.name,
            args.qualification_task,
            repo=REPO,
            dry_run=args.dry_run,
            refresh_base=not args.no_refresh_base,
        )
    except (_promotion.PromotionError, OSError, ValueError) as exc:
        print(f"promotion error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


def cmd_bind_existing_source(args) -> int:
    try:
        from .existing_source import bind
        out = bind(args.name, args.qualification_task, repo=REPO, spec_path=args.spec,
                   reviewed_main_commit=args.reviewed_main_commit, evidence_path=args.evidence_path,
                   dry_run=args.dry_run)
    except (RuntimeError, OSError, ValueError, KeyError, ImportError) as exc:
        print(f"existing-source binding error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


def cmd_publish_target(args) -> int:
    try:
        out = _target_publish.publish(
            args.name,
            repo=REPO,
            spec_path=args.spec,
            dry_run=args.dry_run,
        )
    except (_target_publish.PublishError, OSError, ValueError) as exc:
        print(f"target publication error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


def cmd_recover_promotion_base(args) -> int:
    try:
        paths = _validated_evidence_paths(args.evidence_path)
        out = _promotion.recover_base(args.name, paths, repo=REPO, dry_run=args.dry_run)
    except (_promotion.PromotionError, _lifecycle.LifecycleError, OSError, ValueError) as exc:
        print(f"promotion base recovery error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


def cmd_qualify_target(args) -> int:
    from .target_qualify import qualify
    import subprocess
    try:
        qualify(args.name, repo=REPO, snapshot=Path(args.snapshot).expanduser().resolve(),
                timeout=args.timeout, review_path=args.semantic_review, deadline=args.deadline,
                auxiliary_snapshot=args.auxiliary_snapshot,
                benchmark_review_path=args.benchmark_review, resume_receipt=args.resume_receipt)
    except (_target_publish.PublishError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"target qualification error: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_deliver_target(args) -> int:
    """Compose the existing source/publication/hardware authorities in order."""
    from .target_qualify import qualify
    import subprocess
    try:
        st = _state.load(args.name)
        if st.promotion.get("status") in {"promoted", "existing_source_requalified"}:
            if st.promotion.get("qualification_task") != args.qualification_task:
                raise _promotion.PromotionError("existing promotion binds a different qualification task")
        else:
            _promotion.promote(args.name, args.qualification_task, repo=REPO)
        _target_publish.publish(args.name, repo=REPO, spec_path=args.spec)
        qualify(args.name, repo=REPO, snapshot=Path(args.snapshot).expanduser().resolve(),
                timeout=args.timeout, review_path=args.semantic_review, deadline=args.deadline,
                auxiliary_snapshot=args.auxiliary_snapshot,
                benchmark_review_path=args.benchmark_review, resume_receipt=args.resume_receipt)
    except (_promotion.PromotionError, _target_publish.PublishError, OSError,
            ValueError, subprocess.SubprocessError) as exc:
        print(f"target delivery error: {exc}", file=sys.stderr)
        return 1
    return 0


def _validated_evidence_paths(values: list[str] | None) -> list[str]:
    """Resolve evidence to existing, repository-contained files."""
    if not values:
        raise ValueError("at least one --evidence-path is required")
    normalized = []
    root = REPO.resolve()
    for raw in values:
        candidate = Path(raw)
        resolved = (
            candidate.resolve()
            if candidate.is_absolute()
            else (root / candidate).resolve()
        )
        try:
            relative = resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"evidence must live inside the repository: {raw}"
            ) from exc
        if not resolved.is_file():
            raise ValueError(f"evidence file does not exist: {relative}")
        normalized.append(str(relative))
    return normalized


def cmd_record_floor(args) -> int:
    try:
        evidence_paths = _validated_evidence_paths(args.evidence_path)
        with _state.campaign_lock(args.name):
            st = _state.load(args.name)
            phase = args.phase or st.current_phase()
            record = st.record_floor(
                phase,
                status=args.status,
                evidence_paths=evidence_paths,
                note=args.note or "",
                mechanism=args.mechanism or "",
            )
            _state.save(st)
    except (OSError, ValueError) as exc:
        print(f"record-floor error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"phase": phase, **record}, indent=2))
    return 0


def cmd_set_direction(args) -> int:
    try:
        evidence_paths = (
            _validated_evidence_paths(args.evidence_path)
            if args.evidence_path
            else []
        )
        with _state.campaign_lock(args.name):
            st = _state.load(args.name)
            if args.status not in _state.ACTIVE_DIRECTION_STATUSES:
                active = [
                    slug
                    for slug, task in st.tasks.items()
                    if task.get("direction_id") == args.id
                    and task.get("status") not in _state.TERMINAL_STATES
                ]
                if active:
                    raise ValueError(
                        f"cannot mark direction {args.status} while its tasks "
                        f"are active: {', '.join(active)}"
                    )
            record = st.set_direction(
                args.id,
                status=args.status,
                reason=args.reason,
                evidence_paths=evidence_paths,
                mechanism=args.mechanism or "",
                reopen_trigger=args.reopen_trigger or "",
                origin=args.origin or "",
                source_refs=args.source_ref or [],
                hypothesis=args.hypothesis or "",
                falsifier=args.falsifier or "",
                headroom_citation=args.headroom_citation or "",
                evaluated_against_commit=args.evaluated_against_commit or "",
                reason_code=args.reason_code or "",
                dependencies=([] if args.clear_dependencies else args.depends_on),
                subsumed_by=args.subsumed_by or "",
            )
            _state.save(st)
    except (OSError, ValueError) as exc:
        print(f"set-direction error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"id": args.id, **record}, indent=2))
    return 0


def cmd_sync_memory(args) -> int:
    try:
        with _state.campaign_lock(args.name):
            st = _state.load(args.name)
            result = _direction_inventory.sync(st)
            _state.save(st)
    except (OSError, ValueError) as exc:
        print(f"sync-memory error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


def cmd_triage_memory(args) -> int:
    """Conservatively pre-classify unambiguously mismatched unassessed recipes."""
    try:
        with _state.campaign_lock(args.name):
            st = _state.load(args.name)
            _direction_inventory.sync(st, repo_root=REPO)
            result = _direction_inventory.triage_unassessed(
                st,
                backend=args.backend,
                modality=args.modality,
                dry_run=args.dry_run,
                repo_root=REPO,
            )
            if not args.dry_run:
                _state.save(st)
                if result["triaged_count"] > 0:
                    ev = _events.make_event(
                        type="memory_classified",
                        slug="-",
                        summary=(
                            f"triage-memory auto-closed {result['triaged_count']} "
                            f"target-mismatched recipes (backend={args.backend}"
                            + (f", modality={args.modality}" if args.modality else "")
                            + f"); {result['remaining_unassessed_count']} remain for review"
                        ),
                        artifacts=["recipes/INDEX.md"],
                    )
                    _events.append(args.name, ev)
    except (OSError, ValueError) as exc:
        print(f"triage-memory error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


def cmd_classify_memory(args) -> int:
    try:
        evidence_paths = _validated_evidence_paths(args.evidence_path)
        with _state.campaign_lock(args.name):
            st = _state.load(args.name)
            record = _direction_inventory.classify(
                st,
                args.id,
                status=args.status,
                reason_code=args.reason_code,
                reason=args.reason,
                evidence_paths=evidence_paths,
                direction_id=args.direction_id or "",
                subsumed_by=args.subsumed_by or "",
            )
            _state.save(st)
            event = _events.make_event(
                type="memory_classified",
                slug="-",
                summary=(
                    f"recipe {args.id} -> {record['status']}: "
                    f"{record['reason']}"
                ),
                artifacts=evidence_paths,
            )
            _events.append(args.name, event)
    except (OSError, ValueError) as exc:
        print(f"classify-memory error: {exc}", file=sys.stderr)
        return 1
    _notify.notify_event(args.name, event)
    print(json.dumps({"id": args.id, **record}, indent=2))
    return 0


def cmd_close_frontier(args) -> int:
    try:
        evidence_paths = _validated_evidence_paths(args.evidence_path)
        with _state.campaign_lock(args.name):
            st = _state.load(args.name)
            # Re-snapshot at closure so a newly added, changed, or removed
            # recipe cannot be omitted through a stale inventory.
            _direction_inventory.sync(st)
            certificate = _coverage.close_frontier(
                st,
                summary=args.summary,
                evidence_paths=evidence_paths,
            )
            completed = _coverage.mark_complete_if_covered(st)
            _state.save(st)
            event = _events.make_event(
                type="campaign_complete" if completed else "frontier_closed",
                slug="-",
                summary=(
                    f"frontier closed at manifest "
                    f"{certificate['manifest_sha256'][:12]}; "
                    f"status={st.status}"
                ),
                artifacts=evidence_paths,
            )
            _events.append(args.name, event)
    except (OSError, ValueError) as exc:
        print(f"close-frontier error: {exc}", file=sys.stderr)
        return 1
    _notify.notify_event(args.name, event)
    print(
        json.dumps(
            {"status": st.status, "frontier_closure": certificate},
            indent=2,
        )
    )
    return 0


def cmd_resume_replan(args) -> int:
    reason = args.reason.strip()
    if not reason:
        print("resume-replan requires a non-empty --reason", file=sys.stderr)
        return 1
    try:
        evidence_paths = _validated_evidence_paths(args.evidence_path)
    except (OSError, ValueError) as exc:
        print(f"resume-replan error: {exc}", file=sys.stderr)
        return 1
    with _state.campaign_lock(args.name):
        st = _state.load(args.name)
        if st.status != "replan_required":
            print(
                f"resume-replan requires status=replan_required "
                f"(got {st.status!r})",
                file=sys.stderr,
            )
            return 1
        st.counters["consecutive_stops"] = 0
        st.status = "running"
        st.invalidate_frontier()
        _state.save(st)
        event = _events.make_event(
            type="owner_reopen",
            slug="-",
            summary=f"manager replan acknowledged: {reason}",
            artifacts=evidence_paths,
        )
        _events.append(args.name, event)
    _notify.notify_event(args.name, event)
    print(f"resumed campaign '{args.name}' after evidence-backed replan")
    return 0


def cmd_migrate_direction_policy(args) -> int:
    """Explicitly migrate a quiescent legacy campaign to coverage policy v1."""
    reason = args.reason.strip()
    if not reason:
        print(
            "migrate-direction-policy requires a non-empty --reason",
            file=sys.stderr,
        )
        return 1
    try:
        evidence_paths = _validated_evidence_paths(args.evidence_path)
        with _state.campaign_lock(args.name):
            st = _state.load(args.name)
            if st.direction_policy_version >= 1:
                raise ValueError("campaign already uses direction policy v1")
            if st.running_tasks():
                raise ValueError("migration requires no active tasks")

            prior_status = st.status
            st.direction_policy_version = 1
            for record in st.directions.values():
                record.setdefault("origin", "legacy_manual")
                record.setdefault("history", [])
                if record.get("status") in {"done", "abandoned"}:
                    record["history"].append(
                        {
                            key: value
                            for key, value in record.items()
                            if key != "history"
                        }
                    )
                    record["status"] = "unassessed"
                    record["reason_code"] = None
                    record["reason"] = (
                        "legacy terminal disposition requires v1 evidence/code "
                        "backfill"
                    )
                    record["updated_utc"] = _state.utcnow()
            if prior_status == "done":
                st.status = "stopped_incomplete"
            _direction_inventory.sync(st)
            st.invalidate_frontier()
            _state.save(st)
            event = _events.make_event(
                type="direction_policy_migrated",
                slug="-",
                summary=(
                    f"direction policy v0 -> v1; status "
                    f"{prior_status} -> {st.status}; reason: {reason}"
                ),
                artifacts=evidence_paths,
            )
            _events.append(args.name, event)
    except (OSError, ValueError) as exc:
        print(f"migrate-direction-policy error: {exc}", file=sys.stderr)
        return 1
    _notify.notify_event(args.name, event)
    print(
        f"migrated campaign '{args.name}' to direction policy v1; "
        f"status={st.status}"
    )
    return 0


def cmd_advance_phase(args) -> int:
    with _state.campaign_lock(args.name):
        st = _state.load(args.name)
        if st.running_tasks():
            print("cannot advance phase while tasks are active", file=sys.stderr)
            return 1
        if st.phase_index + 1 >= len(st.phases):
            print("campaign is already at its final phase", file=sys.stderr)
            return 1
        current = st.current_phase()
        floor_record = st.floor_progress.get(current, {})
        if floor_record.get("status") not in {"complete", "skipped"}:
            print(
                f"cannot advance phase: {current!r} lacks a record-floor "
                "complete/measured-skip evidence record",
                file=sys.stderr,
            )
            return 1
        try:
            _validated_evidence_paths(floor_record.get("evidence_paths"))
        except ValueError as exc:
            print(
                f"cannot advance phase: floor evidence is stale: {exc}",
                file=sys.stderr,
            )
            return 1
        st.phase_index += 1
        _state.save(st)
        print(f"advanced to phase {st.phase_index}: {st.phases[st.phase_index]}")
    return 0


def cmd_resync_integration_head(args) -> int:
    """Forward-only resync of state.integration_head to the live integration branch tip."""
    reason = args.reason.strip()
    if not reason:
        print("resync-integration-head requires a non-empty --reason", file=sys.stderr)
        return 1
    with _state.campaign_lock(args.name):
        st = _state.load(args.name)
        if st.running_tasks():
            print("resync-integration-head requires no active tasks", file=sys.stderr)
            return 1
        repo = _state.REPO
        ref = f"refs/heads/{st.integration_branch}"
        tip, err = _commit_pin.resolve_commit(repo, ref)
        if tip is None:
            print(f"cannot resolve {ref}: {err}", file=sys.stderr)
            return 1
        before = st.integration_head
        if before == tip:
            print(json.dumps({"campaign": args.name, "integration_head": tip, "changed": False}))
            return 0
        if before:
            import subprocess as _sp
            chk = _sp.run(
                ["git", "merge-base", "--is-ancestor", before, tip],
                cwd=repo, capture_output=True, text=True, check=False,
            )
            if chk.returncode != 0:
                print(
                    f"refusing non-fast-forward resync: {before[:12]} is not an ancestor of {tip[:12]}",
                    file=sys.stderr,
                )
                return 1
        st.integration_head = tip
        _state.save(st)
    ev = _events.make_event(
        type="integration_head_resynced",
        slug="-",
        verdict="UNKNOWN",
        summary=f"integration_head {before[:12]} -> {tip[:12]} ({st.integration_branch}): {reason[:200]}",
    )
    _events.append(args.name, ev)
    print(json.dumps({"campaign": args.name, "before": before, "after": tip, "changed": True}))
    return 0


def cmd_owner_reopen(args) -> int:
    """Reopen a falsely terminal campaign after an explicit owner correction.

    This is deliberately stricter than editing ``campaign_state.json``:
    terminal state, quiescence, corrected counters, and every immediate stop
    threshold are checked under the campaign lock, then an append-only audit
    event records the correction.
    """
    reason = args.reason.strip()
    if not reason:
        print("owner-reopen requires a non-empty --reason", file=sys.stderr)
        return 1

    with _state.campaign_lock(args.name):
        st = _state.load(args.name)
        if st.status not in _coverage.TERMINAL_CAMPAIGN_STATUSES:
            print(
                "owner-reopen requires a terminal/reviewable status "
                f"(got {st.status!r})",
                file=sys.stderr,
            )
            return 1
        if st.running_tasks():
            print("owner-reopen requires no active tasks", file=sys.stderr)
            return 1

        before = dict(st.counters)
        requested = {
            "wins": args.wins,
            "enables": args.enables,
            "stops": args.stops,
            "consecutive_stops": args.consecutive_stops,
        }
        for key, value in requested.items():
            if value is not None:
                if value < 0:
                    print(f"{key} must be non-negative", file=sys.stderr)
                    return 1
                st.counters[key] = value

        counted = (
            int(st.counters["wins"])
            + int(st.counters["enables"])
            + int(st.counters["stops"])
        )
        if counted > int(st.counters["dispatched"]):
            print(
                "corrected wins+enables+stops cannot exceed dispatched",
                file=sys.stderr,
            )
            return 1

        max_stops = int(st.budget.get("max_consecutive_stops", 3))
        if int(st.counters["consecutive_stops"]) >= max_stops:
            print(
                "corrected consecutive_stops must be below "
                f"max_consecutive_stops={max_stops}",
                file=sys.stderr,
            )
            return 1

        max_tasks = int(st.budget.get("max_tasks", 20))
        if int(st.counters["dispatched"]) >= max_tasks:
            print(
                f"cannot reopen: max_tasks={max_tasks} is already exhausted",
                file=sys.stderr,
            )
            return 1

        created, deadline = st.wall_window()
        max_hours = (deadline - created).total_seconds() / 3600.0
        if _dt.datetime.now(_dt.timezone.utc) >= deadline:
            print(
                f"cannot reopen: max_wall_hours={max_hours:g} is already exhausted",
                file=sys.stderr,
            )
            return 1

        st.status = "running"
        st.invalidate_frontier()
        _state.save(st)
        event = _events.make_event(
            type="owner_reopen",
            slug="-",
            verdict="UNKNOWN",
            summary=(
                f"owner correction: counters {before} -> {st.counters}; "
                f"reason: {reason}"
            ),
        )
        _events.append(args.name, event)

    _notify.notify_event(args.name, event)
    print(
        f"reopened campaign '{args.name}': "
        f"consecutive_stops={st.counters['consecutive_stops']}"
    )
    return 0


def cmd_advise(args) -> int:
    """Emit a read-only CONTINUE / PIVOT / DIAGNOSE / STOP advisory brief."""
    headroom_path = Path(args.headroom) if args.headroom else None
    if headroom_path is not None and not headroom_path.is_absolute():
        headroom_path = REPO / headroom_path
    prev_campaigns_dir = _state.CAMPAIGNS_DIR
    try:
        if args.campaigns_dir:
            _state.CAMPAIGNS_DIR = Path(args.campaigns_dir).resolve()
        report = _advisory.analyze_campaign(
            args.name,
            headroom_path=headroom_path,
            noise_floor_pct=args.noise_floor_pct,
            roi_floor_pct=args.roi_floor_pct,
            saturation_pct=args.saturation_pct,
            window=args.window,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"advise error: {exc}", file=sys.stderr)
        return 1
    finally:
        _state.CAMPAIGNS_DIR = prev_campaigns_dir
    if args.json:
        text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    else:
        text = _advisory.render_markdown(report, lang=args.lang)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


def cmd_stop_early(args) -> int:
    """End a quiescent campaign before its wall when no further dispatch is planned.

    Records ``stopped_incomplete`` exactly as a wall stop would: clocks,
    counters, directions and the frontier stay as recorded, so open directions
    remain open for a continuation. It neither closes the frontier nor
    qualifies or promotes anything.
    """
    reason = args.reason.strip()
    raw = Path(args.evidence_path)
    root = REPO.resolve()
    evidence = (root / raw).resolve()
    if not reason or raw.is_absolute() or not evidence.is_relative_to(root) or not evidence.is_file():
        print("stop-early requires a reason and an existing repo-relative evidence file", file=sys.stderr)
        return 1
    with _state.campaign_lock(args.name):
        st = _state.load(args.name)
        if st.status not in {"running", "replan_required"}:
            print(f"stop-early requires an active campaign (got {st.status!r})", file=sys.stderr)
            return 1
        unsettled = sorted(
            slug for slug, task in st.tasks.items()
            if task.get("status") not in _state.TERMINAL_STATES
            or (task.get("merge") or {}).get("archived") is not True
        )
        if st.running_tasks() or unsettled:
            print(
                "stop-early requires every task terminal and archived: "
                + ", ".join(unsettled or sorted(st.running_tasks())),
                file=sys.stderr,
            )
            return 1
        remaining_h = max(0.0, (st.wall_window()[1] - _dt.datetime.now(_dt.timezone.utc)).total_seconds() / 3600)
        st.status = "stopped_incomplete"
        _state.save(st)
        event = _events.make_event(
            type="stopped",
            slug="-",
            verdict="UNKNOWN",
            summary=(
                f"early stop with {remaining_h:.2f} h of wall unused: {reason}; "
                "clock, counters and direction coverage preserved"
            ),
            artifacts=[str(evidence.relative_to(root))],
        )
        _events.append(args.name, event)
    _notify.notify_event(args.name, event)
    print(f"stopped campaign '{args.name}' early (stopped_incomplete, {remaining_h:.2f} h unused)")
    return 0


def cmd_owner_escalate(args) -> int:
    """Evidence-close a quiescent campaign blocked by trusted infrastructure."""
    reason = args.reason.strip()
    raw = Path(args.evidence_path)
    root = REPO.resolve()
    evidence = (root / raw).resolve()
    if not reason or raw.is_absolute() or not evidence.is_relative_to(root) or not evidence.is_file():
        print("owner-escalate requires a reason and an existing repo-relative evidence file", file=sys.stderr)
        return 1
    with _state.campaign_lock(args.name):
        st = _state.load(args.name)
        if st.status not in {"running", "replan_required"}:
            print(f"owner-escalate requires an active campaign (got {st.status!r})", file=sys.stderr)
            return 1
        if st.running_tasks():
            print("owner-escalate requires no active tasks", file=sys.stderr)
            return 1
        st.status = "escalated"
        st.invalidate_frontier()
        _state.save(st)
        event = _events.make_event(
            type="escalated",
            slug="-",
            verdict="UNKNOWN",
            summary=f"owner escalation: {reason}",
            artifacts=[str(evidence.relative_to(root))],
        )
        _events.append(args.name, event)
    _notify.notify_event(args.name, event)
    print(f"escalated campaign '{args.name}' with evidence {args.evidence_path}")
    return 0


def _positive_hours(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("hours must be finite and positive")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="orchestrate.campaign.cli")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("init", help="create a campaign")
    pi.add_argument("--name", required=True)
    pi.add_argument("--objective", required=True)
    pi.add_argument("--floor", default="docs/OPTIMIZATION-FLOOR-checklist.md")
    pi.add_argument("--max-parallel-workers", dest="max_parallel_workers", type=int)
    pi.add_argument("--max-tasks", dest="max_tasks", type=int)
    pi.add_argument("--max-wall-hours", dest="max_wall_hours", type=float)
    pi.add_argument("--worker-timeout-hours", type=_positive_hours,
                    help="Supervisor hard wall limit per worker awaiting a valid terminal report (default: 8)")
    pi.add_argument("--min-e2e-gain", dest="min_e2e_gain", type=float)
    pi.add_argument("--max-consecutive-stops", dest="max_consecutive_stops", type=int)
    pi.add_argument("--no-auto-merge", action="store_true")
    pi.add_argument(
        "--phase-profile",
        choices=sorted(_state.PHASE_PROFILES),
        default="default",
        help="phase list profile: default (Stages 0-6) or serving (Stage-8 post-migration)",
    )
    pi.add_argument("--external-target-engine", default=None, help="downstream serving engine name (e.g. apxinf)")
    pi.add_argument("--external-target-repo", default=None, help="path to downstream serving-engine git worktree")
    pi.add_argument("--external-target-branch", default=None, help="branch inside the external target repo")
    pi.add_argument("--external-source-commit", default=None, help="frozen EngineTailor source commit being migrated")
    pi.add_argument(
        "--external-worktree-isolation",
        choices=["auto", "always", "never"],
        default="auto",
        help="isolate external target repo per task worktree: auto (when max_parallel_workers>1), always, or never",
    )
    pi.add_argument(
        "--gpu-sharing",
        choices=list(_state.GPU_SHARING_MODES),
        default=None,
        help="GPU leasing mode: exclusive (default, 1 physical GPU per worker) or lock-queued (N concurrent workers sharing 1 accelerator via ENGINETAILOR_ACCELERATOR_LOCK)",
    )
    pi.add_argument("--port-manifest", default=None, help="JSON manifest of proven mechanisms for Stage-8 batch porting")
    pi.add_argument(
        "--phase-profile",
        choices=sorted(_state.PHASE_PROFILES),
        default="default",
        help="phase list profile: default (Stages 0-6) or serving (Stage-8 post-migration)",
    )
    pi.add_argument(
        "--phase-profile",
        choices=sorted(_state.PHASE_PROFILES),
        default="default",
        help="phase list profile: default (Stages 0-6) or serving (Stage-8 post-migration)",
    )
    pi.add_argument("--external-target-engine", default=None, help="downstream serving engine name (e.g. apxinf)")
    pi.add_argument("--external-target-repo", default=None, help="path to downstream serving-engine git worktree")
    pi.add_argument("--external-target-branch", default=None, help="branch inside the external target repo")
    pi.add_argument("--external-source-commit", default=None, help="frozen EngineTailor source commit being migrated")
    pi.add_argument("--port-manifest", default=None, help="JSON manifest of proven mechanisms for Stage-8 batch porting")
    pi.add_argument(
        "--lifecycle-policy",
        choices=["target", "legacy-main"],
        default="target",
        help=(
            "target (default) pins base -> campaign integration -> strict target; "
            "legacy-main is compatibility-only"
        ),
    )
    pi.add_argument(
        "--target-id",
        default=None,
        help="stable target id; defaults to the campaign name",
    )
    pi.add_argument(
        "--substrate-ref",
        default="base",
        help="minimal substrate ref pinned once at campaign initialization",
    )
    pi.add_argument(
        "--existing-target-ref",
        default=None,
        help="exact trusted-main commit containing a previously qualified target engine",
    )
    pi.add_argument(
        "--integration-branch",
        default=None,
        help="target integration branch; defaults to campaign/<name>",
    )
    pi.add_argument(
        "--integration-worktree",
        default=None,
        help="persistent clean merge worktree; defaults beside the main checkout",
    )
    pi.add_argument(
        "--target-branch",
        default=None,
        help="strict published target branch; defaults to target/<target-id>",
    )
    pi.add_argument(
        "--resume-integration",
        action="store_true",
        help="bind an audited existing integration branch instead of refusing it",
    )
    pi.add_argument(
        "--ecosystem-policy",
        choices=["required", "optional"],
        default="required",
        help="new default requires a generic reviewed intake before dispatch",
    )
    pi.add_argument(
        "--optimization-intake",
        default=None,
        help="repo-relative intake JSON to register during initialization",
    )
    pi.add_argument("--force", action="store_true")
    pi.set_defaults(func=cmd_init)

    pri = sub.add_parser(
        "register-intake",
        help="bind a reviewed generic optimization intake to a campaign",
    )
    pri.add_argument("--name", required=True)
    pri.add_argument("--path", required=True)
    pri.add_argument("--sha256", default=None)
    pri.add_argument("--replace", action="store_true")
    pri.set_defaults(func=cmd_register_intake)

    ps = sub.add_parser("status", help="print campaign state + events")
    ps.add_argument("--name", required=True)
    status_format = ps.add_mutually_exclusive_group()
    status_format.add_argument("--json", action="store_true")
    status_format.add_argument(
        "--manager-json",
        action="store_true",
        help="print the compact deterministic manager read model",
    )
    ps.add_argument("--events", type=int, default=5)
    ps.set_defaults(func=cmd_status)

    pa_adv = sub.add_parser(
        "advise",
        help="read-only CONTINUE / PIVOT / DIAGNOSE / STOP advisory brief from state, ROI and headroom",
    )
    pa_adv.add_argument("--name", required=True)
    pa_adv.add_argument(
        "--campaigns-dir",
        default=None,
        help="optional read-only override for campaigns directory",
    )
    pa_adv.add_argument(
        "--headroom",
        default=None,
        help="optional headroom_ledger.json or headroom report JSON path",
    )
    pa_adv.add_argument(
        "--noise-floor-pct",
        type=float,
        default=None,
        help="calibrated A/A noise floor in percent (e.g. 0.5)",
    )
    pa_adv.add_argument(
        "--roi-floor-pct",
        type=float,
        default=3.0,
        help="minimum actionable e2e gain percent before flagging diminishing returns (default 3.0)",
    )
    pa_adv.add_argument(
        "--saturation-pct",
        type=float,
        default=85.0,
        help="attainable-roofline percentage considered near hardware saturation (default 85.0)",
    )
    pa_adv.add_argument(
        "--window",
        type=int,
        default=5,
        help="sliding window of recent terminal tasks for marginal ROI (default 5)",
    )
    pa_adv.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    pa_adv.add_argument("--lang", choices=["zh", "en"], default="zh", help="Markdown output language")
    pa_adv.add_argument("--out", default=None, help="optional file path to write the brief")
    pa_adv.set_defaults(func=cmd_advise)

    for command, review in (("record-experiment-plan", False),
                            ("record-experiment-review", True)):
        parser = sub.add_parser(command, help="record immutable advisory experiment evidence")
        parser.add_argument("--name", required=True)
        parser.add_argument("--path", required=True, help="JSON document; see docs/AGENT-OPTIMIZATION.md")
        parser.set_defaults(func=cmd_record_experiment, review=review)
    pef = sub.add_parser("experiment-feedback", help="read attributed experiment outcomes; never launches work")
    pef.add_argument("--name", required=True)
    pef.set_defaults(func=cmd_experiment_feedback)

    pre = sub.add_parser(
        "rebuild-events",
        help="repair derived events.jsonl from canonical events/<id>.json",
    )
    pre.add_argument("--name", required=True)
    pre.set_defaults(func=cmd_rebuild_events)

    pd = sub.add_parser("dispatch", help="spawn a worker (wraps spawn.sh)")
    pd.add_argument("--name", required=True)
    pd.add_argument("--slug", required=True)
    pd.add_argument("--task", default=None, help="task source .md (default: campaigns/<name>/tasks/<slug>.md or tasks/<slug>.md)")
    pd.add_argument("--gpu", type=int, default=None, help="preferred GPU index")
    pd.add_argument(
        "--worker",
        default=None,
        choices=["claude", "codex", "agy"],
        help="worker backend (default: $ENGINETAILOR_CAMPAIGN_WORKER or codex)",
    )
    pd.add_argument(
        "--model",
        default=None,
        help="worker model (default: $ENGINETAILOR_CAMPAIGN_WORKER_MODEL, else family default)",
    )
    pd.add_argument(
        "--effort",
        default=None,
        help="reasoning effort (default: $ENGINETAILOR_CAMPAIGN_WORKER_EFFORT; codex=ultra, claude=xhigh)",
    )
    pd.add_argument(
        "--member",
        default=None,
        help="agent-pool member to bind for this worker (default: the worker role)",
    )
    pd.add_argument("--dry-run", action="store_true")
    pd.set_defaults(func=cmd_dispatch)

    pdm = sub.add_parser(
        "dispatch-many",
        help="atomically reserve and concurrently spawn multiple workers",
    )
    pdm.add_argument("--name", required=True)
    pdm.add_argument(
        "--slug",
        action="append",
        required=True,
        help=(
            "task slug; repeat once per worker. Task source defaults to "
            "campaigns/<name>/tasks/<slug>.md or tasks/<slug>.md"
        ),
    )
    pdm.add_argument(
        "--worker",
        default=None,
        choices=["claude", "codex", "agy"],
        help="worker backend shared by this batch",
    )
    pdm.add_argument(
        "--model",
        default=None,
        help="worker model shared by this batch",
    )
    pdm.add_argument(
        "--effort",
        default=None,
        help="reasoning effort shared by this batch",
    )
    pdm.add_argument(
        "--member",
        action="append",
        default=None,
        metavar="[SLUG=]NAME",
        help="agent-pool member for the batch, or for one slug; repeat per slug",
    )
    pdm.add_argument("--dry-run", action="store_true")
    pdm.set_defaults(func=cmd_dispatch_many)

    pc = sub.add_parser("collect", help="RESULT.md -> compact summary")
    pc.add_argument("--name", default=None)
    pc.add_argument("--slug", default=None)
    pc.add_argument("--path", default=None, help="explicit RESULT.md path")
    pc.set_defaults(func=cmd_collect)

    psu = sub.add_parser("supervisor", help="run the poll loop")
    psu.add_argument("--name", required=True)
    psu.add_argument("--interval", type=float, default=20.0)
    psu.add_argument("--once", action="store_true", help="single tick then exit")
    psu.add_argument("--max-ticks", type=int, default=None)
    psu.set_defaults(func=cmd_supervisor)

    pn = sub.add_parser("notify", help="inject a line into the manager tmux")
    pn.add_argument("--name", required=True)
    pn.add_argument("--message", required=True)
    pn.set_defaults(func=cmd_notify)

    pse = sub.add_parser("stop-early", help="end a quiescent campaign before its wall as stopped_incomplete")
    pse.add_argument("--name", required=True)
    pse.add_argument("--reason", required=True)
    pse.add_argument("--evidence-path", required=True)
    pse.set_defaults(func=cmd_stop_early)

    poe = sub.add_parser("owner-escalate", help="terminally escalate a quiescent infrastructure blocker")
    poe.add_argument("--name", required=True)
    poe.add_argument("--reason", required=True)
    poe.add_argument("--evidence-path", required=True)
    poe.set_defaults(func=cmd_owner_escalate)

    prv = sub.add_parser("reverify", help="bounded independent verification of a retained escalated task")
    prv.add_argument("--name", required=True)
    prv.add_argument("--slug", required=True)
    prv.add_argument("--wall-minutes", type=int, required=True)
    prv.add_argument("--reason", required=True)
    prv.set_defaults(func=cmd_reverify)

    pm = sub.add_parser("merge", help="apply auto-merge policy for one task")
    pm.add_argument("--name", required=True)
    pm.add_argument("--slug", required=True)
    pm.add_argument("--dry-run", action="store_true")
    pm.add_argument("--assume-red", action="store_true", help="treat verify as RED (test)")
    pm.set_defaults(func=cmd_merge)

    pct = sub.add_parser(
        "cleanup-task",
        help="safely remove one archived task worktree and local branch",
    )
    pct.add_argument("--name", required=True)
    pct.add_argument("--slug", required=True)
    pct.set_defaults(func=cmd_cleanup_task)

    ppt = sub.add_parser(
        "promote-target",
        help="promote a final-qualified campaign integration tip to main",
    )
    ppt.add_argument("--name", required=True)
    ppt.add_argument("--qualification-task", required=True)
    ppt.add_argument("--dry-run", action="store_true")
    ppt.add_argument(
        "--no-refresh-base",
        action="store_true",
        help="owner-recovery only: leave the minimal substrate refresh pending",
    )
    ppt.set_defaults(func=cmd_promote_target)

    pbs = sub.add_parser("bind-existing-source",
        help="bind fresh final qualification of an unchanged existing target without applying source")
    pbs.add_argument("--name", required=True)
    pbs.add_argument("--qualification-task", required=True)
    pbs.add_argument("--spec", required=True)
    pbs.add_argument("--reviewed-main-commit", required=True)
    pbs.add_argument("--evidence-path", required=True)
    pbs.add_argument("--dry-run", action="store_true")
    pbs.set_defaults(func=cmd_bind_existing_source)

    pbr = sub.add_parser("recover-promotion-base",
        help="finish an already-promoted target's failed base refresh after committed inventory review")
    pbr.add_argument("--name", required=True)
    pbr.add_argument("--evidence-path", action="append", required=True)
    pbr.add_argument("--dry-run", action="store_true")
    pbr.set_defaults(func=cmd_recover_promotion_base)

    pbw = sub.add_parser("bind-original-window",
        help="bind a committed earlier owner clock without extending or reseeding a projection or existing-target campaign")
    pbw.add_argument("--name", required=True)
    pbw.add_argument("--spec", required=True)
    pbw.add_argument("--dry-run", action="store_true")
    pbw.set_defaults(func=cmd_bind_original_window)

    pfs = sub.add_parser("finalize-source-search",
        help="stop at a committed owner source cutoff after exact-tip qualification")
    pfs.add_argument("--name", required=True)
    pfs.add_argument("--qualification-task", required=True)
    pfs.add_argument("--evidence-path", action="append", required=True)
    pfs.add_argument("--reserve-spec", help="committed additive earlier delivery reserve; original owner clocks remain unchanged")
    pfs.add_argument("--dry-run", action="store_true")
    pfs.set_defaults(func=cmd_finalize_source_search)

    ppb = sub.add_parser(
        "publish-target",
        help="build and atomically update the strict orphan target source branch",
    )
    ppb.add_argument("--name", required=True)
    ppb.add_argument(
        "--spec",
        default=None,
        help=(
            "schema-v3 target delivery spec; defaults to the previous strict "
            "target branch's target-spec.json"
        ),
    )
    ppb.add_argument("--dry-run", action="store_true")
    ppb.set_defaults(func=cmd_publish_target)

    pqt = sub.add_parser("qualify-target", help="test the exact published target and register its hardware qualification note")
    pqt.add_argument("--name", required=True)
    pqt.add_argument("--snapshot", required=True)
    pqt.add_argument("--auxiliary-snapshot", "--draft-snapshot", dest="auxiliary_snapshot")
    pqt.add_argument("--benchmark-review", help="full output review bound to joint benchmark records")
    pqt.add_argument("--resume-receipt", help="exact-target staged receipt awaiting semantic or benchmark review")
    pqt.add_argument("--timeout", type=int, default=1800, help="per-command wall timeout in seconds")
    pqt.add_argument("--deadline", help="absolute timestamp with timezone; bounds all commands and cleanup")
    pqt.add_argument("--semantic-review", help="agent full-answer review; version2 requires every advertised mode")
    pqt.set_defaults(func=cmd_qualify_target)

    pdt = sub.add_parser("deliver-target", help="promote qualified source, publish, then qualify the public target")
    pdt.add_argument("--name", required=True)
    pdt.add_argument("--qualification-task", required=True)
    pdt.add_argument("--spec", required=True)
    pdt.add_argument("--snapshot", required=True)
    pdt.add_argument("--timeout", type=int, default=1800)
    pdt.add_argument("--deadline", help="absolute timestamp with timezone; bounds all commands and cleanup")
    pdt.add_argument("--semantic-review")
    pdt.add_argument("--auxiliary-snapshot", "--draft-snapshot", dest="auxiliary_snapshot")
    pdt.add_argument("--benchmark-review")
    pdt.add_argument("--resume-receipt")
    pdt.set_defaults(func=cmd_deliver_target)

    prf = sub.add_parser(
        "record-floor",
        help="record measured complete/skip evidence for a floor phase",
    )
    prf.add_argument("--name", required=True)
    prf.add_argument(
        "--phase",
        default=None,
        help="phase name (default: current; future phases are rejected)",
    )
    prf.add_argument("--status", required=True, choices=["complete", "skipped"])
    prf.add_argument(
        "--evidence-path",
        action="append",
        required=True,
        help="existing repo-relative evidence file; repeat as needed",
    )
    prf.add_argument("--note", default="")
    prf.add_argument(
        "--mechanism",
        default="",
        help="required for skipped: concrete incompatibility mechanism",
    )
    prf.set_defaults(func=cmd_record_floor)

    psd = sub.add_parser(
        "set-direction",
        help="register or disposition an experience/autonomous direction",
    )
    psd.add_argument("--name", required=True)
    psd.add_argument("--id", required=True)
    psd.add_argument(
        "--status",
        required=True,
        choices=sorted(_state.DIRECTION_STATUSES),
    )
    psd.add_argument("--reason", required=True)
    psd.add_argument(
        "--origin",
        choices=sorted(_state.DIRECTION_ORIGINS),
        default="",
        help="required for every new v1 direction",
    )
    psd.add_argument(
        "--reason-code",
        choices=sorted(_state.DIRECTION_REASON_CODES),
        default="",
        help="structured terminal/skip reason",
    )
    psd.add_argument("--source-ref", action="append")
    psd.add_argument("--hypothesis", default="")
    psd.add_argument("--falsifier", default="")
    psd.add_argument("--headroom-citation", default="")
    psd.add_argument("--evaluated-against-commit", default="")
    dependency_edit = psd.add_mutually_exclusive_group()
    dependency_edit.add_argument("--depends-on", action="append")
    dependency_edit.add_argument(
        "--clear-dependencies",
        action="store_true",
        help="remove every dependency from an existing direction",
    )
    psd.add_argument("--subsumed-by", default="")
    psd.add_argument(
        "--mechanism",
        default="",
        help="required for abandoned: why the direction cannot help here",
    )
    psd.add_argument(
        "--reopen-trigger",
        default="",
        help="required for parked/blocked and reopening parked/blocked/abandoned",
    )
    psd.add_argument(
        "--evidence-path",
        action="append",
        help="existing repo-relative terminal/mechanism/reopen evidence file",
    )
    psd.set_defaults(func=cmd_set_direction)

    psm = sub.add_parser(
        "sync-memory",
        help="snapshot every recipe so none can be silently omitted",
    )
    psm.add_argument("--name", required=True)
    psm.set_defaults(func=cmd_sync_memory)

    ptm = sub.add_parser(
        "triage-memory",
        help="conservatively auto-close backend/modality-mismatched unassessed recipes",
    )
    ptm.add_argument("--name", required=True)
    ptm.add_argument("--backend", required=True, choices=["cuda", "metal"])
    ptm.add_argument("--modality", default=None, choices=["llm", "diffusion", "vla", "audio"])
    ptm.add_argument("--dry-run", action="store_true")
    ptm.set_defaults(func=cmd_triage_memory)

    pcm = sub.add_parser(
        "classify-memory",
        help="classify one snapshotted recipe as relevant/not-applicable/subsumed",
    )
    pcm.add_argument("--name", required=True)
    pcm.add_argument("--id", required=True)
    pcm.add_argument(
        "--status",
        required=True,
        choices=["relevant", "not_applicable", "subsumed"],
    )
    pcm.add_argument(
        "--reason-code",
        required=True,
        choices=sorted(_state.DIRECTION_REASON_CODES),
    )
    pcm.add_argument("--reason", required=True)
    pcm.add_argument("--direction-id", default="")
    pcm.add_argument("--subsumed-by", default="")
    pcm.add_argument(
        "--evidence-path",
        action="append",
        required=True,
    )
    pcm.set_defaults(func=cmd_classify_memory)

    pcf = sub.add_parser(
        "close-frontier",
        help="certify a current fully disposed direction frontier",
    )
    pcf.add_argument("--name", required=True)
    pcf.add_argument("--summary", required=True)
    pcf.add_argument(
        "--evidence-path",
        action="append",
        required=True,
    )
    pcf.set_defaults(func=cmd_close_frontier)

    prr = sub.add_parser(
        "resume-replan",
        help="resume after consecutive STOPs with a documented replan",
    )
    prr.add_argument("--name", required=True)
    prr.add_argument("--reason", required=True)
    prr.add_argument(
        "--evidence-path",
        action="append",
        required=True,
        help="current profile/PLAN artifact supporting the replan",
    )
    prr.set_defaults(func=cmd_resume_replan)

    pmp = sub.add_parser(
        "migrate-direction-policy",
        help="audit and migrate a quiescent legacy campaign to coverage v1",
    )
    pmp.add_argument("--name", required=True)
    pmp.add_argument("--reason", required=True)
    pmp.add_argument(
        "--evidence-path",
        action="append",
        required=True,
        help="PLAN/audit artifact justifying migration",
    )
    pmp.set_defaults(func=cmd_migrate_direction_policy)

    pa = sub.add_parser(
        "advance-phase",
        help="advance only after record-floor evidence and no active tasks",
    )
    pa.add_argument("--name", required=True)
    pa.set_defaults(func=cmd_advance_phase)

    por = sub.add_parser(
        "owner-reopen",
        help="audit and reopen a falsely terminal, quiescent campaign",
    )
    por.add_argument("--name", required=True)
    por.add_argument("--reason", required=True)
    por.add_argument("--wins", type=int)
    por.add_argument("--enables", type=int)
    por.add_argument("--stops", type=int)
    por.add_argument("--consecutive-stops", type=int, required=True)
    por.set_defaults(func=cmd_owner_reopen)

    prih = sub.add_parser(
        "resync-integration-head",
        help="forward-only resync of state.integration_head to refs/heads/<integration_branch>",
    )
    prih.add_argument("--name", required=True)
    prih.add_argument("--reason", required=True)
    prih.set_defaults(func=cmd_resync_integration_head)

    pc = sub.add_parser("continue", help="append a committed owner-authorized stage and qualified continuation seed")
    pc.add_argument("--name", required=True)
    pc.add_argument("--spec", required=True)
    pc.add_argument("--dry-run", action="store_true")
    pc.set_defaults(func=cmd_continue)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
