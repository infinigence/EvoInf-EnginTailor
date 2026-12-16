"""Run campaign commands via python -m orchestrate.campaign.cli.

build_parser binds public names to handlers. See cli_options for their flags.
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import json
import os
import shutil
import sys
import time
from pathlib import Path

from . import advisory as _advisory
from . import cleanup as _cleanup
from . import cli_options as _options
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
    if args.json:
        out = st.to_dict()
        out["coverage"] = _coverage.summarize(st)
        out["ecosystem_status"] = _iteration.ecosystem_status(st, repo_root=REPO)
        out["recent_events"] = recent_events
        out["gpus_free"] = gpus_free
        print(json.dumps(out, indent=2))
        return 0

    from orchestrate.experiment_target import queued_target
    queue_mediated = queued_target(st, repository=REPO) is not None
    assessment = _coverage.assess(st)
    manager = _iteration.manager_view(
        assessment,
        repo_root=REPO,
        gpus_free=gpus_free,
        recent_events=recent_events,
        queue_mediated=queue_mediated,
    )
    if getattr(args, "manager_json", False):
        print(json.dumps(manager, indent=2))
        return 0
    coverage = assessment.summary
    ecosystem_status = manager["ecosystem"]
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


def _qualification_options(args) -> dict:
    return {
        "repo": REPO,
        "snapshot": Path(args.snapshot).expanduser().resolve(),
        "timeout": args.timeout,
        "review_path": args.semantic_review,
        "deadline": args.deadline,
        "auxiliary_snapshot": args.auxiliary_snapshot,
        "benchmark_review_path": args.benchmark_review,
        "resume_receipt": args.resume_receipt,
    }


def cmd_qualify_target(args) -> int:
    from .target_qualify import qualify
    import subprocess
    try:
        qualify(args.name, **_qualification_options(args))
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
        qualify(args.name, **_qualification_options(args))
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="orchestrate.campaign.cli")
    commands = parser.add_subparsers(dest="cmd", required=True)

    def add(name, handler, help_text, options=None, *, require_name=True, **defaults):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--name", required=require_name)
        if options:
            options(command)
        command.set_defaults(func=handler, **defaults)

    # Setup and reporting
    add("init", cmd_init, "create a campaign", _options.init)
    add("register-intake", cmd_register_intake,
        "bind a reviewed generic optimization intake to a campaign", _options.register_intake)
    add("status", cmd_status, "print campaign state + events", _options.status)
    add("advise", cmd_advise,
        "read-only CONTINUE / PIVOT / DIAGNOSE / STOP advisory brief from state, ROI and headroom",
        _options.advise)
    for name, review in (("record-experiment-plan", False), ("record-experiment-review", True)):
        add(name, cmd_record_experiment, "record immutable advisory experiment evidence",
            _options.experiment_record, review=review)
    add("experiment-feedback", cmd_experiment_feedback,
        "read attributed experiment outcomes; never launches work")
    add("rebuild-events", cmd_rebuild_events, "repair derived events.jsonl from canonical events/<id>.json")

    # Workers and task results
    add("dispatch", cmd_dispatch, "spawn a worker (wraps spawn.sh)", _options.dispatch)
    add("dispatch-many", cmd_dispatch_many,
        "atomically reserve and concurrently spawn multiple workers", _options.dispatch_many)
    add("collect", cmd_collect, "RESULT.md -> compact summary", _options.collect, require_name=False)
    add("supervisor", cmd_supervisor, "run the poll loop", _options.supervisor)
    add("notify", cmd_notify, "inject a line into the manager tmux", _options.notify)
    add("stop-early", cmd_stop_early,
        "end a quiescent campaign before its wall as stopped_incomplete", _options.reason_and_evidence)
    add("owner-escalate", cmd_owner_escalate,
        "terminally escalate a quiescent infrastructure blocker", _options.reason_and_evidence)
    add("reverify", cmd_reverify,
        "bounded independent verification of a retained escalated task", _options.reverify)
    add("merge", cmd_merge, "apply auto-merge policy for one task", _options.merge)
    add("cleanup-task", cmd_cleanup_task,
        "safely remove one archived task worktree and local branch", _options.cleanup_task)

    # Source promotion and delivery
    add("promote-target", cmd_promote_target,
        "promote a final-qualified campaign integration tip to main", _options.promote_target)
    add("bind-existing-source", cmd_bind_existing_source,
        "bind fresh final qualification of an unchanged existing target without applying source",
        _options.bind_existing_source)
    add("recover-promotion-base", cmd_recover_promotion_base,
        "finish an already-promoted target's failed base refresh after committed inventory review",
        _options.recover_promotion_base)
    add("bind-original-window", cmd_bind_original_window,
        "bind a committed earlier owner clock without extending or reseeding a projection or existing-target campaign",
        _options.spec_and_dry_run)
    add("finalize-source-search", cmd_finalize_source_search,
        "stop at a committed owner source cutoff after exact-tip qualification",
        _options.finalize_source_search)
    add("publish-target", cmd_publish_target,
        "build and atomically update the strict orphan target source branch", _options.publish_target)
    add("qualify-target", cmd_qualify_target,
        "test the exact published target and register its hardware qualification note",
        _options.qualify_target)
    add("deliver-target", cmd_deliver_target,
        "promote qualified source, publish, then qualify the public target", _options.deliver_target)

    # Coverage and owner decisions
    add("record-floor", cmd_record_floor,
        "record measured complete/skip evidence for a floor phase", _options.record_floor)
    add("set-direction", cmd_set_direction,
        "register or disposition an experience/autonomous direction", _options.set_direction)
    add("sync-memory", cmd_sync_memory, "snapshot every recipe so none can be silently omitted")
    add("triage-memory", cmd_triage_memory,
        "conservatively auto-close backend/modality-mismatched unassessed recipes", _options.triage_memory)
    add("classify-memory", cmd_classify_memory,
        "classify one snapshotted recipe as relevant/not-applicable/subsumed", _options.classify_memory)
    add("close-frontier", cmd_close_frontier,
        "certify a current fully disposed direction frontier", _options.close_frontier)
    add("resume-replan", cmd_resume_replan,
        "resume after consecutive STOPs with a documented replan", _options.resume_replan)
    add("migrate-direction-policy", cmd_migrate_direction_policy,
        "audit and migrate a quiescent legacy campaign to coverage v1", _options.migrate_direction_policy)
    add("advance-phase", cmd_advance_phase, "advance only after record-floor evidence and no active tasks")
    add("owner-reopen", cmd_owner_reopen,
        "audit and reopen a falsely terminal, quiescent campaign", _options.owner_reopen)
    add("resync-integration-head", cmd_resync_integration_head,
        "forward-only resync of state.integration_head to refs/heads/<integration_branch>",
        _options.resync_integration_head)
    add("continue", cmd_continue,
        "append a committed owner-authorized stage and qualified continuation seed",
        _options.spec_and_dry_run)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
