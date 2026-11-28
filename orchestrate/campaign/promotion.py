"""Promote one fully-qualified target campaign tip to ``main``.

Experiment WINs accumulate on the campaign integration branch. Promotion is a
separate authority boundary: it requires a read-only final qualification task
whose independently verified base is exactly the current integration tip.
Only the delta after the pinned substrate or existing target is applied to
``main``; the projection deletions that make ``base`` small can therefore never
replay onto the canonical integration branch.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import lifecycle
from . import merge as _merge
from . import state as _state


class PromotionError(RuntimeError):
    """A target promotion invariant failed."""


_PROMOTABLE_CAMPAIGN_STATES = {"complete", "complete_with_skips", "stopped_incomplete"}


def _git(
    repo: Path,
    *args: str,
    text: bool = True,
    input_data: bytes | str | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        input=input_data,
        capture_output=True,
        text=text,
        check=False,
    )


def _integration_head(state: Any, repo: Path) -> str:
    lifecycle.validate_state(state, repo=repo)
    return lifecycle.resolve_commit(repo, f"refs/heads/{state.integration_branch}")


def _qualification_task(state: Any, slug: str, integration_head: str) -> dict:
    task = state.tasks.get(slug)
    if not isinstance(task, dict):
        raise PromotionError(f"unknown qualification task {slug!r}")
    if task.get("change_class") != "measurement":
        raise PromotionError("final qualification must be a read-only measurement task")
    if task.get("integration_policy") != "archive_only":
        raise PromotionError("final qualification must use integration_policy=archive_only")
    if task.get("base_commit") != integration_head:
        raise PromotionError(
            "qualification task did not start from the current integration tip: "
            f"{str(task.get('base_commit', ''))[:12]} != {integration_head[:12]}"
        )
    verification = task.get("verify")
    if not isinstance(verification, dict) or verification.get("green") is not True:
        raise PromotionError("qualification task lacks independent green verification")
    candidate = task.get("candidate_commit")
    if candidate != integration_head:
        raise PromotionError(
            "final qualification candidate is not the exact integration tip"
        )
    if verification.get("candidate_commit") != candidate:
        raise PromotionError("qualification verification does not bind its candidate")
    result = task.get("result")
    if not isinstance(result, dict) or str(result.get("gate", "")).upper() != "PASS":
        raise PromotionError("qualification task did not record gate PASS")
    merge_record = task.get("merge")
    if (
        not isinstance(merge_record, dict)
        or merge_record.get("archived") is not True
        or merge_record.get("action") != "archive"
    ):
        raise PromotionError("qualification task has no durable archive")
    return task


def _committed_evidence(repo: Path, relative: str, expected: str) -> bytes:
    """Bind a regular evidence file to both main and its retained local bytes."""
    if not isinstance(relative, str):
        raise PromotionError("prior qualification evidence has an invalid path")
    path = Path(relative)
    if (not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected)
            or path.is_absolute() or not path.parts or any(p in {".", ".."} for p in path.parts)):
        raise PromotionError("prior qualification evidence has an invalid binding")
    candidate = repo / path
    if (any(part.is_symlink() for part in [candidate, *candidate.parents] if part != repo.parent)
            or not candidate.is_file() or not candidate.resolve().is_relative_to(repo.resolve())):
        raise PromotionError("prior qualification evidence must be a retained regular repository file")
    entry = _git(repo, "--literal-pathspecs", "ls-tree", "main", "--", relative)
    blob = _git(repo, "show", f"main:{relative}", text=False)
    if (entry.returncode or not entry.stdout.startswith(("100644 blob ", "100755 blob "))
            or blob.returncode or hashlib.sha256(blob.stdout).hexdigest() != expected
            or candidate.read_bytes() != blob.stdout):
        raise PromotionError("prior qualification evidence must be committed unchanged on main: " + relative)
    return blob.stdout


def _qualified_previous_promotion(state: Any, repo: Path, head: str, overlaps: list[str]) -> dict:
    """Recognize only this campaign's unchanged, publicly qualified promotion."""
    prior = state.promotion
    if prior.get("status") != "promoted" or prior.get("publication_status") != "hardware_qualified":
        raise PromotionError("main overlap requires this campaign's prior hardware-qualified promotion")
    promoted = lifecycle.resolve_commit(repo, str(prior.get("main_commit", "")))
    qualified = lifecycle.resolve_commit(repo, str(prior.get("integration_commit", "")))
    main = lifecycle.resolve_commit(repo, "main")
    if (_git(repo, "merge-base", "--is-ancestor", promoted, main).returncode
            or _git(repo, "merge-base", "--is-ancestor", qualified, head).returncode):
        raise PromotionError("prior qualified promotion ancestry no longer holds")
    _qualification_task(state, prior.get("qualification_task", ""), qualified)
    delta = _git(repo, "diff", "--name-only", "--no-renames", state.substrate_commit, qualified, "--")
    applied = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "--no-renames", "-r", promoted)
    parents = _git(repo, "rev-list", "--parents", "-n", "1", promoted)
    paths = delta.stdout.splitlines()
    if (delta.returncode or applied.returncode or parents.returncode or len(parents.stdout.split()) != 2
            or not paths or not applied.stdout.splitlines()
            or not set(applied.stdout.splitlines()).issubset(paths) or not set(overlaps).issubset(paths)):
        raise PromotionError("main overlap is not the recorded qualified source promotion")
    for path in paths:
        entries = [_git(repo, "--literal-pathspecs", "ls-tree", commit, "--", path)
                   for commit in (qualified, promoted, main)]
        if any(e.returncode for e in entries) or len({e.stdout for e in entries}) != 1:
            raise PromotionError("prior qualified promoted source drifted: " + path)
    if prior.get("target_branch") != state.target_branch:
        raise PromotionError("prior qualified target identity changed")
    target = lifecycle.resolve_commit(repo, str(prior.get("target_commit", "")))
    if lifecycle.resolve_commit(repo, state.target_branch) != target:
        raise PromotionError("prior qualified target ref changed")
    note = prior.get("hardware_qualification")
    noted = _git(repo, "notes", "--ref=enginetailor-target-qualification", "show", target)
    try:
        actual_note = json.loads(noted.stdout)
    except (ValueError, TypeError):
        actual_note = None
    if (not isinstance(note, dict) or noted.returncode or actual_note != note
            or note.get("status") != "hardware_qualified" or note.get("source_commit") != promoted
            or note.get("target_commit") != target):
        raise PromotionError("prior qualified promotion lacks its exact public Git note")
    raw = _committed_evidence(repo, note.get("receipt", ""), note.get("receipt_sha256", ""))
    try:
        receipt = json.loads(raw)
    except ValueError as exc:
        raise PromotionError("prior public qualification receipt is invalid") from exc
    commands, artifacts = receipt.get("commands"), receipt.get("artifacts")
    if (receipt.get("schema") != "enginetailor.target_delivery_qualification.v1"
            or receipt.get("status") != "PASS" or receipt.get("source_commit") != promoted
            or receipt.get("target_commit") != target or receipt.get("target_branch") != state.target_branch
            or not isinstance(commands, dict) or not commands
            or any(not isinstance(c, dict) or c.get("returncode") != 0 for c in commands.values())
            or not isinstance(artifacts, dict) or not artifacts):
        raise PromotionError("prior public qualification receipt is not complete green evidence")
    if not {"check", "gate", "control", "infer", "bench"}.issubset(
            key.rsplit("/", 1)[-1] for key in commands):
        raise PromotionError("prior public qualification receipt lacks complete public actions")
    if note.get("modes") != receipt.get("modes"):
        raise PromotionError("prior public qualification mode scope changed")
    folder = Path(note["receipt"]).parent
    for relative, expected in artifacts.items():
        _committed_evidence(repo, (folder / relative).as_posix(), expected)
    return {"main_commit": promoted, "integration_commit": qualified, "target_commit": target,
            "qualification_task": prior["qualification_task"], "receipt": note["receipt"],
            "receipt_sha256": note["receipt_sha256"], "checked_source_paths": paths,
            "checked_main_commit": main}


def validate(state: Any, qualification_slug: str, *, repo: Path) -> dict[str, Any]:
    """Return the immutable promotion plan after checking every authority edge."""

    if state.lifecycle_policy_version < 1:
        raise PromotionError("legacy main-based campaigns cannot use target promotion")
    if state.status not in _PROMOTABLE_CAMPAIGN_STATES:
        raise PromotionError(
            "campaign must be terminal before promotion "
            f"(got {state.status!r})"
        )
    if state.running_tasks():
        raise PromotionError("campaign still has active tasks")
    target = state.target_identity
    missing = [key for key in ("id", "model", "hardware", "workload") if not target.get(key)]
    if missing:
        raise PromotionError("campaign target identity is incomplete: " + ", ".join(missing))
    head = _integration_head(state, repo)
    _qualification_task(state, qualification_slug, head)
    ancestry = _git(
        repo,
        "merge-base",
        "--is-ancestor",
        state.substrate_commit,
        head,
    )
    if ancestry.returncode != 0:
        raise PromotionError("integration tip no longer descends from pinned substrate")
    changed = _git(
        repo,
        "diff",
        "--name-only",
        "--no-renames",
        f"{state.substrate_commit}..{head}",
        "--",
    )
    if changed.returncode != 0:
        raise PromotionError("cannot enumerate target source delta")
    paths = [line for line in changed.stdout.splitlines() if line]
    blocked = [
        path
        for path in paths
        if path == "runs"
        or path.startswith("runs/")
        or path == "campaigns"
        or path.startswith("campaigns/")
        or path in {"RESULT.md", "EXPERIENCE.md"}
        or path.startswith("evidence/")
    ]
    if blocked:
        raise PromotionError(
            "integration lane contains control/evidence paths: " + ", ".join(blocked[:8])
        )
    if str(getattr(state, "substrate_kind", "projection")) in {"existing_target", "qualified_continuation"}:
        # _integration_head validated this exact seed's reachability from main.
        # Existing targets already contain main source, not projection deletions.
        origin = state.substrate_commit
    else:
        receipt = lifecycle.verify_substrate(repo, state.substrate_commit)
        origin = str(receipt["source_commit"])
    main_changes = _git(
        repo,
        "diff",
        "--name-only",
        "--no-renames",
        f"{origin}..main",
        "--",
    )
    if main_changes.returncode != 0:
        raise PromotionError("cannot inspect committed main drift since substrate build")
    drifted = [line for line in main_changes.stdout.splitlines() if line]
    overlaps = sorted(
        path
        for path in drifted
        if any(_merge._paths_overlap(path, target_path) for target_path in paths)
    )
    previous = None
    if overlaps and state.promotion:
        previous = _qualified_previous_promotion(state, repo, head, overlaps)
    elif overlaps:
        raise PromotionError(
            "main changed qualified target paths after substrate creation; "
            "rebase and requalify: "
            + ", ".join(overlaps[:8])
        )
    return {
        "search_outcome": state.status,
        "target_id": target["id"],
        "substrate_commit": state.substrate_commit,
        "substrate_source_commit": origin,
        "integration_branch": state.integration_branch,
        "integration_commit": head,
        "target_branch": state.target_branch,
        "qualification_task": qualification_slug,
        "changed_paths": paths,
        **({"qualified_previous_promotion": previous,
            "delta_base_commit": previous["integration_commit"]} if previous else {}),
    }


def _apply_delta(repo: Path, plan: dict[str, Any], campaign: str) -> str:
    changed_paths = list(plan["changed_paths"])
    if not changed_paths:
        raise PromotionError("qualified campaign has no target source delta to promote")
    ready, reason = _merge._main_ready(
        campaign,
        touched_paths=tuple(changed_paths),
    )
    if not ready:
        raise PromotionError(reason)
    staged = _git(repo, "diff", "--cached", "--quiet")
    if staged.returncode not in {0, 1}:
        raise PromotionError("cannot inspect the main index")
    if staged.returncode == 1:
        raise PromotionError("main has staged owner changes; promotion requires a clean index")

    patch = _git(
        repo,
        "--literal-pathspecs",
        "diff",
        "--binary",
        "--full-index",
        plan.get("delta_base_commit", plan["substrate_source_commit"]),
        plan["integration_commit"],
        "--",
        *changed_paths,
        text=False,
    )
    if patch.returncode != 0:
        raise PromotionError("cannot materialize target source delta")
    applied = _git(
        repo,
        "apply",
        "--index",
        "--3way",
        "-",
        text=False,
        input_data=patch.stdout,
    )
    if applied.returncode != 0:
        _git(repo, "reset", "--merge", "HEAD")
        detail = (applied.stderr or applied.stdout).decode(errors="replace")[:300]
        raise PromotionError(f"target delta conflicts with main: {detail}")
    actual = _git(repo, "diff", "--cached", "--name-only", "--no-renames")
    actual_paths = {line for line in actual.stdout.splitlines() if line}
    unexpected = actual_paths - set(changed_paths)
    if actual.returncode != 0 or unexpected:
        _git(repo, "reset", "--merge", "HEAD")
        raise PromotionError(
            "promotion staged paths outside the qualified delta: "
            + ", ".join(sorted(unexpected)[:8])
        )
    exact = _git(
        repo,
        "--literal-pathspecs",
        "diff",
        "--cached",
        "--quiet",
        plan["integration_commit"],
        "--",
        *changed_paths,
    )
    if exact.returncode != 0:
        _git(repo, "reset", "--merge", "HEAD")
        if exact.returncode == 1:
            raise PromotionError(
                "promotion index does not exactly match the qualified integration tip"
            )
        raise PromotionError("cannot verify the staged qualified target delta")
    committed = _git(
        repo,
        "commit",
        "-m",
        f"target({plan['target_id']}): promote campaign {campaign}",
    )
    if committed.returncode != 0:
        _git(repo, "reset", "--merge", "HEAD")
        detail = (committed.stderr or committed.stdout).strip()[:300]
        raise PromotionError(f"cannot commit target promotion: {detail}")
    return lifecycle.resolve_commit(repo, "HEAD")


def _refresh_base(repo: Path) -> str:
    script = repo / "scripts" / "make_base.sh"
    result = subprocess.run(
        ["bash", str(script)],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[-500:]
        raise PromotionError(f"main promotion succeeded but base refresh failed: {detail}")
    return lifecycle.resolve_commit(repo, "refs/heads/base")


def promote(
    name: str,
    qualification_slug: str,
    *,
    repo: Path,
    dry_run: bool = False,
    refresh_base: bool = True,
) -> dict[str, Any]:
    """Promote a qualified integration tip and refresh the minimal substrate."""

    with _state.campaign_lock(name):
        state = _state.load(name)
        plan = validate(state, qualification_slug, repo=repo)
        if dry_run:
            return {**plan, "dry_run": True}
        with _merge._merge_lock():
            # Re-load under the global source lock so neither campaign state nor
            # destination refs can move between validation and application.
            state = _state.load(name)
            plan = validate(state, qualification_slug, repo=repo)
            history = []
            if plan.get("qualified_previous_promotion"):
                prior = dict(state.promotion)
                history = [*prior.pop("previous_promotions", []), prior]
            main_commit = _apply_delta(repo, plan, name)
            smoke = subprocess.run(
                [sys.executable, "-m", "enginetailor.smoke"],
                cwd=str(repo),
                capture_output=True,
                text=True,
                check=False,
            )
            if smoke.returncode != 0:
                rollback = _merge._revert_exact_commit(repo, main_commit)
                raise PromotionError(f"post-promotion smoke failed; {rollback}")
            try:
                base_commit = _refresh_base(repo) if refresh_base else ""
            except PromotionError:
                state.promotion = {
                    "status": "promoted_base_refresh_failed",
                    "promoted_utc": _state.utcnow(),
                    "qualification_task": qualification_slug,
                    "integration_commit": plan["integration_commit"],
                    "main_commit": main_commit,
                    "base_commit": "",
                    "target_branch": state.target_branch,
                    "publication_status": "blocked",
                    **({"previous_promotions": history} if history else {}),
                }
                _state.save(state)
                raise
            state.promotion = {
                "status": "promoted",
                "promoted_utc": _state.utcnow(),
                "qualification_task": qualification_slug,
                "integration_commit": plan["integration_commit"],
                "main_commit": main_commit,
                "base_commit": base_commit,
                "target_branch": state.target_branch,
                "publication_status": "pending",
                "search_outcome": state.status,
                **({"previous_promotions": history} if history else {}),
            }
            _state.save(state)
        return {
            **plan,
            "main_commit": main_commit,
            "base_commit": base_commit,
            "publication_status": "pending",
            "dry_run": False,
        }


def validate_base_recovery(state: Any, evidence_paths: list[str], *, repo: Path) -> dict[str, Any]:
    """Check an already-promoted delta; never apply or nominate target source."""
    prior = state.promotion
    if prior.get("status") != "promoted_base_refresh_failed":
        raise PromotionError("base recovery requires promoted_base_refresh_failed")
    if state.status not in _PROMOTABLE_CAMPAIGN_STATES or state.running_tasks():
        raise PromotionError("base recovery requires a terminal quiescent campaign")
    if any(not task.get("merge", {}).get("archived") for task in state.tasks.values()):
        raise PromotionError("base recovery requires every task archived")
    head = _integration_head(state, repo)
    if head != prior.get("integration_commit") or head != state.integration_head:
        raise PromotionError("integration moved after the recorded promotion")
    if prior.get("target_branch") != state.target_branch:
        raise PromotionError("target identity moved after the recorded promotion")
    _qualification_task(state, prior.get("qualification_task", ""), head)
    promoted = lifecycle.resolve_commit(repo, str(prior.get("main_commit", "")))
    main = lifecycle.resolve_commit(repo, "refs/heads/main")
    if _git(repo, "merge-base", "--is-ancestor", promoted, main).returncode:
        raise PromotionError("recorded promotion is no longer reachable from main")
    delta = _git(repo, "diff", "--name-only", "--no-renames", f"{state.substrate_commit}..{head}", "--")
    applied = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", promoted)
    parents = _git(repo, "rev-list", "--parents", "-n", "1", promoted)
    if delta.returncode or applied.returncode or parents.returncode or len(parents.stdout.split()) != 2:
        raise PromotionError("cannot bind the original single-commit source promotion")
    paths = delta.stdout.splitlines()
    if not paths or sorted(paths) != sorted(applied.stdout.splitlines()):
        raise PromotionError("recorded main commit is not exactly the qualified target delta")
    checked = set(paths)
    # Include unchanged target helpers beside modified runtime files. A later
    # main-only gate/helper edit must not disappear behind delta-only equality.
    prefixes = {str(Path(path).parent) for path in paths if path.startswith("enginetailor/models/")}
    for prefix in prefixes:
        for commit in (head, promoted, main):
            listed = _git(repo, "ls-tree", "-r", "--name-only", commit, "--", prefix + "/")
            if listed.returncode:
                raise PromotionError("cannot enumerate qualified target closure")
            checked.update(listed.stdout.splitlines())
    for path in sorted(checked):
        # Git tree entries bind type/mode as well as blob bytes, including
        # legitimate deletions. A mode/symlink change is source drift too.
        entries = [_git(repo, "--literal-pathspecs", "ls-tree", commit, "--", path)
                   for commit in (head, promoted, main)]
        if any(entry.returncode for entry in entries) or len({entry.stdout for entry in entries}) != 1:
            raise PromotionError("qualified promoted source drifted: " + path)
    ready, reason = _merge._main_ready(state.name, touched_paths=tuple(sorted(checked)))
    if not ready:
        raise PromotionError(reason)
    if _git(repo, "diff", "--cached", "--quiet").returncode != 0:
        raise PromotionError("base recovery requires a clean main index")
    evidence = {}
    if not evidence_paths:
        raise PromotionError("committed base inventory review evidence is required")
    for raw in evidence_paths:
        candidate = repo / raw
        path = candidate.resolve()
        if candidate.is_symlink() or not path.is_relative_to(repo.resolve()) or not path.is_file():
            raise PromotionError("base review must be a repository file")
        relative = path.relative_to(repo.resolve()).as_posix()
        blob = _git(repo, "show", f"{main}:{relative}", text=False)
        if blob.returncode or blob.stdout != path.read_bytes():
            raise PromotionError("base review must be committed unchanged on main")
        evidence[relative] = hashlib.sha256(blob.stdout).hexdigest()
    return {"campaign": state.name, "main_source_commit": main,
            "promoted_main_commit": promoted, "integration_commit": head,
            "qualification_task": prior["qualification_task"], "checked_source_paths": sorted(checked),
            "review_evidence_sha256": evidence, "search_outcome": state.status,
            "source_reapplied": False, "qualification_or_clock_changed": False}


def recover_base(name: str, evidence_paths: list[str], *, repo: Path, dry_run: bool = False) -> dict[str, Any]:
    """Finish a failed ordinary base refresh after committed inventory review."""
    from . import events
    if _state.campaign_dir(name).resolve() != (repo / "campaigns" / name).resolve():
        raise PromotionError("campaign state directory does not belong to the recovery repository")
    with _state.campaign_lock(name), _merge._merge_lock():
        state = _state.load(name)
        plan = validate_base_recovery(state, evidence_paths, repo=repo)
        if dry_run:
            return {**plan, "dry_run": True, "base_refresh_called": False}
        prior = dict(state.promotion)
        base = _refresh_base(repo)
        receipt = lifecycle.verify_substrate(repo, base)
        if receipt["source_commit"] != plan["main_source_commit"] or lifecycle.resolve_commit(repo, "main") != plan["main_source_commit"]:
            raise PromotionError("base refresh does not bind the reviewed unchanged main source")
        # Recheck qualification and all source bytes after the real builder.
        if validate_base_recovery(state, evidence_paths, repo=repo) != plan:
            raise PromotionError("recovery authority changed during base refresh")
        recovered = {**plan, "base_commit": base, "recovered_utc": _state.utcnow(),
                     "prior_failed_promotion": prior, "status": "promoted",
                     "public_hardware_qualification": False}
        folder = _state.campaign_dir(name) / "promotion-base-recovery"
        folder.mkdir(exist_ok=True)
        output = folder / (plan["main_source_commit"][:12] + "-" + base[:12] + ".json")
        with output.open("x") as stream:
            json.dump(recovered, stream, sort_keys=True, indent=2)
            stream.write("\n")
        relative = output.relative_to(repo.resolve()).as_posix()
        state.promotion = {**prior, "status": "promoted", "base_commit": base,
                           "publication_status": "pending", "base_recovered_utc": recovered["recovered_utc"],
                           "base_recovery_receipt": relative, "search_outcome": state.status}
        _state.save(state)
        events.append(name, events.make_event(type="promotion_base_recovered", slug="-",
            summary="Reviewed base inventory refresh recovered; exact archived qualified source and original failed promotion retained. No source reapplication, clock/search change or public hardware qualification.",
            artifacts=[relative, *evidence_paths]))
        return {**recovered, "receipt": relative, "dry_run": False}
