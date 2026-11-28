"""Shared worker-handoff policy for supervisor, merge, and worker preflight.

The worker branch contains reusable code/tests/recipes.  Runtime reports and
raw measurements remain outside that branch so the orchestrator can archive
them exactly once under ``runs/<slug>/``.  Keeping this policy in one module
prevents the supervisor from accepting a handoff that merge will later reject.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Mapping

from . import collect


_SOURCE_DIRS = (
    "enginetailor/",
    "scratch/",
    "scripts/",
    "tests/",
    "recipes/",
    "vendor/",
)
_SOURCE_SUFFIXES = (
    ".py",
    ".cu",
    ".cuh",
    ".cc",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
    ".sh",
    ".so",
)


def is_orchestrator_owned(path: str) -> bool:
    """Whether ``path`` is report/evidence owned by the orchestrator."""
    return path == "RESULT.md" or path == "runs" or path.startswith("runs/")


def changed_paths(
    worktree: Path,
    base_commit: str,
    candidate_commit: str,
) -> tuple[set[str] | None, str]:
    """Return the final path diff for one worker candidate."""
    changed = subprocess.run(
        [
            "git",
            "-C",
            str(worktree),
            "diff",
            "--name-only",
            "--no-renames",
            "-z",
            f"{base_commit}..{candidate_commit}",
            "--",
        ],
        capture_output=True,
        text=True,
    )
    if changed.returncode != 0:
        return None, f"cannot inspect worker branch: {changed.stderr.strip()[:200]}"
    return {path for path in changed.stdout.split("\0") if path}, ""


def artifact_boundary_clean(
    worktree: Path,
    base_commit: str,
    candidate_commit: str,
) -> tuple[bool, str]:
    """Reject committed RESULT/run evidence before verification or merge."""
    paths, error = changed_paths(worktree, base_commit, candidate_commit)
    if paths is None:
        return False, error
    blocked = sorted(path for path in paths if is_orchestrator_owned(path))
    if blocked:
        return False, (
            "worker commit contains orchestrator-owned artifacts; uncommit "
            "RESULT.md and runs/**, keep them in the worktree for archive.sh: "
            + ", ".join(blocked[:8])
        )
    return True, "worker commit contains only worker-owned paths"


def compiled_change_intent(worktree: Path) -> tuple[str, list[str], str]:
    """Return the versioned mutation intent from the compiled task contract."""

    path = worktree / ".task-contract.json"
    if not path.is_file():
        return "", [], ""
    try:
        contract = json.loads(path.read_text(errors="strict"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return "", [], f"cannot read compiled change intent: {exc}"
    policy = contract.get("policy", {})
    if not isinstance(policy, dict):
        return "", [], "compiled task policy must be an object"
    change_class = policy.get("change_class", "")
    paths = policy.get("source_change_paths", [])
    # Legacy Stage-1 bring-ups compile as v0/v1 with change_class=null and
    # empty source_change_paths (task_contract drops v2 change-intent fields).
    # Treat that shape as "no enforced scope" instead of a type error; v2+
    # still requires a real string class.
    version = contract.get("task_contract_version")
    if (
        change_class is None
        and isinstance(version, int)
        and version < 2
        and paths == []
    ):
        return "", [], ""
    if not isinstance(change_class, str) or not isinstance(paths, list) or not all(
        isinstance(item, str) for item in paths
    ):
        return "", [], "compiled change intent has invalid types"
    return change_class, paths, ""


def inconclusive_humanize_stop(worktree: Path, result_text: str) -> bool:
    """An unchanged, clean Humanize STOP can archive unknown execution results."""
    front = collect.parse_front_matter(result_text)
    if (front.get('verdict', '').upper() != 'STOP' or front.get('gate', '').lower() != 'n/a'
            or front.get('execution_inconclusive', '').lower() != 'true'
            or front.get('execution_cleanup_complete', '').lower() != 'true'
            or any(front.get(key, '').lower() != 'false' for key in ('default_on', 'win_bar_met', 'strategic_merge'))):
        return False
    slug = front.get('slug', '')
    lines = [line.strip() for line in result_text.splitlines() if line.strip()]
    if not slug or not lines or lines[-1] != f'TASK-DONE {slug}':
        return False
    try:
        policy = json.loads((worktree / '.task-contract.json').read_text())['policy']
        if (policy.get('worker_executor') not in {'hmz', 'hmz_ralph_loop', 'hmz_flame_chase'}
                or policy.get('change_class') not in {'candidate', 'measurement'}):
            return False
        base = (worktree / '.task-base').read_text().strip()
        head = subprocess.run(['git', '-C', str(worktree), 'rev-parse', 'HEAD'], capture_output=True, text=True)
        if head.returncode or not base or head.stdout.strip() != base:
            return False
        return worktree_inputs_clean(worktree)[0]
    except (OSError, ValueError, KeyError, TypeError):
        return False


def unchanged_candidate_stop(
    worktree: Path,
    slug: str,
    base_commit: str,
    candidate_commit: str,
    change_class: str,
) -> bool:
    """Allow a failed nomination to finish without manufacturing a commit.

    This only waives the ahead-of-base check. Source cleanliness, dispatch
    binding, independent verification and archive policy still apply.
    """
    if change_class != "candidate" or candidate_commit != base_commit:
        return False
    try:
        result = collect.collect(worktree / "RESULT.md")
    except OSError:
        return False
    front = result.get("front_matter", {})
    gate = front.get("gate", "").strip().upper()
    measured = gate == "N/A" and front.get("direction_outcome", "").strip().upper() == "TESTED_STOP"
    return (
        result.get("slug") == slug
        and result.get("task_done_slug") == slug
        and front.get("verdict", "").strip().upper() == "STOP"
        and (gate == "FAIL" or measured
             or inconclusive_humanize_stop(worktree, (worktree / 'RESULT.md').read_text()))
        and all(
            result.get(key) is False
            for key in ("default_on", "win_bar_met", "strategic_merge")
        )
    )


def change_scope_clean(
    worktree: Path,
    base_commit: str,
    candidate_commit: str,
    *,
    change_class: str,
    source_change_paths: list[str] | tuple[str, ...],
) -> tuple[bool, str]:
    """Enforce a v2 task's declared source boundary against its final diff.

    An entry with a trailing slash declares that directory's subtree; every
    other entry is one exact file.  A directory written without the slash
    declares no file at all, so it is rejected here instead of passing as a
    no-op that never covers what the author meant.
    """

    if not change_class:
        return True, "legacy task has no enforced source-change scope"
    paths, error = changed_paths(worktree, base_commit, candidate_commit)
    if paths is None:
        return False, error
    if change_class == "measurement":
        if source_change_paths:
            return False, "measurement task declares source_change_paths"
        if paths:
            return False, (
                "read-only measurement task changed source: "
                + ", ".join(sorted(paths)[:8])
            )
        return True, "read-only measurement source tree equals its dispatch base"
    if change_class == "candidate":
        if not isinstance(source_change_paths, (list, tuple)) or not all(
            isinstance(item, str) for item in source_change_paths
        ):
            return False, "candidate source_change_paths must be a string list"
        declared = set(source_change_paths)
        if not declared:
            return False, "candidate task has no declared source_change_paths"
        misdeclared = sorted(
            entry
            for entry in declared
            if not entry.endswith("/") and (worktree / entry).is_dir()
        )
        if misdeclared:
            return False, (
                "candidate declares a directory without a trailing slash, which "
                "covers no file; write the subtree as "
                + ", ".join(f"{entry}/" for entry in misdeclared[:8])
                + " or list its exact files"
            )
        subtrees = tuple(entry for entry in declared if entry.endswith("/"))
        exact = declared - set(subtrees)
        outside = sorted(
            path
            for path in paths
            if path not in exact and not path.startswith(subtrees)
        )
        if outside:
            return False, (
                "candidate changed paths outside source_change_paths: "
                + ", ".join(outside[:8])
            )
        return True, "candidate diff stays within declared source_change_paths"
    return False, f"ordinary worker has unsupported change_class={change_class!r}"


def worktree_inputs_clean(worktree: Path) -> tuple[bool, str]:
    """Require all executable inputs committed; allow report/run sidecars."""
    if not worktree.is_dir():
        return False, "worktree is missing"
    status = subprocess.run(
        [
            "git",
            "-C",
            str(worktree),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        capture_output=True,
        text=True,
    )
    if status.returncode != 0:
        return False, f"cannot inspect worker status: {status.stderr.strip()[:160]}"
    for line in status.stdout.splitlines():
        code = line[:2]
        path = line[3:].strip().split(" -> ")[-1]
        if code != "??":
            return False, f"tracked/index change remains: {path}"
        if path.startswith(_SOURCE_DIRS) or (
            path.endswith(_SOURCE_SUFFIXES) and not path.startswith("runs/")
        ):
            return False, f"untracked executable/source input remains: {path}"
    return True, "worktree code inputs are clean"


def gpu_lease_matches(
    worktree: Path,
    environ: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Check the dispatch-owned physical GPU lease when spawn recorded one."""
    lease_path = worktree / ".gpu-lease"
    if not lease_path.exists():
        return True, "no GPU lease sidecar (legacy/direct spawn)"
    try:
        expected = lease_path.read_text(errors="strict").strip()
    except (OSError, UnicodeError) as exc:
        return False, f"cannot read .gpu-lease: {exc}"
    actual = (environ if environ is not None else os.environ).get(
        "CUDA_VISIBLE_DEVICES", ""
    )
    if expected != actual:
        return False, (
            "CUDA_VISIBLE_DEVICES differs from the dispatch lease: "
            f"expected {expected!r}, got {actual!r}"
        )
    return True, f"GPU lease matches CUDA_VISIBLE_DEVICES={expected!r}"
