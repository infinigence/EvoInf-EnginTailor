"""Fail-closed cleanup for terminal campaign task worktrees.

Cleanup is intentionally narrower than ``git worktree remove --force``. It
proves that the task was archived, the branch still names the independently
verified candidate, and every remaining uncommitted path is a known runtime
handoff artifact. Any source edit, unknown ignored payload, moved ref, or
unregistered worktree leaves the task in place for manual recovery.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )


_RUNTIME_EXACT = {
    "TASK.md",
    "RESULT.md",
    ".task-base",
    ".task-contract.json",
    ".task-started",
    ".gpu-lease",
    ".worker-prompt.txt",
    ".worker-goal.txt",
}


def _runtime_path(
    path: str,
    slug: str,
    ecosystem_material_paths: set[str] | None = None,
) -> bool:
    normalized = path.rstrip("/")
    return (
        normalized in _RUNTIME_EXACT
        or normalized in (ecosystem_material_paths or set())
        or normalized == "evidence"
        or normalized.startswith("evidence/")
        or normalized == f"runs/{slug}"
        or normalized.startswith(f"runs/{slug}/")
    )


def _discardable_cache(path: str) -> bool:
    """Caches that contain no task evidence or source and are safe to drop."""

    normalized = path.rstrip("/")
    parts = PurePosixPath(normalized).parts
    return (
        "__pycache__" in parts
        or normalized.endswith((".pyc", ".pyo"))
        or bool(parts and parts[0] in {".pytest_cache", ".mypy_cache", ".ruff_cache"})
    )


def _status_records(worktree: Path) -> tuple[list[tuple[str, str]], str]:
    result = _git(
        worktree,
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
        "--ignored=matching",
    )
    if result.returncode != 0:
        return [], (result.stderr or result.stdout).strip()[:240]
    records: list[tuple[str, str]] = []
    raw = [item for item in result.stdout.split("\0") if item]
    index = 0
    while index < len(raw):
        item = raw[index]
        if len(item) < 4 or item[2] != " ":
            return [], f"malformed git status record {item[:80]!r}"
        status = item[:2]
        path = item[3:]
        records.append((status, path))
        # Porcelain v1 -z emits a second path for rename/copy records. Those
        # are tracked changes and will be blocked, but consume the extra item
        # so it cannot be misparsed as another status record.
        if "R" in status or "C" in status:
            index += 1
            if index >= len(raw):
                return [], "malformed rename/copy status record"
        index += 1
    return records, ""


def _registered_worktrees(repo: Path) -> set[Path]:
    result = _git(repo, "worktree", "list", "--porcelain")
    if result.returncode != 0:
        return set()
    paths = []
    for line in result.stdout.splitlines():
        if line.startswith("worktree "):
            paths.append(Path(line.removeprefix("worktree ")).resolve())
    return set(paths)


def archive_receipt(archive: Path, candidate: str) -> dict[str, str]:
    if archive.is_symlink():
        raise ValueError("archive directory cannot be a symlink")
    receipt = {}
    for name in ("META.md", "RESULT.md", "diff.patch", "TASK.md", ".task-contract.json"):
        path = archive / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing or invalid archive file: {name}")
        with path.open("rb") as source:
            receipt[name] = hashlib.file_digest(source, "sha256").hexdigest()
    metadata = (archive / "META.md").read_text()
    if re.findall(r"^- head:\s+([0-9a-f]{40})\s*$", metadata, re.MULTILINE) != [candidate]:
        raise ValueError("archive does not bind the pinned candidate")
    if not (archive / "RESULT.md").stat().st_size or re.search(r"^- MISSING:.*RESULT\.md", metadata, re.MULTILINE):
        raise ValueError("archive lacks the worker report")
    return receipt


def cleanup_task(state: Any, slug: str, *, repo: Path) -> dict[str, Any]:
    """Remove one safely archived task worktree and local ref, or explain why not."""

    task = state.tasks.get(slug)
    if not isinstance(task, dict):
        return {"status": "blocked", "reason": "unknown task"}
    prior = task.get("cleanup")
    if isinstance(prior, dict) and prior.get("status") == "cleaned":
        return {**prior, "idempotent": True}
    if getattr(state, "cleanup_policy", "manual") != "safe":
        return {"status": "skipped", "reason": "campaign cleanup policy is manual"}
    merge_record = task.get("merge")
    if not isinstance(merge_record, dict) or merge_record.get("archived") is not True:
        return {"status": "blocked", "reason": "durable archive is not confirmed"}
    archive = repo / "runs" / slug
    if not archive.is_dir() or not (archive / "META.md").is_file():
        return {"status": "blocked", "reason": "local run archive is incomplete"}
    if (archive / "EXTERNAL-RETENTION.json").exists():
        # Keep the original task worktree/ref until separately authorized cleanup.
        return {
            "status": "blocked",
            "reason": "external-retention archive requires local originals to remain intact",
        }

    candidate = task.get("candidate_commit")
    if not isinstance(candidate, str) or len(candidate) != 40:
        return {"status": "blocked", "reason": "candidate commit is not pinned"}
    try:
        receipt = archive_receipt(archive, candidate)
    except (OSError, ValueError) as exc:
        return {"status": "blocked", "reason": str(exc)}
    if receipt != merge_record.get("archive_sha256"):
        return {"status": "blocked", "reason": "local archive differs from its saved receipt"}
    worktree_text = task.get("worktree")
    if not isinstance(worktree_text, str) or not worktree_text:
        return {"status": "blocked", "reason": "task worktree path is missing"}
    worktree = Path(worktree_text).expanduser().resolve()
    if worktree == repo.resolve() or worktree not in _registered_worktrees(repo):
        return {"status": "blocked", "reason": "task worktree is not registered"}
    expected_branch = f"task/{slug}"
    branch = _git(worktree, "symbolic-ref", "--short", "HEAD")
    if branch.returncode != 0 or branch.stdout.strip() != expected_branch:
        return {
            "status": "blocked",
            "reason": f"worktree is not attached to {expected_branch}",
        }
    head = _git(worktree, "rev-parse", "--verify", "HEAD^{commit}")
    ref = _git(repo, "rev-parse", "--verify", f"refs/heads/{expected_branch}^{{commit}}")
    if (
        head.returncode != 0
        or ref.returncode != 0
        or head.stdout.strip() != candidate
        or ref.stdout.strip() != candidate
    ):
        return {"status": "blocked", "reason": "task worktree/ref moved after verification"}

    records, error = _status_records(worktree)
    if error:
        return {"status": "blocked", "reason": f"cannot inventory worktree: {error}"}
    ecosystem_material_paths = {
        str(path).rstrip("/")
        for path in task.get("ecosystem_material_paths", [])
        if isinstance(path, str) and path
    }
    blocked = [
        f"{status} {path}"
        for status, path in records
        if status not in {"??", "!!"}
        or not (
            _runtime_path(path, slug, ecosystem_material_paths)
            or (status == "!!" and _discardable_cache(path))
        )
    ]
    if blocked:
        return {
            "status": "blocked",
            "reason": "unarchived or source-like worktree paths remain: "
            + ", ".join(blocked[:8]),
            "blocked_paths": blocked[:32],
        }

    inventory = "\n".join(f"{status} {path}" for status, path in sorted(records))
    inventory_sha256 = hashlib.sha256(inventory.encode()).hexdigest()
    removed = _git(repo, "worktree", "remove", "--force", str(worktree))
    if removed.returncode != 0:
        detail = (removed.stderr or removed.stdout).strip()[:240]
        return {"status": "blocked", "reason": f"worktree removal failed: {detail}"}
    deleted = _git(
        repo,
        "update-ref",
        "-d",
        f"refs/heads/{expected_branch}",
        candidate,
    )
    if deleted.returncode != 0:
        detail = (deleted.stderr or deleted.stdout).strip()[:240]
        return {
            "status": "partial",
            "reason": f"worktree removed but conditional ref deletion failed: {detail}",
            "worktree_removed": True,
            "branch_deleted": False,
            "inventory_sha256": inventory_sha256,
        }
    ext_cleanup = None
    if isinstance(task.get("external_worktree"), dict):
        from . import external_worktree

        ext_cleanup = external_worktree.remove(task["external_worktree"])
        if ext_cleanup.get("status") != "cleaned":
            return {
                "status": "partial",
                "reason": (
                    "task worktree cleaned but external worktree cleanup did not complete: "
                    + str(ext_cleanup.get("reason") or ext_cleanup.get("status"))
                ),
                "worktree_removed": True,
                "branch_deleted": True,
                "runtime_paths": len(records),
                "inventory_sha256": inventory_sha256,
                "candidate_commit": candidate,
                "external_cleanup": ext_cleanup,
            }
    return {
        "status": "cleaned",
        "reason": "archive proved; runtime-only residue removed",
        "worktree_removed": True,
        "branch_deleted": True,
        "runtime_paths": len(records),
        "inventory_sha256": inventory_sha256,
        "candidate_commit": candidate,
        **({"external_cleanup": ext_cleanup} if ext_cleanup is not None else {}),
    }
