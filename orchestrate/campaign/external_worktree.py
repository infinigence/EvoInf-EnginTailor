"""Isolated per-task git worktrees and cherry-pick integration for external targets.

When a campaign targets an external serving-engine repository (such as APXinf,
vLLM, or SGLang) with ``max_parallel_workers > 1`` (or explicit
``worktree_isolation="always"``), parallel workers cannot safely share one
checked-out working directory.

This module gives each dispatched task its own git worktree and branch
(``<repo>-<slug>`` on ``et-task/<slug>``) rooted at the current HEAD of
``external_target.branch``.  When a task finishes with an independently verified
``WIN`` or ``ENABLE`` under ``integration_policy=external_commit``,
``integrate()`` cherry-picks the task's external commits back onto the parent
branch under a per-repository flock, failing closed with a full rollback on any
conflict.  ``remove()`` cleans up the isolated worktree and branch during safe
task cleanup.
"""

from __future__ import annotations

import contextlib
import hashlib
import subprocess
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore

ISOLATION_MODES = ("auto", "always", "never")
_LOCK_TMPL = "/tmp/enginetailor-ext-repo-{digest}.lock"


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )


@contextlib.contextmanager
def _repo_lock(parent_repo: Path):
    if fcntl is None:
        yield
        return
    digest = hashlib.sha256(str(parent_repo.resolve()).encode()).hexdigest()[:16]
    lock_path = _LOCK_TMPL.format(digest=digest)
    f = open(lock_path, "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def should_isolate(state: Any) -> bool:
    """Return True when tasks in this campaign should receive isolated external worktrees."""
    ext = getattr(state, "external_target", None)
    if not isinstance(ext, dict) or not str(ext.get("repo_path") or "").strip():
        return False
    mode = str(ext.get("worktree_isolation") or "auto").strip().lower()
    if mode == "always":
        return True
    if mode == "never":
        return False
    budget = getattr(state, "budget", None) or {}
    return int(budget.get("max_parallel_workers", 1)) > 1


def worktree_path(parent_repo: str | Path, slug: str) -> Path:
    base = Path(parent_repo).expanduser().resolve()
    return base.parent / f"{base.name}-{slug}"


def branch_name(slug: str) -> str:
    return f"et-task/{slug}"


def plan_isolation(state: Any, slug: str) -> dict[str, str] | None:
    """Compute the planned isolated worktree paths without mutating git (safe for dry-run)."""
    if not should_isolate(state):
        return None
    ext = state.external_target
    base = Path(str(ext["repo_path"])).expanduser().resolve()
    parent_branch = str(ext.get("branch") or "").strip()
    return {
        "parent_repo": str(base),
        "parent_branch": parent_branch,
        "repo_path": str(worktree_path(base, slug)),
        "branch": branch_name(slug),
    }


def _resolve_parent_branch(base: Path, configured_branch: str) -> str:
    branch = configured_branch.strip()
    if branch:
        return branch
    sym = _git(base, "symbolic-ref", "--short", "HEAD")
    if sym.returncode != 0 or not sym.stdout.strip():
        raise RuntimeError(
            f"external target repo {base} is detached and no branch was configured"
        )
    return sym.stdout.strip()


def _registered_worktrees(repo: Path) -> set[Path]:
    res = _git(repo, "worktree", "list", "--porcelain")
    if res.returncode != 0:
        return set()
    return {
        Path(line.removeprefix("worktree ")).resolve()
        for line in res.stdout.splitlines()
        if line.startswith("worktree ")
    }


def provision(parent_repo: str | Path, parent_branch: str, slug: str) -> dict[str, str]:
    """Create an isolated git worktree of ``parent_repo`` for one task."""
    base = Path(parent_repo).expanduser().resolve()
    if not base.is_dir() or not (base / ".git").exists():
        raise RuntimeError(f"external target repo is not a git worktree: {base}")

    wt = worktree_path(base, slug)
    branch = branch_name(slug)

    with _repo_lock(base):
        resolved_branch = _resolve_parent_branch(base, parent_branch)
        head = _git(base, "rev-parse", "--verify", f"refs/heads/{resolved_branch}^{{commit}}")
        if head.returncode != 0:
            head = _git(base, "rev-parse", "--verify", f"{resolved_branch}^{{commit}}")
        if head.returncode != 0:
            raise RuntimeError(
                f"cannot resolve external target branch {resolved_branch!r} in {base}: "
                f"{head.stderr.strip()[:200]}"
            )
        base_commit = head.stdout.strip()

        if wt.exists():
            # Allow idempotent reuse only if it is a clean registered worktree at exact base.
            registered = _registered_worktrees(base)
            cur_branch = _git(wt, "symbolic-ref", "--short", "HEAD")
            cur_head = _git(wt, "rev-parse", "--verify", "HEAD^{commit}")
            dirty = _git(wt, "status", "--porcelain", "--untracked-files=no")
            if (
                wt.resolve() in registered
                and cur_branch.returncode == 0
                and cur_branch.stdout.strip() == branch
                and cur_head.returncode == 0
                and cur_head.stdout.strip() == base_commit
                and dirty.returncode == 0
                and not dirty.stdout.strip()
            ):
                return {
                    "parent_repo": str(base),
                    "parent_branch": resolved_branch,
                    "repo_path": str(wt),
                    "branch": branch,
                    "base_commit": base_commit,
                }
            raise RuntimeError(
                f"external task worktree already exists and is not clean at base: {wt}"
            )

        existing_branch = _git(base, "rev-parse", "--verify", f"refs/heads/{branch}^{{commit}}")
        if existing_branch.returncode == 0:
            raise RuntimeError(
                f"external task branch {branch!r} already exists in {base}"
            )

        added = _git(base, "worktree", "add", str(wt), "-b", branch, base_commit)
        if added.returncode != 0:
            detail = (added.stderr or added.stdout).strip()[:240]
            raise RuntimeError(f"failed to create external worktree {wt}: {detail}")

    return {
        "parent_repo": str(base),
        "parent_branch": resolved_branch,
        "repo_path": str(wt),
        "branch": branch,
        "base_commit": base_commit,
    }


def rollback_provision(info: dict[str, str] | None) -> None:
    """Undo a freshly provisioned external worktree if dispatch fails before start."""
    if not isinstance(info, dict):
        return
    parent_text = info.get("parent_repo")
    wt_text = info.get("repo_path")
    branch = info.get("branch")
    base_commit = info.get("base_commit")
    if not (parent_text and wt_text and branch and base_commit):
        return
    base = Path(parent_text)
    wt = Path(wt_text)
    if not base.is_dir():
        return
    with _repo_lock(base):
        if wt.exists():
            _git(base, "worktree", "remove", "--force", str(wt))
        _git(base, "update-ref", "-d", f"refs/heads/{branch}", base_commit)


def integrate(info: dict[str, str], *, slug: str) -> tuple[bool, dict[str, Any]]:
    """Cherry-pick verified external task commits onto ``parent_branch`` under flock.

    Fails closed and rolls back completely if the parent checkout is dirty, on
    the wrong branch, or hits a cherry-pick conflict.
    """
    base = Path(str(info["parent_repo"])).expanduser().resolve()
    parent_branch = str(info["parent_branch"]).strip()
    wt = Path(str(info["repo_path"])).expanduser().resolve()
    branch = str(info["branch"]).strip()
    base_commit = str(info["base_commit"]).strip()

    if not base.is_dir() or not wt.is_dir():
        return False, {"integrated": False, "error": f"external repo or worktree missing for {slug}"}

    with _repo_lock(base):
        wt_branch = _git(wt, "symbolic-ref", "--short", "HEAD")
        if wt_branch.returncode != 0 or wt_branch.stdout.strip() != branch:
            return False, {
                "integrated": False,
                "error": f"external worktree {wt} is not on expected branch {branch!r}",
            }
        wt_dirty = _git(wt, "status", "--porcelain", "--untracked-files=no")
        if wt_dirty.returncode != 0 or wt_dirty.stdout.strip():
            return False, {
                "integrated": False,
                "error": f"external worktree {wt} has uncommitted tracked edits",
            }
        wt_head_res = _git(wt, "rev-parse", "--verify", "HEAD^{commit}")
        if wt_head_res.returncode != 0:
            return False, {"integrated": False, "error": "cannot resolve external worktree HEAD"}
        task_head = wt_head_res.stdout.strip()

        anc = _git(wt, "merge-base", "--is-ancestor", base_commit, task_head)
        if anc.returncode != 0:
            return False, {
                "integrated": False,
                "error": f"external base {base_commit[:12]} is not an ancestor of {task_head[:12]}",
            }

        rev_list = _git(wt, "rev-list", "--reverse", f"{base_commit}..{task_head}")
        if rev_list.returncode != 0:
            return False, {"integrated": False, "error": f"cannot list external commits: {rev_list.stderr.strip()[:200]}"}
        commits = [line.strip() for line in rev_list.stdout.splitlines() if line.strip()]
        if not commits:
            return True, {
                "integrated": False,
                "reason": "no new external commits to integrate",
                "base_commit": base_commit,
                "task_head": task_head,
                "commits": [],
            }

        parent_cur = _git(base, "symbolic-ref", "--short", "HEAD")
        if parent_cur.returncode != 0 or parent_cur.stdout.strip() != parent_branch:
            got = parent_cur.stdout.strip() if parent_cur.returncode == 0 else "DETACHED"
            return False, {
                "integrated": False,
                "error": f"external parent repo {base} must be on {parent_branch!r} (got {got!r})",
            }
        parent_dirty = _git(base, "status", "--porcelain", "--untracked-files=no")
        if parent_dirty.returncode != 0 or parent_dirty.stdout.strip():
            return False, {
                "integrated": False,
                "error": f"external parent repo {base} has uncommitted tracked edits",
            }
        parent_before_res = _git(base, "rev-parse", "--verify", "HEAD^{commit}")
        if parent_before_res.returncode != 0:
            return False, {"integrated": False, "error": "cannot resolve external parent HEAD"}
        parent_before = parent_before_res.stdout.strip()

        cp = _git(base, "cherry-pick", *commits)
        if cp.returncode != 0:
            _git(base, "cherry-pick", "--abort")
            cur_after_abort = _git(base, "rev-parse", "--verify", "HEAD^{commit}")
            if cur_after_abort.returncode == 0 and cur_after_abort.stdout.strip() != parent_before:
                _git(base, "reset", "--hard", parent_before)
            detail = (cp.stderr or cp.stdout).strip()[:240]
            return False, {
                "integrated": False,
                "aborted": True,
                "parent_before": parent_before,
                "commits": commits,
                "error": f"external cherry-pick conflict on {parent_branch}: {detail}",
            }

        parent_after_res = _git(base, "rev-parse", "--verify", "HEAD^{commit}")
        parent_after = parent_after_res.stdout.strip() if parent_after_res.returncode == 0 else ""
        return True, {
            "integrated": True,
            "parent_branch": parent_branch,
            "parent_before": parent_before,
            "parent_after": parent_after,
            "task_head": task_head,
            "commits": commits,
        }


def remove(info: dict[str, str]) -> dict[str, Any]:
    """Safely remove an archived task's isolated external worktree and branch."""
    base = Path(str(info["parent_repo"])).expanduser().resolve()
    wt = Path(str(info["repo_path"])).expanduser().resolve()
    branch = str(info["branch"]).strip()

    if not base.is_dir():
        return {"status": "blocked", "reason": f"external parent repo missing: {base}"}

    with _repo_lock(base):
        if not wt.exists():
            deleted = _git(base, "branch", "-D", branch)
            return {
                "status": "cleaned",
                "already_absent": True,
                "worktree_removed": False,
                "branch_deleted": deleted.returncode == 0,
            }

        if wt == base or wt.resolve() not in _registered_worktrees(base):
            return {"status": "blocked", "reason": f"external worktree is not registered: {wt}"}

        cur_branch = _git(wt, "symbolic-ref", "--short", "HEAD")
        if cur_branch.returncode != 0 or cur_branch.stdout.strip() != branch:
            return {
                "status": "blocked",
                "reason": f"external worktree is not attached to {branch!r}",
            }

        # Check tracked and untracked (non-ignored) files; ignored build dirs (e.g. target/) are ok.
        status = _git(wt, "status", "--porcelain", "--untracked-files=all")
        if status.returncode != 0:
            return {"status": "blocked", "reason": "cannot inspect external worktree status"}
        if status.stdout.strip():
            preview = ", ".join(line.strip() for line in status.stdout.splitlines()[:8])
            return {
                "status": "blocked",
                "reason": f"external worktree has uncommitted or untracked files: {preview}",
            }

        rm = _git(base, "worktree", "remove", "--force", str(wt))
        if rm.returncode != 0:
            detail = (rm.stderr or rm.stdout).strip()[:240]
            return {"status": "blocked", "reason": f"external worktree removal failed: {detail}"}

        deleted = _git(base, "branch", "-D", branch)
        if deleted.returncode != 0:
            detail = (deleted.stderr or deleted.stdout).strip()[:240]
            return {
                "status": "partial",
                "reason": f"external worktree removed but branch deletion failed: {detail}",
                "worktree_removed": True,
                "branch_deleted": False,
            }
        return {
            "status": "cleaned",
            "reason": "external worktree and task branch removed",
            "worktree_removed": True,
            "branch_deleted": True,
        }
