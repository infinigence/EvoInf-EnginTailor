"""Immutable commit identities for campaign dispatch, verify, and merge.

The worker worktree is an untrusted optimization surface.  In particular,
``.task-base`` is useful provenance, but it cannot by itself be the authority
for what the orchestrator dispatched.  A new dispatch therefore records the
base commit in campaign state and every later boundary cross-checks the file,
worktree HEAD, and task branch against that trusted state.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


def resolve_commit(repo: Path, ref: str) -> tuple[str | None, str]:
    """Resolve *ref* to one full commit object id."""
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", f"{ref}^{{commit}}"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None, result.stderr.strip()[:200] or f"cannot resolve {ref!r}"
    commit = result.stdout.strip()
    if not commit or any(char.isspace() for char in commit):
        return None, f"git returned malformed commit for {ref!r}"
    return commit, ""


def _file_sha256(path: Path) -> tuple[str | None, str]:
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        return None, f"cannot read {path}: {exc}"
    return digest, ""


def validate_task_material(task: dict) -> tuple[bool, str]:
    """Cross-check worker task inputs against immutable dispatch snapshots."""
    material = task.get("task_material")
    if not isinstance(material, dict):
        return (
            False,
            "legacy/untrusted task record has no dispatch-pinned task_material; "
            "redispatch is required",
        )
    required = (
        "task_sha256",
        "contract_sha256",
        "task_snapshot",
        "contract_snapshot",
    )
    missing = [key for key in required if not material.get(key)]
    if missing:
        return False, "task_material is missing: " + ", ".join(missing)

    worktree = Path(task.get("worktree", ""))
    checks = (
        (worktree / "TASK.md", str(material["task_sha256"]), "worker TASK.md"),
        (
            worktree / ".task-contract.json",
            str(material["contract_sha256"]),
            "worker .task-contract.json",
        ),
        (
            Path(str(material["task_snapshot"])),
            str(material["task_sha256"]),
            "trusted TASK snapshot",
        ),
        (
            Path(str(material["contract_snapshot"])),
            str(material["contract_sha256"]),
            "trusted contract snapshot",
        ),
    )
    for path, expected, label in checks:
        actual, error = _file_sha256(path)
        if actual is None:
            return False, f"{label} unavailable: {error}"
        if actual != expected:
            return (
                False,
                f"{label} hash {actual[:12]} does not match dispatch pin "
                f"{expected[:12]}",
            )
    return True, "task and compiled contract match dispatch snapshots"


def validate_base(task: dict) -> tuple[str | None, str]:
    """Validate worker ``.task-base`` against the dispatch-time state pin."""
    trusted = task.get("base_commit")
    if not isinstance(trusted, str) or not trusted.strip():
        return (
            None,
            "legacy/untrusted task record has no base_commit; redispatch under "
            "the commit-pinning protocol",
        )
    trusted = trusted.strip()
    if any(char.isspace() for char in trusted):
        return None, "trusted base_commit is malformed"

    worktree = Path(task.get("worktree", ""))
    base_path = worktree / ".task-base"
    if not worktree.is_dir() or not base_path.is_file():
        return None, "worktree or .task-base is missing"
    try:
        worker_base = base_path.read_text(errors="strict").strip()
    except (OSError, UnicodeError) as exc:
        return None, f"cannot read worker .task-base: {type(exc).__name__}"
    if worker_base != trusted:
        return (
            None,
            f"worker .task-base {worker_base[:12]!r} does not match trusted "
            f"base_commit {trusted[:12]!r}",
        )

    resolved, error = resolve_commit(worktree, trusted)
    if resolved is None:
        return None, f"trusted base_commit is not a commit: {error}"
    if resolved != trusted:
        return None, "trusted base_commit is not a full canonical commit id"
    return trusted, ""


def current_candidate(
    task: dict,
    slug: str,
) -> tuple[str | None, str]:
    """Return HEAD only when worktree, task branch, and any existing pin agree."""
    base, error = validate_base(task)
    if base is None:
        return None, error

    worktree = Path(task["worktree"])
    head, error = resolve_commit(worktree, "HEAD")
    if head is None:
        return None, f"cannot resolve worker HEAD: {error}"
    attached = subprocess.run(
        ["git", "-C", str(worktree), "symbolic-ref", "--short", "HEAD"],
        capture_output=True,
        text=True,
    )
    expected_branch = f"task/{slug}"
    if attached.returncode != 0 or attached.stdout.strip() != expected_branch:
        return (
            None,
            f"worker HEAD is not attached to {expected_branch} "
            f"(got {attached.stdout.strip()!r})",
        )
    branch, error = resolve_commit(worktree, f"refs/heads/task/{slug}")
    if branch is None:
        return None, f"cannot resolve task/{slug} branch: {error}"
    if head != branch:
        return (
            None,
            f"worker HEAD {head[:12]} does not match task/{slug} {branch[:12]}",
        )

    pinned = task.get("candidate_commit")
    if pinned is not None:
        if not isinstance(pinned, str) or not pinned.strip():
            return None, "candidate_commit in campaign state is malformed"
        if pinned.strip() != head:
            return (
                None,
                f"worker HEAD/branch moved from pinned candidate_commit "
                f"{pinned.strip()[:12]} to {head[:12]}",
            )

    ancestor = subprocess.run(
        ["git", "-C", str(worktree), "merge-base", "--is-ancestor", base, head],
        capture_output=True,
        text=True,
    )
    if ancestor.returncode == 1:
        return None, f"trusted base_commit {base[:12]} is not an ancestor of HEAD"
    if ancestor.returncode != 0:
        return None, f"cannot validate base ancestry: {ancestor.stderr.strip()[:200]}"
    return head, ""


def validate_candidate(task: dict, slug: str) -> tuple[str | None, str]:
    """Require a persisted candidate pin and prove the branch still names it."""
    pinned = task.get("candidate_commit")
    if not isinstance(pinned, str) or not pinned.strip():
        return (
            None,
            "legacy/untrusted task record has no candidate_commit; independent "
            "verification must pin a fresh completion before merge",
        )
    current, error = current_candidate(task, slug)
    if current is None:
        return None, error
    if current != pinned.strip():
        return None, "candidate commit changed after independent verification"
    return current, ""
