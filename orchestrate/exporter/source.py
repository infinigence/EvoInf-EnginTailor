"""Read runtime bytes from an immutable Git commit, never the dirty worktree."""

from __future__ import annotations

import contextlib
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

from .common import ensure_relative_path


class GitSourceError(ValueError):
    pass


def _git(
    repo: Path,
    *args: str,
    text: bool = True,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=text,
        check=False,
    )


def resolve_commit(repo: Path, ref: str) -> str:
    result = _git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[:300]
        raise GitSourceError(f"cannot resolve source ref {ref!r}: {detail}")
    commit = result.stdout.strip()
    if len(commit) < 40 or any(character.isspace() for character in commit):
        raise GitSourceError(f"git returned malformed commit for {ref!r}")
    return commit


def commit_tree(repo: Path, commit: str) -> str:
    result = _git(repo, "rev-parse", "--verify", f"{commit}^{{tree}}")
    if result.returncode != 0:
        raise GitSourceError(f"cannot resolve tree for source commit {commit}")
    return result.stdout.strip()


def require_ancestor(repo: Path, commit: str, main_ref: str) -> None:
    result = _git(repo, "merge-base", "--is-ancestor", commit, main_ref)
    if result.returncode == 1:
        raise GitSourceError(
            f"source commit {commit[:12]} is not reachable from {main_ref!r}; "
            "v1 release export is main-history only"
        )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[:300]
        raise GitSourceError(
            f"cannot prove source ancestry against {main_ref!r}: {detail}"
        )


def read_blob(repo: Path, commit: str, source_path: str) -> tuple[bytes, int]:
    relative = ensure_relative_path(source_path, label="source file")
    path_text = relative.as_posix()
    listing = _git(repo, "ls-tree", commit, "--", path_text)
    if listing.returncode != 0 or not listing.stdout.strip():
        raise GitSourceError(
            f"runtime profile file is absent at {commit[:12]}: {path_text}"
        )
    first = listing.stdout.splitlines()[0]
    try:
        metadata, listed_path = first.split("\t", 1)
        mode_text, object_type, _object_id = metadata.split()
    except ValueError as exc:
        raise GitSourceError(f"malformed git tree entry for {path_text}") from exc
    if listed_path != path_text or object_type != "blob":
        raise GitSourceError(f"runtime profile path is not a regular blob: {path_text}")
    if mode_text not in ("100644", "100755"):
        raise GitSourceError(
            f"runtime profile path has unsupported git mode {mode_text}: {path_text}"
        )
    blob = _git(repo, "show", f"{commit}:{path_text}", text=False)
    if blob.returncode != 0:
        detail = blob.stderr.decode(errors="replace")[:300]
        raise GitSourceError(f"cannot read {commit[:12]}:{path_text}: {detail}")
    return blob.stdout, int(mode_text[-3:], 8)


def blob_exists(repo: Path, commit: str, source_path: str) -> bool:
    """Return whether a profile path is a regular source blob at ``commit``."""
    relative = ensure_relative_path(source_path, label="source file")
    path_text = relative.as_posix()
    listing = _git(repo, "ls-tree", commit, "--", path_text)
    if listing.returncode != 0:
        raise GitSourceError(
            f"cannot inspect runtime profile path at {commit[:12]}: {path_text}"
        )
    if not listing.stdout.strip():
        return False
    first = listing.stdout.splitlines()[0]
    try:
        metadata, listed_path = first.split("\t", 1)
        mode_text, object_type, _object_id = metadata.split()
    except ValueError as exc:
        raise GitSourceError(f"malformed git tree entry for {path_text}") from exc
    if listed_path != path_text or object_type != "blob":
        raise GitSourceError(f"runtime profile path is not a regular blob: {path_text}")
    if mode_text not in ("100644", "100755"):
        raise GitSourceError(
            f"runtime profile path has unsupported git mode {mode_text}: {path_text}"
        )
    return True


def _verify_exact_checkout(worktree: Path) -> None:
    """Prove checkout bytes equal Git blobs and no hook/filter added files."""
    inventory = _git(
        worktree,
        "status",
        "--porcelain=v1",
        "--ignored=matching",
        "--untracked-files=all",
    )
    if inventory.returncode != 0:
        raise GitSourceError(
            f"cannot inspect detached source checkout: {inventory.stderr[:300]}"
        )
    if inventory.stdout.strip():
        preview = ", ".join(
            line[3:].strip() for line in inventory.stdout.splitlines()[:8]
        )
        raise GitSourceError(
            "detached checkout contains modified/untracked/ignored paths "
            f"before qualification: {preview}"
        )

    tracked = _git(worktree, "ls-files", "-s", "-z")
    if tracked.returncode != 0:
        raise GitSourceError(f"cannot list detached source files: {tracked.stderr[:300]}")
    for entry in tracked.stdout.split("\0"):
        if not entry:
            continue
        try:
            metadata, relative = entry.split("\t", 1)
            mode, expected_blob, stage = metadata.split()
        except ValueError as exc:
            raise GitSourceError("malformed detached checkout index entry") from exc
        if stage != "0" or mode not in ("100644", "100755"):
            raise GitSourceError(
                f"unsupported tracked entry in release source: {mode} {relative}"
            )
        actual = _git(
            worktree,
            "hash-object",
            "--no-filters",
            "--",
            relative,
        )
        if actual.returncode != 0 or actual.stdout.strip() != expected_blob:
            raise GitSourceError(
                f"checkout bytes differ from Git object (hook/filter?): {relative}"
            )


def verify_tracked_checkout(worktree: Path, commit: str) -> None:
    """Prove every tracked byte and index entry still matches ``commit``."""
    tree = _git(worktree, "ls-tree", "-r", "-z", commit)
    index = _git(worktree, "ls-files", "-s", "-z")
    if tree.returncode != 0 or index.returncode != 0:
        raise GitSourceError("cannot inspect tracked release source after qualification")

    expected: dict[str, tuple[str, str]] = {}
    for entry in tree.stdout.split("\0"):
        if not entry:
            continue
        try:
            metadata, relative = entry.split("\t", 1)
            mode, object_type, object_id = metadata.split()
        except ValueError as exc:
            raise GitSourceError("malformed release source tree entry") from exc
        if object_type != "blob" or mode not in ("100644", "100755"):
            raise GitSourceError(
                f"unsupported tracked release source: {mode} {relative}"
            )
        expected[relative] = (mode, object_id)

    indexed: dict[str, tuple[str, str]] = {}
    for entry in index.stdout.split("\0"):
        if not entry:
            continue
        try:
            metadata, relative = entry.split("\t", 1)
            mode, object_id, stage = metadata.split()
        except ValueError as exc:
            raise GitSourceError("malformed release source index entry") from exc
        if stage != "0":
            raise GitSourceError(f"unmerged release source index entry: {relative}")
        indexed[relative] = (mode, object_id)
    if indexed != expected:
        raise GitSourceError(
            "tracked release source index changed during qualification"
        )

    for relative, (_mode, object_id) in expected.items():
        actual = _git(
            worktree,
            "hash-object",
            "--no-filters",
            "--",
            relative,
        )
        if actual.returncode != 0 or actual.stdout.strip() != object_id:
            raise GitSourceError(
                f"tracked source changed during qualification: {relative}"
            )


@contextlib.contextmanager
def detached_worktree(repo: Path, commit: str) -> Iterator[Path]:
    """Materialize a clean full source tree for release qualification."""
    parent = Path(tempfile.mkdtemp(prefix="enginetailor-release-source-"))
    worktree = parent / "source"
    added = False
    try:
        result = subprocess.run(
            [
                "git",
                "-c",
                "core.hooksPath=/dev/null",
                "-C",
                str(repo),
                "worktree",
                "add",
                "--detach",
                str(worktree),
                commit,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()[:500]
            raise GitSourceError(f"cannot create detached source worktree: {detail}")
        added = True
        _verify_exact_checkout(worktree)
        yield worktree
    finally:
        if added:
            _git(repo, "worktree", "remove", "--force", str(worktree))
        if parent.exists():
            shutil.rmtree(parent)
