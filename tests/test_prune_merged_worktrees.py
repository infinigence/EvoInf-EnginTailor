"""prune-merged-worktrees.sh must tell "work landed" from "no work yet".

Round 95's audit (#457) found the script's merge test was
`git merge-base --is-ancestor HEAD BASE`, which over all 184 local branches on
that host was identical to `rev-list --count BASE..HEAD == 0`.  Asking only
"does this branch lack commits BASE has?" fails in both directions:

  - a squash-merged branch keeps its own commits forever, so it reads unmerged
    and the worktree is never pruned (13 of 18 "unmerged" verdicts were merged
    PRs -- the reason the host reached 30 worktrees);
  - a worktree freshly created at BASE has no commits at all, so it reads
    merged and is offered for deletion while a worker is about to use it.

Every repository here is built in a tmp dir with a real squash merge, so the
tests exercise the script's own verdicts rather than restating its source.

Round 121 (#537) made the evidence content-level: a squash *message* match no
longer authorises removal, because a hunk can be rewritten before the squash
(leftover-fix-2eb877ed2996).  `test_message_match_is_refuted_when_a_hunk_did_not_land`
and `test_modified_only_branch_survives_later_drift` pin the two directions.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest


REPO = Path(__file__).resolve().parents[1]
SCRIPT = Path(os.environ.get("PRUNE_SCRIPT",
                                 str(REPO / "scripts" / "prune-merged-worktrees.sh")))

ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@e",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@e",
    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
}


def git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, env=ENV,
                          capture_output=True, text=True)
    assert done.returncode == 0, f"git {' '.join(args)}: {done.stderr}"
    return done.stdout.strip()


def commit(cwd: Path, name: str, body: str, message: str) -> None:
    (cwd / name).write_text(body)
    git(cwd, "add", name)
    git(cwd, "commit", "-m", message)


def prune(repo: Path, *args: str) -> str:
    """Run the dry-run and return its output.  BASE points at a local ref so the
    fixture needs no remote; the script's `git fetch` simply finds none."""
    done = subprocess.run(["bash", str(SCRIPT), *args], cwd=repo,
                          env={**ENV, "BASE": "main"},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


def verdict(output: str, path: Path) -> str:
    """WOULD REMOVE / SKIP / STALE for one worktree, with its reason.  Only
    verdict lines count: the `primary=`/`self=` header also names a path."""
    want = str(path.resolve())
    for line in output.splitlines():
        head, _, rest = line.partition(" ")
        if head in {"WOULD", "SKIP", "STALE", "REMOVED"} and want in rest:
            return line
    raise AssertionError(f"no verdict for {want} in:\n{output}")


@pytest.fixture
def origin(tmp_path: Path) -> Path:
    """A repo with one commit on main, and nothing else."""
    repo = tmp_path / "origin"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    commit(repo, "README", "base\n", "base commit")
    return repo


def squash_merge(repo: Path, branch: str, pr: int) -> None:
    """Land `branch` on main the way GitHub's squash button does: one new commit
    whose subject carries `(#pr)` and whose body lists the branch's subjects.
    The branch itself is left exactly where it was."""
    subjects = git(repo, "log", f"main..{branch}", "--format=%s").splitlines()
    title = f"{subjects[-1]} (#{pr})"
    body = "\n".join(f"* {s}" for s in subjects)
    # No checkout: the branch is live in a worktree, and commit-tree needs none.
    tree = git(repo, "rev-parse", f"{branch}^{{tree}}")
    merged = git(repo, "commit-tree", tree, "-p", git(repo, "rev-parse", "main"),
                 "-m", title, "-m", body)
    git(repo, "update-ref", "refs/heads/main", merged)
    git(repo, "reset", "-q", "--hard", "main")


def work_branch(repo: Path, name: str, commits: int = 2) -> Path:
    """A task worktree with `commits` commits of its own."""
    tree = repo.parent / name
    git(repo, "worktree", "add", "-q", "-b", name, str(tree), "main")
    for n in range(commits):
        commit(tree, f"{name}-{n}.txt", f"{name} {n}\n", f"{name}: step {n}")
    return tree


# --- the squash blind spot (criterion 1) -----------------------------------

def test_squash_merged_branch_is_prunable(origin: Path) -> None:
    tree = work_branch(origin, "feature")
    squash_merge(origin, "feature", pr=101)

    # The old criterion still says "not merged" -- that is the whole bug.
    assert subprocess.run(["git", "merge-base", "--is-ancestor", "feature", "main"],
                          cwd=origin, env=ENV).returncode != 0

    assert "WOULD REMOVE" in verdict(prune(origin), tree)


def test_squash_verdict_names_its_evidence(origin: Path) -> None:
    """Round 121: the evidence is the commit at which the branch's changed-path
    bytes appear on BASE, not just a matching squash message."""
    tree = work_branch(origin, "feature")
    squash_merge(origin, "feature", pr=102)
    line = verdict(prune(origin), tree)
    assert "merged: content at " in line


def test_fast_forward_merged_branch_is_refused_by_design(origin: Path) -> None:
    """The one case the old test got right that this one gives up.

    A fast-forward merge leaves the branch with no commits BASE lacks -- exactly
    the shape of a worktree that never committed anything.  Refs cannot tell the
    two apart: both are ancestors of BASE, and "main has moved past me" is true
    of a month-old idle worktree too.  Since one reading deletes finished work
    and the other deletes a worker's live directory, the tie goes to keeping the
    worktree.  It costs nothing here -- PRs in this repo are squash-merged, and
    on the audited host every ahead==0 branch was an uncommitted one -- and a
    stale worktree is visible and cheap, while a deleted one is neither.
    """
    tree = work_branch(origin, "feature")
    git(origin, "merge", "-q", "--ff-only", "feature")
    commit(origin, "later.txt", "main moved on\n", "unrelated later commit")
    line = verdict(prune(origin), tree)
    assert "WOULD REMOVE" not in line
    assert "no commits of its own" in line


def test_unmerged_branch_is_kept(origin: Path) -> None:
    tree = work_branch(origin, "feature")
    commit(origin, "other.txt", "elsewhere\n", "an unrelated commit on main")
    line = verdict(prune(origin), tree)
    assert "SKIP" in line and "not found on main" in line


def test_modified_only_branch_survives_later_drift(origin: Path) -> None:
    """A branch can own a change to an existing file only.  The content check
    matches the bytes at the squash commit, so a later main commit on the same
    file must not make the landed squash look unmerged."""
    tree = origin.parent / "feature"
    git(origin, "worktree", "add", "-q", "-b", "feature", str(tree), "main")
    (tree / "README").write_text("base plus the branch's line\n")
    git(tree, "add", "README")
    git(tree, "commit", "-qm", "feature: edit the shared file")
    (tree / "README").write_text("base plus the branch's line\nand the branch's second line\n")
    git(tree, "add", "README")
    git(tree, "commit", "-qm", "feature: extend the shared file")
    squash_merge(origin, "feature", pr=112)
    commit(origin, "README",
           "base plus the branch's line\nand the branch's second line\nand a later main line\n",
           "main: moves on after the squash")
    line = verdict(prune(origin), tree)
    assert "WOULD REMOVE" in line and "content at" in line


def test_message_match_is_refuted_when_a_hunk_did_not_land(origin: Path) -> None:
    """Round 121's leftover-fix-2eb877ed2996 shape: the squash message lists the
    branch's subject, but a hunk was rewritten before the squash, so the branch
    content is NOT on main.  A subject-only heuristic would delete that work."""
    tree = work_branch(origin, "feature", commits=1)
    commit(origin, "feature-0.txt", "a different version of the work\n",
           "feature: step 0 (#111)")
    line = verdict(prune(origin), tree)
    assert "SKIP" in line
    assert "squash message matches but the branch content is not on main" in line
    assert "WOULD REMOVE" not in line


def test_partially_merged_branch_is_kept(origin: Path) -> None:
    """One commit landed, a second did not: the branch still holds unique work."""
    tree = work_branch(origin, "feature", commits=1)
    squash_merge(origin, "feature", pr=103)
    commit(tree, "extra.txt", "after the merge\n", "feature: a follow-up nobody merged")
    assert "SKIP" in verdict(prune(origin), tree)


# --- the fresh-worktree hole (criterion 2) ---------------------------------

def test_freshly_created_worktree_is_never_prunable(origin: Path) -> None:
    """Created at main, clean, no commits yet -- the 2026-11-14 incident shape.
    It must be refused with no --older-than and no marker file."""
    tree = origin.parent / "fresh"
    git(origin, "worktree", "add", "-q", "-b", "task/fresh", str(tree), "main")

    # The old criterion calls this merged, which is how it got offered.
    assert subprocess.run(["git", "merge-base", "--is-ancestor", "task/fresh", "main"],
                          cwd=origin, env=ENV).returncode == 0

    line = verdict(prune(origin), tree)
    assert "WOULD REMOVE" not in line
    assert "no commits of its own" in line


def test_fresh_worktree_stays_safe_once_main_moves_on(origin: Path) -> None:
    """Being left behind by main is not evidence the task finished."""
    tree = origin.parent / "fresh"
    git(origin, "worktree", "add", "-q", "-b", "task/fresh", str(tree), "main")
    for n in range(3):
        commit(origin, f"moved-{n}.txt", f"{n}\n", f"main moves on {n}")
    assert "WOULD REMOVE" not in verdict(prune(origin), tree)


def test_older_than_cannot_delete_a_fresh_worktree(origin: Path) -> None:
    """--older-than used to be an *alternative* to the merge test, so an old
    clean directory was deletable whatever its branch said.  It is now a further
    restriction, and cannot reach a worktree the merge test refuses."""
    tree = origin.parent / "fresh"
    git(origin, "worktree", "add", "-q", "-b", "task/fresh", str(tree), "main")
    os.utime(tree, (0, 0))  # as stale as a directory can look
    assert "WOULD REMOVE" not in verdict(prune(origin, "--older-than=1"), tree)


def test_older_than_still_restricts_a_merged_worktree(origin: Path) -> None:
    tree = work_branch(origin, "feature")
    squash_merge(origin, "feature", pr=104)
    assert "WOULD REMOVE" in verdict(prune(origin), tree)
    line = verdict(prune(origin, "--older-than=1"), tree)
    assert "WOULD REMOVE" not in line and "touched within 1d" in line


def test_older_than_without_equals_is_refused(origin: Path) -> None:
    """It used to be accepted and silently ignored, which reads as 'the filter
    ran and matched nothing'."""
    done = subprocess.run(["bash", str(SCRIPT), "--older-than", "1"], cwd=origin,
                          env={**ENV, "BASE": "main"}, capture_output=True, text=True)
    assert done.returncode == 2
    assert "--older-than=N" in done.stderr


# --- uncommitted work keeps its veto ---------------------------------------

def test_dirty_merged_worktree_is_kept(origin: Path) -> None:
    tree = work_branch(origin, "feature")
    squash_merge(origin, "feature", pr=105)
    (tree / "unsaved.txt").write_text("not committed anywhere\n")
    assert "dirty" in verdict(prune(origin), tree)


def test_ignored_evidence_blocks_a_merged_worktree(origin: Path) -> None:
    """`git status --porcelain` hides ignored paths, so results written under
    devlocal/ or runs/ were invisible to the dirty test.  On the audited host
    one worktree's whole 164 KiB of results sat in devlocal/."""
    commit(origin, ".gitignore", "/devlocal/\n", "ignore devlocal")
    tree = work_branch(origin, "feature")
    squash_merge(origin, "feature", pr=106)
    results = tree / "devlocal" / "run-01"
    results.mkdir(parents=True)
    (results / "receipt.json").write_text('{"unarchived": true}\n')

    assert git(tree, "status", "--porcelain") == "", "fixture must be invisibly dirty"
    assert "dirty" in verdict(prune(origin), tree)


def test_ordinary_ignored_files_do_not_block(origin: Path) -> None:
    """The blocking set is the evidence roots, not every ignored file: a blanket
    rule would call __pycache__ uncommitted work and nothing would ever prune."""
    commit(origin, ".gitignore", "__pycache__/\n", "ignore bytecode")
    tree = work_branch(origin, "feature")
    squash_merge(origin, "feature", pr=107)
    cache = tree / "__pycache__"
    cache.mkdir()
    (cache / "mod.cpython-313.pyc").write_bytes(b"\x00")
    assert "WOULD REMOVE" in verdict(prune(origin), tree)


def test_active_marker_blocks_a_merged_worktree(origin: Path) -> None:
    """Round 61 kept a worktree alive by making it dirty on purpose, because the
    script had no way to say "in use".  The marker is now read directly."""
    tree = work_branch(origin, "feature")
    squash_merge(origin, "feature", pr=108)
    (tree / ".ACTIVE-DO-NOT-PRUNE").write_text("round 61 in progress\n")
    git(tree, "add", "-A")
    git(tree, "commit", "-q", "-m", "feature: mark the worktree active")
    line = verdict(prune(origin), tree)
    assert "WOULD REMOVE" not in line and "ACTIVE-DO-NOT-PRUNE" in line


# --- the structural guarantees ---------------------------------------------

def test_main_checkout_is_never_a_candidate(origin: Path) -> None:
    work_branch(origin, "feature")
    assert "(main checkout)" in verdict(prune(origin), origin)


def test_dry_run_removes_nothing(origin: Path) -> None:
    tree = work_branch(origin, "feature")
    squash_merge(origin, "feature", pr=109)
    output = prune(origin)
    assert "WOULD REMOVE" in output
    assert tree.is_dir(), "a dry run must not touch the filesystem"
    assert "dry run" in output
