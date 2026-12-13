from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from orchestrate.campaign import merge


def _archive_script_environment(root: Path) -> dict[str, str]:
    """Resolve archive.sh's bare python to this suite's original interpreter."""
    shim_dir = root / "interpreter-bin"
    shim_dir.mkdir(exist_ok=True)
    launcher = shim_dir / "python"
    # A relocated symlink loses the venv's pyvenv.cfg discovery. Exec the
    # original interpreter path so both its executable and prefix are preserved.
    launcher.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    launcher.chmod(0o755)
    return {"PATH": os.pathsep.join([str(shim_dir), os.environ.get("PATH", "")])}


class _GitFixture:
    def __init__(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.repo = Path(self.tempdir.name) / "repo"
        self.repo.mkdir()
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")
        (self.repo / "code.py").write_text("value = 1\n")
        self.git("add", "code.py")
        self.git("commit", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD").stdout.strip()
        self.git("switch", "-qc", "task/sample")
        (self.repo / ".task-base").write_text(self.base + "\n")

    def git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(self.repo), *args],
            check=True,
            capture_output=True,
            text=True,
        )

    def close(self) -> None:
        self.tempdir.cleanup()


class MergeArtifactPreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = _GitFixture()
        self.repo_patch = mock.patch.object(merge, "REPO", self.fx.repo)
        self.repo_patch.start()

    def tearDown(self) -> None:
        self.repo_patch.stop()
        self.fx.close()

    def test_root_result_is_accepted_as_archive_only_handoff(self):
        (self.fx.repo / "RESULT.md").write_text("worker result\n")
        self.fx.git("add", "RESULT.md")
        self.fx.git("commit", "-qm", "commit root result")

        ready, reason = merge._preflight_worker_artifacts(
            self.fx.repo,
            "task/sample",
            base_commit=self.fx.base,
            candidate_commit=self.fx.git(
                "rev-parse", "task/sample"
            ).stdout.strip(),
        )

        self.assertTrue(ready, reason)
        self.assertIn("archive-only", reason)
        self.assertEqual(self.fx.git("rev-parse", "main").stdout.strip(), self.fx.base)

    def test_evidence_tree_is_accepted_as_archive_only_handoff(self):
        evidence = self.fx.repo / "evidence" / "gate.log"
        evidence.parent.mkdir()
        evidence.write_text("GATE PASS\n")
        self.fx.git("add", "evidence/gate.log")
        self.fx.git("commit", "-qm", "commit raw evidence")

        ready, reason = merge._preflight_worker_artifacts(
            self.fx.repo,
            "task/sample",
            base_commit=self.fx.base,
            candidate_commit=self.fx.git(
                "rev-parse", "task/sample"
            ).stdout.strip(),
        )

        self.assertTrue(ready, reason)
        self.assertIn("archive-only", reason)
        self.assertEqual(self.fx.git("rev-parse", "main").stdout.strip(), self.fx.base)

    def test_any_worker_archive_is_rejected_before_main_moves(self):
        evidence = self.fx.repo / "runs" / "sample" / "evidence.bin"
        evidence.parent.mkdir(parents=True)
        evidence.write_bytes(b"\x00worker evidence\xff")
        self.fx.git("add", "runs/sample/evidence.bin")
        self.fx.git("commit", "-qm", "commit run evidence")

        ready, reason = merge._preflight_worker_artifacts(
            self.fx.repo,
            "task/sample",
            base_commit=self.fx.base,
            candidate_commit=self.fx.git(
                "rev-parse", "task/sample"
            ).stdout.strip(),
        )

        self.assertFalse(ready)
        self.assertIn("runs/sample/evidence.bin", reason)
        self.assertEqual(self.fx.git("rev-parse", "main").stdout.strip(), self.fx.base)

    def test_source_only_change_is_allowed(self):
        (self.fx.repo / "code.py").write_text("value = 2\n")
        self.fx.git("add", "code.py")
        self.fx.git("commit", "-qm", "candidate")

        ready, reason = merge._preflight_worker_artifacts(
            self.fx.repo,
            "task/sample",
            base_commit=self.fx.base,
            candidate_commit=self.fx.git(
                "rev-parse", "task/sample"
            ).stdout.strip(),
        )

        self.assertTrue(ready, reason)

    def test_squash_integration_excludes_archive_only_artifacts_from_main_history(self):
        (self.fx.repo / "code.py").write_text("value = 2\n")
        (self.fx.repo / "RESULT.md").write_text("worker result\n")
        evidence = self.fx.repo / "evidence" / "gate.log"
        evidence.parent.mkdir()
        evidence.write_text("GATE PASS\n")
        self.fx.git("add", "code.py", "RESULT.md", "evidence/gate.log")
        self.fx.git("commit", "-qm", "verified worker result")
        branch_head = self.fx.git("rev-parse", "HEAD").stdout.strip()
        self.fx.git("switch", "-q", "main")

        integrated, reason = merge._squash_worker_source(
            "task/sample", "campaign: integrate verified source"
        )

        self.assertTrue(integrated, reason)
        self.assertEqual((self.fx.repo / "code.py").read_text(), "value = 2\n")
        self.assertFalse((self.fx.repo / "RESULT.md").exists())
        self.assertFalse((self.fx.repo / "evidence").exists())
        self.assertNotEqual(self.fx.git("rev-parse", "HEAD").stdout.strip(), self.fx.base)
        self.assertEqual(
            len(self.fx.git("rev-list", "--parents", "-n", "1", "HEAD").stdout.split()),
            2,
            "sanitized integration must be a one-parent commit",
        )
        self.assertEqual(
            self.fx.git("log", "--format=%H", "main", "--", "RESULT.md").stdout,
            "",
            "worker RESULT commit must not become an ancestor of main",
        )
        self.assertNotIn(
            branch_head,
            set(self.fx.git("rev-list", "main").stdout.splitlines()),
        )

    def test_branch_movement_from_candidate_pin_is_rejected(self):
        (self.fx.repo / "code.py").write_text("value = 2\n")
        self.fx.git("add", "code.py")
        self.fx.git("commit", "-qm", "candidate")
        candidate = self.fx.git("rev-parse", "HEAD").stdout.strip()

        (self.fx.repo / "code.py").write_text("value = 3\n")
        self.fx.git("add", "code.py")
        self.fx.git("commit", "-qm", "moved")
        ready, reason = merge._preflight_worker_artifacts(
            self.fx.repo,
            "task/sample",
            base_commit=self.fx.base,
            candidate_commit=candidate,
        )

        self.assertFalse(ready)
        self.assertIn("moved from pinned candidate_commit", reason)

    def test_old_worker_cannot_restore_a_retired_ledger(self):
        ledger = self.fx.repo / "EXPERIENCE.md"
        self.fx.git("switch", "-q", "main")
        ledger.write_text("legacy\n")
        self.fx.git("add", "EXPERIENCE.md")
        self.fx.git("commit", "-qm", "old base")
        self.fx.git("switch", "-q", "task/sample")
        self.fx.git("merge", "-q", "main")
        ledger.write_text("legacy worker entry\n")
        (self.fx.repo / "code.py").write_text("value = 2\n")
        self.fx.git("commit", "-qam", "old worker result")
        self.fx.git("switch", "-q", "main")
        self.fx.git("rm", "-q", "EXPERIENCE.md")
        self.fx.git("commit", "-qm", "retire ledger")
        integrated, reason = merge._squash_worker_source("task/sample", "integrate code")
        self.assertTrue(integrated, reason)
        self.assertFalse(ledger.exists())
        self.assertEqual((self.fx.repo / "code.py").read_text(), "value = 2\n")

    def test_experience_edits_are_kept_ours_even_on_squash_conflict(self):
        self.fx.git("switch", "-q", "main")
        (self.fx.repo / "EXPERIENCE.md").write_text("# EXPERIENCE\n\nmain line\n")
        self.fx.git("add", "EXPERIENCE.md")
        self.fx.git("commit", "-qm", "main ledger advance")
        self.fx.base = self.fx.git("rev-parse", "HEAD").stdout.strip()

        self.fx.git("switch", "-q", "task/sample")
        self.fx.git("merge", "-q", "main")
        (self.fx.repo / ".task-base").write_text(self.fx.base + "\n")
        (self.fx.repo / "code.py").write_text("value = 2\n")
        (self.fx.repo / "EXPERIENCE.md").write_text(
            "# EXPERIENCE\n\nmain line\nworker line\n"
        )
        self.fx.git("add", "code.py", "EXPERIENCE.md")
        self.fx.git("commit", "-qm", "worker source + ledger")

        self.fx.git("switch", "-q", "main")
        (self.fx.repo / "EXPERIENCE.md").write_text(
            "# EXPERIENCE\n\nmain line\nfalse-archive residue\n"
        )
        self.fx.git("add", "EXPERIENCE.md")
        self.fx.git("commit", "-qm", "false archive residue")

        integrated, reason = merge._squash_worker_source(
            "task/sample", "campaign: integrate verified source"
        )

        self.assertTrue(integrated, reason)
        self.assertEqual((self.fx.repo / "code.py").read_text(), "value = 2\n")
        self.assertEqual(
            (self.fx.repo / "EXPERIENCE.md").read_text(),
            "# EXPERIENCE\n\nmain line\nfalse-archive residue\n",
        )
        self.assertNotIn(
            "worker line",
            (self.fx.repo / "EXPERIENCE.md").read_text(),
        )


class _ProvenanceFixture:
    """A real repo shaped like `main`: archived runs plus their built index."""

    def __init__(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.repo = Path(self.tempdir.name) / "repo"
        (self.repo / "scripts").mkdir(parents=True)
        (self.repo / "runs").mkdir()
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")
        self.generator = self.repo / "scripts" / "build_run_index.py"
        shutil.copy2(
            Path(__file__).resolve().parents[1] / "scripts" / "build_run_index.py",
            self.generator,
        )
        (self.repo / "code.py").write_text("value = 1\n")
        self.write_run("earlier-run", "STOP")
        self.git("add", "-A")
        self.git("commit", "-qm", "seed archived run")
        self.generate_index()
        self.git("add", "runs/INDEX.md")
        self.git("commit", "-qm", "build run index")

    def git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(self.repo), *args],
            check=True,
            capture_output=True,
            text=True,
        )

    def write_run(self, slug: str, verdict: str) -> Path:
        run = self.repo / "runs" / slug
        run.mkdir(parents=True, exist_ok=True)
        (run / "RESULT.md").write_text(f"# RESULT — {slug}\n\nVerdict: {verdict}\n")
        return run

    def generate_index(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(self.generator), *args],
            cwd=str(self.repo),
            capture_output=True,
            text=True,
            check=False,
        )

    def head(self) -> str:
        return self.git("rev-parse", "HEAD").stdout.strip()

    def committed_paths(self) -> list[str]:
        return self.git(
            "show", "--name-only", "--format=", "HEAD"
        ).stdout.split()

    def index_text(self) -> str:
        return (self.repo / "runs" / "INDEX.md").read_text()

    def close(self) -> None:
        self.tempdir.cleanup()


class RunIndexProvenanceTests(unittest.TestCase):
    """runs/INDEX.md is produced by the archive commit, not by a follow-up.

    CI runs ``build_run_index.py --check``; these cover the producer side so a
    campaign cannot archive a run behind a stale or owner-contaminated index.
    """

    def setUp(self) -> None:
        self.fx = _ProvenanceFixture()
        self.repo_patch = mock.patch.object(merge, "REPO", self.fx.repo)
        self.repo_patch.start()
        self.fx.write_run("new-run", "WIN")

    def tearDown(self) -> None:
        self.repo_patch.stop()
        self.fx.close()

    def _assert_fails_closed(self, fragment: str) -> None:
        head = self.fx.head()
        index_before = self.fx.index_text()

        committed, log = merge._commit_provenance("new-run")

        self.assertFalse(committed, log)
        self.assertIn(fragment, log)
        self.assertEqual(self.fx.head(), head, "no provenance commit may exist")
        self.assertEqual(self.fx.index_text(), index_before)

    def test_archived_run_lands_with_a_current_index(self):
        committed, log = merge._commit_provenance("new-run")

        self.assertTrue(committed, log)
        self.assertEqual(
            sorted(self.fx.committed_paths()),
            ["runs/INDEX.md", "runs/new-run/RESULT.md"],
        )
        self.assertIn("new-run", self.fx.index_text())
        check = self.fx.generate_index("--check")
        self.assertEqual(check.returncode, 0, check.stdout + check.stderr)

    def test_repeated_archive_stays_current_without_duplicating_the_run(self):
        first, log = merge._commit_provenance("new-run")
        self.assertTrue(first, log)

        previous = self.fx.head()
        second, log = merge._commit_provenance("new-run")

        self.assertTrue(second, log)
        self.assertEqual(self.fx.head(), previous)
        self.assertFalse((self.fx.repo / "EXPERIENCE.md").exists())
        self.assertEqual(self.fx.index_text().count("`new-run`"), 1)
        check = self.fx.generate_index("--check")
        self.assertEqual(check.returncode, 0, check.stdout + check.stderr)

    def test_first_archive_creates_index_without_importing_local_ledger(self):
        self.fx.git("rm", "-q", "runs/INDEX.md")
        self.fx.git("commit", "-qm", "fixture predates index")
        ledger = self.fx.repo / "EXPERIENCE.md"
        ledger.write_text("private local notes\n")
        committed, log = merge._commit_provenance("new-run")
        self.assertTrue(committed, log)
        self.assertEqual(sorted(self.fx.committed_paths()), ["runs/INDEX.md", "runs/new-run/RESULT.md"])
        self.assertEqual(ledger.read_text(), "private local notes\n")
        self.assertEqual(self.fx.generate_index("--check").returncode, 0)

    def test_generator_failure_leaves_no_provenance_commit(self):
        self.fx.generator.write_text("import sys\nsys.exit(3)\n")
        self.fx.git("add", "scripts/build_run_index.py")
        self.fx.git("commit", "-qm", "generator broken on main")

        head = self.fx.head()
        committed, log = merge._commit_provenance("new-run")

        self.assertFalse(committed, log)
        self.assertIn("run index generation failed", log)
        self.assertEqual(self.fx.head(), head)
        self.assertNotIn(
            "runs/new-run/RESULT.md",
            self.fx.git("log", "--name-only", "--format=").stdout,
        )

    def test_commit_failure_is_not_reported_as_an_archived_run(self):
        hook = self.fx.repo / ".git" / "hooks" / "pre-commit"
        hook.parent.mkdir(parents=True, exist_ok=True)
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)

        head = self.fx.head()
        committed, log = merge._commit_provenance("new-run")

        self.assertFalse(committed, log)
        self.assertEqual(self.fx.head(), head)

    def test_missing_generator_is_reported_instead_of_a_stale_index(self):
        self.fx.git("rm", "-q", "scripts/build_run_index.py")
        self.fx.git("commit", "-qm", "generator removed")

        self._assert_fails_closed("scripts/build_run_index.py missing")

    def test_unrelated_owner_work_survives_the_provenance_commit(self):
        (self.fx.repo / "code.py").write_text("value = 2\n")
        (self.fx.repo / "staged.py").write_text("STAGED = True\n")
        self.fx.git("add", "staged.py")
        (self.fx.repo / "notes.txt").write_text("owner scratch\n")
        (self.fx.repo / "runs" / "untracked-draft").mkdir()
        (self.fx.repo / "runs" / "untracked-draft" / "RESULT.md").write_text(
            "# RESULT — untracked-draft\n\nVerdict: DRAFT\n"
        )

        committed, log = merge._commit_provenance("new-run")

        self.assertTrue(committed, log)
        self.assertEqual(
            sorted(self.fx.committed_paths()),
            ["runs/INDEX.md", "runs/new-run/RESULT.md"],
        )
        self.assertEqual((self.fx.repo / "code.py").read_text(), "value = 2\n")
        self.assertEqual(
            (self.fx.repo / "notes.txt").read_text(), "owner scratch\n"
        )
        status = self.fx.git("status", "--porcelain=v1", "-uall").stdout
        self.assertIn(" M code.py", status)
        self.assertIn("A  staged.py", status)
        self.assertIn("?? notes.txt", status)
        # Untracked run drafts are invisible to `git ls-files`, so they are not
        # a generator input and must neither block nor enter the index.
        self.assertIn("?? runs/untracked-draft/RESULT.md", status)
        self.assertNotIn("untracked-draft", self.fx.index_text())

    def test_dirty_run_index_is_never_overwritten(self):
        (self.fx.repo / "runs" / "INDEX.md").write_text("owner draft index\n")

        self._assert_fails_closed("runs/INDEX.md")

    def test_locally_edited_run_document_fails_closed(self):
        (self.fx.repo / "runs" / "earlier-run" / "RESULT.md").write_text(
            "# RESULT — earlier-run\n\nVerdict: RETHINKING\n"
        )

        self._assert_fails_closed("runs/earlier-run/RESULT.md")

    def test_unrelated_staged_run_addition_fails_closed(self):
        self.fx.write_run("owner-staged-run", "STOP")
        self.fx.git("add", "runs/owner-staged-run")

        self._assert_fails_closed("runs/owner-staged-run/RESULT.md")
        self.assertIn(
            "A  runs/owner-staged-run/RESULT.md",
            self.fx.git("status", "--porcelain=v1").stdout,
        )

    def test_locally_modified_generator_fails_closed(self):
        self.fx.generator.write_text(
            self.fx.generator.read_text() + "\n# operator experiment\n"
        )

        self._assert_fails_closed("scripts/build_run_index.py")


class ArchiveCopyTests(unittest.TestCase):
    def test_destination_collision_is_contained_without_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "source"
            destination = root / "destination"
            source.mkdir()
            destination.mkdir()
            (source / "RESULT.md").write_text("new\n")
            (destination / "RESULT.md").write_text("existing\n")

            copied, log = merge._copy_archive(source, destination)

            self.assertFalse(copied)
            self.assertIn("archive copy failed", log)
            self.assertEqual((destination / "RESULT.md").read_text(), "existing\n")


class ArchiveEvidenceLimitTests(unittest.TestCase):
    def test_oversized_file_fails_before_partial_archive(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            subprocess.run(
                ["git", "-C", str(repo), "init", "-q", "-b", "main"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.name", "Test"],
                check=True,
            )
            orchestrate = repo / "orchestrate"
            orchestrate.mkdir()
            shutil.copy2(
                Path(__file__).resolve().parents[1] / "orchestrate" / "archive.sh",
                orchestrate / "archive.sh",
            )
            shutil.copy2(
                Path(__file__).resolve().parents[1]
                / "orchestrate"
                / "archive_intake.py",
                orchestrate / "archive_intake.py",
            )
            (repo / "code.py").write_text("value = 1\n")
            subprocess.run(
                ["git", "-C", str(repo), "add", "."],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-qm", "base"],
                check=True,
            )

            worktree = root / "enginetailor-big"
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo),
                    "worktree",
                    "add",
                    "-qb",
                    "task/big",
                    str(worktree),
                ],
                check=True,
            )
            evidence = worktree / "runs" / "big" / "raw.bin"
            evidence.parent.mkdir(parents=True)
            evidence.write_bytes(b"x" * 17)

            result = subprocess.run(
                ["bash", str(orchestrate / "archive.sh"), "big"],
                cwd=repo,
                env={
                    **_archive_script_environment(root),
                    "ENGINETAILOR_ARCHIVE_EVIDENCE_MAX_FILE_BYTES": "16",
                    "ENGINETAILOR_ARCHIVE_EVIDENCE_MAX_BYTES": "64",
                },
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("exceeds per-file archive limit", result.stderr)
            self.assertIn("URI/SHA-256/byte-size manifest", result.stderr)
            self.assertFalse((repo / "runs" / "big").exists())

            cache_worktree = root / "enginetailor-cache"
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo),
                    "worktree",
                    "add",
                    "-qb",
                    "task/cache",
                    str(cache_worktree),
                ],
                check=True,
            )
            cache = cache_worktree / "runs" / "cache" / "cache-accepted"
            cache.mkdir(parents=True)
            (cache / "generated.py").write_text("value = 1\n")

            rejected = subprocess.run(
                ["bash", str(orchestrate / "archive.sh"), "cache"],
                cwd=repo,
                env=_archive_script_environment(root),
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("external-only evidence", rejected.stderr)
            self.assertIn("URI/content key", rejected.stderr)
            self.assertFalse((repo / "runs" / "cache").exists())

    def test_archive_script_preserves_test_interpreter_and_environment(self):
        with tempfile.TemporaryDirectory() as td:
            env = _archive_script_environment(Path(td))
            # Keep shell tools available without relying on an ambient Python.
            env["PATH"] = os.pathsep.join(
                [env["PATH"].split(os.pathsep)[0], "/usr/bin", "/bin"]
            )
            probe = subprocess.run(
                [
                    "python", "-c",
                    "import json, sys; "
                    "print(json.dumps([sys.executable, sys.prefix, sys.base_prefix]))",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(
                json.loads(probe.stdout),
                [sys.executable, sys.prefix, sys.base_prefix],
            )


if __name__ == "__main__":
    unittest.main()
