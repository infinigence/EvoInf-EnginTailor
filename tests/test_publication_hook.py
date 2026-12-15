"""Exercise Git's real pre-push protocol using throwaway local repositories,
and verify the hook that will actually run in this clone."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CHECK = Path(__file__).resolve().parents[1] / "scripts/check_publication.py"


class PublicationHook(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        self.env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "Test Author")
        self.git("config", "user.email", "author@example.org")
        self.git("init", "--bare", "-q", "remote.git")
        self.git("remote", "add", "origin", str(self.root / "remote.git"))
        subprocess.run([sys.executable, CHECK, "--install"], cwd=self.root, env=self.env, check=True)
        self.file("enginetailor/models/llama/family.py", "MANIFEST = None")
        self.git("commit", "-qm", "Initial public model")
        self.git("push", "origin", "main")
        self.initial = self.git("rev-parse", "HEAD")

    def git(self, *args, reject=False):
        result = subprocess.run(["git", *args], cwd=self.root, env=self.env,
                                text=True, capture_output=True)
        if reject:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Publication blocked:", result.stderr)
            return result.stderr
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def file(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        self.git("add", "-f", "--", name)

    def test_add_family_but_do_not_replace_main_with_base(self):
        self.file("enginetailor/models/flux/family.py", "MANIFEST = None")
        self.file("README.md", "enginetailor.models.flux disk-cache-derived-read-only-tensors")
        self.git("commit", "-qm", "Extend the source map")
        self.git("push", "origin", "main")
        self.git("rm", "-qr", "enginetailor/models/flux")
        self.git("commit", "-qm", "Remove a model")
        self.assertIn("model family", self.git("push", "origin", "main", reject=True))
        self.file(".base-source.json", "{}")
        self.git("commit", "-qm", "Generated base")
        self.assertIn("generated base", self.git("push", "origin", "main", reject=True))
        self.git("push", "origin", "HEAD:refs/heads/base")

    def test_removed_secret_blocks_entire_multi_ref_push(self):
        marker = "github_" + "pat_" + "x" * 36
        self.file("tests/new fixture.txt", marker)
        self.git("commit", "-qm", "Temporary input")
        self.git("rm", "-q", "tests/new fixture.txt")
        self.git("commit", "-qm", "Clean tip")
        error = self.git("push", "origin", "main", "HEAD:refs/heads/other", reject=True)
        self.assertIn("credential", error)
        self.assertNotIn(marker, error)
        self.assertEqual(self.git("ls-remote", "--heads", "origin"), self.initial + "\trefs/heads/main")

    def test_tag_annotation_and_commit_message(self):
        marker = "/Users" + "/private-example/research"
        self.git("tag", "-a", "paper", "-m", marker)
        self.assertIn(":tag:", self.git("push", "origin", "refs/tags/paper", reject=True))
        self.git("commit", "--allow-empty", "-qm", marker)
        self.assertIn(":commit:", self.git("push", "origin", "HEAD:refs/heads/review", reject=True))

    def test_explicit_pin_does_not_admit_neighboring_run_files(self):
        pinned = "campaigns/demo/suite.json"
        self.file(".gitignore", "/campaigns/*/**\n!/" + pinned + "\n")
        self.file(pinned, "{}")
        self.git("commit", "-qm", "Frozen input")
        self.git("push", "origin", "main")
        self.file("campaigns/demo/trace.json", "{}")
        self.git("commit", "-qm", "Raw trace")
        self.assertIn("campaign", self.git("push", "origin", "main", reject=True))

    def test_dirty_worktree_cannot_hide_a_committed_record(self):
        self.file("runs/private/RESULT.md", "raw results")
        self.git("commit", "-qm", "Local experiment")
        self.git("rm", "-q", "runs/private/RESULT.md")
        self.assertIn("private record", self.git("push", "origin", "main", reject=True))

    def test_installer_preserves_existing_hook(self):
        hook = self.root / ".git/hooks/pre-push"
        hook.write_text("custom hook", encoding="utf-8")
        result = subprocess.run([sys.executable, CHECK, "--install"], cwd=self.root,
                                env=self.env, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(hook.read_text(), "custom hook")

    def test_policy_source_is_scanned_without_exempting_new_values(self):
        name = "scripts/check_publication.py"
        source = CHECK.read_text()
        self.file(name, source)
        self.git("commit", "-qm", "Install reviewed policy")
        self.git("push", "origin", "main")
        self.file(name, source + '\npath = "/Users' + '/private-example/work"\n')
        self.git("commit", "-qm", "Accidental local path")
        self.assertIn("local home directory", self.git("push", "origin", "main", reject=True))

    def test_installed_hook_matches_the_policy_source(self):
        """A hook copied by an earlier --install keeps the rules of that day, and a
        policy file is self-stripped only where its literal is a substring of the
        checker's own rules. A stale copy therefore stops matching, leaks its rule
        literals into the scan, and blocks the next push with an unrelated label."""
        repository = CHECK.parents[1]
        configured = subprocess.run(["git", "config", "--get", "core.hooksPath"],
                                    cwd=repository, capture_output=True)
        if configured.returncode == 0:
            self.skipTest("custom core.hooksPath: integrate the checker into your existing hook")
        path = subprocess.run(["git", "rev-parse", "--git-path", "hooks/pre-push"],
                              cwd=repository, capture_output=True, text=True, check=True).stdout.strip()
        hook = Path(path)
        if not hook.is_absolute():
            hook = repository / hook
        if not hook.exists():
            self.skipTest("no pre-push hook installed in this clone")
        self.assertEqual(
            hook.read_bytes(), CHECK.read_bytes(),
            "stale pre-push hook: rerun python3 scripts/check_publication.py --install")
