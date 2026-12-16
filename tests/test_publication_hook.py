"""Exercise Git's real pre-push protocol using throwaway local repositories,
and verify the hook that will actually run in this clone."""

import hashlib
import json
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
        self.file("enginetailor/models/llama/model.py", "def forward(value): return value")
        self.file(".gitignore", "/campaigns/*/**\n!/campaigns/demo/suite.json\n")
        self.file("campaigns/demo/suite.json", "{}")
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
        self.file("enginetailor/models/flux/model.py", "def forward(value): return value")
        self.file("README.md", "enginetailor.models.flux disk-cache-derived-read-only-tensors")
        self.git("commit", "-qm", "Extend the source map")
        self.git("push", "origin", "main")
        self.git("rm", "-qr", "enginetailor/models/flux")
        self.git("commit", "-qm", "Remove a model")
        self.assertIn("model family", self.git("push", "origin", "main", reject=True))
        self.file(".base-source.json", "{}")
        self.git("commit", "-qm", "Generated base")
        self.assertIn("generated base", self.git("push", "origin", "main", reject=True))
        self.assertIn("base", self.git("push", "origin", "HEAD:refs/heads/base", reject=True))

    def test_main_rejects_a_manifest_without_implementation(self):
        self.git("rm", "-q", "enginetailor/models/llama/model.py")
        self.git("commit", "-qm", "Remove runtime but retain registration")
        self.assertIn("no implementation", self.git("push", "origin", "main", reject=True))

    def test_private_refs_are_not_public_review_branches(self):
        for branch in ("task/trial", "campaign/run", "archive/snapshot", "candidate/draft"):
            with self.subTest(branch=branch):
                error = self.git("push", "origin", f"HEAD:refs/heads/{branch}", reject=True)
                self.assertIn("private experiment", error)
        self.git("checkout", "-qb", "campaign/local")
        for source in ("HEAD", "campaign/local"):
            error = self.git("push", "origin", f"{source}:refs/heads/review/topic", reject=True)
            self.assertIn("private experiment", error)
        self.git("checkout", "-q", "main")
        self.git("push", "origin", "HEAD:refs/heads/review/topic")
        self.git("push", "origin", ":refs/heads/review/topic")

    def test_base_requires_matching_profile_and_unchanged_projected_files(self):
        for name, text in (("README.md", "Guide"), ("docs/SUBSTRATE.md", "Guide"),
                           ("environments/requirements-substrate.txt", "torch"),
                           ("requirements.txt", "torch"), ("base-manifest.exclude", "")):
            self.file(name, text)
        inventory = sorted(self.git("ls-files").splitlines() + ["base-manifest.paths", ".base-source.json"])
        self.file("base-manifest.paths", "\n".join(inventory) + "\n")
        self.git("commit", "-qm", "Review the inventory")
        self.git("push", "origin", "main")
        receipt = {
            "schema_version": 2, "source_commit": self.git("rev-parse", "HEAD"),
            "source_tree": self.git("rev-parse", "HEAD^{tree}"),
            "path_manifest_blob": self.git("rev-parse", "HEAD:base-manifest.paths"),
            "exclude_manifest_blob": self.git("rev-parse", "HEAD:base-manifest.exclude"),
            "generated_files": {
                name: {"source_path": path, "blob": self.git("rev-parse", "HEAD:" + path)}
                for name, path in (("README.md", "docs/SUBSTRATE.md"),
                                   ("requirements.txt", "environments/requirements-substrate.txt"))
            },
        }
        self.file(".base-source.json", json.dumps(receipt))
        self.git("commit", "-qm", "Generate the base")
        self.git("push", "origin", "HEAD:refs/heads/base")
        self.assertIn("blocked", self.git("push", "origin", "HEAD:refs/heads/base-metal", reject=True))
        self.file("README.md", "Not from the source")
        self.git("commit", "-qm", "Modify generated file")
        self.assertIn("content", self.git("push", "origin", "HEAD:refs/heads/base", reject=True))

    def test_target_needs_exact_inventory_and_local_qualification(self):
        ref = "HEAD:refs/heads/target/demo"
        self.assertIn("target-manifest", self.git("push", "origin", ref, reject=True))
        self.git("checkout", "--orphan", "delivery")
        self.git("rm", "-qrf", ".")
        self.file("run.py", "print('demo')")
        self.file("target-spec.json", json.dumps({"source_commit": self.initial}))
        records = [{"path": name, "mode": "100644", "git_blob": self.git("rev-parse", ":" + name),
                    "role": "generated-target-file"} for name in ("run.py", "target-spec.json")]
        digest = hashlib.sha256((json.dumps(records, indent=2, sort_keys=True) + "\n").encode())
        self.file("target-manifest.json", json.dumps({
            "schema_version": 1, "files": records, "file_count": len(records),
            "inventory_sha256": digest.hexdigest(), "source_commit": self.initial,
            "branch": "target/demo",
        }))
        self.git("commit", "-qm", "Target snapshot")
        self.assertIn("qualification note", self.git("push", "origin", ref, reject=True))
        commit = self.git("rev-parse", "HEAD")
        receipt = {"schema": "enginetailor.target_delivery_qualification.v1", "status": "PASS",
                   "target_commit": commit, "source_commit": self.initial, "target_branch": "target/demo"}
        raw = json.dumps(receipt).encode()
        note = {"status": "hardware_qualified", "target_commit": commit, "receipt": "receipt.json",
                "source_commit": self.initial, "receipt_sha256": hashlib.sha256(raw).hexdigest()}
        self.git("notes", "--ref=enginetailor-target-qualification", "add", "-m", json.dumps(note))
        path = self.root / "receipt.json"
        path.write_text("{}")
        self.assertIn("receipt changed", self.git("push", "origin", ref, reject=True))
        path.write_bytes(raw)
        self.git("push", "origin", ref)
        self.assertIn("manifest", self.git("push", "origin", "HEAD:refs/heads/target/other", reject=True))
        self.file("run.py", "print('different')")
        self.git("commit", "--amend", "-q", "--no-edit")
        self.assertIn("manifest", self.git("push", "--force", "origin", ref, reject=True))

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
        self.file(pinned, '{"version": 2}')
        self.git("commit", "-qm", "Frozen input")
        self.git("push", "origin", "main")
        self.file("campaigns/demo/trace.json", "{}")
        self.git("commit", "-qm", "Raw trace")
        self.assertIn("campaign", self.git("push", "origin", "main", reject=True))
        self.file(".gitignore", "!/" + pinned + "\n!/campaigns/demo/trace.json\n")
        self.git("commit", "-qm", "Try to approve a trial record in the same change")
        self.assertIn("new campaign", self.git("push", "origin", "main", reject=True))
        self.assertIn("new campaign", self.git("push", "origin", "HEAD:refs/heads/review/pins", reject=True))

    def test_review_branch_can_retire_a_published_input_without_repinning_it(self):
        pinned = "campaigns/demo/suite.json"
        self.git("rm", "-q", pinned)
        self.file(".gitignore", "/campaigns/*/**\n")
        self.git("commit", "-qm", "Retire an unused input")
        self.git("push", "origin", "HEAD:refs/heads/review/retire")
        self.git("push", "origin", "main")
        self.file(pinned, "different material")
        self.git("commit", "-qm", "Restore a private run")
        self.git("rm", "-q", pinned)
        self.git("commit", "-qm", "Clean tip")
        self.assertIn("unpinned", self.git("push", "origin", "HEAD:refs/heads/review/retry", reject=True))

    def test_generated_logs_traces_and_local_credentials_are_never_new_inputs(self):
        for path in ("targets/demo/run.log", "targets/demo/intake.draft.json",
                     "capture.nsys-rep", "profile.trace/data", "capture.gputrace/data",
                     "nested/.netrc", "client.p12", ".npmrc"):
            with self.subTest(path=path):
                self.file(path, "local")
                self.git("commit", "-qm", "Accidentally stage a local artifact")
                self.assertIn("private record", self.git("push", "origin", "main", reject=True))
                self.git("reset", "--hard", self.initial)

    def test_dirty_worktree_cannot_hide_a_committed_record(self):
        self.file("runs/private/RESULT.md", "raw results")
        self.git("commit", "-qm", "Local experiment")
        self.git("rm", "-q", "runs/private/RESULT.md")
        self.assertIn("private record", self.git("push", "origin", "main", reject=True))

    def test_force_added_scratch_probe_stays_local(self):
        self.file("scratch/probe.py", "print('one-off probe')")
        self.git("commit", "-qm", "Force-add a local probe")
        error = self.git("push", "origin", "HEAD:refs/heads/review/demo", reject=True)
        self.assertIn("scratch/probe.py", error)
        self.assertIn("private record", error)

    def test_installer_preserves_existing_hook(self):
        hook = self.root / ".git/hooks/pre-push"
        hook.write_text("custom hook", encoding="utf-8")
        result = subprocess.run([sys.executable, CHECK, "--install"], cwd=self.root,
                                env=self.env, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(hook.read_text(), "custom hook")

    def test_upgrade_only_replaces_a_known_checker(self):
        name = "scripts/check_publication.py"
        self.file(name, CHECK.read_text())
        self.git("commit", "-qm", "Record the original checker")
        self.file(name, CHECK.read_text() + "\n")
        self.git("commit", "-qm", "Review checker update")
        subprocess.run([sys.executable, self.root / name, "--install"], cwd=self.root,
                       env=self.env, check=True)
        self.assertEqual((self.root / ".git/hooks/pre-push").read_bytes(), (self.root / name).read_bytes())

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
