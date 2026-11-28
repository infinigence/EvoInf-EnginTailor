"""CPU evidence controls; fake gate output never asserts hardware qualification."""
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from orchestrate.campaign import supervisor
from orchestrate.campaign.verification_evidence import Capture, validate_record

class VerificationEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name).resolve() / "repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "-q", "-b", "main", str(self.repo)], check=True)
        subprocess.run(["git", "-C", str(self.repo), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "config", "user.email", "test@example.com"], check=True)
        self.tools = self.repo / "orchestrate/verify.sh"
        self.tools.parent.mkdir()
        self.tools.write_text("# fixture only\n")
        family = self.repo / "enginetailor/models/llama"
        family.mkdir(parents=True)
        (family / "gate.py").write_text("# registered fixture\n")
        subprocess.run(["git", "-C", str(self.repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.repo), "commit", "-qm", "fixture"], check=True)
        self.wt = self.repo.parent / "worker"
        runtime = self.wt / "enginetailor/models/llama"
        runtime.mkdir(parents=True)
        self.source = runtime / "candidate.py"
        self.source.write_text("# exact candidate fixture\n")
        self.task = {"base_commit": "a" * 40, "candidate_commit": "b" * 40,
                     "worktree": str(self.wt), "source_change_paths": [],
                     "gpu": 0, "gpus": [0], "verify_env": {},
                     "verification_deadline_unix": time.time() + 10}
        self.root = self.repo / "campaigns/test/independent-verification/sample"
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(mock.patch("orchestrate.verify_config.resolve", return_value={"gate_module": "enginetailor.models.llama.gate"}))

    def capture(self):
        return Capture(self.repo, self.root, "sample", self.task, "b" * 40, {})

    def test_measurement_task_binds_registered_family_and_complete_raw_output(self):
        capture = self.capture()
        result = subprocess.CompletedProcess([], 0,
            'MEASUREMENT_JSON {"fixture":true}\n' + 'diagnostic\n' * 20 + 'ALL GREEN\n', 'full stderr\n')
        capture.persist(result)
        record = capture.finish(True, "CPU fixture green")
        data = json.loads((self.repo / record["path"]).read_text())
        self.assertTrue(data["green"])
        self.assertEqual(capture.stdout.read_text(), result.stdout)
        self.assertEqual(capture.stderr.read_text(), result.stderr)
        self.assertIn("enginetailor/models/llama/gate.py", [r["path"] for r in data["tools_before"]])
        self.assertEqual([r["path"] for r in data["source_before"]], ["enginetailor/models/llama/candidate.py"])
        self.assertEqual(data["source_before"], data["source_after"])

    def test_tool_fix_on_main_after_verification_keeps_the_receipt_valid(self):
        # The receipt binds the tools that ran; a later fix on main is a new commit,
        # not tampering with this verification (docs/HASHING.md).
        capture = self.capture()
        capture.persist(subprocess.CompletedProcess([], 0, "MEASUREMENT_JSON {}\nALL GREEN\n", "stderr\n"))
        record = capture.finish(True, "CPU fixture green")
        self.tools.write_text(self.tools.read_text() + "# later fix on main\n")
        validate_record(self.repo, record, self.task, "b" * 40)
        self.source.write_text(self.source.read_text() + "# candidate drift\n")
        with self.assertRaisesRegex(ValueError, "bound file changed"):
            validate_record(self.repo, record, self.task, "b" * 40)

    def test_tool_and_runtime_mutations_cannot_be_green(self):
        for path in (self.tools, self.source):
            with self.subTest(path=path.name):
                capture = self.capture()
                path.write_text(path.read_text() + "# mutation\n")
                record = capture.finish(True, "a gate green marker cannot override source drift")
                self.assertFalse(record["green"])
                self.assertFalse(json.loads((capture.directory / "receipt.json").read_text())["source_tools_unchanged"])

    def run_verify(self, capture_error=False, **patches):
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(supervisor, "REPO", self.repo))
            stack.enter_context(mock.patch.object(supervisor, "VERIFY", self.tools))
            stack.enter_context(mock.patch.object(supervisor, "trusted_verify_env", return_value=({}, "")))
            stack.enter_context(mock.patch.object(supervisor.commit_pin, "validate_task_material", side_effect=patches.get("material", [(True, ""), (True, ""), (True, "")])))
            stack.enter_context(mock.patch.object(supervisor.commit_pin, "validate_candidate", side_effect=patches.get("candidate", [("b" * 40, "")] * 3)))
            stack.enter_context(mock.patch.object(supervisor, "worktree_clean", side_effect=patches.get("clean", [(True, "")] * 3)))
            stack.enter_context(mock.patch.object(supervisor.gpu, "exclusive_locks", return_value=contextlib.nullcontext()))
            run = stack.enter_context(mock.patch.object(supervisor, "_run_before_deadline", side_effect=patches.get("run", [subprocess.CompletedProcess([], 0, "MEASUREMENT_JSON {}\nALL GREEN\n", "fixture stderr\n")])))
            if capture_error:
                stack.enter_context(mock.patch.object(Capture, "finish", side_effect=OSError("receipt write failed")))
            result = supervisor.run_verify("sample", self.task, evidence_root=self.root)
        return result, run

    def test_every_post_capture_refusal_finalizes_non_green(self):
        scenarios = {
            "material": {"material": [(True, ""), (False, "material moved")]},
            "candidate": {"candidate": [("b" * 40, ""), (None, "ref moved")]},
            "clean": {"clean": [(True, ""), (False, "worktree dirty")]},
            "timeout": {"run": [TimeoutError("bounded fixture timeout")]},
            "Popen failure": {"run": [OSError("unable to start fixture")]},
        }
        for name, kwargs in scenarios.items():
            with self.subTest(name=name):
                result, _ = self.run_verify(**kwargs)
                self.assertFalse(result[0])
                record = self.task["verify_evidence"]
                data = json.loads((self.repo / record["path"]).read_text())
                self.assertEqual(data["status"], "complete")
                self.assertFalse(data["green"])
                self.assertEqual(len(data["raw_output"]), 2)

    def test_broker_deadline_refusal_finalizes_non_green(self):
        self.task.update(gpu_allocator="broker", verification_deadline_unix=time.time() - 1)
        result, run = self.run_verify()
        self.assertFalse(result[0])
        run.assert_not_called()
        data = json.loads((self.repo / self.task["verify_evidence"]["path"]).read_text())
        self.assertEqual(data["status"], "complete")
        self.assertFalse(data["green"])

    def test_capture_write_failure_blocks_green(self):
        result, _ = self.run_verify(capture_error=True)
        self.assertFalse(result[0])
        self.assertIn("capture finalization failed", self.task["verify_evidence"]["error"])
        self.assertTrue(any(self.root.rglob("stdout.log")))

    def test_streaming_failure_and_timeout_retain_partial_stdout_stderr(self):
        for script, deadline, expected in (
            ('print("MEASUREMENT_JSON fixture",flush=True);print("full stderr",file=__import__("sys").stderr,flush=True);raise SystemExit(7)', time.time() + 5, 7),
            ('print("partial stdout",flush=True);print("partial stderr",file=__import__("sys").stderr,flush=True);__import__("time").sleep(10)', time.time() + .2, None),
        ):
            capture = self.capture()
            try:
                result = supervisor._run_before_deadline([sys.executable, "-c", script], env=dict(os.environ), deadline=deadline,
                    stdout_path=capture.stdout, stderr_path=capture.stderr)
                self.assertEqual(result.returncode, expected)
                capture.persist(result)
            except TimeoutError:
                self.assertIsNone(expected)
            record = capture.finish(False, "fixture rejection")
            self.assertFalse(record["green"])
            self.assertTrue(capture.stdout.read_text())
            self.assertTrue(capture.stderr.read_text())

    def test_receipt_validator_rejects_raw_tamper_and_stale_commit(self):
        capture = self.capture()
        capture.persist(subprocess.CompletedProcess([], 0, "ALL GREEN\n", "raw stderr\n"))
        record = capture.finish(True, "fixture")
        validate_record(self.repo, record, self.task, "b" * 40)
        with self.assertRaises(ValueError):
            validate_record(self.repo, record, self.task, "c" * 40)
        capture.stdout.write_text("tampered")
        with self.assertRaises(ValueError):
            validate_record(self.repo, record, self.task, "b" * 40)

    def test_missing_and_nonregular_raw_stream_cannot_return_green(self):
        for kind in ("missing", "directory", "symlink"):
            with self.subTest(kind=kind):
                capture = self.capture()
                capture.stdout.unlink()
                if kind == "directory":
                    capture.stdout.mkdir()
                elif kind == "symlink":
                    capture.stdout.symlink_to(self.tools)
                record = capture.finish(True, "raw stream must exist and be regular")
                self.assertFalse(record["green"])
                data = json.loads((capture.directory / "receipt.json").read_text())
                self.assertTrue(any("error" in r for r in data["raw_output"]))
