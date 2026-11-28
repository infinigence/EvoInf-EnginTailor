"""Task preflight reads a registered gate from its immutable execution base."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

from orchestrate import task_contract
from orchestrate.gate_registry import GATES
from orchestrate.task_contract import TaskContractError, compile_task_contract, verify_compiled_contract

TASK = '''---
task_contract_version: 2
change_class: measurement
source_change_paths:
integration_policy: archive_only
model: local-test
hardware: CPU fixture
workload: fixed fixture
primary_metric: request_ms
metric_direction: lower
benchmark_command: "python -m enginetailor.models.llama.bench"
benchmark_repeats: 5
win_bar: "anchor: unchanged quality"
headroom_citation: fixture.json
budget_limit: "1min / 1 measurement"
gate_module: enginetailor.models.llama.gate
gate_command: "python -m enginetailor.models.llama.gate"
precision: bf16
---
'''


class GateSourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.git("init", "--quiet")
        self.git("config", "user.name", "Gate test")
        self.git("config", "user.email", "gate-test@example.invalid")
        self.gate = self.root / "enginetailor/models/llama/gate.py"
        self.gate.parent.mkdir(parents=True)
        self.gate.write_text("# fixture gate\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "gate present")
        self.present = self.git("rev-parse", "HEAD")
        self.tree = self.git("rev-parse", "HEAD^{tree}")
        self.git("rm", "--quiet", str(self.gate.relative_to(self.root)))
        self.git("commit", "--quiet", "-m", "gate absent")
        self.absent = self.git("rev-parse", "HEAD")
        self.gate.parent.mkdir(parents=True, exist_ok=True)
        self.task = self.root / "TASK.md"
        self.task.write_text(TASK)

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True, stderr=subprocess.DEVNULL).strip()

    def compile(self, commit=None):
        return compile_task_contract(self.task, strict=True, repo_root=self.root, gate_source_commit=commit)

    def test_gate_can_exist_only_in_pinned_campaign_source(self):
        with self.assertRaisesRegex(TaskContractError, "gate module does not exist"):
            self.compile()
        compiled = self.compile(self.present)
        self.assertEqual(compiled["acceptance"]["gate_module"], "enginetailor.models.llama.gate")

    def test_working_tree_gate_cannot_mask_missing_dispatch_gate(self):
        self.gate.write_text("# uncommitted local gate\n")
        with self.assertRaisesRegex(TaskContractError, "pinned source"):
            self.compile(self.absent)

    def test_trusted_gate_uses_controller_not_older_runtime_seed(self):
        module = "enginetailor.models.llama.gate"
        capability = replace(GATES[module], trusted_entry=True)
        self.gate.write_text("# reviewed controller fixture\n")
        with mock.patch.dict(GATES, {module: capability}), mock.patch.object(
                task_contract, "__file__", str(self.root / "orchestrate/task_contract.py")):
            self.assertEqual(self.compile(self.absent)["acceptance"]["gate_module"], module)
            self.gate.unlink()
            with self.assertRaisesRegex(TaskContractError, "gate module does not exist"):
                self.compile(self.present)

    def test_pin_must_be_an_exact_commit_not_ref_or_tree(self):
        for value in ("HEAD", self.present[:12], self.tree, "f" * 40):
            with self.subTest(value=value), self.assertRaises(TaskContractError):
                self.compile(value)

    def test_symlink_gate_is_not_a_regular_source_file(self):
        self.gate.symlink_to("outside.py")
        self.git("add", str(self.gate.relative_to(self.root)))
        self.git("commit", "--quiet", "-m", "symlink gate")
        with self.assertRaisesRegex(TaskContractError, "regular file"):
            self.compile(self.git("rev-parse", "HEAD"))

    def test_pinned_and_materialized_contracts_are_identical(self):
        expected = self.compile(self.present)
        self.gate.write_text("# fixture gate\n")
        self.assertEqual(self.compile(), expected)
        path = self.root / "compiled.json"
        path.write_text(json.dumps(expected))
        self.assertEqual(verify_compiled_contract(self.task, path, repo_root=self.root, gate_source_commit=self.present), expected)


if __name__ == "__main__":
    unittest.main()
