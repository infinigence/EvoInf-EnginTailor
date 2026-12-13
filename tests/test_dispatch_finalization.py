"""Exercise post-spawn provenance and failure persistence with real state reloads."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from orchestrate.campaign import dispatch, events, state
from orchestrate.task_contract import compile_task_contract


TASK = """---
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
"""


class DispatchFinalizationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.repo, self.worker = self.root / "repo", self.root / "worker"
        subprocess.run(["git", "init", "--quiet", "-b", "main", str(self.repo)], check=True)
        self.git("config", "user.name", "Dispatch test")
        self.git("config", "user.email", "dispatch-test@example.invalid")
        gate = self.repo / "enginetailor/models/llama/gate.py"
        gate.parent.mkdir(parents=True)
        gate.write_text("# pinned gate fixture\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "gate present")
        self.base = self.git("rev-parse", "HEAD")
        self.git("rm", "--quiet", str(gate.relative_to(self.repo)))
        self.git("commit", "--quiet", "-m", "main has no target gate")
        self.git("worktree", "add", "--quiet", "--detach", str(self.worker), self.base)
        self.task = self.repo / "TASK.md"
        self.task.write_text(TASK)
        (self.worker / "TASK.md").write_text(TASK)
        (self.worker / ".task-base").write_text(self.base + "\n")
        (self.worker / ".task-contract.json").write_text(json.dumps(
            compile_task_contract(self.task, strict=True, repo_root=self.repo, gate_source_commit=self.base)))
        self.state_patch = mock.patch.object(state, "CAMPAIGNS_DIR", self.repo / "campaigns")
        self.state_patch.start()
        self.addCleanup(self.state_patch.stop)
        campaign = state.CampaignState("fixture")
        campaign.set_direction("stock", status="todo", reason="post-spawn test")
        state.save(campaign)
        self.plan = {
            "name": "fixture", "slug": "sample", "gpu": 3, "gpus": [3], "session": "enginetailor-sample",
            "worktree": str(self.worker), "composed_task": str(self.task), "trusted_task_bytes": TASK.encode(),
            "base_commit": self.base, "worker": "codex", "model": "gpt-6-astra", "effort": "xhigh",
            "verify_env": {}, "cmd": ["fixture-spawn"], "env": {},
            "task_record": {"base_commit": self.base, "direction_id": "stock", "change_class": "measurement",
                            "integration_policy": "archive_only", "source_change_paths": []},
        }
        self.real_run = subprocess.run
        self.spawn_returncode = 0
        self.commands = []

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.repo, text=True, stderr=subprocess.DEVNULL).strip()

    def fake_spawn(self, command, *args, **kwargs):
        self.commands.append(command)
        if command[0] == "fixture-spawn":
            return subprocess.CompletedProcess(command, self.spawn_returncode, "spawned\n", "fixture failure" if self.spawn_returncode else "")
        if command[0] == "tmux":
            return subprocess.CompletedProcess(command, 0, "", "")
        return self.real_run(command, *args, **kwargs)

    def invoke(self, *, batch=False):
        with mock.patch.object(dispatch, "REPO", self.repo), \
                mock.patch.object(dispatch, "_prepare_dispatch_plan", return_value=self.plan), \
                mock.patch.object(dispatch, "_release_plan_lease") as release, \
                mock.patch.object(dispatch.subprocess, "run", side_effect=self.fake_spawn):
            if batch:
                campaign = state.load("fixture")
                task = campaign.new_task("sample", gpu=3, gpus=[3], session=self.plan["session"], worktree=str(self.worker))
                task.update(self.plan["task_record"])
                campaign.counters["dispatched"] += 1
                state.save(campaign)
                try:
                    return dispatch._launch_prepared(self.plan)
                finally:
                    self.release_count = release.call_count
            try:
                return dispatch.dispatch("fixture", "sample", worker="codex", model="gpt-6-astra", effort="xhigh")
            finally:
                self.release_count = release.call_count

    def assert_failed_and_preserved(self):
        campaign = state.load("fixture")
        task = campaign.tasks["sample"]
        self.assertEqual(task["status"], "failed")
        self.assertIsNone(task["gpu"])
        self.assertEqual(task["gpus"], [])
        self.assertEqual(campaign.active_worker_count(), 0)
        self.assertEqual(campaign.counters["dispatched"], 1)
        self.assertEqual(task["base_commit"], self.base)
        self.assertIsNone(task["result"])
        self.assertIsNone(task["verify"])
        self.assertEqual(self.release_count, 1)
        self.assertTrue(self.worker.is_dir())
        recorded = events.read_all("fixture")
        self.assertEqual(recorded[-1]["type"], "escalated")
        self.assertEqual(recorded[-1]["verdict"], "FAIL")
        self.assertFalse(any(e["type"] == "dispatched" for e in recorded))

    def test_single_finalization_uses_gate_at_pinned_source(self):
        result = self.invoke()
        loaded = state.load("fixture")
        self.assertEqual(loaded.tasks["sample"]["status"], "running")
        self.assertEqual(result["base_commit"], self.base)
        self.assertTrue(Path(result["task_material"]["contract_snapshot"]).is_file())
        self.assertFalse((self.repo / "enginetailor/models/llama/gate.py").exists())

    def test_batch_finalization_uses_gate_at_pinned_source(self):
        result = self.invoke(batch=True)
        self.assertEqual(state.load("fixture").tasks["sample"]["status"], "running")
        self.assertEqual(result["base_commit"], self.base)

    def test_task_capture_failure_updates_reloaded_state(self):
        (self.worker / "TASK.md").write_text(TASK + "untrusted change\n")
        with self.assertRaisesRegex(RuntimeError, "spawn provenance validation failed"):
            self.invoke()
        self.assert_failed_and_preserved()
        task = state.load("fixture").tasks["sample"]
        self.assertIn("spawned TASK.md differs", task["provenance_error"])
        self.assertIn("ecosystem_material_paths", task)
        self.assertTrue(any(c[:2] == ["tmux", "kill-session"] for c in self.commands))

    def test_base_validation_failure_updates_reloaded_state(self):
        with mock.patch.object(dispatch.commit_pin, "validate_base", return_value=(None, "base mismatch")), \
                self.assertRaisesRegex(RuntimeError, "base mismatch"):
            self.invoke()
        self.assert_failed_and_preserved()
        self.assertIn("task_material", state.load("fixture").tasks["sample"])

    def test_material_validation_failure_updates_reloaded_state(self):
        with mock.patch.object(dispatch.commit_pin, "validate_task_material", return_value=(False, "material mismatch")), \
                self.assertRaisesRegex(RuntimeError, "material mismatch"):
            self.invoke()
        self.assert_failed_and_preserved()

    def test_batch_capture_failure_remains_terminal(self):
        (self.worker / "TASK.md").write_text(TASK + "untrusted change\n")
        with self.assertRaisesRegex(RuntimeError, "spawn provenance validation failed"):
            self.invoke(batch=True)
        self.assert_failed_and_preserved()

    def test_spawn_command_failure_remains_terminal(self):
        self.spawn_returncode = 7
        with self.assertRaisesRegex(RuntimeError, "spawn.sh failed"):
            self.invoke()
        self.assert_failed_and_preserved()

    def test_batch_rollback_seals_registered_queue_before_any_spawn(self):
        campaign = state.load("fixture")
        campaign.set_direction("other", status="todo", reason="second worker")
        campaign.budget["max_parallel_workers"] = 2
        state.save(campaign)
        binding = {"binding": str(self.root / "queue.json"), "sha256": "a" * 64}
        plans = [
            dict(self.plan, slug=slug, direction_id=slug, gpu=index, gpus=[index],
                 queue_registration={}, env={}, task_record={"direction_id": slug})
            for index, slug in enumerate(("stock", "other"))
        ]
        with (
            mock.patch.object(dispatch, "REPO", self.repo),
            mock.patch.object(dispatch, "_prepare_dispatch_plan", side_effect=plans),
            mock.patch("orchestrate.measurement_queue.register", side_effect=[binding, ValueError("queue full")]),
            mock.patch("orchestrate.measurement_queue.seal") as seal,
            mock.patch.object(dispatch.gpu, "release_many") as release,
            mock.patch.object(dispatch, "_launch_prepared") as launch,
            self.assertRaisesRegex(ValueError, "queue full"),
        ):
            dispatch.dispatch_many("fixture", [{"slug": plan["slug"]} for plan in plans])
        seal.assert_called_once_with(binding, terminal=True)
        self.assertEqual(release.call_args_list, [mock.call([0], owner="fixture"), mock.call([1], owner="fixture")])
        launch.assert_not_called()
        self.assertEqual(state.load("fixture").tasks, {})


if __name__ == "__main__":
    unittest.main()
