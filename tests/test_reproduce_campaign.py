from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from orchestrate import reproduce_campaign as repro
from orchestrate.campaign import cli, state


def _target_file(root: Path) -> Path:
    objective = root / "reproduction" / "objective.md"
    objective.parent.mkdir(parents=True)
    objective.write_text("# Fixed Qwen target\n", encoding="utf-8")
    (root / "reproduction" / "requirements.lock").write_text("torch==2.13.0\n", encoding="utf-8")
    config = root / "reproduction" / "target.json"
    config.write_text(json.dumps({
        "schema_version": 1,
        "name": "qwen-local",
        "target_id": "qwen-m2-b1",
        "objective": "reproduction/objective.md",
        "environment_lock": "reproduction/requirements.lock",
        "model": {"repo_id": "Qwen/Qwen3-0.6B", "revision": "a" * 40},
        "hardware": {"device_name": "Apple M2", "memory_bytes": 17179869184},
        "workload": {"batch": 1, "prompt_tokens": 512, "steps": 128, "max_context": 2048},
        "accelerator": {"kind": "metal", "index": 0, "lock": "/tmp/qwen-metal.lock"},
        "budget": {"max_tasks": 2, "max_wall_hours": 3, "max_parallel_workers": 1},
    }), encoding="utf-8")
    return config


class ReproductionBoundaryTests(unittest.TestCase):
    def test_continuation_requires_qualified_promoted_parent_and_unchanged_facts(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(repro, "REPO", Path(temp)):
            root = Path(temp)
            target = repro.load_target(_target_file(root))
            parent = replace(target, name="previous")
            cdir = root / "campaigns/previous"
            cdir.mkdir(parents=True)
            data = dict(name="previous", target_identity={"id": target.target_id},
                        status="stopped_incomplete", tasks={}, promotion={"status": "promoted", "main_commit": "b"*40})
            (cdir / "campaign_state.json").write_text(json.dumps(data))
            repro._write_receipt(parent)
            with mock.patch.object(repro, "_run") as command:
                self.assertEqual(repro.continuation_source(target, "previous"), "b"*40)
                command.assert_called_once_with(["git", "merge-base", "--is-ancestor", "b"*40, "main"], capture=True)
            data["promotion"] = {}
            (cdir / "campaign_state.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(repro.ReproductionError, "qualified and promoted"):
                repro.continuation_source(target, "previous")
            data["status"] = "running"
            (cdir / "campaign_state.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(repro.ReproductionError, "terminal"):
                repro.continuation_source(target, "previous")

    def test_worker_timeout_reaches_the_campaign_initializer(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(repro, "REPO", Path(temp).resolve()):
            root = Path(temp)
            target = repro.load_target(_target_file(root))
            target = replace(target, budget={**target.budget, "worker_timeout_hours": 1})
            def command(args, **kwargs):
                return subprocess.CompletedProcess(args, 0, "codex-cli 0.160.0\n" if args[-1:] == ["--version"] else "b"*40, "")
            with mock.patch.object(repro, "preflight", return_value=Path("/pinned/bin/python")), \
                 mock.patch.object(repro, "_codex_binary", return_value=Path("/codex")), \
                 mock.patch.object(repro, "resolve_model", return_value=root), \
                 mock.patch.object(repro, "_run", side_effect=command) as run, \
                 mock.patch.object(repro, "_write_receipt"), \
                 mock.patch.object(repro, "_load_state", return_value={"substrate_commit": "b"*40}), \
                 mock.patch.object(repro, "_session_exists", return_value=False), \
                 mock.patch.object(repro, "_wait_for_manager"), \
                 mock.patch.object(repro, "_report"):
                repro.run_campaign(target, offline=True, detach=True, interval=1)
            init = next(c.args[0] for c in run.call_args_list if "orchestrate.campaign.cli" in c.args[0])
            self.assertEqual(init[init.index("--worker-timeout-hours")+1], "1")

    def test_existing_mlx_launch_pins_main_instead_of_broadening_generic_base(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(repro, "REPO", Path(temp).resolve()):
            root = Path(temp).resolve()
            target = repro.load_target(_target_file(root))
            source = "b" * 40

            def run(argv, **kwargs):
                return subprocess.CompletedProcess(argv, 0, source + "\n", "")

            with mock.patch.object(repro, "preflight", return_value=Path("/pinned/venv/bin/python")), \
                 mock.patch.object(repro, "_codex_binary", return_value=Path("/pinned/bin/codex")), \
                 mock.patch.object(repro, "resolve_model", return_value=root / "snapshot"), \
                 mock.patch.object(repro, "_run", side_effect=run) as command, \
                 mock.patch.object(repro, "_write_receipt"), \
                 mock.patch.object(repro, "_wait_for_manager"), \
                 mock.patch.object(repro, "_session_exists", return_value=False), \
                 mock.patch.object(repro, "_load_state", return_value={}), \
                 mock.patch.object(repro, "_report"):
                self.assertEqual(repro.run_campaign(target, offline=True, detach=True, interval=1), 0)
            init = next(call for call in command.call_args_list if "init" in call.args[0])
            assert "--existing-target-ref" in init.args[0]
            assert source in init.args[0]
            assert "--substrate-ref" not in init.args[0]
            projection = next(call for call in command.call_args_list
                              if "scripts/make_base.sh" in call.args[0])
            assert projection.kwargs["env"]["ENGINETAILOR_PYTHON"] == "/pinned/venv/bin/python"

    def test_owner_escalation_requires_evidence_and_no_active_task(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            evidence = root / "evidence.md"
            evidence.write_text("# Verified trust-plane blocker\n", encoding="utf-8")
            with mock.patch.object(cli, "REPO", root), \
                 mock.patch.object(state, "REPO", root), \
                 mock.patch.object(state, "CAMPAIGNS_DIR", root / "campaigns"), \
                 mock.patch.object(cli._notify, "notify_event"):
                campaign = state.CampaignState("qwen-local")
                campaign.tasks["busy"] = {"status": "running"}
                state.save(campaign)
                args = cli.build_parser().parse_args([
                    "owner-escalate", "--name", "qwen-local", "--reason", "gate selector blocked",
                    "--evidence-path", "evidence.md",
                ])
                self.assertEqual(cli.cmd_owner_escalate(args), 1)
                self.assertEqual(state.load("qwen-local").status, "running")
                campaign.tasks.clear()
                state.save(campaign)
                self.assertEqual(cli.cmd_owner_escalate(args), 0)
                self.assertEqual(state.load("qwen-local").status, "escalated")
                events = list((root / "campaigns" / "qwen-local" / "events").glob("*.json"))
                self.assertEqual(len(events), 1)
                self.assertEqual(json.loads(events[0].read_text())["type"], "escalated")

    def test_resume_rejects_changed_objective_and_budget(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(repro, "REPO", Path(temp)):
            root = Path(temp)
            target = repro.load_target(_target_file(root))
            cdir = root / "campaigns" / target.name
            cdir.mkdir(parents=True)
            (cdir / "OBJECTIVE.md").write_bytes(target.objective.read_bytes())
            (cdir / "campaign_state.json").write_text(json.dumps({
                "name": target.name, "target_identity": {"id": target.target_id},
                "budget": target.budget,
            }), encoding="utf-8")
            repro._write_receipt(target)
            repro._verify_resume(target)

            target.objective.write_text("# Modified target\n", encoding="utf-8")
            with self.assertRaisesRegex(repro.ReproductionError, "changed"):
                repro._verify_resume(target)
            target.objective.write_text("# Fixed Qwen target\n", encoding="utf-8")
            (cdir / "campaign_state.json").write_text(json.dumps({
                "name": target.name, "target_identity": {"id": target.target_id},
                "budget": {"max_tasks": 9, "max_wall_hours": 3, "max_parallel_workers": 1},
            }), encoding="utf-8")
            with self.assertRaisesRegex(repro.ReproductionError, "budget differs"):
                repro._verify_resume(target)

    def test_wrong_existing_target_never_starts_or_downloads(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(repro, "REPO", Path(temp)):
            root = Path(temp)
            target = repro.load_target(_target_file(root))
            cdir = root / "campaigns" / target.name
            cdir.mkdir(parents=True)
            (cdir / "campaign_state.json").write_text(json.dumps({
                "name": target.name, "target_identity": {"id": "different-target"},
            }), encoding="utf-8")
            with mock.patch.object(repro, "preflight", return_value=Path("/fake/python")), \
                 mock.patch.object(repro, "resolve_model") as download, \
                 mock.patch.object(repro, "_run") as command:
                with self.assertRaisesRegex(repro.ReproductionError, "different target"):
                    repro.run_campaign(target, offline=True, detach=True, interval=1)
                download.assert_not_called()
                command.assert_not_called()

    def test_terminal_resume_reports_without_restarting_agents(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(repro, "REPO", Path(temp)):
            root = Path(temp)
            target = repro.load_target(_target_file(root))
            cdir = root / "campaigns" / target.name
            cdir.mkdir(parents=True)
            (cdir / "OBJECTIVE.md").write_bytes(target.objective.read_bytes())
            (cdir / "campaign_state.json").write_text(json.dumps({
                "name": target.name,
                "target_identity": {"id": target.target_id},
                "budget": target.budget,
                "status": "complete",
            }), encoding="utf-8")
            repro._write_receipt(target)
            with mock.patch.object(repro, "preflight") as preflight, \
                 mock.patch.object(repro, "_run") as command:
                self.assertEqual(repro.run_campaign(target, offline=True, detach=False, interval=1), 0)
                preflight.assert_not_called()
                command.assert_not_called()

    def test_config_cannot_escape_repository(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(repro, "REPO", Path(temp)):
            path = _target_file(Path(temp))
            data = json.loads(path.read_text(encoding="utf-8"))
            data["objective"] = "../other.md"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(repro.ReproductionError, "inside repository"):
                repro.load_target(path)

    def test_launch_waits_for_exact_tracked_manager_goal(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(repro, "REPO", Path(temp)):
            root = Path(temp)
            target = repro.load_target(_target_file(root))
            cdir = root / "campaigns" / target.name
            cdir.mkdir(parents=True)
            objective = "Manage this exact campaign"
            (cdir / ".manager-goal.txt").write_text(objective + "\n", encoding="utf-8")
            codex_home = root / "codex-home"
            codex_home.mkdir()
            with sqlite3.connect(codex_home / "goals_1.sqlite") as connection:
                connection.execute("CREATE TABLE thread_goals (objective TEXT, created_at_ms INTEGER, status TEXT, tokens_used INTEGER)")
                connection.execute("INSERT INTO thread_goals VALUES (?, ?, ?, ?)", (objective, 100, "active", 10))
            with mock.patch.dict("os.environ", {"CODEX_HOME": str(codex_home)}), \
                 mock.patch.object(repro, "_session_exists", return_value=True), \
                 mock.patch.object(repro.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")):
                repro._wait_for_manager(target, created_after_ms=100)
            with mock.patch.object(repro, "_session_exists", return_value=False):
                with self.assertRaisesRegex(repro.ReproductionError, "loop exited"):
                    repro._wait_for_manager(target, created_after_ms=100)


if __name__ == "__main__":
    unittest.main()
