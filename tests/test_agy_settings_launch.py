"""Regression tests for agy gateway settings, campaign CLI, and orchestrator fixes."""
from __future__ import annotations

from pathlib import Path
import subprocess
import unittest

from orchestrate.campaign import cli as campaign_cli
from orchestrate.campaign import merge as campaign_merge
from orchestrate.campaign import state as campaign_state
from orchestrate import task_contract

ROOT = Path(__file__).resolve().parents[1]


class AgySettingsLaunchTests(unittest.TestCase):
    """Verify --settings forwarding in agy worker and manager launches."""

    def build(self, script: str, variables: dict, settings: str | None) -> str:
        lines = (ROOT / script).read_text(encoding="utf-8").splitlines()
        command = next(i for i, line in enumerate(lines) if "AGY_CMD=" in line)
        start = max(i for i in range(command + 1) if lines[i].startswith("elif "))
        end = next(i for i in range(command, len(lines)) if "tmux send-keys" in lines[i])
        block = "\n".join(lines[start:end]).replace("elif ", "if ", 1) + "\nfi"
        env = {"PATH": "/usr/bin:/bin", **variables}
        if settings is not None:
            env["ENGINETAILOR_AGY_SETTINGS"] = settings
        res = subprocess.run(
            ["/bin/bash", "-c", block + "\nprintf '%s' \"$AGY_CMD\""],
            env=env, capture_output=True, text=True, check=True,
        )
        return res.stdout

    def test_worker_launch_uses_settings_file(self):
        variables = {"WORKER": "agy", "MODEL": "gateway/model-fast", "EFFORT": ""}
        plain = self.build("orchestrate/spawn.sh", variables, None)
        self.assertEqual(plain, "agy --model 'gateway/model-fast' --dangerously-skip-permissions")
        flagged = self.build("orchestrate/spawn.sh", variables, "/tmp/agent profile/settings.json")
        self.assertIn("--settings /tmp/agent\\ profile/settings.json", flagged)
        self.assertTrue(flagged.endswith("--dangerously-skip-permissions"))

    def test_manager_launch_uses_settings_file(self):
        variables = {"MANAGER": "agy", "MANAGER_MODEL": "gateway/model-fast", "MANAGER_EFFORT": "low"}
        flagged = self.build("orchestrate/campaign/manager_start.sh", variables, "/tmp/settings.json")
        self.assertIn("--effort 'low' --settings /tmp/settings.json", flagged)
        self.assertTrue(flagged.endswith("--dangerously-skip-permissions"))

    def test_settings_forwarded_across_campaign_scripts(self):
        for script in (
            "orchestrate/campaign/loop.sh",
            "orchestrate/campaign/loop_start.sh",
            "orchestrate/campaign/manager_start.sh",
            "orchestrate/spawn.sh",
        ):
            with self.subTest(script=script):
                self.assertIn("ENGINETAILOR_AGY_SETTINGS", (ROOT / script).read_text(encoding="utf-8"))


class OrchestratorHardeningTests(unittest.TestCase):
    """Verify battle-tested orchestrator bugfixes ported from internal campaigns."""

    def test_command_argv_strips_inline_shell_comments(self):
        argv = task_contract._command_argv(
            "python -m enginetailor.smoke --flag 1  # inline note", "benchmark_command"
        )
        self.assertEqual(argv, ["python", "-m", "enginetailor.smoke", "--flag", "1"])

    def test_measurement_and_archive_only_tasks_do_not_bump_consecutive_stops(self):
        st = campaign_state.CampaignState("hardening-test")
        for change_class, policy in (("measurement", ""), ("candidate", "archive_only")):
            task = {"change_class": change_class, "integration_policy": policy}
            campaign_merge._count_archived_outcome(st, task, "STOP", archived=True)
            self.assertTrue(task["outcome_counted"])
            self.assertEqual(st.counters["consecutive_stops"], 0)
            self.assertEqual(st.counters["stops"], 0)

        opt_task = {"change_class": "candidate", "integration_policy": "merge"}
        campaign_merge._count_archived_outcome(st, opt_task, "STOP", archived=True)
        self.assertEqual(st.counters["consecutive_stops"], 1)
        self.assertEqual(st.counters["stops"], 1)

    def test_batch_members_expansion(self):
        self.assertEqual(
            campaign_cli._batch_members(["fast", "b=strong"], ["a", "b", "c"]),
            ["fast", "strong", "fast"],
        )
        with self.assertRaises(ValueError):
            campaign_cli._batch_members(["unknown=strong"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
