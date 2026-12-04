from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from orchestrate.campaign import cli, state


class StopEarlyTest(unittest.TestCase):
    def _run(self, root: Path, *extra: str) -> int:
        args = cli.build_parser().parse_args([
            "stop-early", "--name", "lane", "--reason", "no priced lever left",
            "--evidence-path", "closure.md", *extra,
        ])
        return cli.cmd_stop_early(args)

    def test_stops_only_a_quiescent_fully_archived_campaign(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "closure.md").write_text("# closure report\n", encoding="utf-8")
            with mock.patch.object(cli, "REPO", root), \
                 mock.patch.object(state, "REPO", root), \
                 mock.patch.object(state, "CAMPAIGNS_DIR", root / "campaigns"), \
                 mock.patch.object(cli._notify, "notify_event"):
                campaign = state.CampaignState("lane")
                campaign.status = "running"
                campaign.counters["consecutive_stops"] = 2
                campaign.tasks["busy"] = {"status": "running"}
                state.save(campaign)
                self.assertEqual(self._run(root), 1)

                campaign.tasks["busy"] = {"status": "archived", "merge": {}}
                state.save(campaign)
                self.assertEqual(self._run(root), 1, "unarchived task must block the stop")
                self.assertEqual(state.load("lane").status, "running")

                campaign.tasks["busy"] = {"status": "archived", "merge": {"archived": True}}
                state.save(campaign)
                self.assertEqual(self._run(root), 0)

                stopped = state.load("lane")
                self.assertEqual(stopped.status, "stopped_incomplete")
                self.assertEqual(stopped.counters["consecutive_stops"], 2)
                events = [json.loads(p.read_text()) for p in (root / "campaigns" / "lane" / "events").glob("*.json")]
                self.assertEqual([e["type"] for e in events], ["stopped"])
                self.assertIn("early stop", events[0]["summary"])
                self.assertEqual(events[0]["artifacts"], ["closure.md"])

                self.assertEqual(self._run(root), 1, "a terminal campaign cannot be stopped again")

    def test_requires_existing_repo_relative_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with mock.patch.object(cli, "REPO", root), \
                 mock.patch.object(state, "REPO", root), \
                 mock.patch.object(state, "CAMPAIGNS_DIR", root / "campaigns"):
                campaign = state.CampaignState("lane")
                campaign.status = "running"
                state.save(campaign)
                self.assertEqual(self._run(root), 1)
                self.assertEqual(state.load("lane").status, "running")


if __name__ == "__main__":
    unittest.main()
