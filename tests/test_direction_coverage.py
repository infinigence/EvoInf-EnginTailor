from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from orchestrate.campaign import (
    cli,
    coverage,
    direction_inventory,
    direction_outcome,
    dispatch,
    state,
    supervisor,
)


class DirectionCoverageTests(unittest.TestCase):
    def test_v1_state_round_trip_writes_derived_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            campaigns = Path(td) / "campaigns"
            st = state.CampaignState("round-trip")
            st.direction_policy_version = 1
            st.set_direction(
                "known",
                status="eligible",
                origin="experience",
                reason="historical mechanism",
            )
            with mock.patch.object(state, "CAMPAIGNS_DIR", campaigns):
                state.save(st)
                loaded = state.load("round-trip")
                manifest = (
                    campaigns / "round-trip" / "direction_manifest.json"
                )
                self.assertTrue(manifest.is_file())
            self.assertEqual(loaded.direction_policy_version, 1)
            self.assertIn("known", loaded.directions)

    def test_memory_and_autonomous_directions_share_one_completion_gate(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            recipes = repo / "recipes"
            recipes.mkdir()
            (recipes / "INDEX.md").write_text(
                "| id | op | bottleneck | verdict | hook |\n"
                "|---|---|---|---|---|\n"
                "| [known-win](known-win.md) | op | launch | WIN | x |\n"
                "| [wrong-target](wrong-target.md) | op | compute | ANTI | y |\n"
            )
            (recipes / "known-win.md").write_text("known\n")
            (recipes / "wrong-target.md").write_text("other target\n")

            st = state.CampaignState("coverage")
            st.direction_policy_version = 1
            synced = direction_inventory.sync(st, repo)
            self.assertEqual(synced["total"], 2)

            st.set_direction(
                "known-direction",
                status="eligible",
                origin="recipe",
                reason="recipe preconditions match",
            )
            direction_inventory.classify(
                st,
                "known-win",
                status="relevant",
                reason_code="PRECONDITION_MATCH",
                reason="linked for target evaluation",
                evidence_paths=["recipes/known-win.md"],
                direction_id="known-direction",
            )
            direction_inventory.classify(
                st,
                "wrong-target",
                status="not_applicable",
                reason_code="TARGET_MISMATCH",
                reason="recipe requires another accelerator generation",
                evidence_paths=["recipes/wrong-target.md"],
            )
            st.set_direction(
                "known-direction",
                status="tested_win",
                origin="recipe",
                reason_code="MEASURED_WIN",
                reason="paired A/B cleared the registered bar",
                evidence_paths=["runs/known/RESULT.md"],
                evaluated_against_commit="a" * 40,
            )

            before = coverage.summarize(st)
            self.assertEqual(before["directions_unresolved"], [])
            self.assertEqual(before["memory_unresolved"], [])
            self.assertEqual(before["experimental_coverage"], 1.0)
            coverage.close_frontier(
                st,
                summary="final profile produced no uncovered material bottleneck",
                evidence_paths=["runs/final/profile.json"],
            )
            self.assertEqual(
                coverage.mark_complete_if_covered(st),
                "complete_with_skips",
            )

    def test_new_direction_invalidates_frontier_certificate(self):
        st = state.CampaignState("coverage")
        st.direction_policy_version = 1
        st.set_direction(
            "first",
            status="tested_stop",
            origin="experience",
            reason_code="MEASURED_STOP",
            reason="measured below bar",
            evidence_paths=["runs/first/RESULT.md"],
        )
        coverage.close_frontier(
            st,
            summary="no other material bottleneck",
            evidence_paths=["runs/final/profile.json"],
        )
        self.assertTrue(coverage.frontier_is_current(st))
        st.set_direction(
            "new-profile-direction",
            status="eligible",
            origin="manager_profile_hypothesis",
            reason="new residual profile",
            hypothesis="remove the newly dominant copy",
            falsifier="copy removal saves less than the registered bar",
            headroom_citation="runs/final/profile.json",
        )
        self.assertFalse(coverage.frontier_is_current(st))
        self.assertIn(
            "new-profile-direction",
            coverage.summarize(st)["directions_unresolved"],
        )

    def test_autonomous_direction_requires_falsifiable_contract(self):
        st = state.CampaignState("coverage")
        st.direction_policy_version = 1
        with self.assertRaisesRegex(ValueError, "hypothesis"):
            st.set_direction(
                "novel",
                status="eligible",
                origin="manager_profile_hypothesis",
                reason="profile idea",
            )

    def test_removed_recipe_reopens_memory_accounting(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            recipes = repo / "recipes"
            recipes.mkdir()
            (recipes / "INDEX.md").write_text(
                "| [old-recipe](old-recipe.md) | op | launch | WIN | x |\n"
            )
            (recipes / "old-recipe.md").write_text("old\n")
            st = state.CampaignState("coverage")
            st.direction_policy_version = 1
            direction_inventory.sync(st, repo)
            direction_inventory.classify(
                st,
                "old-recipe",
                status="not_applicable",
                reason_code="TARGET_MISMATCH",
                reason="other target",
                evidence_paths=["recipes/old-recipe.md"],
            )
            (recipes / "INDEX.md").write_text("")
            direction_inventory.sync(st, repo)
            self.assertEqual(
                st.memory_inventory["old-recipe"]["status"], "unassessed"
            )
            self.assertTrue(st.memory_inventory["old-recipe"]["source_missing"])


class DirectionTaskContractTests(unittest.TestCase):
    @staticmethod
    def _task(recipe_ids: str, direction_id: str) -> str:
        return f"""---
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: B1
backlog_status: ELIGIBLE
floor_item: 0.2
recipe_ids: {recipe_ids}
direction_id: {direction_id}
direction_policy_version: 1
win_bar: '>=5% e2e'
headroom_citation: runs/profile/current.json
budget_limit: 4h
gate_module: enginetailor.models.qwen3.gate
precision: bf16
---
task
"""

    def test_novel_direction_can_dispatch_without_recipe(self):
        st = state.CampaignState("contract")
        st.direction_policy_version = 1
        st.set_direction(
            "novel",
            status="eligible",
            origin="manager_profile_hypothesis",
            reason="current profile exposes a new boundary",
            hypothesis="fusing the boundary removes at least 5% e2e",
            falsifier="paired A/B is below 5%",
            headroom_citation="runs/profile/current.json",
        )
        with tempfile.TemporaryDirectory() as td:
            task = Path(td) / "TASK.md"
            task.write_text(self._task("none", "novel"))
            front_matter = dispatch.validate_task_contract(st, task)
        self.assertEqual(front_matter["recipe_ids"], "none")

    def test_experience_direction_cannot_silently_omit_recipe(self):
        st = state.CampaignState("contract")
        st.direction_policy_version = 1
        st.set_direction(
            "known",
            status="eligible",
            origin="experience",
            reason="historical transfer",
        )
        with tempfile.TemporaryDirectory() as td:
            task = Path(td) / "TASK.md"
            task.write_text(self._task("none", "known"))
            with self.assertRaisesRegex(RuntimeError, "autonomous"):
                dispatch.validate_task_contract(st, task)


class DirectionOutcomeTests(unittest.TestCase):
    def test_v1_result_requires_existing_structured_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            worktree = Path(td)
            evidence = worktree / "runs" / "sample" / "paired.json"
            evidence.parent.mkdir(parents=True)
            evidence.write_text("{}\n")
            result = """---
direction_id: novel
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: paired A/B did not clear 5 percent
direction_evidence: runs/sample/paired.json
---
"""
            ready, reason = direction_outcome.validate_result(
                worktree,
                result,
                direction_id="novel",
                policy_version=1,
            )
            self.assertTrue(ready, reason)

            missing = result.replace("runs/sample/paired.json", "runs/sample/missing.json")
            ready, reason = direction_outcome.validate_result(
                worktree,
                missing,
                direction_id="novel",
                policy_version=1,
            )
            self.assertFalse(ready)
            self.assertIn("missing", reason)

    def test_verified_archived_outcome_updates_pinned_direction(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            archived = repo / "runs" / "sample"
            archived.mkdir(parents=True)
            (archived / "RESULT.md").write_text("archived\n")

            st = state.CampaignState("campaign")
            st.direction_policy_version = 1
            st.set_direction(
                "known",
                status="in_progress",
                origin="recipe",
                reason="evaluate historical mechanism",
            )
            st.tasks["sample"] = {
                "direction_id": "known",
                "direction_policy_version": 1,
                "direction_snapshot_sha256": st.direction_snapshot_sha256(
                    "known"
                ),
                "candidate_commit": "a" * 40,
            }
            summary = {
                "direction_id": "known",
                "direction_outcome": "TESTED_STOP",
                "direction_reason_code": "MEASURED_STOP",
                "direction_reason": "paired A/B stayed below the bar",
                "direction_evidence": ["RESULT.md"],
            }
            with mock.patch.object(direction_outcome._state, "REPO", repo):
                record = direction_outcome.apply_archived(
                    st,
                    "sample",
                    summary,
                    verify_green=True,
                    merge_action="archive",
                )
            self.assertIsNotNone(record)
            self.assertEqual(st.directions["known"]["status"], "tested_stop")
            self.assertEqual(
                st.directions["known"]["evidence_paths"],
                ["runs/sample/RESULT.md"],
            )


class CoverageStopSemanticsTests(unittest.TestCase):
    def _run_stop_check(self, st: state.CampaignState) -> list[dict]:
        emitted: list[dict] = []
        with (
            mock.patch.object(supervisor._state, "load", return_value=st),
            mock.patch.object(supervisor._state, "save"),
            mock.patch.object(supervisor.events, "append"),
            mock.patch.object(supervisor.notify, "notify_event"),
            mock.patch.object(
                supervisor, "_stop_finished_worker_session", return_value=(True, "")
            ),
        ):
            supervisor._check_stop_rules("campaign", emitted)
        return emitted

    def test_consecutive_stops_request_replan_not_completion(self):
        st = state.CampaignState("campaign")
        st.direction_policy_version = 1
        st.counters["consecutive_stops"] = 3
        events = self._run_stop_check(st)
        self.assertEqual(st.status, "replan_required")
        self.assertEqual(events[0]["type"], "replan_required")
        self.assertIn("not scientific completion", events[0]["summary"])

    def test_task_budget_is_stopped_incomplete(self):
        st = state.CampaignState("campaign")
        st.direction_policy_version = 1
        st.counters["dispatched"] = st.budget["max_tasks"]
        events = self._run_stop_check(st)
        self.assertEqual(st.status, "stopped_incomplete")
        self.assertEqual(events[0]["type"], "budget_hit")

    def test_legacy_migration_reopens_ambiguous_terminal_directions(self):
        st = state.CampaignState("campaign")
        st.status = "done"
        st.set_direction(
            "legacy",
            status="done",
            reason="legacy terminal label",
        )
        args = cli.build_parser().parse_args(
            [
                "migrate-direction-policy",
                "--name",
                "campaign",
                "--reason",
                "adopt direction coverage",
                "--evidence-path",
                "docs/TASK-CONTRACT.md",
            ]
        )
        with (
            mock.patch.object(
                cli._state,
                "campaign_lock",
                return_value=mock.MagicMock(
                    __enter__=mock.Mock(return_value=None),
                    __exit__=mock.Mock(return_value=False),
                ),
            ),
            mock.patch.object(cli._state, "load", return_value=st),
            mock.patch.object(cli._state, "save"),
            mock.patch.object(
                cli._direction_inventory,
                "sync",
                return_value={"total": 0},
            ),
            mock.patch.object(cli._events, "append"),
            mock.patch.object(cli._notify, "notify_event"),
        ):
            self.assertEqual(cli.cmd_migrate_direction_policy(args), 0)
        self.assertEqual(st.direction_policy_version, 1)
        self.assertEqual(st.status, "stopped_incomplete")
        self.assertEqual(st.directions["legacy"]["status"], "unassessed")


if __name__ == "__main__":
    unittest.main()
