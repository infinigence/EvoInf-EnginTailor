"""Unit tests for Stage-8 serving-engine campaign orchestration and standalone tools."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from orchestrate import recipe_gate, workload_coverage
from orchestrate.campaign import (
    direction_inventory as _direction_inventory,
    direction_outcome as _direction_outcome,
    dispatch as _dispatch,
    merge as _merge,
    state as _state,
    supervisor as _supervisor,
)
from orchestrate.task_contract import _resolve_change_intent


class Stage8ServingCampaignTests(unittest.TestCase):
    def test_phase_profiles_and_floor_prefixes(self) -> None:
        self.assertEqual(
            _state.PHASE_PROFILES["serving"],
            ["migrate", "serving_audit", "serving_opt", "serving_qualify"],
        )
        for phase, prefix in (
            ("migrate", "8.1"),
            ("serving_audit", "8.2"),
            ("serving_opt", "8.3"),
            ("serving_qualify", "8.4"),
        ):
            self.assertEqual(_state.FLOOR_ITEM_PREFIX[phase], prefix)

    def test_external_target_roundtrip(self) -> None:
        st = _state.CampaignState(
            name="demo-stage8",
            phases=list(_state.SERVING_PHASES),
            external_target={
                "engine": "apxinf",
                "repo_path": "/tmp/fake-engine",
                "branch": "feat/metal-target",
                "source_commit": "7e4b6321",
            },
        )
        raw = st.to_dict()
        self.assertEqual(raw["phases"], _state.SERVING_PHASES)
        self.assertEqual(raw["external_target"]["engine"], "apxinf")
        reloaded = _state.CampaignState.from_dict(raw)
        self.assertEqual(reloaded.phases, _state.SERVING_PHASES)
        self.assertEqual(reloaded.external_target, st.external_target)

    def test_compose_task_preserves_immutable_draft_hash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tasks_dir = Path(td)
            draft = tasks_dir / "demo-serving-wire.md"
            original = "# Draft task\nbody\n"
            draft.write_text(original)
            with mock.patch.object(_state, "tasks_dir", return_value=tasks_dir):
                composed = _dispatch.compose_task("demo", "demo-serving-wire", draft)
            self.assertEqual(draft.read_text(), original)
            self.assertEqual(composed.name, "demo-serving-wire.composed.md")
            self.assertIn("<!-- WORKER_ADDENDUM -->", composed.read_text())

    def test_external_commit_policy_preserves_tested_win(self) -> None:
        change_class, paths, policy = _resolve_change_intent(
            {"change_class": "measurement", "integration_policy": "external_commit"},
            version=2,
        )
        self.assertEqual((change_class, paths, policy), ("measurement", [], "external_commit"))

        dec = _merge._respect_integration_policy(
            {"action": "merge", "reason": "WIN"},
            {"integration_policy": "external_commit"},
        )
        self.assertEqual(dec["action"], "archive")
        self.assertIn("external_commit", dec["reason"])

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "runs" / "hc-wire").mkdir(parents=True)
            (repo / "runs" / "hc-wire" / "RESULT.md").write_text("ok\n")
            st = _state.CampaignState(
                name="demo-s8",
                phases=list(_state.SERVING_PHASES),
                direction_policy_version=1,
                external_target={"engine": "apxinf", "repo_path": "/tmp/apx", "branch": "feat/x"},
            )
            st.set_direction(
                "d-hc",
                status="in_progress",
                reason="start",
                reason_code="SOURCE_HYPOTHESIS",
                origin="backlog",
            )
            st.tasks["hc-wire"] = {
                "direction_policy_version": 1,
                "direction_id": "d-hc",
                "direction_snapshot_sha256": st.direction_snapshot_sha256("d-hc"),
                "integration_policy": "external_commit",
                "candidate_commit": "abc123",
            }
            summary = {
                "verdict": "WIN",
                "direction_id": "d-hc",
                "direction_outcome": "TESTED_WIN",
                "direction_reason_code": "MEASURED_WIN",
                "direction_reason": "13.7% TPOT win",
                "direction_evidence": ["RESULT.md"],
            }
            with mock.patch.object(_state, "REPO", repo):
                rec = _direction_outcome.apply_archived(
                    st, "hc-wire", summary, verify_green=True, merge_action="archive"
                )
            self.assertIsNotNone(rec)
            self.assertEqual(rec["status"], "tested_win")
            self.assertEqual(rec["reason_code"], "INTEGRATED_EXTERNAL")

    def test_supervisor_hard_block_circuit_breaker(self) -> None:
        task = {"session": "enginetailor-demo"}
        with mock.patch.object(
            _supervisor,
            "_capture_worker_pane",
            return_value='request failed (code 403): HTML response "Attention Required! | Cloudflare"',
        ):
            blocked1, _ = _supervisor._detect_worker_hard_block(
                task, "demo", grace_minutes=5.0, now_ts=1000.0
            )
            self.assertFalse(blocked1)
            self.assertIn("hard_block_first_seen_utc", task)
            blocked2, reason = _supervisor._detect_worker_hard_block(
                task, "demo", grace_minutes=5.0, now_ts=1360.0
            )
            self.assertTrue(blocked2)
            self.assertIn("cloudflare_403", reason)

        with mock.patch.object(_supervisor, "_capture_worker_pane", return_value="running tests..."):
            blocked3, _ = _supervisor._detect_worker_hard_block(
                task, "demo", grace_minutes=5.0, now_ts=1400.0
            )
            self.assertFalse(blocked3)
            self.assertNotIn("hard_block_first_seen_utc", task)

    def test_serving_subgates_and_port_manifest(self) -> None:
        manifest = _state.validate_port_manifest(
            {
                "source_commit": "7e4b6321",
                "mechanisms": [
                    {"id": "hc_megakernel", "equivalence_class": "bit_exact", "share_pct": 30.0},
                    {"id": "moe_swiglu", "equivalence_class": "bit_exact", "share_pct": 32.0},
                ],
            }
        )
        st = _state.CampaignState(
            name="demo-s8",
            phases=list(_state.SERVING_PHASES),
            port_manifest=manifest,
        )
        self.assertTrue(st.is_serving_profile())
        self.assertFalse(st.exact_kernel_port_unlocked())
        st.record_floor("8.1a_short_ref_parity", status="complete", evidence_paths=["PORT.md"])
        self.assertTrue(st.exact_kernel_port_unlocked())
        self.assertFalse(st.full_matrix_parity_complete())
        st.record_floor("8.1b_full_matrix_parity", status="complete", evidence_paths=["PORT.md"])
        self.assertTrue(st.full_matrix_parity_complete())
        reloaded = _state.CampaignState.from_dict(st.to_dict())
        self.assertEqual(len(reloaded.port_manifest["mechanisms"]), 2)

    def test_serving_profile_triage_closes_internal_search_recipes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "recipes").mkdir()
            (root / "recipes" / "internal-heuristic.md").write_text(
                "# Internal heuristic\nOnly about internal search scheduling.\n"
            )
            (root / "recipes" / "serving-parity.md").write_text(
                "# Serving parity\nVerify bit-exact parity and TPOT on serving migration.\n"
            )
            st = _state.CampaignState(
                name="demo-s8",
                phases=list(_state.SERVING_PHASES),
                memory_inventory={
                    "internal-heuristic": {"status": "unassessed", "source_path": "recipes/internal-heuristic.md"},
                    "serving-parity": {"status": "unassessed", "source_path": "recipes/serving-parity.md"},
                },
            )
            res = _direction_inventory.triage_unassessed(st, backend="metal", repo_root=root)
            self.assertEqual(res["profile"], "serving")
            self.assertEqual(st.memory_inventory["internal-heuristic"]["status"], "not_applicable")
            self.assertEqual(st.memory_inventory["internal-heuristic"]["reason_code"], "DEFERRED_OUT_OF_SCOPE")
            self.assertEqual(st.memory_inventory["serving-parity"]["status"], "unassessed")

    def test_standalone_tools_importable(self) -> None:
        self.assertTrue(hasattr(workload_coverage, "compile_workload_coverage"))
        self.assertTrue(hasattr(recipe_gate, "main"))


if __name__ == "__main__":
    unittest.main()
