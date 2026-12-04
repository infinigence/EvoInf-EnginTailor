"""Tests for the read-only campaign advisory engine (`orchestrate.campaign.advisory` + `cli advise`)."""

from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from orchestrate.campaign import advisory, cli, events, state


def _seed_campaign(
    root: Path,
    name: str = "demo",
    *,
    status: str = "running",
    max_wall_hours: float = 24.0,
    elapsed_hours: float = 4.0,
    max_tasks: int = 20,
    dispatched: int = 4,
    consecutive_stops: int = 0,
    directions: dict | None = None,
    event_rows: list[dict] | None = None,
    now_utc: dt.datetime | None = None,
) -> dt.datetime:
    now = now_utc or dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    created = now - dt.timedelta(hours=elapsed_hours)
    st = state.CampaignState(name)
    st.created_utc = created.strftime("%Y-%m-%dT%H:%M:%SZ")
    st.status = status
    st.budget["max_wall_hours"] = max_wall_hours
    st.budget["max_tasks"] = max_tasks
    st.counters["dispatched"] = dispatched
    st.counters["consecutive_stops"] = consecutive_stops
    st.directions = directions or {
        "dir-a": {"status": "eligible", "origin": "manager_profile_hypothesis"},
    }
    state.save(st)
    for row in event_rows or []:
        events.append(name, events.make_event(**row))
    return now


class CampaignAdvisoryTest(unittest.TestCase):
    def _patch(self, root: Path):
        return (
            mock.patch.object(cli, "REPO", root),
            mock.patch.object(state, "REPO", root),
            mock.patch.object(state, "CAMPAIGNS_DIR", root / "campaigns"),
        )

    def test_continue_with_actionable_headroom_and_read_only_guarantee(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1, p2, p3 = self._patch(root)
            with p1, p2, p3:
                now = _seed_campaign(
                    root,
                    event_rows=[
                        {
                            "type": "merged",
                            "slug": "t1",
                            "verdict": "WIN",
                            "gate": "PASS",
                            "metric_delta": {"name": "ms", "before": 20.0, "after": 16.0, "direction": "lower"},
                            "summary": "win",
                            "artifacts": [],
                        }
                    ],
                )
                ledger = root / "ledger.json"
                ledger.write_text(json.dumps({
                    "schema": "enginetailor.headroom.ledger.v1",
                    "unit": "cycle",
                    "reference_ms": 16.0,
                    "physical_floor_ms": 9.0,
                    "kernel_excess_ms": 5.0,
                    "idle_overhead_ms": 2.0,
                    "unattributed_ms": 0.0,
                    "gpu_busy_pct": 87.5,
                    "constraint_tax_pct": 5.0,
                    "top_levers": [{"name": "dense_gemv", "share_pct": 40.0, "recoverable_ms": 3.2}],
                }))
                state_path = root / "campaigns" / "demo" / "campaign_state.json"
                before_bytes = state_path.read_bytes()

                report = advisory.analyze_campaign("demo", headroom_path=ledger, now_utc=now)
                self.assertEqual(report["recommendation"], "CONTINUE")
                self.assertEqual(report["confidence"], "high")
                self.assertEqual(report["roi"]["total_merged_wins"], 1)
                self.assertAlmostEqual(report["headroom"]["attainable_pct"], 56.25)
                self.assertEqual(state_path.read_bytes(), before_bytes, "advise must be strictly read-only")

    def test_pivot_when_saturated_under_high_constraint_tax(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1, p2, p3 = self._patch(root)
            with p1, p2, p3:
                now = _seed_campaign(root, consecutive_stops=2)
                ledger = root / "ledger.json"
                ledger.write_text(json.dumps({
                    "schema": "enginetailor.headroom.ledger.v1",
                    "unit": "step",
                    "reference_ms": 100.0,
                    "physical_floor_ms": 88.0,
                    "kernel_excess_ms": 8.0,
                    "idle_overhead_ms": 2.0,
                    "unattributed_ms": 2.0,
                    "gpu_busy_pct": 96.0,
                    "constraint_tax_pct": 35.0,
                    "constraint_note": "Layer-E bit-exact blocks BF16/INT8 VAE and sparse attention",
                }))
                report = advisory.analyze_campaign("demo", headroom_path=ledger, now_utc=now)
                self.assertEqual(report["recommendation"], "PIVOT")
                self.assertEqual(report["confidence"], "high")
                self.assertIn("enginetailor-campaign-advisory", report["suggested_skills"])

    def test_diagnose_catches_gpu_busy_false_saturation_and_high_unattributed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1, p2, p3 = self._patch(root)
            with p1, p2, p3:
                now = _seed_campaign(root)
                # Case A: GPU-busy 98% with no floor model
                no_floor = root / "no_floor.json"
                no_floor.write_text(json.dumps({
                    "schema": "enginetailor.headroom.ledger.v1",
                    "unit": "cycle",
                    "reference_ms": 20.0,
                    "physical_floor_ms": None,
                    "kernel_excess_ms": 0.0,
                    "idle_overhead_ms": 0.4,
                    "unattributed_ms": 0.0,
                    "gpu_busy_pct": 98.0,
                }))
                r1 = advisory.analyze_campaign("demo", headroom_path=no_floor, now_utc=now)
                self.assertEqual(r1["recommendation"], "DIAGNOSE")
                self.assertIn("enginetailor-attainable-roofline", r1["suggested_skills"])

                # Case B: Unattributed time > 25%
                high_unattr = root / "unattr.json"
                high_unattr.write_text(json.dumps({
                    "schema": "enginetailor.headroom.ledger.v1",
                    "unit": "cycle",
                    "reference_ms": 20.0,
                    "physical_floor_ms": 8.0,
                    "kernel_excess_ms": 4.0,
                    "idle_overhead_ms": 1.0,
                    "unattributed_ms": 7.0,
                }))
                r2 = advisory.analyze_campaign("demo", headroom_path=high_unattr, now_utc=now)
                self.assertEqual(r2["recommendation"], "DIAGNOSE")

    def test_stop_when_near_attainable_floor_and_diminishing_returns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1, p2, p3 = self._patch(root)
            with p1, p2, p3:
                now = _seed_campaign(
                    root,
                    consecutive_stops=2,
                    event_rows=[
                        {
                            "type": "archived",
                            "slug": "t1",
                            "verdict": "STOP",
                            "gate": "PASS",
                            "metric_delta": {"name": "ms", "before": 15.80, "after": 15.78, "direction": "lower"},
                            "summary": "noise",
                            "artifacts": [],
                        },
                        {
                            "type": "archived",
                            "slug": "t2",
                            "verdict": "STOP",
                            "gate": "PASS",
                            "metric_delta": {"name": "ms", "before": 15.78, "after": 15.76, "direction": "lower"},
                            "summary": "noise",
                            "artifacts": [],
                        },
                    ],
                )
                # Also verify parsing native `enginetailor headroom report --json` waterfall format!
                mst_json = root / "headroom_report.json"
                mst_json.write_text(json.dumps({
                    "work": {"unit": "cycle"},
                    "waterfall": {
                        "reference_cycle_ms": 15.78,
                        "rows": [
                            {"bucket": "floor", "ms": 13.82},
                            {"bucket": "gpu_above_floor", "ms": 0.98},
                            {"bucket": "host_late", "ms": 0.70},
                            {"bucket": "submit_latency", "ms": 0.28},
                            {"bucket": "residual", "ms": 0.0},
                        ],
                    },
                    "levers": [{"name": "host_late", "share": 0.044, "ms": 0.70}],
                }))
                report = advisory.analyze_campaign(
                    "demo",
                    headroom_path=mst_json,
                    noise_floor_pct=0.5,
                    now_utc=now,
                )
                self.assertEqual(report["recommendation"], "STOP")
                self.assertEqual(report["headroom"]["source_schema"], "enginetailor.headroom.report")
                self.assertAlmostEqual(report["headroom"]["attainable_pct"], 87.58, places=1)

    def test_cli_advise_json_and_markdown_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1, p2, p3 = self._patch(root)
            with p1, p2, p3:
                _seed_campaign(root, elapsed_hours=22.5, max_wall_hours=24.0)
                out_json = root / "brief.json"
                args = cli.build_parser().parse_args([
                    "advise", "--name", "demo", "--json", "--out", str(out_json),
                ])
                self.assertEqual(cli.cmd_advise(args), 0)
                doc = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(doc["schema"], advisory.SCHEMA)
                self.assertEqual(doc["recommendation"], "STOP")

                out_md = root / "brief.md"
                args_md = cli.build_parser().parse_args([
                    "advise", "--name", "demo", "--lang", "zh", "--out", str(out_md),
                ])
                self.assertEqual(cli.cmd_advise(args_md), 0)
                md = out_md.read_text(encoding="utf-8")
                self.assertIn("STOP", md)
                self.assertIn("建议下一步动作", md)

    def test_forecast_calibration_over_optimistic_streak_triggers_diagnose(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1, p2, p3 = self._patch(root)
            with p1, p2, p3:
                now = _seed_campaign(root, consecutive_stops=1)
                cdir = root / "campaigns" / "demo"
                (cdir / "planning" / "plans").mkdir(parents=True)
                (cdir / "planning" / "reviews").mkdir(parents=True)
                for idx in range(1, 4):
                    slug = f"trial-{idx}"
                    (cdir / "planning" / "plans" / f"{slug}.json").write_text(
                        json.dumps({"task_slug": slug, "expected_gain_percent": 6.0})
                    )
                    (cdir / "planning" / "reviews" / f"{slug}.json").write_text(
                        json.dumps({
                            "task_slug": slug,
                            "observed_gain_percent": 0.1,
                            "conclusion": "falsified",
                        })
                    )
                report = advisory.analyze_campaign("demo", now_utc=now)
                self.assertEqual(report["recommendation"], "DIAGNOSE")
                self.assertEqual(report["forecast_calibration"]["over_optimistic_streak"], 3)
                self.assertAlmostEqual(report["forecast_calibration"]["mean_bias_pct"], 5.9, places=1)
                self.assertTrue(any("Forecast calibration alert" in w for w in report["warnings"]))

    def test_manager_view_embeds_advisory_and_supervisor_writes_brief(self):
        from orchestrate.campaign import iteration, supervisor

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1, p2, p3 = self._patch(root)
            with p1, p2, p3, mock.patch.object(supervisor.notify, "notify") as mock_notify, \
                 mock.patch.object(supervisor.notify, "notify_event"):
                _seed_campaign(root, elapsed_hours=20.0, max_wall_hours=24.0)
                st = state.load("demo")
                view = iteration.manager_view(st, repo_root=root, gpus_free=1)
                self.assertIn("advisory", view)
                self.assertIn(view["advisory"]["recommendation"], advisory.RECOMMENDATIONS)

                emitted: list[dict] = []
                supervisor._check_stop_rules("demo", emitted)
                adv_md = root / "campaigns" / "demo" / "ADVISORY.md"
                self.assertTrue(adv_md.is_file(), "supervisor should write ADVISORY.md at <=25% wall remaining")
                self.assertTrue(mock_notify.called)


if __name__ == "__main__":
    unittest.main()
