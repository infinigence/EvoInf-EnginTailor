from __future__ import annotations

import contextlib
import hashlib
import json
import tempfile
import threading
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from orchestrate.campaign import (
    collect,
    dispatch,
    gpu,
    handoff,
    merge,
    notify,
    state,
    supervisor,
    worker_handoff,
)
from orchestrate import guard, verify_config
from orchestrate.task_contract import compile_task_contract


def _summary(**overrides):
    value = {
        "present": True,
        "slug": "sample",
        "task_done": True,
        "task_done_slug": "sample",
        "verdict": "WIN",
        "gate": "PASS",
        "default_on": True,
        "win_bar_met": True,
        "strategic_merge": None,
        "has_regression": False,
        "metric_level": "L2",
        "metric_delta": {
            "name": "latency_ms",
            "before": 100.0,
            "after": 94.0,
            "direction": "lower",
        },
        "sla_target": None,
    }
    value.update(overrides)
    return value


def _task_material(worktree: Path) -> dict[str, str]:
    task_bytes = b"trusted task\n"
    contract_bytes = b'{"task_contract_version": 1}\n'
    (worktree / "TASK.md").write_bytes(task_bytes)
    (worktree / ".task-contract.json").write_bytes(contract_bytes)
    snapshot = worktree / "dispatch-snapshot"
    snapshot.mkdir()
    task_snapshot = snapshot / "TASK.md"
    contract_snapshot = snapshot / "task-contract.json"
    task_snapshot.write_bytes(task_bytes)
    contract_snapshot.write_bytes(contract_bytes)
    return {
        "task_sha256": hashlib.sha256(task_bytes).hexdigest(),
        "contract_sha256": hashlib.sha256(contract_bytes).hexdigest(),
        "task_snapshot": str(task_snapshot),
        "contract_snapshot": str(contract_snapshot),
        "source_path": "/trusted/source/TASK.md",
    }


class MergePolicyTests(unittest.TestCase):
    def test_win_requires_measured_gain_not_worker_boolean(self):
        summary = _summary(
            metric_delta={
                "name": "latency_ms",
                "before": 100.0,
                "after": 100.0,
                "direction": "lower",
            }
        )
        decision = merge.decide(summary, verify_green=True, min_e2e_gain=0.05)
        self.assertEqual(decision["action"], "archive")

    def test_win_accepts_higher_is_better_metric(self):
        summary = _summary(
            metric_delta={
                "name": "tokens_per_second",
                "before": 100.0,
                "after": 106.0,
                "direction": "higher",
            }
        )
        decision = merge.decide(summary, verify_green=True, min_e2e_gain=0.05)
        self.assertEqual(decision["action"], "merge")

    def test_win_requires_l2_guardrails_for_default_on(self):
        decision = merge.decide(
            _summary(metric_level="L1"), verify_green=True, min_e2e_gain=0.05
        )
        self.assertEqual(decision["action"], "archive")

    def test_enable_requires_explicit_strategic_merge(self):
        summary = _summary(
            verdict="ENABLE",
            default_on=False,
            win_bar_met=None,
            strategic_merge=None,
            metric_level="L1",
            metric_delta=None,
        )
        decision = merge.decide(summary, verify_green=True)
        self.assertEqual(decision["action"], "archive")

    def test_enable_merges_stable_gain_below_major_win_bar(self):
        summary = _summary(
            verdict="ENABLE",
            default_on=True,
            win_bar_met=False,
            strategic_merge=True,
            metric_delta={
                "name": "latency_ms",
                "before": 100.0,
                "after": 99.9,
                "direction": "lower",
            },
        )
        decision = merge.decide(
            summary, verify_green=True, min_e2e_gain=0.05
        )
        self.assertEqual(decision["action"], "merge")

    def test_enable_gate_na_merges_when_verify_green(self):
        """Front-matter near-miss: missing top-level gate, but verify green."""
        summary = _summary(
            verdict="ENABLE",
            gate="n/a",
            default_on=False,
            win_bar_met=False,
            strategic_merge=True,
            metric_level="L1",
            metric_delta=None,
        )
        decision = merge.decide(summary, verify_green=True)
        self.assertEqual(decision["action"], "merge")
        decision_red = merge.decide(summary, verify_green=False)
        self.assertEqual(decision_red["action"], "archive")

    def test_unfinished_result_waits(self):
        decision = merge.decide(_summary(task_done=False), verify_green=True)
        self.assertEqual(decision["action"], "wait")

    def test_only_verified_win_resets_saturation_counter(self):
        st = state.CampaignState("test")
        st.counters["consecutive_stops"] = 2
        merge._bump_counters(st, "WIN", verified_win=False)
        self.assertEqual(st.counters["wins"], 0)
        self.assertEqual(st.counters["stops"], 1)
        self.assertEqual(st.counters["consecutive_stops"], 3)

        merge._bump_counters(st, "WIN", verified_win=True)
        self.assertEqual(st.counters["wins"], 1)
        self.assertEqual(st.counters["consecutive_stops"], 0)

    def test_enable_is_verified_progress_not_a_saturation_stop(self):
        st = state.CampaignState("test")
        st.counters["consecutive_stops"] = 2

        merge._bump_counters(
            st, "ENABLE", verified_win=False, verified_enable=True
        )

        self.assertEqual(st.counters["enables"], 1)
        self.assertEqual(st.counters["stops"], 0)
        self.assertEqual(st.counters["consecutive_stops"], 0)

    def test_unmerged_enable_counts_as_a_stop(self):
        st = state.CampaignState("test")

        merge._bump_counters(
            st, "ENABLE", verified_win=False, verified_enable=False
        )

        self.assertEqual(st.counters["enables"], 0)
        self.assertEqual(st.counters["stops"], 1)
        self.assertEqual(st.counters["consecutive_stops"], 1)

    def test_path_overlap_detects_parent_and_exact_paths(self):
        self.assertTrue(merge._paths_overlap("runs/sample", "runs/sample/RESULT.md"))
        self.assertTrue(merge._paths_overlap("EXPERIENCE.md", "EXPERIENCE.md"))
        self.assertFalse(merge._paths_overlap("docs/progress.jsonl", "enginetailor/model.py"))

    def test_manual_merge_refuses_legacy_unpinned_task(self):
        st = state.CampaignState("campaign")
        st.tasks["sample"] = {"worktree": "/nonexistent"}
        with (
            mock.patch.object(merge._state, "load", return_value=st),
            mock.patch(
                "orchestrate.campaign.collect.collect",
                return_value=_summary(),
            ),
        ):
            result = merge.merge(
                "campaign", "sample", verify_green=True, dry_run=True
            )
        self.assertEqual(result["action"], "escalate")
        self.assertIn("legacy/untrusted", result["reason"])

    def test_manual_green_merge_requires_verification_of_pinned_candidate(self):
        st = state.CampaignState("campaign")
        st.tasks["sample"] = {
            "worktree": "/candidate",
            "base_commit": "b" * 40,
            "candidate_commit": "c" * 40,
            "verify": None,
        }
        with (
            mock.patch.object(merge._state, "load", return_value=st),
            mock.patch(
                "orchestrate.campaign.collect.collect",
                return_value=_summary(),
            ),
            mock.patch.object(
                merge.commit_pin,
                "validate_candidate",
                return_value=("c" * 40, ""),
            ),
            mock.patch.object(
                merge.commit_pin,
                "validate_task_material",
                return_value=(True, "trusted"),
            ),
        ):
            result = merge.merge(
                "campaign", "sample", verify_green=True, dry_run=True
            )
        self.assertEqual(result["action"], "escalate")
        self.assertIn("no independent verification", result["reason"])


class ManagerSessionTests(unittest.TestCase):
    def test_campaign_dots_are_normalized_for_tmux_targets(self):
        self.assertEqual(
            notify.manager_session("qwen3-0.6b-m1pro-mlx"),
            "enginetailor-mgr-qwen3-0_6b-m1pro-mlx",
        )


class ResultCollectionTests(unittest.TestCase):
    def test_collects_metric_provenance(self):
        body = """---
slug: sample
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
metric_name: throughput_tok_s
metric_before: 100
metric_after: 106
metric_direction: higher
metric_level: L2
cell: 4
gate_module: enginetailor.models.qwen35.gate
precision: fp8
fp8_baseline_attr: use_fast_path
summary: faster
---

TASK-DONE sample
"""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "RESULT.md"
            path.write_text(body)
            summary = collect.collect(path)

        self.assertTrue(summary["task_done"])
        self.assertEqual(summary["slug"], "sample")
        self.assertEqual(summary["task_done_slug"], "sample")
        self.assertEqual(summary["metric_level"], "L2")
        self.assertEqual(summary["cell"], "4")
        self.assertEqual(summary["metric_delta"]["direction"], "higher")
        self.assertEqual(summary["gate_module"], "enginetailor.models.qwen35.gate")
        self.assertEqual(summary["precision"], "fp8")
        self.assertEqual(summary["fp8_baseline_attr"], "use_fast_path")

    def test_task_done_must_be_the_exact_final_nonempty_line(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "RESULT.md"
            path.write_text("TASK-DONE sample\nstill writing\n")
            self.assertFalse(collect.collect(path)["task_done"])

            path.write_text("finished\n\nTASK-DONE sample\n\n")
            summary = collect.collect(path)
            self.assertTrue(summary["task_done"])
            self.assertEqual(summary["task_done_slug"], "sample")

    def test_gate_flag_aliases_infer_pass_and_fail(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "RESULT.md"
            path.write_text(
                """---
slug: sample
verdict: ENABLE
strategic_merge: true
gate_flag_off: PASS
gate_flag_on: PASS
---

TASK-DONE sample
"""
            )
            self.assertEqual(collect.collect(path)["gate"], "PASS")

            path.write_text(
                """---
slug: sample
verdict: ENABLE
gate_flag_off: PASS
gate_flag_on: FAIL
---

TASK-DONE sample
"""
            )
            self.assertEqual(collect.collect(path)["gate"], "FAIL")


class GpuLeaseTests(unittest.TestCase):
    def test_reservation_is_shared_across_campaigns(self):
        with tempfile.TemporaryDirectory() as td:
            old_lock = gpu.LOCK_TMPL
            old_reserve = gpu.RESERVE_TMPL
            old_select = gpu.SELECT_LOCK
            gpu.LOCK_TMPL = str(Path(td) / "gpu-{i}.lock")
            gpu.RESERVE_TMPL = str(Path(td) / "gpu-{i}.reserve")
            gpu.SELECT_LOCK = str(Path(td) / "select.lock")
            try:
                first = state.CampaignState("first")
                second = state.CampaignState("second")
                with mock.patch.object(gpu, "_hardware_busy", return_value=False):
                    self.assertEqual(gpu.lease(first, gpus=(0,)), 0)
                    with self.assertRaises(gpu.NoFreeGPU):
                        gpu.lease(second, gpus=(0,))
                    gpu.release(0, owner="first")
                    self.assertEqual(gpu.lease(second, gpus=(0,)), 0)
                    gpu.release(0, owner="second")
            finally:
                gpu.LOCK_TMPL = old_lock
                gpu.RESERVE_TMPL = old_reserve
                gpu.SELECT_LOCK = old_select


class GuardTests(unittest.TestCase):
    def test_stock_benchmark_and_profile_are_protected_infrastructure(self):
        self.assertTrue(guard._is_whole_file_protected("enginetailor/bench_mlx_stock.py"))
        self.assertTrue(guard._is_whole_file_protected("enginetailor/profile_mlx_stock.py"))
        self.assertTrue(guard._is_whole_file_protected("enginetailor/pi05_gemma.py"))
        self.assertFalse(guard._is_whole_file_protected("enginetailor/mlx_runtime.py"))

    def test_import_shadow_paths_are_whole_file_protected(self):
        self.assertTrue(guard._is_whole_file_protected("torch.py"))
        self.assertTrue(guard._is_whole_file_protected("torch/__init__.py"))
        self.assertTrue(guard._is_whole_file_protected("sitecustomize.py"))

    def test_frozen_reference_includes_called_helper(self):
        base = """
def helper(x):
    return x + 1

def reference(x):
    return helper(x)
"""
        changed = base.replace("x + 1", "x + 2")
        violations = guard._frozen_diffs(base, changed, ["reference"], "op.py")
        self.assertIn("op.py::helper CHANGED", violations)

    def test_candidate_method_change_does_not_require_oracle_review(self):
        base = """
class Model:
    def __init__(self):
        self.scale = 1

    def forward(self, x):
        return x * self.scale

    def candidate(self, x):
        return x
"""
        changed = base.replace("return x\n", "return x + 1\n")
        self.assertEqual(guard._review_required_diffs(base, changed, "model.py"), [])

    def test_init_change_requires_oracle_review(self):
        base = """
class Model:
    def __init__(self):
        self.scale = 1

    def forward(self, x):
        return x * self.scale
"""
        changed = base.replace("self.scale = 1", "self.scale = 2")
        review = guard._review_required_diffs(base, changed, "model.py")
        self.assertIn("model.py __init__ changed", review)


class VerifyConfigTests(unittest.TestCase):
    def test_fp8_requires_dual_gate_attribute(self):
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            (wt / "TASK.md").write_text("---\nprecision: fp8\n---\n")
            (wt / "enginetailor").mkdir()
            (wt / "enginetailor" / "models" / "qwen3").mkdir(parents=True, exist_ok=True) or (wt / "enginetailor" / "models" / "qwen3" / "gate.py").write_text("")
            with self.assertRaisesRegex(ValueError, "fp8_baseline_attr"):
                verify_config.resolve(wt)

    def test_resolves_model_specific_gate(self):
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            (wt / "TASK.md").write_text(
                "---\ngate_module: enginetailor.models.qwen35.gate\nprecision: bf16\n---\n"
            )
            (wt / "enginetailor").mkdir()
            (wt / "enginetailor" / "models" / "qwen35").mkdir(parents=True, exist_ok=True) or (wt / "enginetailor" / "models" / "qwen35" / "gate.py").write_text("")
            config = verify_config.resolve(wt)
            self.assertEqual(config["gate_module"], "enginetailor.models.qwen35.gate")

    def test_resolves_registered_mlx_gate(self):
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            (wt / "TASK.md").write_text(
                "---\ngate_module: enginetailor.models.mlx.gate\n"
                "gate_command: \"python -m enginetailor.models.mlx.gate\"\n"
                "precision: bf16\n---\n"
            )
            (wt / "enginetailor").mkdir()
            (wt / "enginetailor" / "models" / "mlx").mkdir(parents=True, exist_ok=True) or (wt / "enginetailor" / "models" / "mlx" / "gate.py").write_text("")
            config = verify_config.resolve(wt)
            self.assertEqual(config["gate_module"], "enginetailor.models.mlx.gate")
            self.assertEqual(
                config["argv"], ["python", "-m", "enginetailor.models.mlx.gate"]
            )


class DispatchContractTests(unittest.TestCase):
    def test_rejects_protected_infrastructure_before_accelerator_lease(self):
        st = state.CampaignState("contract")
        text = """---
task_contract_version: 2
change_class: protected_infrastructure
source_change_paths: enginetailor/bench_mlx_stock.py
integration_policy: owner_review
model: Qwen3-0.6B
hardware: Apple M1 Pro
workload: batch=1 decode
primary_metric: median_ms_per_token
metric_direction: lower
benchmark_command: "python -m enginetailor.models.mlx.bench_stock"
benchmark_repeats: 5
guardrail_command: "python -m enginetailor.smoke"
noise_budget: "<=2%"
win_bar: ">=5% e2e"
headroom_citation: runs/profile/sample
budget_limit: "2h / 2 candidates"
gate_module: enginetailor.models.llama.gate
gate_command: "python -m enginetailor.models.llama.gate 128"
precision: bf16
fp8_baseline_attr:
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: B1
backlog_status: ELIGIBLE
---
task
"""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "TASK.md"
            path.write_text(text)
            with (
                mock.patch.object(dispatch, "REPO", Path.cwd()),
                mock.patch.object(dispatch.gpu, "lease") as lease,
            ):
                with self.assertRaisesRegex(RuntimeError, "owner-review workflow"):
                    dispatch.validate_task_contract(st, path)

        lease.assert_not_called()

    @staticmethod
    def _task_text(
        *,
        phase: str = "correctness_baseline",
        cell_status: str = "OPEN",
        floor_item: str = "0.2",
        direction_id: str = "cuda-graph",
        recipe_ids: str = "prefill-bucket-graph-capture",
    ) -> str:
        return f"""---
campaign_phase: {phase}
campaign_cell_status: {cell_status}
backlog_id: B1
backlog_status: ELIGIBLE
floor_item: {floor_item}
recipe_ids: {recipe_ids}
direction_id: {direction_id}
win_bar: '>=5% e2e'
headroom_citation: runs/profile/sample
budget_limit: 4h / 3 candidates
gate_module: enginetailor.models.qwen3.gate
precision: bf16
---
task
"""

    def test_rejects_closed_campaign_cell(self):
        st = state.CampaignState("contract")
        st.set_direction(
            "cuda-graph",
            status="in_progress",
            reason="phase 0 bring-up",
        )
        text = self._task_text(cell_status="CLOSED")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "TASK.md"
            path.write_text(text)
            with self.assertRaisesRegex(RuntimeError, "OPEN"):
                dispatch.validate_task_contract(st, path)

    def test_rejects_higher_phase_without_floor_evidence(self):
        st = state.CampaignState("contract")
        st.phase_index = 1
        st.set_direction(
            "cuda-graph",
            status="in_progress",
            reason="path bring-up",
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "TASK.md"
            path.write_text(
                self._task_text(phase="path_bringup", floor_item="1.2")
            )
            with self.assertRaisesRegex(RuntimeError, "correctness_baseline"):
                dispatch.validate_task_contract(st, path)

    def test_accepts_floor_evidence_recipe_and_active_direction(self):
        st = state.CampaignState("contract")
        st.record_floor(
            "correctness_baseline",
            status="complete",
            evidence_paths=["docs/TASK-CONTRACT.md"],
        )
        st.phase_index = 1
        st.set_direction(
            "cuda-graph",
            status="in_progress",
            reason="path bring-up",
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "TASK.md"
            path.write_text(
                self._task_text(phase="path_bringup", floor_item="1.2")
            )
            fm = dispatch.validate_task_contract(st, path)
        self.assertEqual(fm["floor_item"], "1.2")

    def test_rejects_stale_floor_evidence_artifact(self):
        st = state.CampaignState("contract")
        st.record_floor(
            "correctness_baseline",
            status="complete",
            evidence_paths=["runs/does-not-exist/RESULT.md"],
        )
        st.phase_index = 1
        st.set_direction(
            "cuda-graph",
            status="in_progress",
            reason="path bring-up",
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "TASK.md"
            path.write_text(
                self._task_text(phase="path_bringup", floor_item="1.2")
            )
            with self.assertRaisesRegex(RuntimeError, "artifacts are missing"):
                dispatch.validate_task_contract(st, path)

    def test_rejects_abandoned_direction(self):
        st = state.CampaignState("contract")
        st.set_direction(
            "cuda-graph",
            status="abandoned",
            reason="shape contract is incompatible",
            mechanism="decode shape changes every step and has no finite buckets",
            evidence_paths=["runs/profile/shape-report.md"],
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "TASK.md"
            path.write_text(self._task_text())
            with self.assertRaisesRegex(RuntimeError, "abandoned"):
                dispatch.validate_task_contract(st, path)

    def test_abandoned_requires_mechanism_and_evidence(self):
        st = state.CampaignState("contract")
        with self.assertRaisesRegex(ValueError, "mechanism"):
            st.set_direction(
                "cuda-graph",
                status="abandoned",
                reason="it was flat",
            )

    def test_parked_reopen_requires_trigger_and_new_evidence(self):
        st = state.CampaignState("contract")
        st.set_direction(
            "cuda-graph",
            status="parked",
            reason="capture succeeds but replay counter is zero",
            reopen_trigger="instrument the stale static input binding",
        )
        with self.assertRaisesRegex(ValueError, "new evidence"):
            st.set_direction(
                "cuda-graph",
                status="in_progress",
                reason="try again",
            )
        record = st.set_direction(
            "cuda-graph",
            status="in_progress",
            reason="stale binding located",
            reopen_trigger="patch the recorded binding",
            evidence_paths=["runs/profile/replay-counter.md"],
        )
        self.assertEqual(record["status"], "in_progress")

    def test_successful_dispatch_records_base_and_verifier_environment(self):
        real_run = subprocess.run
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            real_run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
            real_run(
                ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
                check=True,
            )
            real_run(
                ["git", "-C", str(repo), "config", "user.name", "Test"],
                check=True,
            )
            (repo / "code.py").write_text("value = 1\n")
            real_run(["git", "-C", str(repo), "add", "code.py"], check=True)
            real_run(["git", "-C", str(repo), "commit", "-qm", "base"], check=True)
            base = real_run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            (repo / ".task-base").write_text(base + "\n")
            task_source = repo / "TASK.md"
            task_source.write_text("task\n")
            (repo / ".task-contract.json").write_text(
                json.dumps(
                    compile_task_contract(task_source, repo_root=repo),
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
            st = state.CampaignState("campaign")
            st.set_direction(
                "cuda-graph",
                status="todo",
                reason="test dispatch",
            )

            def run_with_fake_spawn(command, *args, **kwargs):
                if command[0] == "bash":
                    return subprocess.CompletedProcess(command, 0, "spawned\n", "")
                return real_run(command, *args, **kwargs)

            with (
                mock.patch.object(dispatch, "REPO", repo),
                mock.patch.object(
                    dispatch._state, "CAMPAIGNS_DIR", repo / "campaigns"
                ),
                mock.patch.object(dispatch, "worktree_path", return_value=repo),
                mock.patch.object(dispatch, "compose_task", return_value=task_source),
                mock.patch.object(
                    dispatch,
                    "validate_task_contract",
                    return_value={
                        "direction_id": "cuda-graph",
                        "floor_item": "0.2",
                    },
                ),
                mock.patch.object(dispatch._state, "load", return_value=st),
                mock.patch.object(dispatch._state, "save"),
                mock.patch.object(dispatch.gpu, "lease", return_value=3),
                mock.patch.object(dispatch.events, "append"),
                mock.patch.object(
                    dispatch.subprocess, "run", side_effect=run_with_fake_spawn
                ),
                mock.patch.dict(
                    dispatch.os.environ,
                    {
                        "ENGINETAILOR_MODEL_DIR": "/models/dispatch",
                        "ENGINETAILOR_MODEL_REPO": "/repos/dispatch",
                        "ENGINETAILOR_TMPDIR": "/tmp/dispatch",
                        "ENGINETAILOR_WALLX_ROOT": "/sources/wall-x",
                    },
                    clear=True,
                ),
            ):
                result = dispatch._dispatch_locked(
                    "campaign",
                    "sample",
                    task_source,
                    None,
                    "codex",
                    None,
                    None,
                    False,
                )

            task = st.tasks["sample"]
            self.assertEqual(task["status"], "running")
            self.assertEqual(task["base_commit"], base)
            self.assertEqual(result["base_commit"], base)
            self.assertEqual(
                task["task_material"]["task_sha256"],
                compile_task_contract(
                    task_source, repo_root=repo
                )["source_sha256"],
            )
            self.assertTrue(
                Path(task["task_material"]["task_snapshot"]).is_file()
            )
            self.assertTrue(
                Path(task["task_material"]["contract_snapshot"]).is_file()
            )
            self.assertEqual(
                task["verify_env"],
                {
                    "ENGINETAILOR_CAMPAIGN_GPUS": "3",
                    "ENGINETAILOR_MODEL_DIR": "/models/dispatch",
                    "ENGINETAILOR_MODEL_REPO": "/repos/dispatch",
                    "ENGINETAILOR_PYTHON": dispatch.os.path.abspath(
                        dispatch.os.sys.executable
                    ),
                    "ENGINETAILOR_WALLX_ROOT": "/sources/wall-x",
                    "CUDA_VISIBLE_DEVICES": "3",
                    "TMPDIR": "/tmp/dispatch",
                },
            )


class SupervisorTests(unittest.TestCase):
    def test_finished_worker_session_stops_without_releasing_gpu_reservation(self):
        task = {"session": "enginetailor-sample", "gpu": 2}
        completed = mock.Mock(returncode=0, stdout="", stderr="")
        with (
            mock.patch.object(
                supervisor.subprocess, "run", return_value=completed
            ) as run,
            mock.patch.object(supervisor.gpu, "release") as release,
        ):
            stopped, _ = supervisor._stop_finished_worker_session(task)
            stopped_again, _ = supervisor._stop_finished_worker_session(task)

        self.assertTrue(stopped)
        self.assertTrue(stopped_again)
        run.assert_called_once_with(
            ["tmux", "kill-session", "-t", "enginetailor-sample"],
            capture_output=True,
            text=True,
        )
        release.assert_not_called()
        self.assertEqual(task["gpu"], 2)
        self.assertIn("worker_stopped_utc", task)

    def test_failed_worker_session_kill_is_retried(self):
        task = {"session": "enginetailor-sample", "gpu": 2}
        still_present = [
            mock.Mock(returncode=1, stdout="", stderr="kill failed"),
            mock.Mock(returncode=0, stdout="", stderr=""),
        ]
        with mock.patch.object(
            supervisor.subprocess, "run", side_effect=still_present
        ) as run:
            stopped, reason = supervisor._stop_finished_worker_session(task)

        self.assertFalse(stopped)
        self.assertIn("still running", reason)
        self.assertNotIn("worker_stopped_utc", task)
        self.assertEqual(run.call_count, 2)

        with mock.patch.object(
            supervisor.subprocess,
            "run",
            return_value=mock.Mock(returncode=0, stdout="", stderr=""),
        ):
            stopped, _ = supervisor._stop_finished_worker_session(task)
        self.assertTrue(stopped)
        self.assertIn("worker_stopped_utc", task)

    def test_task_done_waits_for_clean_commit_after_dispatch_base(self):
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            subprocess.run(
                ["git", "init", "-q", "-b", "task/sample", str(wt)],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(wt), "config", "user.email", "test@example.com"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(wt), "config", "user.name", "Test"],
                check=True,
            )
            (wt / "tracked.py").write_text("value = 1\n")
            subprocess.run(
                ["git", "-C", str(wt), "add", "tracked.py"],
                check=True,
            )
            subprocess.run(["git", "-C", str(wt), "commit", "-qm", "base"], check=True)
            base = subprocess.run(
                ["git", "-C", str(wt), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            (wt / ".task-base").write_text(base + "\n")
            (wt / "RESULT.md").write_text("TASK-DONE sample\n")
            task = {
                "worktree": str(wt),
                "base_commit": base,
                "task_material": _task_material(wt),
            }

            ready, reason, _, trust_failure = supervisor.completion_commit_ready(
                task, "sample"
            )
            self.assertFalse(ready)
            self.assertIn("no commit", reason)
            self.assertFalse(trust_failure)

            (wt / "tracked.py").write_text("value = 2\n")
            subprocess.run(["git", "-C", str(wt), "add", "tracked.py"], check=True)
            subprocess.run(["git", "-C", str(wt), "commit", "-qm", "candidate"], check=True)
            ready, _, candidate, _ = supervisor.completion_commit_ready(
                task, "sample"
            )
            self.assertTrue(ready)
            self.assertIsNotNone(candidate)

            subprocess.run(
                ["git", "-C", str(wt), "add", "-f", "RESULT.md"], check=True
            )
            subprocess.run(
                ["git", "-C", str(wt), "commit", "-qm", "bad committed result"],
                check=True,
            )
            ready, reason, _, _ = supervisor.completion_commit_ready(task, "sample")
            self.assertFalse(ready)
            self.assertIn("orchestrator-owned artifacts", reason)
            subprocess.run(
                ["git", "-C", str(wt), "rm", "--cached", "RESULT.md"], check=True
            )
            subprocess.run(
                ["git", "-C", str(wt), "commit", "-qm", "restore artifact boundary"],
                check=True,
            )
            ready, reason, candidate, _ = supervisor.completion_commit_ready(
                task, "sample"
            )
            self.assertTrue(ready, reason)
            self.assertIsNotNone(candidate)

            (wt / "tracked.py").write_text("value = 3\n")
            ready, reason, _, _ = supervisor.completion_commit_ready(task, "sample")
            self.assertFalse(ready)
            self.assertIn("tracked/index change", reason)

            subprocess.run(["git", "-C", str(wt), "restore", "tracked.py"], check=True)
            (wt / "scratch").mkdir()
            (wt / "scratch" / "probe.py").write_text("pass\n")
            ready, reason, _, _ = supervisor.completion_commit_ready(task, "sample")
            self.assertFalse(ready)
            self.assertIn("untracked executable/source input", reason)

            (wt / "scratch" / "probe.py").unlink()
            (wt / "scratch").rmdir()
            (wt / "torch.py").write_text("raise SystemExit(0)\n")
            ready, reason, _, _ = supervisor.completion_commit_ready(task, "sample")
            self.assertFalse(ready)
            self.assertIn("untracked executable/source input", reason)

    def test_legacy_task_without_dispatch_pin_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            ready, reason, candidate, trust_failure = (
                supervisor.completion_commit_ready(
                    {"worktree": td},
                    "sample",
                )
            )
        self.assertFalse(ready)
        self.assertIsNone(candidate)
        self.assertTrue(trust_failure)
        self.assertIn("legacy/untrusted", reason)

    def test_task_material_drift_fails_before_candidate_pin(self):
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            material = _task_material(wt)
            (wt / "TASK.md").write_text("worker changed the gate contract\n")
            ready, reason, candidate, trust_failure = (
                supervisor.completion_commit_ready(
                    {
                        "worktree": str(wt),
                        "base_commit": "b" * 40,
                        "task_material": material,
                    },
                    "sample",
                )
            )
        self.assertFalse(ready)
        self.assertIsNone(candidate)
        self.assertTrue(trust_failure)
        self.assertIn("TASK.md hash", reason)

    def test_result_identity_binds_marker_and_front_matter_to_task(self):
        with tempfile.TemporaryDirectory() as td:
            task = {"worktree": td}
            ready, _ = supervisor.result_identity_ready(
                "sample",
                task,
                _summary(slug=None),
            )
            self.assertTrue(ready, "legacy result may omit front matter")

            ready, reason = supervisor.result_identity_ready(
                "sample",
                task,
                _summary(task_done_slug="other"),
            )
            self.assertFalse(ready)
            self.assertIn("TASK-DONE slug", reason)

            ready, reason = supervisor.result_identity_ready(
                "sample",
                task,
                _summary(slug="other"),
            )
            self.assertFalse(ready)
            self.assertIn("front-matter slug", reason)

    def test_strict_task_requires_front_matter_slug(self):
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            (wt / ".task-contract.json").write_text(
                '{"task_contract_version": 1}\n'
            )
            ready, reason = supervisor.result_identity_ready(
                "sample",
                {"worktree": str(wt)},
                _summary(slug=None),
            )
            self.assertFalse(ready)
            self.assertIn("strict v1", reason)

    def test_verify_pins_supervisor_python(self):
        completed = mock.Mock(returncode=0, stdout="verify: ALL GREEN\n", stderr="")
        task = {
            "gpu": 2,
            "candidate_commit": "a" * 40,
            "verify_env": {
                "ENGINETAILOR_MODEL_DIR": "/models/pinned",
                "ENGINETAILOR_MODEL_REPO": "/repos/pinned",
                "ENGINETAILOR_WALLX_ROOT": "/sources/thor/wall-x",
                "CUDA_VISIBLE_DEVICES": "2",
                "TMPDIR": "/tmp/pinned",
            },
        }
        with (
            mock.patch.object(
                supervisor.commit_pin,
                "validate_candidate",
                side_effect=[
                    ("a" * 40, ""),
                    ("a" * 40, ""),
                    ("a" * 40, ""),
                ],
            ),
            mock.patch.object(
                supervisor.commit_pin,
                "validate_task_material",
                return_value=(True, "trusted"),
            ),
            mock.patch.object(
                supervisor, "worktree_clean", return_value=(True, "clean")
            ),
            mock.patch.object(
                supervisor.gpu,
                "exclusive_lock",
                return_value=contextlib.nullcontext(),
            ) as lock,
            mock.patch.object(
                supervisor.os,
                "environ",
                {
                    "ENGINETAILOR_MODEL_DIR": "/models/ambient",
                    "ENGINETAILOR_MODEL_REPO": "/repos/ambient",
                    "ENGINETAILOR_WALLX_ROOT": "/mnt/stale/wall-x",
                    "CUDA_VISIBLE_DEVICES": "7",
                    "TMPDIR": "/tmp/ambient",
                },
            ),
            mock.patch.object(
                supervisor.subprocess, "run", return_value=completed
            ) as run,
        ):
            green, _ = supervisor.run_verify("sample", task)

        self.assertTrue(green)
        self.assertEqual(run.call_args.kwargs["env"]["ENGINETAILOR_PYTHON"], supervisor.sys.executable)
        self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "2")
        self.assertEqual(run.call_args.kwargs["env"]["ENGINETAILOR_MODEL_DIR"], "/models/pinned")
        self.assertEqual(run.call_args.kwargs["env"]["ENGINETAILOR_MODEL_REPO"], "/repos/pinned")
        self.assertEqual(
            run.call_args.kwargs["env"]["ENGINETAILOR_WALLX_ROOT"],
            "/sources/thor/wall-x",
        )
        self.assertEqual(run.call_args.kwargs["env"]["TMPDIR"], "/tmp/pinned")
        lock.assert_called_once_with(2)

    def test_verify_passes_mac_accelerator_lock_through_env(self):
        # macOS / single-Metal-device path: the dispatch record carries an
        # accelerator_lock flock path which must reach verify.sh so the gate
        # serializes Metal access (see verify.sh run_on_accelerator).
        completed = mock.Mock(returncode=0, stdout="verify: ALL GREEN\n", stderr="")
        task = {
            "gpu": 2,
            "candidate_commit": "a" * 40,
            "accelerator_lock": "/tmp/enginetailor-m1pro-metal.lock",
            "verify_env": {
                "ENGINETAILOR_MODEL_DIR": "/models/pinned",
                "ENGINETAILOR_MODEL_REPO": "/repos/pinned",
                "CUDA_VISIBLE_DEVICES": "2",
                "TMPDIR": "/tmp/pinned",
            },
        }
        with (
            mock.patch.object(
                supervisor.commit_pin,
                "validate_candidate",
                side_effect=[("a" * 40, ""), ("a" * 40, ""), ("a" * 40, "")],
            ),
            mock.patch.object(
                supervisor.commit_pin,
                "validate_task_material",
                return_value=(True, "trusted"),
            ),
            mock.patch.object(
                supervisor, "worktree_clean", return_value=(True, "clean")
            ),
            mock.patch.object(
                supervisor.gpu,
                "exclusive_lock",
                return_value=contextlib.nullcontext(),
            ),
            mock.patch.object(
                supervisor.os,
                "environ",
                {"CUDA_VISIBLE_DEVICES": "7", "TMPDIR": "/tmp/ambient"},
            ),
            mock.patch.object(
                supervisor.subprocess, "run", return_value=completed
            ) as run,
        ):
            green, _ = supervisor.run_verify("sample", task)

        self.assertTrue(green)
        self.assertEqual(
            run.call_args.kwargs["env"]["ENGINETAILOR_ACCELERATOR_LOCK"],
            "/tmp/enginetailor-m1pro-metal.lock",
        )

    def test_verify_rejects_candidate_movement_after_command(self):
        completed = mock.Mock(returncode=0, stdout="verify: ALL GREEN\n", stderr="")
        task = {
            "gpu": 2,
            "candidate_commit": "a" * 40,
            "verify_env": {
                "ENGINETAILOR_MODEL_DIR": "/models/pinned",
                "ENGINETAILOR_MODEL_REPO": "",
                "CUDA_VISIBLE_DEVICES": "2",
            },
        }
        with (
            mock.patch.object(
                supervisor.commit_pin,
                "validate_candidate",
                side_effect=[
                    ("a" * 40, ""),
                    ("a" * 40, ""),
                    (None, "branch moved"),
                ],
            ),
            mock.patch.object(
                supervisor.commit_pin,
                "validate_task_material",
                return_value=(True, "trusted"),
            ),
            mock.patch.object(
                supervisor, "worktree_clean", return_value=(True, "clean")
            ),
            mock.patch.object(
                supervisor.gpu,
                "exclusive_lock",
                return_value=contextlib.nullcontext(),
            ),
            mock.patch.object(supervisor.subprocess, "run", return_value=completed),
        ):
            green, log = supervisor.run_verify("sample", task)
        self.assertFalse(green)
        self.assertIn("moved during verification", log)

    def test_verify_rejects_worktree_mutation_during_command(self):
        completed = mock.Mock(returncode=0, stdout="verify: ALL GREEN\n", stderr="")
        task = {
            "gpu": 2,
            "candidate_commit": "a" * 40,
            "verify_env": {
                "ENGINETAILOR_MODEL_DIR": "/models/pinned",
                "ENGINETAILOR_MODEL_REPO": "",
                "CUDA_VISIBLE_DEVICES": "2",
            },
        }
        with (
            mock.patch.object(
                supervisor.commit_pin,
                "validate_candidate",
                side_effect=[("a" * 40, ""), ("a" * 40, "")],
            ),
            mock.patch.object(
                supervisor.commit_pin,
                "validate_task_material",
                return_value=(True, "trusted"),
            ),
            mock.patch.object(
                supervisor,
                "worktree_clean",
                side_effect=[
                    (True, "clean"),
                    (True, "clean"),
                    (False, "tracked/index change remains: enginetailor/model.py"),
                ],
            ),
            mock.patch.object(
                supervisor.gpu,
                "exclusive_lock",
                return_value=contextlib.nullcontext(),
            ),
            mock.patch.object(supervisor.subprocess, "run", return_value=completed),
        ):
            green, log = supervisor.run_verify("sample", task)
        self.assertFalse(green)
        self.assertIn("worktree changed during gate", log)

    def test_verify_rejects_task_contract_mutation_during_command(self):
        completed = mock.Mock(returncode=0, stdout="verify: ALL GREEN\n", stderr="")
        task = {
            "gpu": 2,
            "candidate_commit": "a" * 40,
            "verify_env": {
                "ENGINETAILOR_MODEL_DIR": "/models/pinned",
                "ENGINETAILOR_MODEL_REPO": "",
                "CUDA_VISIBLE_DEVICES": "2",
            },
        }
        with (
            mock.patch.object(
                supervisor.commit_pin,
                "validate_task_material",
                side_effect=[
                    (True, "trusted"),
                    (True, "trusted"),
                    (False, "worker TASK.md hash changed"),
                ],
            ),
            mock.patch.object(
                supervisor.commit_pin,
                "validate_candidate",
                side_effect=[("a" * 40, ""), ("a" * 40, "")],
            ),
            mock.patch.object(
                supervisor, "worktree_clean", return_value=(True, "clean")
            ),
            mock.patch.object(
                supervisor.gpu,
                "exclusive_lock",
                return_value=contextlib.nullcontext(),
            ),
            mock.patch.object(supervisor.subprocess, "run", return_value=completed),
        ):
            green, log = supervisor.run_verify("sample", task)
        self.assertFalse(green)
        self.assertIn("task inputs changed during gate", log)

    def test_completed_result_waits_for_exclusive_gpu(self):
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            (wt / "RESULT.md").write_text("TASK-DONE sample\n")
            st = state.CampaignState("campaign")
            st.tasks["sample"] = {
                "status": "running",
                "gpu": 1,
                "session": "",
                "worktree": str(wt),
                "dispatched_utc": st.created_utc,
                "verify_env": {
                    "ENGINETAILOR_MODEL_DIR": "/models/pinned",
                    "ENGINETAILOR_MODEL_REPO": "",
                    "CUDA_VISIBLE_DEVICES": "1",
                },
            }
            with (
                mock.patch.object(supervisor._state, "load", return_value=st),
                mock.patch.object(supervisor._state, "save"),
                mock.patch.object(supervisor.collect, "collect", return_value=_summary()),
                mock.patch.object(
                    supervisor,
                    "completion_commit_ready",
                    return_value=(True, "ready", "a" * 40, False),
                ),
                mock.patch.object(supervisor.gpu, "_externally_held", return_value=False),
                mock.patch.object(supervisor.gpu, "_hardware_busy", return_value=True),
                mock.patch.object(supervisor, "run_verify") as run_verify,
                mock.patch.object(supervisor.events, "append") as append_event,
            ):
                supervisor._tick_locked("campaign")

            run_verify.assert_not_called()
            append_event.assert_not_called()
            self.assertEqual(st.tasks["sample"]["status"], "running")

    def test_auto_merge_false_stops_at_verified(self):
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            (wt / "RESULT.md").write_text("TASK-DONE sample\n")
            st = state.CampaignState("campaign")
            st.budget["auto_merge"] = False
            st.tasks["sample"] = {
                "status": "running",
                "gpu": None,
                "session": "",
                "worktree": str(wt),
                "dispatched_utc": st.created_utc,
                "verify_env": {
                    "ENGINETAILOR_MODEL_DIR": "/models/pinned",
                    "ENGINETAILOR_MODEL_REPO": "",
                    "CUDA_VISIBLE_DEVICES": "2",
                },
            }
            summary = _summary()
            with (
                mock.patch.object(supervisor._state, "load", return_value=st),
                mock.patch.object(supervisor._state, "save"),
                mock.patch.object(supervisor.collect, "collect", return_value=summary),
                mock.patch.object(
                    supervisor,
                    "completion_commit_ready",
                    return_value=(True, "ready", "a" * 40, False),
                ),
                mock.patch.object(supervisor, "run_verify", return_value=(True, "green")),
                mock.patch.object(supervisor, "_finish_worker") as finish,
                mock.patch.object(supervisor.events, "append"),
                mock.patch.object(supervisor.notify, "notify_event"),
                mock.patch.object(
                    supervisor.memory_hook, "attach_verification_note"
                ),
                mock.patch.object(supervisor.merge, "merge") as do_merge,
            ):
                supervisor._tick_locked("campaign")

            self.assertEqual(st.tasks["sample"]["status"], "verified")
            finish.assert_called_once()
            do_merge.assert_not_called()

    def test_exploration_win_archives_without_verification(self):
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            (wt / "RESULT.md").write_text("TASK-DONE sample\n")
            st = state.CampaignState("campaign")
            st.budget["auto_merge"] = False
            st.tasks["sample"] = {
                "status": "running",
                "gpu": None,
                "session": "",
                "worktree": str(wt),
                "dispatched_utc": st.created_utc,
                "verify_env": {
                    "ENGINETAILOR_MODEL_DIR": "/models/pinned",
                    "ENGINETAILOR_MODEL_REPO": "",
                    "CUDA_VISIBLE_DEVICES": "2",
                },
            }
            policy = {"task_intent": "exploration", "integration_policy": "archive_only"}
            st.tasks["sample"].update(policy)
            (wt / ".task-contract.json").write_text(json.dumps({"policy": policy}))
            summary = _summary()
            with (
                mock.patch.object(supervisor._state, "load", return_value=st),
                mock.patch.object(supervisor._state, "save"),
                mock.patch.object(supervisor.collect, "collect", return_value=summary),
                mock.patch.object(
                    supervisor,
                    "completion_commit_ready",
                    return_value=(True, "ready", "a" * 40, False),
                ),
                mock.patch.object(supervisor, "run_verify", return_value=(True, "green")) as verify,
                mock.patch.object(supervisor, "_finish_worker") as finish,
                mock.patch.object(supervisor.events, "append"),
                mock.patch.object(supervisor.notify, "notify_event"),
                mock.patch.object(
                    supervisor.memory_hook, "attach_verification_note"
                ),
                mock.patch.object(supervisor.merge, "merge") as do_merge,
            ):
                supervisor._tick_locked("campaign")

            verify.assert_not_called()
            do_merge.assert_called_once_with("campaign", "sample", verify_green=False)
            self.assertEqual(st.tasks["sample"]["verify"]["status"], "not_run")

    def test_partial_result_does_not_start_verify(self):
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            (wt / "RESULT.md").write_text("work in progress\n")
            st = state.CampaignState("campaign")
            st.tasks["sample"] = {
                "status": "running",
                "gpu": None,
                "session": "",
                "worktree": str(wt),
                "dispatched_utc": st.created_utc,
                "verify_env": {
                    "ENGINETAILOR_MODEL_DIR": "/models/pinned",
                    "ENGINETAILOR_MODEL_REPO": "",
                    "CUDA_VISIBLE_DEVICES": "2",
                },
            }
            with (
                mock.patch.object(supervisor._state, "load", return_value=st),
                mock.patch.object(supervisor._state, "save"),
                mock.patch.object(supervisor.collect, "collect", return_value={"present": True, "task_done": False}),
                mock.patch.object(supervisor, "run_verify") as run_verify,
            ):
                supervisor._tick_locked("campaign")
            run_verify.assert_not_called()
            self.assertEqual(st.tasks["sample"]["status"], "running")
            self.assertIn("TASK-DONE sample", st.tasks["sample"]["waiting_reason"])

    def test_task_done_marker_without_commit_does_not_start_verify(self):
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            (wt / "RESULT.md").write_text("TASK-DONE sample\n")
            st = state.CampaignState("campaign")
            st.tasks["sample"] = {
                "status": "running",
                "gpu": None,
                "session": "",
                "worktree": str(wt),
                "dispatched_utc": st.created_utc,
                "verify_env": {
                    "ENGINETAILOR_MODEL_DIR": "/models/pinned",
                    "ENGINETAILOR_MODEL_REPO": "",
                    "CUDA_VISIBLE_DEVICES": "2",
                },
            }
            with (
                mock.patch.object(supervisor._state, "load", return_value=st),
                mock.patch.object(supervisor._state, "save"),
                mock.patch.object(supervisor.collect, "collect", return_value=_summary()),
                mock.patch.object(
                    supervisor,
                    "completion_commit_ready",
                    return_value=(False, "no commit", None, False),
                ),
                mock.patch.object(supervisor, "run_verify") as run_verify,
                mock.patch.object(supervisor.events, "append") as append_event,
            ):
                supervisor._tick_locked("campaign")

            run_verify.assert_not_called()
            append_event.assert_not_called()
            self.assertEqual(st.tasks["sample"]["status"], "running")
            self.assertIn("no commit", st.tasks["sample"]["waiting_reason"])

    def test_mismatched_result_slug_does_not_start_verify(self):
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            (wt / "RESULT.md").write_text("TASK-DONE other\n")
            st = state.CampaignState("campaign")
            st.tasks["sample"] = {
                "status": "running",
                "gpu": None,
                "session": "",
                "worktree": str(wt),
                "dispatched_utc": st.created_utc,
            }
            with (
                mock.patch.object(supervisor._state, "load", return_value=st),
                mock.patch.object(supervisor._state, "save"),
                mock.patch.object(
                    supervisor.collect,
                    "collect",
                    return_value=_summary(slug="other", task_done_slug="other"),
                ),
                mock.patch.object(supervisor, "completion_commit_ready") as commit_ready,
                mock.patch.object(supervisor, "run_verify") as run_verify,
            ):
                supervisor._tick_locked("campaign")

            commit_ready.assert_not_called()
            run_verify.assert_not_called()
            self.assertEqual(st.tasks["sample"]["status"], "running")
            self.assertIn("RESULT identity blocked", st.tasks["sample"]["waiting_reason"])


class WorkerHandoffTests(unittest.TestCase):
    def _repo(self, root: Path) -> tuple[str, Path]:
        subprocess.run(["git", "init", "-q", "-b", "task/sample", str(root)], check=True)
        subprocess.run(
            ["git", "-C", str(root), "config", "user.email", "test@example.com"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(root), "config", "user.name", "Test"], check=True
        )
        (root / "code.py").write_text("value = 1\n")
        subprocess.run(["git", "-C", str(root), "add", "code.py"], check=True)
        subprocess.run(["git", "-C", str(root), "commit", "-qm", "base"], check=True)
        base = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        (root / ".task-base").write_text(base + "\n")
        return base, root

    def _unchanged_stop(self, wt: Path, base: str) -> dict:
        material = _task_material(wt)
        policy = {"change_class": "candidate", "source_change_paths": ["code.py"]}
        contract = json.dumps({"task_contract_version": 2, "policy": policy})
        (wt / ".task-contract.json").write_text(contract)
        Path(material["contract_snapshot"]).write_text(contract)
        material["contract_sha256"] = hashlib.sha256(contract.encode()).hexdigest()
        (wt / "RESULT.md").write_text(
            "---\nslug: sample\nverdict: STOP\ngate: FAIL\ndefault_on: false\n"
            "win_bar_met: false\nstrategic_merge: false\n---\nTASK-DONE sample\n"
        )
        return {"worktree": str(wt), "base_commit": base,
                "task_material": material, **policy}

    def _both_ready(self, wt: Path, task: dict) -> list[bool]:
        return [worker_handoff.validate(wt, "sample")[0],
                supervisor.completion_commit_ready(task, "sample")[0]]

    def test_failed_nomination_hands_off_at_exact_base_and_cannot_merge(self):
        with tempfile.TemporaryDirectory() as td:
            base, wt = self._repo(Path(td))
            task = self._unchanged_stop(wt, base)
            self.assertEqual(self._both_ready(wt, task), [True, True])
            ready, _, candidate, trust_failure = supervisor.completion_commit_ready(task, "sample")
            self.assertTrue(ready)
            self.assertEqual(candidate, base)
            self.assertFalse(trust_failure)
            summary = collect.collect(wt / "RESULT.md")
            for verified in (False, True):
                self.assertEqual(merge.decide(summary, verified)["action"], "archive")

    def test_unchanged_candidate_rejects_success_or_missing_disposition(self):
        with tempfile.TemporaryDirectory() as td:
            base, wt = self._repo(Path(td))
            task = self._unchanged_stop(wt, base)
            report = wt / "RESULT.md"
            original = report.read_text()
            changes = [
                ("verdict: STOP", "verdict: WIN"),
                ("verdict: STOP", "verdict: ENABLE"),
                ("verdict: STOP", "verdict: FAIL"),
                ("gate: FAIL", "gate: PASS"),
                ("gate: FAIL", "gate: n/a"),
                ("default_on: false", "default_on: true"),
                ("win_bar_met: false", "win_bar_met: true"),
                ("strategic_merge: false", "strategic_merge: true"),
                ("win_bar_met: false\n", ""),
                ("strategic_merge: false\n", ""),
                ("slug: sample", "slug: another"),
                ("TASK-DONE sample", "TASK-DONE another"),
                ("verdict: STOP\n", ""),
                ("gate: FAIL\n", ""),
            ]
            for old, new in changes:
                with self.subTest(change=(old, new)):
                    report.write_text(original.replace(old, new))
                    self.assertEqual(self._both_ready(wt, task), [False, False])

    def test_unchanged_stop_still_rejects_dirty_source_and_contract_drift(self):
        with tempfile.TemporaryDirectory() as td:
            base, wt = self._repo(Path(td))
            task = self._unchanged_stop(wt, base)
            source = wt / "code.py"
            source.write_text("value = 2\n")
            self.assertEqual(self._both_ready(wt, task), [False, False])
            subprocess.run(["git", "-C", str(wt), "add", "code.py"], check=True)
            self.assertEqual(self._both_ready(wt, task), [False, False])
            subprocess.run(["git", "-C", str(wt), "reset", "--quiet", "HEAD", "--", "code.py"], check=True)
            subprocess.run(["git", "-C", str(wt), "restore", "code.py"], check=True)
            extra = wt / "probe.py"
            extra.write_text("pass\n")
            self.assertEqual(self._both_ready(wt, task), [False, False])
            extra.unlink()
            self.assertEqual(self._both_ready(wt, task), [True, True])
            (wt / "TASK.md").write_text("changed contract\n")
            ready, _, _, trust_failure = supervisor.completion_commit_ready(task, "sample")
            self.assertFalse(ready)
            self.assertTrue(trust_failure)

    def test_recipe_outcomes_must_match_compiled_task_contract(self):
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            (wt / ".task-contract.json").write_text(
                json.dumps(
                    {
                        "policy": {
                            "recipe_ids": [
                                "prefill-bucket-graph-capture",
                                "sdpa-layout-dispatch",
                            ]
                        }
                    }
                )
            )
            good = """---
recipe_outcomes: prefill-bucket-graph-capture=HELD;sdpa-layout-dispatch=DID_NOT_HOLD
---
"""
            ready, reason = worker_handoff.validate_recipe_outcomes(wt, good)
            self.assertTrue(ready, reason)

            missing = """---
recipe_outcomes: prefill-bucket-graph-capture=HELD
---
"""
            ready, reason = worker_handoff.validate_recipe_outcomes(wt, missing)
            self.assertFalse(ready)
            self.assertIn("sdpa-layout-dispatch", reason)

    def test_compiled_change_intent_accepts_null_only_before_v2(self):
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            contract = {
                "task_contract_version": 0,
                "mode": "legacy",
                "policy": {
                    "change_class": None,
                    "source_change_paths": [],
                },
            }
            path = wt / ".task-contract.json"
            path.write_text(json.dumps(contract))

            change_class, paths, error = handoff.compiled_change_intent(wt)

            self.assertEqual(change_class, "")
            self.assertEqual(paths, [])
            self.assertEqual(error, "")

            contract["task_contract_version"] = 1
            path.write_text(json.dumps(contract))
            change_class, paths, error = handoff.compiled_change_intent(wt)
            self.assertEqual((change_class, paths, error), ("", [], ""))

            contract["task_contract_version"] = 2
            path.write_text(json.dumps(contract))
            change_class, paths, error = handoff.compiled_change_intent(wt)
            self.assertEqual(change_class, "")
            self.assertEqual(paths, [])
            self.assertIn("invalid types", error)

    def test_worker_handoff_accepts_uncommitted_report_and_run_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            base, wt = self._repo(Path(td))
            (wt / "code.py").write_text("value = 2\n")
            subprocess.run(["git", "-C", str(wt), "add", "code.py"], check=True)
            subprocess.run(["git", "-C", str(wt), "commit", "-qm", "candidate"], check=True)
            (wt / "RESULT.md").write_text("report\nTASK-DONE sample\n")
            evidence = wt / "runs" / "sample" / "gate.log"
            evidence.parent.mkdir(parents=True)
            evidence.write_text("PASS\n")

            ready, reason = worker_handoff.validate(wt, "sample")

            self.assertTrue(ready, reason)
            head = subprocess.run(
                ["git", "-C", str(wt), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            clean, _ = handoff.artifact_boundary_clean(wt, base, head)
            self.assertTrue(clean)

    def test_worker_handoff_rejects_committed_run_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            _, wt = self._repo(Path(td))
            evidence = wt / "runs" / "sample" / "gate.log"
            evidence.parent.mkdir(parents=True)
            evidence.write_text("PASS\n")
            subprocess.run(
                ["git", "-C", str(wt), "add", "runs/sample/gate.log"], check=True
            )
            subprocess.run(
                ["git", "-C", str(wt), "commit", "-qm", "bad evidence"], check=True
            )
            (wt / "RESULT.md").write_text("TASK-DONE sample\n")

            ready, reason = worker_handoff.validate(wt, "sample")

            self.assertFalse(ready)
            self.assertIn("orchestrator-owned artifacts", reason)


class WorkerModelEffortResolveTests(unittest.TestCase):
    def test_defaults_are_codex_sol_xhigh(self):
        w, m, e = dispatch.resolve_worker_model_effort("codex", environ={})
        self.assertEqual((w, m, e), ("codex", "gpt-6.1-sol", "xhigh"))

    def test_claude_defaults(self):
        w, m, e = dispatch.resolve_worker_model_effort("claude", environ={})
        self.assertEqual((w, m, e), ("claude", "claude-opus-5-5[1m]", "xhigh"))

    def test_campaign_knobs_beat_ambient_enginetailor_model(self):
        env = {
            "ENGINETAILOR_MODEL": "gpt-stale",
            "ENGINETAILOR_REASONING_EFFORT": "low",
            "ENGINETAILOR_CAMPAIGN_WORKER_MODEL": "gpt-6.1-sol",
            "ENGINETAILOR_CAMPAIGN_WORKER_EFFORT": "xhigh",
        }
        w, m, e = dispatch.resolve_worker_model_effort("codex", environ=env)
        self.assertEqual((w, m, e), ("codex", "gpt-6.1-sol", "xhigh"))

    def test_explicit_args_win(self):
        env = {
            "ENGINETAILOR_CAMPAIGN_WORKER_MODEL": "gpt-6.1-sol",
            "ENGINETAILOR_CAMPAIGN_WORKER_EFFORT": "xhigh",
        }
        w, m, e = dispatch.resolve_worker_model_effort(
            "claude", model="claude-opus-5-5[1m]", effort="xhigh", environ=env
        )
        self.assertEqual((w, m, e), ("claude", "claude-opus-5-5[1m]", "xhigh"))

    def test_cli_dispatch_parser_defaults_codex(self):
        from orchestrate.campaign import cli

        args = cli.build_parser().parse_args(
            ["dispatch", "--name", "x", "--slug", "y", "--dry-run"]
        )
        self.assertEqual(dispatch.resolve_worker_model_effort(args.worker, environ={})[0], "codex")

    def test_cli_dispatch_many_collects_repeated_slugs(self):
        from orchestrate.campaign import cli

        args = cli.build_parser().parse_args(
            [
                "dispatch-many",
                "--name",
                "x",
                "--slug",
                "first",
                "--slug",
                "second",
                "--dry-run",
            ]
        )
        self.assertEqual(args.slug, ["first", "second"])
        self.assertEqual(dispatch.resolve_worker_model_effort(args.worker, environ={})[0], "codex")


class WorkerTimeoutInitTests(unittest.TestCase):
    def test_cli_timeout_reaches_saved_campaign_budget(self):
        from orchestrate.campaign import cli
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            obj, floor, cdir = root / "objective.md", root / "floor.md", root / "campaign"
            obj.write_text("fixed target")
            floor.write_text("fixed floor")
            cdir.mkdir()
            args = cli.build_parser().parse_args([
                "init", "--name", "bounded-worker", "--objective", str(obj),
                "--floor", str(floor), "--lifecycle-policy", "legacy-main",
                "--ecosystem-policy", "optional", "--worker-timeout-hours", "0.75",
            ])
            with (mock.patch.object(cli._state, "exists", return_value=False),
                  mock.patch.object(cli._state, "campaign_dir", return_value=cdir),
                  mock.patch.object(cli._state, "save") as save,
                  mock.patch.object(cli._direction_inventory, "sync", return_value={"total": 0, "snapshot_sha256": "a" * 64}),
                  contextlib.redirect_stdout(__import__("io").StringIO())):
                self.assertEqual(cli.cmd_init(args), 0)
                self.assertEqual(save.call_args.args[0].budget["worker_timeout_hours"], 0.75)

    def test_cli_rejects_unbounded_or_nonpositive_timeout(self):
        from orchestrate.campaign import cli
        for raw in ("0", "-1", "inf", "nan"):
            with self.subTest(raw=raw), contextlib.redirect_stderr(__import__("io").StringIO()):
                with self.assertRaises(SystemExit):
                    cli.build_parser().parse_args([
                        "init", "--name", "bounded-worker", "--objective", "objective.md",
                        "--worker-timeout-hours", raw,
                    ])


class OwnerReopenTests(unittest.TestCase):
    def test_reopens_quiescent_escalation_after_owner_correction(self):
        from orchestrate.campaign import cli

        st = state.CampaignState("campaign")
        st.status = "escalated"
        st.counters.update(
            dispatched=5,
            wins=2,
            enables=0,
            stops=3,
            consecutive_stops=2,
        )
        args = cli.build_parser().parse_args(
            [
                "owner-reopen",
                "--name",
                "campaign",
                "--reason",
                "an archive retry counted the same verified stop twice",
                "--wins",
                "2",
                "--enables",
                "0",
                "--stops",
                "2",
                "--consecutive-stops",
                "1",
            ]
        )
        with (
            mock.patch.object(
                cli._state,
                "campaign_lock",
                return_value=contextlib.nullcontext(),
            ),
            mock.patch.object(cli._state, "load", return_value=st),
            mock.patch.object(cli._state, "save") as save,
            mock.patch.object(cli._events, "append") as append,
            mock.patch.object(cli._notify, "notify_event") as notify_event,
        ):
            self.assertEqual(cli.cmd_owner_reopen(args), 0)

        self.assertEqual(st.status, "running")
        self.assertEqual(st.counters["wins"], 2)
        self.assertEqual(st.counters["stops"], 2)
        self.assertEqual(st.counters["consecutive_stops"], 1)
        save.assert_called_once_with(st)
        event = append.call_args.args[1]
        self.assertEqual(event["type"], "owner_reopen")
        self.assertIn("archive retry", event["summary"])
        notify_event.assert_called_once_with("campaign", event)

    def test_reopens_quiescent_done_campaign_with_audit_event(self):
        from orchestrate.campaign import cli

        st = state.CampaignState("campaign")
        st.status = "done"
        st.counters.update(
            dispatched=5,
            wins=0,
            enables=2,
            stops=1,
            consecutive_stops=3,
        )
        args = cli.build_parser().parse_args(
            [
                "owner-reopen",
                "--name",
                "campaign",
                "--reason",
                "two verifier infrastructure failures were miscounted",
                "--enables",
                "0",
                "--stops",
                "1",
                "--consecutive-stops",
                "1",
            ]
        )
        with (
            mock.patch.object(
                cli._state,
                "campaign_lock",
                return_value=contextlib.nullcontext(),
            ),
            mock.patch.object(cli._state, "load", return_value=st),
            mock.patch.object(cli._state, "save") as save,
            mock.patch.object(cli._events, "append") as append,
            mock.patch.object(cli._notify, "notify_event") as notify_event,
        ):
            self.assertEqual(cli.cmd_owner_reopen(args), 0)

        self.assertEqual(st.status, "running")
        self.assertEqual(st.counters["enables"], 0)
        self.assertEqual(st.counters["stops"], 1)
        self.assertEqual(st.counters["consecutive_stops"], 1)
        save.assert_called_once_with(st)
        event = append.call_args.args[1]
        self.assertEqual(event["type"], "owner_reopen")
        self.assertIn("verifier infrastructure failures", event["summary"])
        notify_event.assert_called_once_with("campaign", event)

    def test_rejects_correction_that_would_immediately_stop_again(self):
        from orchestrate.campaign import cli

        st = state.CampaignState("campaign")
        st.status = "done"
        st.counters.update(dispatched=5, consecutive_stops=3)
        args = cli.build_parser().parse_args(
            [
                "owner-reopen",
                "--name",
                "campaign",
                "--reason",
                "bad correction",
                "--consecutive-stops",
                "3",
            ]
        )
        with (
            mock.patch.object(
                cli._state,
                "campaign_lock",
                return_value=contextlib.nullcontext(),
            ),
            mock.patch.object(cli._state, "load", return_value=st),
            mock.patch.object(cli._state, "save") as save,
        ):
            self.assertEqual(cli.cmd_owner_reopen(args), 1)

        self.assertEqual(st.status, "done")
        save.assert_not_called()


class DispatchManyTests(unittest.TestCase):
    def test_launches_prepared_workers_concurrently(self):
        prepared = [
            {"slug": "first", "name": "campaign"},
            {"slug": "second", "name": "campaign"},
        ]
        rendezvous = threading.Barrier(2)

        def launch(plan):
            rendezvous.wait(timeout=2)
            return {"slug": plan["slug"], "dry_run": False}

        with (
            mock.patch.object(dispatch, "_prepare_dispatches", return_value=prepared),
            mock.patch.object(dispatch, "_launch_prepared", side_effect=launch),
        ):
            result = dispatch.dispatch_many(
                "campaign",
                [{"slug": "first"}, {"slug": "second"}],
            )

        self.assertEqual(
            [item["slug"] for item in result["launched"]],
            ["first", "second"],
        )
        self.assertEqual(result["failed"], [])

    def test_rejects_batch_that_cannot_fit_parallel_budget(self):
        st = state.CampaignState("campaign")
        st.budget["max_parallel_workers"] = 1

        with (
            mock.patch.object(dispatch._state, "campaign_lock", return_value=mock.MagicMock(
                __enter__=mock.Mock(return_value=None),
                __exit__=mock.Mock(return_value=False),
            )),
            mock.patch.object(dispatch._state, "load", return_value=st),
            mock.patch.object(dispatch.gpu, "lease") as lease,
        ):
            with self.assertRaisesRegex(RuntimeError, "worker slots exhausted"):
                dispatch._prepare_dispatches(
                    "campaign",
                    [{"slug": "first"}, {"slug": "second"}],
                    worker="codex",
                    model=None,
                    effort=None,
                    dry_run=False,
                )

        lease.assert_not_called()


if __name__ == "__main__":
    unittest.main()
