"""The new quantized gate cannot weaken other authorities or source guards."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from orchestrate import acceptance_runner
from orchestrate.change_policy import is_whole_file_protected
from orchestrate.gate_registry import GATES, capability, validate_invocation
from orchestrate.task_contract import compile_task_contract

MODULE = "enginetailor.models.clef_flash.gate"


class ClefRegistrationTests(unittest.TestCase):
    def test_clef_gate_timeouts(self):
        # main names the field default_timeout_seconds (the lane's timeout_seconds); other gates keep theirs.
        self.assertEqual(GATES[MODULE].default_timeout_seconds, 5400)
        for name in ("enginetailor.models.clef_flash.explore_gate", "enginetailor.models.clef_flash.reassess_gate"):
            self.assertEqual(GATES[name].default_timeout_seconds, 1800)
        self.assertEqual(GATES["enginetailor.models.llama.gate"].default_timeout_seconds, 3600)

    def test_explicit_same_quant_format_only(self):
        validate_invocation(MODULE, ["python", "-m", MODULE], precision="mlx_affine_q4_g64", fp8_baseline_attr="")
        for precision in ("bf16", "fp8", "q4_k_m"):
            with self.assertRaises(ValueError):
                validate_invocation(MODULE, ["python", "-m", MODULE], precision=precision, fp8_baseline_attr="")
        for flag in ("--collector", "--skip-live", "--negative-control", "--measure"):
            with self.assertRaises(ValueError):
                validate_invocation(MODULE, ["python", "-m", MODULE, flag], precision="mlx_affine_q4_g64", fp8_baseline_attr="")

    def test_reference_protocol_and_fixtures_are_protected(self):
        for name in ("reference.py", "contract.py", "protocol_contract.py", "snapshot_contract.py", "review.py", "gate.py", "bench.py", "loader.py", "run.py", "smoke.py", "__init__.py", "LICENSE", "chip.py"):
            self.assertTrue(is_whole_file_protected("enginetailor/models/clef_flash/" + name), name)
        self.assertTrue(is_whole_file_protected("targets/clef-flash9b-4bit-m1pro-text-b1-4k/evaluation/local-dev.requests.jsonl"))
        self.assertTrue(is_whole_file_protected("mlx_vlm/models/qwen3_5/language.py"))
        for name in ("engine.py", "m1pro_mlp_frontier.py", "m4_mlp_frontier.py"):
            self.assertFalse(is_whole_file_protected("enginetailor/models/clef_flash/" + name), name)

    def test_runner_uses_registered_timeout_without_changing_explicit_overrides(self):
        for module, expected in ((MODULE, 5400), ("enginetailor.models.llama.gate", 3600)):
            config = {"gate_module": module, "mode": "v2"}
            with patch.object(acceptance_runner, "command", return_value=(["python", "-m", module], {}, config)), patch.object(acceptance_runner, "_run_captured", return_value=(0, "GATE PASS\n")) as run:
                self.assertEqual(acceptance_runner.execute(Path("."), environ={}), 0)
                self.assertEqual(run.call_args.kwargs["timeout_seconds"], expected)
                acceptance_runner.execute(Path("."), environ={}, timeout_seconds=12)
                self.assertEqual(run.call_args.kwargs["timeout_seconds"], 12)

    def test_strict_v2_compiles_the_real_precision_and_direct_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lane = root / "enginetailor/models/clef_flash"
            lane.mkdir(parents=True)
            (lane / "gate.py").write_text("")
            (lane / "smoke.py").write_text("")
            task = root / "TASK.md"
            task.write_text('''---
task_contract_version: 2
change_class: candidate
source_change_paths: enginetailor/models/clef_flash/engine.py
integration_policy: automated
model: mlx-community/clef-flash-4bit
hardware: Apple M1 Pro
workload: text-only typed decisions; B1; max_total_input4096; truncate=False
primary_metric: equal_stratum_geomean_request_ms
metric_direction: lower
benchmark_command: "python -m enginetailor.models.clef_flash.bench --baseline-commit aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa --output evidence"
benchmark_repeats: 5
win_bar: "stable paired positive gain exceeding fixed A/A noise anchor"
headroom_citation: campaign/profile.json
budget_limit: "90min / 1 candidate"
gate_module: enginetailor.models.clef_flash.gate
gate_command: "python -m enginetailor.models.clef_flash.gate"
precision: mlx_affine_q4_g64
---
''')
            result = compile_task_contract(task, strict=True, repo_root=root)
            self.assertEqual(result["acceptance"]["precision"], "mlx_affine_q4_g64")
            self.assertEqual(result["acceptance"]["precision_policy"], "same_quant")
            self.assertEqual(result["acceptance"]["argv"], ["python", "-m", MODULE])


if __name__ == "__main__":
    unittest.main()
