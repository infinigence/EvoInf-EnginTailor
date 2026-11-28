"""Canonical modules, selectors and acceptance paths form one working system."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from orchestrate.gate_registry import GATES, capability, validate_invocation

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=90)


@pytest.mark.parametrize("name", ["kv_cache", "engine_plan", "ops.registry",
                                  "models.llama.model", "models.llama.sm103_bf16_b1"])
def test_modules_are_actual_canonical_source(name):
    module = importlib.import_module("enginetailor." + name)
    assert module.__name__ == "enginetailor." + name
    assert Path(module.__file__).is_relative_to(ROOT / "enginetailor")


def test_cli_and_direct_module_execute_same_complete_workload(tmp_path):
    outputs = []
    for prefix in (("-m", "enginetailor", "substrate"),
                   ("-m", "enginetailor.substrate")):
        output = tmp_path / f"{len(outputs)}.json"
        result = run(*prefix, "--steps", "8", "--output", str(output))
        assert result.returncode == 0, result.stderr
        assert "SUBSTRATE CHECK PASS" in result.stdout
        outputs.append(json.loads(output.read_text())["check"])
    assert outputs[0] == outputs[1]


def test_runtime_options_consume_canonical_environment():
    from enginetailor.engine_plan import RuntimeOptions, RUNTIME_OPTION_NAMES
    assert all(name.startswith("ENGINETAILOR_") for name in RUNTIME_OPTION_NAMES)
    options = RuntimeOptions.from_environment({"ENGINETAILOR_PREFILL_GEMM": "fp8"})
    assert options.to_dict()["ENGINETAILOR_PREFILL_GEMM"] == "fp8"


def test_registered_gates_use_canonical_sources_and_keep_flag_rules():
    assert all(module.startswith("enginetailor.") for module in GATES)
    # The minimal base intentionally projects only the worked Llama family.
    module = "enginetailor.models.llama.gate"
    assert (ROOT / (module.replace(".", "/") + ".py")).is_file()
    validate_invocation(module, ["python", "-m", module], precision="bf16", fp8_baseline_attr="")
    with pytest.raises(ValueError):
        validate_invocation(module, ["python", "-m", module, "--strict"],
                            precision="bf16", fp8_baseline_attr="")
    with pytest.raises(ValueError, match="unregistered"):
        capability("enginetailor.models.unreviewed.gate")


def test_campaign_help_reaches_real_cli():
    result = run("-m", "enginetailor", "campaign", "init", "--help")
    assert result.returncode == 0, result.stderr
    assert "--substrate-ref" in result.stdout
    assert "--target-id" in result.stdout
