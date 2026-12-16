"""Standalone extraction must preserve the trusted measurement protocol."""
import ast
import inspect
from pathlib import Path

import pytest

from enginetailor.models.mlx import gate_questions, gate_m4, runner, runtime
from enginetailor.models.mlx.m4 import support, runtime as m4_runtime
from orchestrate.change_policy import is_whole_file_protected
from orchestrate.gate_registry import validate_invocation


def syntax(obj):
    return ast.dump(ast.parse(inspect.getsource(obj)), include_attributes=False)


@pytest.mark.parametrize("name", [
    "_encode", "build_prompt_ids", "build_no_think_chat_ids", "workload_from_args",
    "teacher_forced_predictions", "agreement", "greedy_tokens", "_decode_sample",
    "benchmark_decode", "package_versions",
])
def test_protocol_function_is_unchanged(name):
    assert syntax(getattr(support, name)) == syntax(getattr(runner, name))


def test_session_only_loses_unused_profile_method():
    original = ast.parse(inspect.getsource(runtime.MlxSession)).body[0]
    original.body = [node for node in original.body
                     if getattr(node, "name", None) != "profile_decode_top1"]
    actual = ast.parse(inspect.getsource(m4_runtime.MlxSession)).body[0]
    assert ast.dump(actual) == ast.dump(original)


def test_reference_generation_is_unchanged():
    from enginetailor.models.qwen3.reference_generation import reference_answer as old
    from enginetailor.models.mlx.m4.reference import reference_answer as new
    assert syntax(old) == syntax(new)


def test_gate_only_changes_reference_and_runner_imports_and_supported_selections():
    old = ast.parse(inspect.getsource(gate_questions))
    new = ast.parse(inspect.getsource(gate_m4))
    class Normalize(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            return None
        def visit_Assign(self, node):
            if any(isinstance(n, ast.Name) and n.id == "CANDIDATE_VARIANTS" for n in node.targets):
                return None
            return self.generic_visit(node)
    assert ast.dump(Normalize().visit(new)) == ast.dump(Normalize().visit(old))


def test_new_reference_and_protocol_are_guarded():
    for path in ("m4/reference.py", "m4/support.py", "m4/runtime.py", "gate_m4.py", "bench_m4.py"):
        assert is_whole_file_protected("enginetailor/models/mlx/" + path)
    module = "enginetailor.models.mlx.gate_m4"
    validate_invocation(module, ["python", "-m", module, "--candidate-variant=fusion"],
                        precision="bf16", fp8_baseline_attr="")
    with pytest.raises(ValueError):
        validate_invocation(module, ["python", "-m", module, "--candidate-variant=compile-seams"],
                            precision="bf16", fp8_baseline_attr="")


def test_m4_semantics_uses_explicit_standalone_engine(monkeypatch):
    from orchestrate import semantic_compare as sc
    for key in ("RUNTIME", "MODEL", "REVISION", "SUITE"):
        monkeypatch.setattr(sc, key, getattr(sc, key))
    sc.configure_target("mlx-m4", None)
    assert sc.MODEL == "Qwen/Qwen3-0.6B"
    assert sc.RUNTIME == "mlx-m4"
    sc.configure_target("qwen3-cuda", Path(__file__))
    sc.configure_target("mlx-m4", None)
    assert sc.REVISION == support.DEFAULT_REVISION


@pytest.mark.parametrize("peak", [None, 2**30])
def test_standalone_benchmark_reports_match_research_runner(peak, tmp_path, capsys):
    from types import SimpleNamespace
    from enginetailor.models.mlx import bench, bench_m4
    from enginetailor.models.mlx.contracts import BenchmarkResult, MlxWorkload

    workload = MlxWorkload()
    snapshot = SimpleNamespace(repo=workload.model, revision=workload.revision,
                               path=tmp_path, size_bytes=1024, manifest_sha256="a" * 64)
    result = BenchmarkResult((9, 10, 11, 12, 10), 10, 100, peak, workload.steps - 1)
    manifest = {"mlx_variant": "fusion", "model": {"safetensors_weight_dtypes": {"BF16": 1}}}

    def report(module):
        module.validate_benchmark_result(result)
        module._print_report(workload=workload, snapshot=snapshot, result=result, manifest=manifest)
        return capsys.readouterr().out

    expected = report(bench)
    assert "BENCHMARK_JSON " in expected
    assert report(bench_m4) == expected
