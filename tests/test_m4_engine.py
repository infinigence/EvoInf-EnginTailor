"""CPU extraction and lifecycle checks; real-weight parity is qualified separately."""
from __future__ import annotations

import ast
import copy
import inspect
import subprocess
import sys
import textwrap
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from enginetailor.models.mlx.m4 import engine, kernels


ROOT = Path(__file__).resolve().parents[1]
MLX = ROOT / "enginetailor/models/mlx"
RUNNER_SYMBOLS = (
    "_oracle_ordered_rmsnorm", "_oracle_ordered_rope", "_cached_weight_rmsnorm",
    "_cached_table_rope", "_compiled_rmsnorm_body", "_compiled_rope_body",
    "_compiled_weight_rmsnorm", "_compiled_table_rope", "_assert_bits_equal",
    "_assert_order_preserving",
)
FUSION_SYMBOLS = (
    "_norm_instances", "_rope_instances", "_decoder_block_body",
    "_decoder_block_call", "install",
)


class _NormalizeExtraction(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        if (node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)):
            node.body.pop(0)
        return node

    def visit_ImportFrom(self, node):
        # Only these helper references move into their consumer's own module.
        if node.module == "enginetailor.models.mlx.runner":
            assert {a.name for a in node.names} <= {
                "_cached_table_rope", "_assert_order_preserving",
                "_compiled_table_rope", "_compiled_weight_rmsnorm",
            }
            return None
        return node


def _normalized(node):
    return ast.dump(_NormalizeExtraction().visit(copy.deepcopy(node)))


def _function(path, name):
    return next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == name)


@pytest.mark.parametrize("name", RUNNER_SYMBOLS)
def test_selected_seams_keep_exact_arithmetic_ast(name):
    assert _normalized(_function(MLX / "runner.py", name)) == _normalized(
        _function(MLX / "m4/kernels.py", name))


@pytest.mark.parametrize("name", FUSION_SYMBOLS)
def test_decoder_and_install_keep_exact_computation_ast(name):
    assert _normalized(_function(MLX / "candidate_fusion.py", name)) == _normalized(
        _function(MLX / "m4/kernels.py", name))


@pytest.mark.parametrize("name", (
    "install_private_call", "_cleanup_external_candidate",
    "memory_stats", "reset_peak_memory", "_restore_variant_classes", "close",
))
def test_lifecycle_methods_keep_exact_ast(name):
    original = next(n for n in ast.parse((MLX / "runner.py").read_text()).body
                    if isinstance(n, ast.ClassDef) and n.name == "MlxRunner")
    original = next(n for n in original.body if isinstance(n, ast.FunctionDef)
                    and n.name == name)
    moved = ast.parse(textwrap.dedent(inspect.getsource(getattr(engine.MlxRunner, name)))).body[0]
    assert _normalized(original) == _normalized(moved)


def test_import_does_not_load_frameworks_or_research_modules():
    code = """
import sys
import enginetailor.models.mlx.m4.engine
for name in sys.modules:
    assert not name.startswith(('mlx.', 'mlx_lm.', 'torch'))
    assert name not in ('enginetailor.models.mlx.runner', 'enginetailor.models.mlx.variants')
    assert not name.startswith('enginetailor.models.mlx.candidate_')
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


@pytest.mark.parametrize("variant", ["public-baseline", "metal-qk-norm-rope", "w8", "unknown"])
def test_rejects_unsupported_selection_before_optional_imports(variant):
    with pytest.raises(ValueError, match="unsupported M4 selection"):
        engine.MlxRunner(None, variant=variant)


def test_rejects_other_checkpoint_before_optional_imports():
    for repo, revision in [("other", engine.DEFAULT_REVISION), (engine.DEFAULT_MODEL, "other")]:
        with pytest.raises(ValueError, match="pinned Qwen3"):
            engine.MlxRunner(SimpleNamespace(repo=repo, revision=revision))


class Component:
    def __call__(self, *args, **kwargs):
        return "original"


def _model():
    return SimpleNamespace(model=SimpleNamespace(norm=Component()), layers=[
        SimpleNamespace(input_layernorm=Component(), post_attention_layernorm=Component(),
                        self_attn=SimpleNamespace(q_norm=Component(), k_norm=Component(),
                                                  rope=Component()))
    ])


def _bare_runner(variant="fusion"):
    runner = engine.MlxRunner.__new__(engine.MlxRunner)
    runner.variant = variant
    runner.model = _model()
    runner._instance_class_restores = []
    runner._external_candidate_cleanup = None
    runner.mx = SimpleNamespace(synchronize=lambda: None, clear_cache=lambda: None)
    return runner


def test_public_seams_have_instance_ownership_and_reverse_restoration():
    first, second = _bare_runner("public"), _bare_runner("public")
    first._install_variant()
    first_norms = kernels._norm_instances(first.model)
    first_ropes = kernels._rope_instances(first.model)
    assert all(type(x).__call__ is kernels._oracle_ordered_rmsnorm for x in first_norms)
    assert all(type(x).__call__ is kernels._oracle_ordered_rope for x in first_ropes)
    assert all(type(x) is Component for x in kernels._norm_instances(second.model))
    second._install_variant()
    first.close()
    assert all(type(x) is Component for x in first_norms + first_ropes)
    assert all(type(x) is not Component for x in kernels._norm_instances(second.model))
    second.close()


def test_compiled_install_sees_public_seams_and_cleanup_precedes_restoration(monkeypatch):
    runner = _bare_runner()
    norm = runner.model.model.norm
    events = []

    def install(r):
        assert type(norm).__call__ is kernels._oracle_ordered_rmsnorm
        r.install_private_call(norm, lambda self, x: "compiled", "fusion_norm")
        def cleanup():
            events.append(norm(None))
        return cleanup

    monkeypatch.setattr(kernels, "install", install)
    runner._install_variant()
    assert norm(None) == "compiled"
    runner.close()
    assert events == ["compiled"]
    assert type(norm) is Component
    assert runner.model is None


def test_failed_install_restores_all_already_patched_instances(monkeypatch):
    runner = _bare_runner()
    norms = kernels._norm_instances(runner.model)
    ropes = kernels._rope_instances(runner.model)

    def fail(r):
        r.install_private_call(norms[0], lambda self, x: x, "partial")
        raise RuntimeError("installation failed")

    monkeypatch.setattr(kernels, "install", fail)
    with pytest.raises(RuntimeError, match="installation failed"):
        runner._install_variant()
    assert all(type(x) is Component for x in norms + ropes)
    assert runner._instance_class_restores == []


def test_cleanup_error_still_restores_instances_and_releases_model():
    runner = _bare_runner("public")
    norms = kernels._norm_instances(runner.model)
    runner._install_variant()
    def fail():
        raise RuntimeError("cleanup failed")
    runner._external_candidate_cleanup = fail
    with pytest.raises(RuntimeError, match="cleanup failed"):
        runner.close()
    assert runner.model is None
    assert all(type(x) is Component for x in norms)


def test_request_caches_are_independent_native_objects():
    runner = _bare_runner()
    runner._make_prompt_cache = lambda model: [SimpleNamespace(state=[], offset=0)]
    first, second = runner.new_session(), runner.new_session()
    first.cache[0].offset = 7
    first.tokens_seen = 7
    assert first.runner is second.runner is runner
    assert first.cache is not second.cache
    assert second.cache[0].offset == second.tokens_seen == 0


def test_loader_preserves_evaluation_before_install(monkeypatch):
    events = []
    core, mlx, mlx_lm, cache = [ModuleType(n) for n in ("mlx.core", "mlx", "mlx_lm", "mlx_lm.models.cache")]
    core.eval = lambda values: events.append("eval")
    core.synchronize = lambda: events.append("sync")
    core.clear_cache = lambda: events.append("clear")
    mlx.core = core
    model = _model()
    model.parameters = lambda: {"weight": object()}
    def load(path, **kwargs):
        assert path == "/pinned/model"
        assert kwargs == {"lazy": False, "return_config": True}
        events.append("load")
        return model, object(), {"model_type": "qwen3"}
    mlx_lm.load = load
    cache.make_prompt_cache = lambda model: []
    for module in (core, mlx, mlx_lm, cache):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(engine, "mlx_parameter_dtype_summary", lambda m: {"bfloat16": 1})
    monkeypatch.setattr(engine.MlxRunner, "_install_variant", lambda r: events.append("install"))
    runner = engine.MlxRunner(SimpleNamespace(repo=engine.DEFAULT_MODEL,
                             revision=engine.DEFAULT_REVISION, path=Path("/pinned/model")))
    assert events == ["load", "eval", "sync", "install"]
    assert runner.variant == "fusion"
    assert runner.model is model
    runner.close()
