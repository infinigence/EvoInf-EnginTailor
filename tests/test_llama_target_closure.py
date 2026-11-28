"""Actual clean-process import obstruction, beyond grepping source imports."""

import subprocess
import sys


def test_standalone_does_not_import_legacy_models_or_control_services():
    script = r"""
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('enginetailor.models.qwen3', 'enginetailor.models.llama.model',
            'enginetailor.models.llama.target_adapter', 'enginetailor.engine_plan',
            'enginetailor.serve', 'enginetailor.runtime',
            'enginetailor.artifacts', 'orchestrate')):
            raise AssertionError('forbidden runtime import: '+fullname)
sys.meta_path.insert(0,Block())
from enginetailor.models.llama.sm103_bf16_b1 import LlamaB1, Binding, PreparedWeights
from enginetailor.models.llama.sm103_bf16_b1.run import main
try:
    main(['--help'])
except SystemExit as e:
    assert e.code == 0
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_clean_snapshot_to_generation_closure(tmp_path):
    import json

    from safetensors.torch import save_file
    from test_llama_target import tiny

    cfg, weights = tiny()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    save_file(weights, str(tmp_path / "model.safetensors"))
    script = r"""
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('enginetailor.models.qwen3', 'enginetailor.models.llama.model',
            'enginetailor.models.llama.target_adapter', 'enginetailor.engine_plan',
            'enginetailor.serve', 'enginetailor.runtime',
            'enginetailor.artifacts', 'orchestrate')):
            raise AssertionError('forbidden runtime import: '+fullname)
sys.meta_path.insert(0,Block())
import torch
from enginetailor.models.llama.sm103_bf16_b1 import LlamaB1, Binding, generate
engine=LlamaB1.load(sys.argv[1],binding=Binding(),device='cpu')
out=generate(engine,torch.tensor([1,2,3]),max_new_tokens=3)
assert len(out.token_ids)==3 and out.committed_tokens==5
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_root_public_plan_api_is_lazy_and_preserved():
    script = r"""
import sys
import enginetailor
assert 'enginetailor.engine_plan' not in sys.modules
from enginetailor import TargetSpec, PlanError
from enginetailor.engine_plan import TargetSpec as actual, PlanError as error
assert TargetSpec is actual and PlanError is error
assert all(name in dir(enginetailor) for name in enginetailor.__all__)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys;sys.path.insert(0,sys.argv[1]);" + script,
            str(__import__("pathlib").Path(__file__).resolve().parents[1]),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_existing_export_profiles_include_the_new_runtime_closure():
    from orchestrate.exporter.profiles import profile, profile_for_source

    for name in ("qwen3", "qwen3-bf16-c16", "llama"):
        selected = profile(name)
        assert "enginetailor/checkpoint.py" in selected.source_files
        assert "enginetailor/backends/decode_graph.py" in selected.source_files
    current = profile("llama")
    assert "enginetailor/models/llama/target_adapter.py" in current.source_files
    assert "enginetailor/models/llama/sm103_bf16_b1/engine.py" in current.source_files
    # The historical source layout predates the extraction. New layouts may
    # not omit a broken target submodule just because that file is absent.
    added = {
        "enginetailor/checkpoint.py",
        "enginetailor/backends/decode_graph.py",
        "enginetailor/models/llama/target_adapter.py",
    }

    def historical_exists(path):
        return path not in added and not path.startswith(
            "enginetailor/models/llama/sm103_bf16_b1/"
        )

    for version in (1, 2, 3):
        historical = profile_for_source(
            "llama", schema_version=version, source_exists=historical_exists
        )
        assert not added.intersection(historical.source_files)
        assert not any(
            p.startswith("enginetailor/models/llama/sm103_bf16_b1/")
            for p in historical.source_files
        )
        incomplete = profile_for_source(
            "llama",
            schema_version=version,
            source_exists=lambda p: p != "enginetailor/models/llama/sm103_bf16_b1/engine.py",
        )
        assert "enginetailor/models/llama/sm103_bf16_b1/engine.py" in incomplete.source_files
