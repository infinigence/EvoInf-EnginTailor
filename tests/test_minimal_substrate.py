"""Prove the substrate executes a full model path without unrelated lanes."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from enginetailor import checkpoint
from enginetailor.substrate import check, fixture, main, measure


def test_complete_workload_and_five_sample_measurement():
    cfg, weights = fixture()
    prompt = torch.tensor([1, 2, 3, 4])
    result = check(cfg, weights, prompt, 8)
    assert result["teacher_forced"] == {"agree": 8, "total": 8}
    assert result["negative_control_agree"] == 0
    assert result["committed_tokens"] == 11
    assert len(result["generation"]) == 8
    result = measure(cfg, weights, prompt, 8)
    assert len(result["request_ms"]) == len(result["decode_ms_per_token"]) == 5
    assert all(t > 0 for t in result["request_ms"])


def test_check_convicts_corrupted_candidate(monkeypatch):
    from enginetailor.models.llama.sm103_bf16_b1 import LlamaB1
    original = LlamaB1.prefill

    def corrupt(self, *args, **kwargs):
        return original(self, *args, **kwargs).roll(1, dims=-1)

    monkeypatch.setattr(LlamaB1, "prefill", corrupt)
    cfg, weights = fixture()
    with pytest.raises(AssertionError):
        check(cfg, weights, torch.tensor([1, 2, 3, 4]), 8)


def test_snapshot_load_generate_measure_does_not_mutate_checkpoint(tmp_path):
    cfg, weights = fixture()
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(cfg))
    save_file(weights, root / "model.safetensors")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
    manifest = tmp_path / "sha256.json"
    manifest.write_text(json.dumps(hashes))
    output = tmp_path / "measurement.json"
    assert main(["--snapshot", str(root), "--sha256-manifest", str(manifest),
                 "--steps", "8", "--output", str(output)]) == 0
    result = json.loads(output.read_text())
    assert result["synthetic_weights"] is False
    assert result["check"]["teacher_forced"]["agree"] == 8
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()} == hashes
    (root / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        main(["--snapshot", str(root), "--sha256-manifest", str(manifest)])


def test_llama_judges_load_the_exact_shared_reader():
    from enginetailor.models.llama import bench, gate, gate_hf
    for module in (bench, gate, gate_hf):
        assert module.load_hf is checkpoint.load_safetensors_checkpoint
        assert module.find_model_dir is checkpoint.find_model_dir


def test_complete_example_in_clean_process_blocks_other_models_and_http():
    root = Path(__file__).resolve().parents[1]
    script = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('flashinfer', 'deep_gemm')):
            raise ModuleNotFoundError(fullname)
        if fullname.startswith(('enginetailor.models.qwen', 'enginetailor.models.mlx',
                                'enginetailor.runtime', 'enginetailor.artifacts', 'enginetailor.control_plane',
                                'fastapi', 'mlx')):
            raise RuntimeError('forbidden substrate dependency: ' + fullname)
sys.meta_path.insert(0, Block())
from enginetailor.substrate import main
raise SystemExit(main(['--steps', '8']))
"""
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    result = subprocess.run([sys.executable, "-c", script], cwd=root, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "SUBSTRATE CHECK PASS" in result.stdout


def test_projected_inventory_has_one_model_and_no_platform_or_native_assets():
    root = Path(__file__).resolve().parents[1]
    paths = {s for s in (root / "base-manifest.paths").read_text().splitlines()
             if s and not s.startswith("#")}
    families = {p.split("/")[2] for p in paths
                if p.startswith("enginetailor/models/") and p.endswith(".py")
                and len(p.split("/")) > 3}
    assert families == {"llama"}
    assert not any(p.startswith(("native/", "enginetailor/runtime/", "enginetailor/artifacts/",
                                 "enginetailor/control_plane/", "runs/", "vendor/")) for p in paths)
    assert {"enginetailor/substrate.py", "orchestrate/campaign/loop_start.sh",
            "orchestrate/verify.sh", "orchestrate/guard.py", "recipes/INDEX.md"} <= paths


def test_core_cli_lists_only_shipped_commands(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for name in (root / "base-manifest.paths").read_text().splitlines():
        if name.endswith(".py") and name.startswith(("enginetailor/", "orchestrate/")):
            destination = tmp_path / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((root / name).read_bytes())
    cli = [sys.executable, "-E", "-m", "enginetailor"]
    help_text = subprocess.check_output([*cli, "--help"], cwd=tmp_path, text=True)
    commands = next(line for line in help_text.splitlines() if line.startswith("commands: "))
    assert set(commands.removeprefix("commands: ").split(", ")) == {
        "smoke", "substrate", "bringup", "campaign", "reproduce",
    }
    for command in ("run", "export", "headroom", "serve", "experiment"):
        result = subprocess.run([*cli, command, "--help"], cwd=tmp_path, capture_output=True, text=True)
        assert result.returncode != 0
        assert "full EngineTailor checkout" in result.stderr
        assert "Traceback" not in result.stderr
