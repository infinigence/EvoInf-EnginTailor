"""CPU contract checks against the unchanged Qwen/Llama checkpoint reader."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from enginetailor.checkpoint import find_model_dir, load_safetensors_checkpoint

_source = (
    Path(__file__).parent / "fixtures" / "checkpoint_pre_refactor.py"
).read_text()
_legacy = types.ModuleType("legacy_checkpoint_reader")
exec(compile(_source, "legacy_checkpoint_reader.py", "exec"), _legacy.__dict__)
legacy_find = _legacy.find_model_dir
legacy_load = _legacy.load_qwen3


class CheckpointIO(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def snapshot(self, name="snapshot", *, tied=True, explicit_head=False):
        root = self.root / name
        root.mkdir(parents=True)
        config = {"tie_word_embeddings": tied, "hidden_size": 4}
        (root / "config.json").write_text(json.dumps(config))
        embed = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 7
        save_file({"model.embed_tokens.weight": embed}, root / "part-1.safetensors")
        other = {"model.norm.weight": torch.ones(4)}
        if explicit_head:
            other["lm_head.weight"] = embed + 2
        save_file(other, root / "part-2.safetensors")
        return root

    def test_loader_matches_legacy_dtype_values_and_aliasing(self):
        for tied, explicit in [(True, False), (True, True), (False, False)]:
            with self.subTest(tied=tied, explicit_head=explicit):
                root = self.snapshot(
                    f"case-{tied}-{explicit}", tied=tied, explicit_head=explicit
                )
                for dtype in [torch.bfloat16, torch.float32]:
                    old_cfg, old = legacy_load(str(root), "cpu", dtype)
                    cfg, new = load_safetensors_checkpoint(root, "cpu", dtype)
                    self.assertEqual(cfg, old_cfg)
                    self.assertEqual(new.keys(), old.keys())
                    for key in old:
                        self.assertEqual(new[key].dtype, old[key].dtype)
                        self.assertTrue(torch.equal(new[key], old[key]), key)
                    if tied and not explicit:
                        self.assertIs(
                            new["lm_head.weight"], new["model.embed_tokens.weight"]
                        )
                    elif explicit:
                        self.assertIsNot(
                            new["lm_head.weight"], new["model.embed_tokens.weight"]
                        )

    def test_explicit_reader_ignores_ambient_model_directory(self):
        root = self.snapshot()
        before = {p.name: p.read_bytes() for p in root.iterdir()}
        with patch.dict(os.environ, {"ENGINETAILOR_MODEL_DIR": str(self.root / "missing")}):
            _, one = load_safetensors_checkpoint(root, "cpu")
            _, two = load_safetensors_checkpoint(root, "cpu")
        one.pop("model.norm.weight")
        self.assertIn("model.norm.weight", two)
        self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})

    def test_missing_shards_fail_without_partial_result(self):
        root = self.root / "empty"
        root.mkdir()
        (root / "config.json").write_text("{}")
        with self.assertRaisesRegex(FileNotFoundError, "no .safetensors"):
            load_safetensors_checkpoint(root, "cpu")

    def test_legacy_directory_precedence_is_preserved(self):
        explicit = self.snapshot("explicit")
        local = self.snapshot("local")
        home = self.root / "home"
        snaps = home / ".cache/huggingface/hub/models--example--model/snapshots"
        self.snapshot(str(snaps / "a"))
        latest = self.snapshot(str(snaps / "z"))
        with patch.dict(
            os.environ, {"HOME": str(home), "ENGINETAILOR_MODEL_DIR": str(explicit)}
        ):
            self.assertEqual(find_model_dir(str(local)), str(explicit))
            self.assertEqual(find_model_dir(str(local)), legacy_find(str(local)))
        with patch.dict(os.environ, {"HOME": str(home), "ENGINETAILOR_MODEL_DIR": ""}):
            self.assertEqual(find_model_dir(str(local)), str(local))
            self.assertEqual(find_model_dir("example/model"), str(latest))
            self.assertEqual(
                find_model_dir("example/model"), legacy_find("example/model")
            )
            with self.assertRaises(FileNotFoundError):
                find_model_dir("missing/model")

    def test_shared_reader_import_has_no_model_or_service_dependency(self):
        root = Path(__file__).resolve().parents[1]
        code = """
import importlib.abc
import sys
sys.path.insert(0, sys.argv[1])
class BlockModel(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('enginetailor.models', 'enginetailor.runtime',
                                'enginetailor.serve_openai', 'orchestrate')):
            raise AssertionError('forbidden dependency: ' + fullname)
sys.meta_path.insert(0, BlockModel())
from enginetailor.checkpoint import load_safetensors_checkpoint
assert callable(load_safetensors_checkpoint)
"""
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", code, str(root)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
