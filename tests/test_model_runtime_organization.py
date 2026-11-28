"""Trusted-reference invariants for the code-only family extraction.

Digests bind reference ASTs from ec2dccf; they deliberately do not bind mutable
candidate code, formatting, or line numbers. No model weights or GPU needed.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from orchestrate.guard import _func

ROOT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "enginetailor/models/qwen3/model.py": {
        "Qwen3._attn": (
            "3636a0b01b3c11d15b574b33fabc8f5cd44f9d1f81e7ff87b835563a9d320a65"
        ),
        "Qwen3._cos_sin": (
            "347b959d45ccf2f9f6dff6d8b7041cba3ddea481e901d0e799ac153187dc95b6"
        ),
        "Qwen3.forward": (
            "f37a808a9b89b7b08580ab1fabfdf1f80ff0c40160659df26df3972204c270c2"
        ),
        "apply_rope": (
            "d610da3a77cbda939cce50c5bd0d28a56992bddbb3be39c50b4c2f522556ed3d"
        ),
        "linear": ("4997f9f3d0d99dd683f76a67d584a8369f93455d6c50257d5c4a849a9f2434e9"),
    },
    "enginetailor/models/qwen35/model.py": {
        "Qwen35._cos_sin": (
            "faf29cb440392620c708b950c1804912424d1e00035d4eb6dd468e6081b733e9"
        ),
        "Qwen35._full_attn": (
            "2ae226a40c6d2b6315aea1fc4b92f5ff5ac4cedca543a6652e4e7bdfc7bf6471"
        ),
        "Qwen35._gdn": (
            "92b0ce34dbb3356ee63c4d38ff39ec57a6a298290afed93f6f641fcce2079fd4"
        ),
        "Qwen35._mlp": (
            "ae271ea498249f096f792332e0682c821b3be64c135e92ad3ba7335fbed1e86f"
        ),
        "Qwen35.forward": (
            "be5b3fad8c1a5fbeda07cc997abc74370b1b302aff77ba95d326f68179943764"
        ),
        "apply_partial_rope": (
            "57791f5ba3f2e43d284bc3409122450c36effffc06454bcd5e30c468a354101e"
        ),
        "gemma_rmsnorm": (
            "35b75c0f94a3314ccd05b010e6ec45623dcc50070ebcbe67959256965338c13a"
        ),
        "linear": ("4997f9f3d0d99dd683f76a67d584a8369f93455d6c50257d5c4a849a9f2434e9"),
        "rmsnorm_gated": (
            "8c54b2b2e9ecb9bb9e9de5a3861018a1194de4bf3e92e64f0c07eac5c966a251"
        ),
        "rotate_half": (
            "4e5487f773eac53d6a8226d57682580b8932e6e8f461d8fef2eb1cb143281bfd"
        ),
    },
}


def _normal(node):
    if isinstance(node, ast.AST):
        return [
            type(node).__name__,
            [
                (name, _normal(value))
                for name, value in ast.iter_fields(node)
                if not (name == "type_params" and not value)
            ],
        ]
    if isinstance(node, list):
        return [_normal(value) for value in node]
    if node is Ellipsis:
        return {"literal": "Ellipsis"}
    if isinstance(node, bytes):
        return {"bytes": node.hex()}
    return node


def test_frozen_reference_asts_are_unchanged():
    for relative, functions in EXPECTED.items():
        tree = ast.parse((ROOT / relative).read_text())
        for name, expected in functions.items():
            node = _func(tree, name)
            assert node is not None, (relative, name)
            digest = hashlib.sha256(
                json.dumps(_normal(node), sort_keys=True).encode()
            ).hexdigest()
            assert digest == expected, (relative, name)


def test_dense_targets_share_state_generation_and_snapshot_verifier():
    from enginetailor import checkpoint, sequence
    from enginetailor.models.llama.sm103_bf16_b1 import engine as llama_engine
    from enginetailor.models.llama.sm103_bf16_b1 import generate as llama_generate
    from enginetailor.models.llama.sm103_bf16_b1 import run as llama_cli
    from enginetailor.models.qwen3.sm103_bf16_b1 import engine as qwen_engine
    from enginetailor.models.qwen3.sm103_bf16_b1 import generate as qwen_generate
    from enginetailor.models.qwen3.sm103_bf16_b1 import run as qwen_cli

    assert (
        llama_engine.RequestState is qwen_engine.RequestState is sequence.RequestState
    )
    assert llama_generate is qwen_generate is sequence.generate
    assert (
        llama_cli.verify_snapshot
        is qwen_cli.verify_snapshot
        is checkpoint.verify_snapshot
    )


def test_export_profiles_keep_current_and_historical_source_closures():
    from orchestrate.exporter.profiles import profile, profile_for_source

    new_qwen = {
        "enginetailor/models/qwen3/target_adapter.py",
        "enginetailor/models/qwen3/standalone_b1.py",
        "enginetailor/models/qwen3/sm103_bf16_b1/engine.py",
        "enginetailor/models/qwen3/sm103_bf16_b1/forward.py",
    }
    for name in ("qwen3", "qwen3-bf16-c16"):
        assert new_qwen <= set(profile(name).source_files)
        assert "enginetailor/sequence.py" in profile(name).source_files
        for schema in (1, 2, 3):
            prior = profile_for_source(
                name,
                schema_version=schema,
                source_exists=lambda p: p != "enginetailor/sequence.py"
                and p not in new_qwen
                and not p.startswith("enginetailor/models/qwen3/sm103_bf16_b1/"),
            )
            assert not (new_qwen & set(prior.source_files))
            partial = profile_for_source(
                name,
                schema_version=schema,
                source_exists=lambda p: p != "enginetailor/models/qwen3/sm103_bf16_b1/engine.py",
            )
            assert "enginetailor/models/qwen3/sm103_bf16_b1/engine.py" in partial.source_files
    assert "enginetailor/sequence.py" in profile("llama").source_files


def test_relocated_reference_dependencies_remain_protected():
    from orchestrate.change_policy import is_whole_file_protected
    assert is_whole_file_protected("enginetailor/checkpoint.py")
    assert is_whole_file_protected("enginetailor/models/qwen35/cache.py")
    assert not is_whole_file_protected("enginetailor/models/qwen35/prefill.py")
    assert not is_whole_file_protected("enginetailor/models/oasis/runtime.py")
