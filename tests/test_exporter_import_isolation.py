from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_exporter_common_import_does_not_eagerly_load_release_graph() -> None:
    repo = Path(__file__).resolve().parents[1]
    script = f"""
import sys
sys.path.insert(0, {str(repo)!r})
from orchestrate.exporter.common import canonical_json_bytes
assert canonical_json_bytes({{'ok': True}})
for name in (
    'orchestrate.exporter.capsule',
    'orchestrate.exporter.contract',
    'orchestrate.exporter.qualification',
    'orchestrate.exporter.verifier',
):
    assert name not in sys.modules, name
from orchestrate.task_contract import verify_compiled_contract
import orchestrate.campaign.cli
print(verify_compiled_contract.__name__)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "verify_compiled_contract"


def test_exporter_public_symbols_remain_available_lazily() -> None:
    from orchestrate import exporter

    assert exporter.ExportError.__name__ == "ExportError"
    assert callable(exporter.verify_capsule)
    assert callable(exporter.build_push_and_sign_capsule_release)


def test_model_import_does_not_initialize_optional_inductor_variant() -> None:
    repo = Path(__file__).resolve().parents[1]
    script = f"""
import sys
sys.path.insert(0, {str(repo)!r})
import torch
def fail_compile(*_args, **_kwargs):
    raise AssertionError('torch.compile called during import')
torch.compile = fail_compile
import enginetailor.ops.rmsnorm
print('imported')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "imported"
