"""The standalone manifest must close without the historical engine portfolio."""
import json
from pathlib import Path
import shutil

import pytest

from scripts.audit_m4_closure import audit


def fixture(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = json.loads((root / 'campaigns/m4-standalone-delivery/target-spec.json').read_text())
    # Pure closure fixture; baseline deliberately still bridges to the old engine.
    paths = spec['common_runtime_files'] + spec['overlay_files'] + spec['delivery']['tools']
    for path in paths:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.endswith('m4/engine.py'):
            target.write_text('from . import kernels\nfrom .runtime import MlxSession\n')
        elif path.endswith('m4/kernels.py'):
            target.write_text('"""Closure test fixture."""\n')
        else:
            shutil.copyfile(root / path, target)
    return spec


def test_minimal_proposal_reaches_only_its_required_files(tmp_path):
    spec = fixture(tmp_path)
    result = audit(tmp_path, spec)
    assert result['proposed_files'] == 28
    assert result['total_bytes_upper_bound'] <= 300000


def test_bridge_is_not_a_standalone_engine(tmp_path):
    spec = fixture(tmp_path)
    (tmp_path / 'enginetailor/models/mlx/m4/engine.py').write_text('from ..runner import MlxRunner\n')
    with pytest.raises(ValueError, match='unrelated runtime import'):
        audit(tmp_path, spec)


def test_missing_required_kernel_fails(tmp_path):
    spec = fixture(tmp_path)
    spec['common_runtime_files'].remove('enginetailor/models/mlx/m4/runtime.py')
    with pytest.raises(ValueError, match='missing local module'):
        audit(tmp_path, spec)
