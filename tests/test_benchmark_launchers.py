"""Exercise public launchers without model files, GPU processes or a local scratch tree."""
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("script,args,missing", [
    ("tip_board.sh", ["--level", "L1", "--cell", "3", "--dtype", "bf16"], "bench_batched_prefill.py"),
    ("tip_board.sh", ["--level", "L2", "--cell", "4"], "bench_distinct_decode.py"),
    ("tip_board.sh", ["--level", "L3"], "bench_batched_prefill.py"),
    ("bench_fp8_fairness.sh", [], "bench_batched_prefill.py"),
    ("bench_fp8_fairness.sh", ["--dry-run"], None),
])
def test_local_prerequisites_before_collecting_results(tmp_path, script, args, missing):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    launcher = shutil.copy2(Path(__file__).resolve().parents[1] / "scripts" / script, scripts)
    result = subprocess.run(["bash", launcher, *args], cwd=tmp_path, text=True, capture_output=True)
    if missing:
        assert result.returncode == 2
        assert f"scratch/{missing}" in result.stderr
    else:
        assert result.returncode == 0
        assert "dry-run" in result.stdout
    assert not (tmp_path / "runs").exists()
