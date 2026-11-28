"""Path moves must preserve executable callers without loading GPU backends."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from enginetailor.models.qwen3 import bench_pp_tg
from orchestrate.change_policy import is_whole_file_protected

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('backend', ['sglang', 'vllm'])
def test_peer_measurement_resolves_script_outside_repo_cwd(monkeypatch, tmp_path, backend):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout='', stderr='', returncode=0)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench_pp_tg.subprocess, 'run', run)
    common = dict(depths=[16], n_gen=4, do_pp=True, do_tg=True, model_name='fixture')
    if backend == 'sglang':
        bench_pp_tg.run_sglang(**common, mem_fraction_static=0.7, extra_args=[])
    else:
        bench_pp_tg.run_vllm(**common, gpu_memory_utilization=0.8, repeats=3)
    assert len(commands) == 2
    expected = ROOT / 'scripts' / f'measure_{backend}.py'
    assert expected.is_file()
    assert all(Path(command[1]) == expected for command in commands)
    assert is_whole_file_protected(expected.relative_to(ROOT).as_posix())


@pytest.mark.parametrize('target', ['sm100', 'sm103'])
def test_conda_nested_requirements_resolve_from_yaml_directory(target):
    config = ROOT / 'environments' / f'environment-{target}.yml'
    paths = [line.strip().removeprefix('- -r ') for line in config.read_text().splitlines()
             if line.strip().startswith('- -r ')]
    assert len(paths) == 2
    assert all((config.parent / path).is_file() for path in paths)
