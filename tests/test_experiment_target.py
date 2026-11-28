"""Portable launcher contracts; no weights, device runtime or live agents."""
import json
import subprocess
import sys
import shutil
import zipfile
from pathlib import Path
from unittest import mock

import pytest

from orchestrate import experiment_target as config
from orchestrate import reproduce_campaign as repro
from orchestrate import experiment_environment as bootstrap


def _bootstrap_wheel(directory, name, dependency=None):
    module = name.replace("-", "_")
    info = f"{module}-1.0.dist-info"
    files = {
        f"{module}.py": "VALUE = 1\n",
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n" +
                             (f"Requires-Dist: {dependency}==1.0\n" if dependency else ""),
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    files[f"{info}/RECORD"] = "".join(f"{path},,\n" for path in [*files, f"{info}/RECORD"])
    with zipfile.ZipFile(directory / f"{module}-1.0-py3-none-any.whl", "w") as wheel:
        for path, contents in files.items():
            wheel.writestr(path, contents)


@pytest.mark.skipif(not shutil.which("uv"), reason="bootstrap requires the uv CLI")
def test_fresh_bootstrap_installs_required_transitive_package(target_file, tmp_path, monkeypatch):
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    _bootstrap_wheel(wheels, "enginetailor-bootstrap-child")
    _bootstrap_wheel(wheels, "enginetailor-bootstrap-parent", "enginetailor-bootstrap-child")
    (tmp_path / "uv.toml").write_text(f"[pip]\nno-index = true\nfind-links = [{json.dumps(str(wheels))}]\n")
    (tmp_path / "requirements.lock").write_text("enginetailor-bootstrap-parent==1.0\n")
    data = json.loads(target_file.read_text())
    data["experiment"]["python"] = f"{sys.version_info.major}.{sys.version_info.minor}"
    target_file.write_text(json.dumps(data))
    monkeypatch.delenv("ENGINETAILOR_PYTHON", raising=False)
    monkeypatch.setenv("ENGINETAILOR_VENV", str(tmp_path / "venv"))
    monkeypatch.setenv("UV_OFFLINE", "true")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setattr(bootstrap, "REPO", tmp_path)
    monkeypatch.chdir(tmp_path)
    executed = []
    monkeypatch.setattr(bootstrap.os, "execve", lambda *args: executed.append(args))
    bootstrap.main(["--config", str(target_file), "--check"])
    python, command, env = executed[0]
    subprocess.run([python, "-c", "import enginetailor_bootstrap_parent, enginetailor_bootstrap_child"], check=True)
    assert command[3] == "check"
    assert env["ENGINETAILOR_PYTHON"] == python


def test_prepared_interpreter_is_never_reprovisioned(target_file, tmp_path, monkeypatch):
    monkeypatch.setenv("ENGINETAILOR_PYTHON", sys.executable)
    monkeypatch.setattr(bootstrap, "REPO", tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda *a, **k: pytest.fail("prepared environment changed"))
    executed = []
    monkeypatch.setattr(bootstrap.os, "execve", lambda *args: executed.append(args))
    bootstrap.main(["--config", str(target_file), "--check"])
    assert executed[0][0] == str(Path(sys.executable).absolute())


@pytest.fixture
def target_file(tmp_path, monkeypatch):
    monkeypatch.setattr(repro, "REPO", tmp_path)
    for name in ("objective.md", "requirements.lock", "suite.json", "intake.json"):
        (tmp_path / name).write_text("{}")
    data = {
        "schema_version": 2, "name": "cuda-trial", "target_id": "qwen-gpu-chat",
        "objective": "objective.md", "environment_lock": "requirements.lock",
        "model": {"repo_id": "Qwen/Qwen3-4B", "revision": "1cfa9a7208912126459214e8b04321603b3df60c"},
        "hardware": {"device_name": "Test NVIDIA", "memory_bytes": 1000},
        "workload": {"batch": 1, "prompt_tokens": 128, "steps": 64, "max_context": 2048},
        "accelerator": {"kind": "cuda", "index": 0, "lock": ""},
        "budget": {"max_tasks": 2, "max_wall_hours": 1, "max_parallel_workers": 1},
        "experiment": {"adapter": "cuda_qwen3", "python": "3.12",
                       "source": {"kind": "existing", "ref": "main"},
                       "resources": {"mode": "broker", "queue_timeout": 120, "run_timeout": 240},
                       "semantic": {"suite": "suite.json", "baseline_variant": "public", "candidate_variant": "public"},
                       "intake": "intake.json", "require_vendor_closure": True},
    }
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(data))
    return path


def test_cuda_config_does_not_import_mlx(target_file):
    with mock.patch.dict(sys.modules, {"mlx": None, "mlx.core": None, "mlx_lm": None}):
        target = repro.load_target(target_file)
        assert config.adapter(target).semantic_runtime(target) == "qwen3-cuda"
        assert target.workload["prompt_tokens"] == 128


def test_a_target_owned_adapter_is_resolved_from_its_directory(target_file, tmp_path, monkeypatch):
    data = json.loads(target_file.read_text())
    data["target_id"] = "local-target"
    target_file.write_text(json.dumps(data))
    monkeypatch.setattr(config, "ROOT", tmp_path)
    adapter_dir = tmp_path / "targets" / "local-target"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter.py").write_text(
        "def validate(target):\n    pass\n\n"
        "def preflight(target, python, run):\n    pass\n\n"
        "def resolve_model(target, python, offline, run):\n    return None\n\n"
        "def semantic_runtime(target):\n    return 'target-owned'\n"
    )
    target = repro.load_target(target_file)
    assert config.adapter(target).semantic_runtime(target) == "target-owned"


@pytest.mark.parametrize("field,value", [
    ("adapter", "../../bad"), ("adapter", "unregistered_runtime"),
    ("resources", {"mode": "unmanaged", "queue_timeout": 10, "run_timeout": 10}),
    ("semantic", {"suite": "../escape.json", "baseline_variant": "public", "candidate_variant": "public"}),
])
def test_invalid_contract_rejected_before_launch(target_file, field, value):
    data = json.loads(target_file.read_text())
    data["experiment"][field] = value
    target_file.write_text(json.dumps(data))
    with pytest.raises((repro.ReproductionError, ImportError)):
        repro.load_target(target_file)


def test_broker_cannot_select_a_physical_gpu(target_file):
    data = json.loads(target_file.read_text())
    data["accelerator"]["index"] = 3
    target_file.write_text(json.dumps(data))
    with pytest.raises(repro.ReproductionError, match="broker owns"):
        repro.load_target(target_file)


def test_config_budget_nan_is_rejected(target_file):
    data = json.loads(target_file.read_text())
    data["budget"]["max_wall_hours"] = float("nan")
    target_file.write_text(json.dumps(data))
    with pytest.raises(repro.ReproductionError, match="finite"):
        repro.load_target(target_file)


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_worker_timeout_is_validated_before_launch(target_file, timeout):
    data = json.loads(target_file.read_text())
    data["budget"]["worker_timeout_hours"] = timeout
    target_file.write_text(json.dumps(data))
    with pytest.raises(repro.ReproductionError, match="worker_timeout_hours"):
        repro.load_target(target_file)


def test_suite_mutation_invalidates_resume_receipt(target_file):
    target = repro.load_target(target_file)
    before = repro._receipt(target)
    (target_file.parent / "suite.json").write_text('{"changed":true}')
    assert repro._receipt(target) != before


def test_content_pinned_snapshot_does_not_require_an_hf_directory_name(target_file, monkeypatch):
    from enginetailor.models.mlx.snapshot import snapshot_manifest
    weights = target_file.parent / "my-local-weights"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    (weights / "model.safetensors").write_bytes(b"test content identity only")
    data = json.loads(target_file.read_text())
    data["model"]["manifest_sha256"] = snapshot_manifest(weights)[0]
    target_file.write_text(json.dumps(data))
    target = repro.load_target(target_file)
    monkeypatch.setenv("ENGINETAILOR_MODEL_DIR", str(weights))
    assert config.resolve_hf(target, Path("/python"), True, mock.Mock()) == weights
    (weights / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(repro.ReproductionError, match="content differs"):
        config.resolve_hf(target, Path("/python"), True, mock.Mock())


@pytest.fixture
def broker_env(tmp_path, monkeypatch):
    broker = tmp_path / "gpu-run"
    broker.touch()
    monkeypatch.setenv("ENGINETAILOR_GPU_RUN", str(broker))
    monkeypatch.setenv("ENGINETAILOR_BROKER_SOCKET", str(tmp_path / "broker.sock"))
    monkeypatch.setenv("ENGINETAILOR_BROKER_OWNER", "test-owner")
    return broker


def test_device_command_requires_completed_broker_receipt(target_file, broker_env):
    target = repro.load_target(target_file)
    run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, "probe output\n", ""))
    with pytest.raises(repro.ReproductionError, match="lease receipt"):
        config.device_run(target, ["/pinned/python", "probe.py"], run=run)
    argv = run.call_args.args[0]
    assert argv[0] == str(broker_env)
    assert argv[argv.index("--mode") + 1] == "exclusive"
    assert argv[argv.index("--run-timeout") + 1] == "240"
    assert argv[argv.index("--") + 1:] == ["/pinned/python", "probe.py"]
    assert run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "-1"


def test_public_target_broker_child_receives_its_manifest_spec(broker_env, tmp_path, monkeypatch):
    from orchestrate.campaign.broker import command
    spec = tmp_path / 'target-spec.json'
    monkeypatch.setenv('ENGINETAILOR_TARGET_SPEC', str(spec))
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path/'cache'))
    import os
    argv = command(os.environ, label='target-gate', mode='exclusive', queue_timeout=60,
                   run_timeout=120, cwd=tmp_path, argv=['/pinned/python','-m','orchestrate.target_qwen3','gate'])
    assert f'ENGINETAILOR_TARGET_SPEC={spec}' in argv
    assert f'XDG_CACHE_HOME={tmp_path / "cache"}' in argv


def test_cuda_probe_checks_admitted_device(target_file, broker_env):
    target = repro.load_target(target_file)
    output = ('[gpu-run] accepted job gpuq-abcd\n[gpu-run] running on physical GPUs 7\n'
              'ENGINETAILOR_DEVICE={"name":"Test NVIDIA","memory":1000}\n'
              '[gpu-run] finished state=completed exit=0\n')
    run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, output, ""))
    config.adapter(target).preflight(target, Path("/pinned/python"), run)
    run.return_value.stdout = output.replace('"memory":1000', '"memory":500')
    (target_file.parent / "other-launch.json").write_text(json.dumps(
        {"hardware": {"device_name": "Test NVIDIA", "memory_bytes": 1000}}))
    (target_file.parent / "unrelated.json").write_text(json.dumps(
        {"hardware": {"device_name": "Another GPU", "memory_bytes": 1000}}))
    with pytest.raises(repro.ReproductionError) as error:
        config.adapter(target).preflight(target, Path("/pinned/python"), run)
    message = str(error.value)
    assert "\n" not in message
    assert '"hardware": {"device_name": "Test NVIDIA", "memory_bytes": 500}' in message
    assert message.endswith("in experiment.json, other-launch.json, then commit.")


@pytest.mark.filterwarnings("ignore:.*found in sys.modules:RuntimeWarning")
def test_module_entry_reports_adapter_errors_without_traceback(tmp_path, monkeypatch, capsys):
    import runpy
    target = tmp_path / "experiment.json"
    target.write_text(json.dumps({"schema_version": 2}))

    def adapter_failure(*_args, **_kwargs):
        raise repro.ReproductionError("hardware mismatch: fixture")

    monkeypatch.setattr(config, "load", adapter_failure)
    monkeypatch.setattr(sys, "argv", ["reproduce_campaign", "check", str(target)])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("orchestrate.reproduce_campaign", run_name="__main__")
    assert exit_info.value.code == 1
    assert capsys.readouterr().err == "reproduction: hardware mismatch: fixture\n"


def test_check_warns_about_everything_the_launch_refuses(target_file, capsys):
    def git(argv, **_kwargs):
        stdout = "feature\n" if argv[1] == "branch" else " M README.md\n"
        return subprocess.CompletedProcess(argv, 0, stdout, "")

    with mock.patch.object(repro, "preflight", return_value=Path("/locked/bin/python")), \
            mock.patch.object(repro, "resolve_model"), \
            mock.patch.object(repro, "_run", side_effect=git), \
            mock.patch.object(repro, "_codex_binary",
                              side_effect=repro.ReproductionError("Codex CLI not found; set --codex-bin")):
        assert repro.main(["check", str(target_file)]) == 0
    out = capsys.readouterr().out
    assert "refuse: campaign launch must run from the main checkout, found feature" in out
    assert "refuse: commit reviewed source" in out
    assert "refuse: Codex CLI not found" in out
    assert out.rstrip().endswith("Locked interpreter for this target: /locked/bin/python")


@pytest.mark.parametrize("kind,flag", [("existing", "--existing-target-ref"), ("base", "--substrate-ref")])
def test_full_cuda_launch_uses_config_and_leased_originals(target_file, broker_env, kind, flag):
    data = json.loads(target_file.read_text())
    data["experiment"]["source"] = {"kind": kind, "ref": "main" if kind == "existing" else "base"}
    target_file.write_text(json.dumps(data))
    target = repro.load_target(target_file)
    pin = "b" * 40
    state = {"substrate_commit": pin}
    def device_run(target, argv, **kwargs):
        output = Path(argv[argv.index("--output") + 1])
        output.mkdir()
        (output / "receipt.json").write_text('{"status":"completed"}')
    with mock.patch.object(repro, "preflight", return_value=Path("/pinned/bin/python")), \
         mock.patch.object(repro, "resolve_model", return_value=Path("/weights/pinned")), \
         mock.patch.object(repro, "_codex_binary", return_value=Path("/bin/codex")), \
         mock.patch.object(repro, "_run", return_value=subprocess.CompletedProcess([], 0, pin, "")) as run, \
         mock.patch.object(config, "device_run", side_effect=device_run) as device, \
         mock.patch.object(repro, "_write_receipt"), mock.patch.object(repro, "_load_state", return_value=state), \
         mock.patch.object(repro, "_session_exists", return_value=False), mock.patch.object(repro, "_wait_for_manager"):
        assert repro.run_campaign(target, offline=True, detach=True, interval=1) == 0
    init = next(c.args[0] for c in run.call_args_list if "init" in c.args[0])
    assert init[init.index(flag) + 1] == pin
    assert "--optimization-intake" in init
    loop = next(c for c in run.call_args_list if "orchestrate/campaign/loop_start.sh" in c.args[0])
    env = loop.kwargs["env"]
    assert env["ENGINETAILOR_SEMANTIC_RUNTIME"] == "qwen3-cuda"
    assert env["ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT"] == "public"
    assert env["ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED"] == "1"
    assert env["ENGINETAILOR_REQUIRE_VENDOR_CLOSURE"] == "1"
    assert env["ENGINETAILOR_GPU_ALLOCATOR"] == "broker"
    device.assert_called_once()


def test_generic_help_does_not_provision_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("ENGINETAILOR_PYTHON", "/missing/python")
    script = Path(__file__).resolve().parents[1] / "scripts/optimize.sh"
    result = subprocess.run(["bash", str(script), "--help"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0
    assert "--config" in result.stdout and "NVIDIA" in result.stdout


def test_generic_check_preserves_arguments_and_never_runs_campaign(monkeypatch, tmp_path):
    fake = tmp_path / "prepared environment" / "bin/python"
    fake.parent.mkdir(parents=True)
    fake.write_text(f"#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n")
    fake.chmod(0o755)
    monkeypatch.setenv("ENGINETAILOR_PYTHON", str(fake))
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(["bash", str(root / "scripts/optimize.sh"), "--config",
                             "targets/qwen3-06b-m4-bf16/optimization-v2.json", "--check",
                             "--snapshot", "/weights/with spaces", "--model", "test-model"],
                            cwd=tmp_path, capture_output=True, text=True, check=True)
    argv = json.loads(result.stdout)
    assert argv[:3] == ["-m", "orchestrate.reproduce_campaign", "check"]
    assert "run" not in argv
    assert argv[argv.index("--snapshot") + 1] == "/weights/with spaces"
    assert argv[argv.index("--model") + 1] == "test-model"


def test_local_admission_wraps_probe_but_does_not_double_lock_comparator(target_file):
    from dataclasses import replace
    target = repro.load_target(target_file)
    target.experiment["resources"]["mode"] = "lock"
    target = replace(target, lock=str(target_file.parent / "device.lock"))
    with mock.patch.object(config, "environment", return_value={}), \
         mock.patch.dict("os.environ", {"ENGINETAILOR_PYTHON": "/pinned/python"}):
        run = mock.Mock()
        config.device_run(target, ["probe"], run=run)
        assert run.call_args.args[0] == ["/pinned/python", "-m", "orchestrate.lock_run", "--lock", target.lock, "--", "probe"]
        config.device_run(target, ["comparator"], run=run, locks_internally=True)
        assert run.call_args.args[0] == ["comparator"]


def test_cuda_qwen3_accepts_single_gpu_lock_mode(target_file, monkeypatch):
    data = json.loads(target_file.read_text())
    data["experiment"]["resources"]["mode"] = "lock"
    data["accelerator"]["index"] = 2
    data["accelerator"]["lock"] = str(target_file.parent / "cuda-measure.lock")
    target_file.write_text(json.dumps(data))
    target = repro.load_target(target_file)
    assert target.experiment["resources"]["mode"] == "lock"
    assert target.lock.endswith("cuda-measure.lock")
    assert config.adapter(target).semantic_runtime(target) == "qwen3-cuda"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    output = 'ENGINETAILOR_DEVICE={"name":"Test NVIDIA","memory":1000}\n'
    run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, output, ""))
    config.adapter(target).preflight(target, Path("/pinned/python"), run)
    assert run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "2"
