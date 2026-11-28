"""`python -m enginetailor run` dispatch and error paths; no weights or device."""
import sys
import types

import pytest

from enginetailor import run


def _platform(monkeypatch, system, machine):
    monkeypatch.setattr(run.platform, "system", lambda: system)
    monkeypatch.setattr(run.platform, "machine", lambda: machine)


@pytest.mark.parametrize("system,machine,cuda,expected", [
    ("Darwin", "arm64", False, "mac"),
    ("Darwin", "x86_64", False, "unsupported"),
    ("Linux", "x86_64", True, "cuda"),
    ("Linux", "x86_64", False, "unsupported"),
])
def test_backend_follows_platform_and_cuda(monkeypatch, system, machine, cuda, expected):
    _platform(monkeypatch, system, machine)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda)))
    assert run.backend() == expected


def test_unsupported_machine_explains_in_one_line(monkeypatch, capsys):
    monkeypatch.setattr(run, "backend", lambda: "unsupported")
    assert run.main(["hello"]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert "Apple silicon Mac (MLX) or an NVIDIA GPU with CUDA" in err


def test_mac_without_mlx_points_at_the_locked_environment(monkeypatch, capsys):
    monkeypatch.setattr(run, "backend", lambda: "mac")
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    assert run.main(["hello"]) == 1
    err = capsys.readouterr().err
    assert "MLX is not installed" in err
    assert "-r environments/requirements-mac.lock" in err


def test_missing_mac_weights_names_the_download_command(monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    from huggingface_hub.errors import LocalEntryNotFoundError

    def cache_miss(*_args, **_kwargs):
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.delenv("ENGINETAILOR_MODEL_DIR", raising=False)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", cache_miss)
    with pytest.raises(run.RunError) as error:
        run._mac_snapshot()
    assert str(error.value).endswith(
        "hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca")


def test_incomplete_mac_snapshot_names_the_download_command(monkeypatch, tmp_path):
    monkeypatch.setenv("ENGINETAILOR_MODEL_DIR", str(tmp_path))
    with pytest.raises(run.RunError, match="hf download Qwen/Qwen3-0.6B --revision "):
        run._mac_snapshot()


def test_cuda_delegates_to_the_qwen3_run_entry(monkeypatch):
    import enginetailor.models.qwen3 as qwen3
    seen = []
    fake = types.ModuleType("enginetailor.models.qwen3.run")
    fake.main = lambda: seen.append(list(sys.argv[1:]))
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    monkeypatch.setattr(qwen3, "run", fake, raising=False)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setattr(run, "backend", lambda: "cuda")
    assert run.main(["Why?", "--max-tokens", "7", "--variant", "eager"]) == 0
    assert seen == [["Why?", "7", "eager"]]


def test_cuda_rejects_an_mlx_variant_before_loading(monkeypatch, capsys):
    monkeypatch.setattr(run, "backend", lambda: "cuda")
    assert run.main(["Why?", "--variant", "fusion"]) == 1
    assert "choose from: graph, eager" in capsys.readouterr().err
