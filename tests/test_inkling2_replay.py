import hashlib
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from enginetailor.models.inkling2 import contracts
from scripts import check_inkling2_metalinfer, prepare_inkling2_replay


def test_selected_metal_operators_are_isolated(monkeypatch):
    selected = ("flash_banded_attention", "wide_gemv", "route_topk", "rms_norm_fused")
    library = SimpleNamespace(**{name: (lambda value, op=name: (op, value)) for name in selected})
    monkeypatch.setitem(sys.modules, "metalinfer", library)
    original = object()
    kernels = SimpleNamespace(l2_clip_fused=original)
    calls = check_inkling2_metalinfer.install_operators(kernels, selected)
    for name in selected:
        assert getattr(kernels, name)(42) == (name, 42)
    assert calls == dict.fromkeys(selected, 1)
    assert kernels.l2_clip_fused is original


def test_residual_dispatch_counts_only_supported_streams(monkeypatch):
    library = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "metalinfer", library)
    monkeypatch.setattr(check_inkling2_metalinfer, "metalinfer_residual", lambda *args: "library")
    for multi in (False, True):
        if multi:
            library.attn_res_streams = lambda *args: "library"
        kernels = SimpleNamespace(_attn_res_mix_gpu=lambda *args: ("native", args[-1]))
        calls = check_inkling2_metalinfer.install_operators(kernels, ("attn_res",))
        for count in range(1, 6):
            result = kernels._attn_res_mix_gpu(count, 1, [None] * count, None, None, 1.0, regs=True)
            supported = count == 2 or (multi and count <= 4)
            assert result == ("library" if supported else ("native", True))
        assert calls["attn_res"] == (4 if multi else 1)
        assert calls["native_attn_res"] == (1 if multi else 4)


def test_mtp_follows_checkpoint_content_not_directory_name(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    select = check_inkling2_metalinfer.select_mtp
    for arm, checkpoint in contracts.CHECKPOINTS.items():
        data = arm.encode()
        monkeypatch.setitem(contracts.CHECKPOINTS, arm, replace(
            checkpoint, config_sha256=hashlib.sha256(data).hexdigest()
        ))
        config.write_bytes(data)
        assert select(tmp_path, None) == (arm, arm == "original")
        assert select(tmp_path, False) == (arm, False)
    config.write_bytes(b"oq4e")
    with pytest.raises(ValueError, match="BF16"):
        select(tmp_path, True)
    config.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="config.json"):
        select(tmp_path, None)


def test_replay_rejects_damaged_manifest_without_publishing(tmp_path, monkeypatch):
    output = tmp_path / "replay"
    monkeypatch.setattr(prepare_inkling2_replay.subprocess, "check_output", lambda *args, **kwargs: b"{}")
    with pytest.raises(ValueError, match="reference manifest"):
        prepare_inkling2_replay.prepare(tmp_path, output)
    assert not output.exists()
    output.mkdir()
    with pytest.raises(FileExistsError):
        prepare_inkling2_replay.prepare(tmp_path, output)
