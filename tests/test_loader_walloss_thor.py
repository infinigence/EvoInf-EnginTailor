"""CPU-safe Thor pin tests for ``enginetailor.models.walloss.loader`` (no weight/CUDA load)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from enginetailor.models.walloss import loader as lw


THOR_ROOT = lw._THOR_SOURCE_ROOT
SIDECAR = (
    Path(__file__).resolve().parents[1]
    / "enginetailor"
    / "models"
    / "walloss"
    / "testdata"
    / "walloss05_thor"
    / "config.yml"
)


def test_default_pin_is_sm100(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENGINETAILOR_WALLX_ROOT", raising=False)
    pin = lw._resolve_target_pin()
    assert pin.name == "sm100"
    assert pin.source_root == lw._SOURCE_ROOT
    assert pin.source_commit == lw._SOURCE_COMMIT
    assert pin.compute_capability == (10, 0)
    assert pin.train_config_path is None
    assert pin.snapshot_mode == "hf_tree"


def test_thor_pin_selected_by_enginetailor_wallx_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENGINETAILOR_WALLX_ROOT", str(THOR_ROOT))
    pin = lw._resolve_target_pin()
    assert pin.name == "thor"
    assert pin.source_root.resolve() == THOR_ROOT.resolve()
    assert pin.source_commit == lw._THOR_SOURCE_COMMIT
    assert pin.compute_capability == (11, 0)
    assert pin.train_config_path == SIDECAR.resolve()
    assert pin.snapshot_mode == "sha256_sidecar"


def test_wrong_enginetailor_wallx_root_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENGINETAILOR_WALLX_ROOT", "/tmp/not-the-thor-pin")
    with pytest.raises(RuntimeError, match="ENGINETAILOR_WALLX_ROOT selects"):
        lw._resolve_target_pin()


def test_thor_sidecar_accepts_exact_bytes() -> None:
    manifest = lw._verify_thor_sidecar(SIDECAR)
    assert manifest["size"] == 1159
    assert manifest["sha256"] == lw._THOR_CONFIG_SIDECAR_SHA256


def test_thor_sidecar_rejects_wrong_hash(tmp_path: Path) -> None:
    bad = tmp_path / "config.yml"
    bad.write_bytes(b"x" * 1159)
    with pytest.raises(RuntimeError, match="SHA-256"):
        lw._verify_thor_sidecar(bad)


def test_thor_sidecar_rejects_wrong_size(tmp_path: Path) -> None:
    bad = tmp_path / "config.yml"
    bad.write_text("too-small\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="size"):
        lw._verify_thor_sidecar(bad)


def test_thor_runtime_tree_sha_matches_pin() -> None:
    if not THOR_ROOT.is_dir():
        pytest.skip("Thor Wall-X checkout absent")
    digest = lw._runtime_tree_entry_sha256(THOR_ROOT)
    assert digest == lw._THOR_RUNTIME_TREE_SHA256


def test_thor_source_rejects_wrong_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Point git -C at a throwaway repo with the wrong HEAD.
    repo = tmp_path / "wall-x"
    repo.mkdir()
    (repo / "wall_x").mkdir()
    (repo / "wall_x" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    import subprocess

    subprocess.check_call(["git", "init"], cwd=repo, stdout=subprocess.DEVNULL)
    subprocess.check_call(
        ["git", "-C", str(repo), "config", "user.email", "t@example.com"]
    )
    subprocess.check_call(["git", "-C", str(repo), "config", "user.name", "t"])
    subprocess.check_call(["git", "-C", str(repo), "add", "wall_x", "pyproject.toml"])
    subprocess.check_call(
        ["git", "-C", str(repo), "commit", "-m", "init"],
        stdout=subprocess.DEVNULL,
    )
    with pytest.raises(RuntimeError, match="Wall-X HEAD"):
        lw._verify_thor_source_tree(repo, lw._THOR_SOURCE_COMMIT)


def test_sm100_verify_source_still_defaults_to_sm100_commit() -> None:
    # Ensure the keyword default remains the SM100 commit constant.
    assert lw._verify_source_tree.__kwdefaults__ == {
        "expected_commit": lw._SOURCE_COMMIT
    }


def test_semantic_hash_table_covers_required_files() -> None:
    required = {
        "model.safetensors",
        "config.json",
        "ar_normalizer_action.pth",
        "normalizer_action.pth",
        "normalizer_propri.pth",
        "preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
    }
    assert set(lw._THOR_SEMANTIC_SHA256) == required
    assert set(lw._THOR_SEMANTIC_SIZES) == required
    for name, digest in lw._THOR_SEMANTIC_SHA256.items():
        assert len(digest) == 64
        assert int(digest, 16) >= 0
        assert lw._THOR_SEMANTIC_SIZES[name] > 0


def test_sha256_helper_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    data = b"enginetailor-thor-pin-test"
    path.write_bytes(data)
    assert lw._sha256_file(path) == hashlib.sha256(data).hexdigest()
