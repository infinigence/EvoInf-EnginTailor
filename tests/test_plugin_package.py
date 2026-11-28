from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from enginetailor.artifacts.plugin_package import (
    PluginEntrypoint,
    PluginPackageError,
    PluginPackageManifest,
    PluginPackageSignatureError,
    SignedPluginPackageManifest,
    discover_signed_plugin_package,
    inspect_engine_provider_package_bundle,
)
from enginetailor.artifacts.supply_chain import WheelhouseLock
from enginetailor.plugin_sdk import (
    PLUGIN_SDK_VERSION,
    discover_plugin_package,
    sign_plugin_package_manifest,
)
from enginetailor.runtime import CURRENT_RUNTIME_ABI, RuntimeABI
from orchestrate.exporter.cli import main as export_main


def _fixture(tmp_path, monkeypatch, *, startup_pth: bool = False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = b'from fixture_helper import VALUE\nPLUGIN = {"name": VALUE}\n'
    helper = b'VALUE = "fixture"\n'
    installed = tmp_path / "site"
    installed.mkdir()
    wheelhouse = (tmp_path / "wheelhouse").resolve()
    wheelhouse.mkdir()
    wheel = wheelhouse / "fixture_plugin-1.0-py3-none-any.whl"
    dist_info = "fixture_plugin-1.0.dist-info"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("fixture_plugin.py", source)
        archive.writestr("fixture_helper.py", helper)
        if startup_pth:
            archive.writestr("fixture_plugin.pth", "import fixture_plugin\n")
        archive.writestr(
            f"{dist_info}/METADATA",
            "Metadata-Version: 2.1\nName: fixture-plugin\nVersion: 1.0\n",
        )
        archive.writestr(
            f"{dist_info}/WHEEL",
            "Wheel-Version: 1.0\nTag: py3-none-any\n",
        )
        archive.writestr(
            f"{dist_info}/RECORD",
            ("fixture_plugin.pth,,\n" if startup_pth else "") + "fixture_helper.py,,\n"
            "fixture_plugin.py,,\n"
            f"{dist_info}/METADATA,,\n"
            f"{dist_info}/WHEEL,,\n"
            f"{dist_info}/RECORD,,\n",
        )
        archive.extractall(installed)
    dependency_lock = WheelhouseLock.from_directory(wheelhouse)
    record = dependency_lock.records[0]
    monkeypatch.syspath_prepend(str(installed))
    sys.modules.pop("fixture_plugin", None)
    sys.modules.pop("fixture_helper", None)
    manifest = PluginPackageManifest(
        distribution="fixture-plugin",
        version="1.0",
        sdk_version=PLUGIN_SDK_VERSION,
        runtime_abi=CURRENT_RUNTIME_ABI,
        dependency_lock=dependency_lock,
        wheel=record,
        entrypoints=(
            PluginEntrypoint(
                "engine_provider",
                "fixture",
                "fixture_plugin",
                "PLUGIN",
            ),
        ),
    )
    return manifest, wheelhouse, installed


def test_signed_plugin_discovery_is_explicit_and_byte_bound(
    tmp_path,
    monkeypatch,
) -> None:
    manifest, wheelhouse, installed = _fixture(tmp_path, monkeypatch)
    private = Ed25519PrivateKey.generate()
    signed = sign_plugin_package_manifest(
        manifest,
        key_id="plugin-publisher",
        private_key=private,
    )
    decoded = SignedPluginPackageManifest.from_json_bytes(signed.to_json_bytes())
    discovered = discover_plugin_package(
        decoded,
        wheelhouse=wheelhouse,
        trust_store={"plugin-publisher": private.public_key()},
    )
    assert [(item.kind, item.name, item.value) for item in discovered] == [
        ("engine_provider", "fixture", {"name": "fixture"})
    ]

    (installed / "fixture_plugin.py").write_text(
        'PLUGIN = {"name": "tampered"}\n', encoding="utf-8"
    )
    with pytest.raises(PluginPackageError, match="differs from its signed wheel"):
        discover_plugin_package(
            decoded,
            wheelhouse=wheelhouse,
            trust_store={"plugin-publisher": private.public_key()},
        )

    (installed / "fixture_plugin.py").write_bytes(
        b'from fixture_helper import VALUE\nPLUGIN = {"name": VALUE}\n'
    )
    (installed / "fixture_helper.py").write_text(
        'VALUE = "tampered"\n', encoding="utf-8"
    )
    with pytest.raises(PluginPackageError, match="differs from its signed wheel"):
        discover_plugin_package(
            decoded,
            wheelhouse=wheelhouse,
            trust_store={"plugin-publisher": private.public_key()},
        )


def test_plugin_package_accepts_public_model_plan_entrypoint() -> None:
    entrypoint = PluginEntrypoint(
        "model_plan",
        "qwen35",
        "fixture_plugin",
        "MODEL_PLAN",
    )
    assert entrypoint.to_dict()["kind"] == "model_plan"


@pytest.mark.skipif(
    not (Path(__file__).parents[1] / "runs/qwen35-122b-a10b-fp8-sm100-tp2-p0/capsule-admission-v1").is_dir(),
    reason="capsule-admission-v1 fixture is not bundled in the public release",
)
def test_embedded_provider_package_inspection_is_non_executing_and_lock_bound(
    tmp_path,
) -> None:
    root = Path(__file__).parents[1]
    inputs = (
        root / "runs/qwen35-122b-a10b-fp8-sm100-tp2-p0/capsule-admission-v1"
    )
    manifest = PluginPackageManifest.from_json_bytes(
        (inputs / "plugin-package-manifest.json").read_bytes()
    )
    private = Ed25519PrivateKey.generate()
    signed = sign_plugin_package_manifest(
        manifest,
        key_id="ephemeral-test-publisher",
        private_key=private,
    )
    inspected = inspect_engine_provider_package_bundle(
        signed.to_json_bytes(),
        wheelhouse=inputs / "wheelhouse",
    )
    assert inspected == manifest

    copied = (tmp_path / "wheelhouse").resolve()
    copied.mkdir()
    source_wheel = inputs / "wheelhouse" / manifest.wheel.filename
    (copied / manifest.wheel.filename).write_bytes(
        source_wheel.read_bytes() + b"tampered"
    )
    with pytest.raises(PluginPackageError, match="signed lock"):
        inspect_engine_provider_package_bundle(
            signed.to_json_bytes(),
            wheelhouse=copied,
        )


def test_embedded_provider_package_inspection_rejects_unrelated_entrypoints(
    tmp_path,
    monkeypatch,
) -> None:
    manifest, wheelhouse, _installed = _fixture(tmp_path, monkeypatch)
    unrelated = PluginPackageManifest(
        distribution=manifest.distribution,
        version=manifest.version,
        sdk_version=manifest.sdk_version,
        runtime_abi=manifest.runtime_abi,
        dependency_lock=manifest.dependency_lock,
        wheel=manifest.wheel,
        entrypoints=(
            manifest.entrypoints[0],
            PluginEntrypoint(
                "trace_sink",
                "fixture-trace",
                "fixture_plugin",
                "PLUGIN",
            ),
        ),
    )
    private = Ed25519PrivateKey.generate()
    signed = sign_plugin_package_manifest(
        unrelated,
        key_id="ephemeral-test-publisher",
        private_key=private,
    )
    with pytest.raises(PluginPackageError, match="exactly one"):
        inspect_engine_provider_package_bundle(
            signed.to_json_bytes(),
            wheelhouse=wheelhouse,
        )


def test_signed_plugin_discovery_rejects_trust_abi_sdk_and_ambient_origin(
    tmp_path,
    monkeypatch,
) -> None:
    manifest, wheelhouse, _installed = _fixture(tmp_path, monkeypatch)
    private = Ed25519PrivateKey.generate()
    signed = sign_plugin_package_manifest(
        manifest,
        key_id="plugin-publisher",
        private_key=private,
    )
    with pytest.raises(PluginPackageSignatureError, match="not trusted"):
        discover_plugin_package(signed, wheelhouse=wheelhouse, trust_store={})

    incompatible = PluginPackageManifest(
        distribution=manifest.distribution,
        version=manifest.version,
        sdk_version="enginetailor.plugin/0.1",
        runtime_abi=manifest.runtime_abi,
        dependency_lock=manifest.dependency_lock,
        wheel=manifest.wheel,
        entrypoints=manifest.entrypoints,
    )
    signed_incompatible = sign_plugin_package_manifest(
        incompatible,
        key_id="plugin-publisher",
        private_key=private,
    )
    with pytest.raises(PluginPackageError, match="SDK version"):
        discover_plugin_package(
            signed_incompatible,
            wheelhouse=wheelhouse,
            trust_store={"plugin-publisher": private.public_key()},
        )

    with pytest.raises(PluginPackageError, match="Runtime ABI"):
        discover_signed_plugin_package(
            signed,
            wheelhouse=wheelhouse,
            trust_store={"plugin-publisher": private.public_key()},
            sdk_version=PLUGIN_SDK_VERSION,
            host_runtime_abi=RuntimeABI("enginetailor.runtime", 1, 0),
        )

    ambient = PluginPackageManifest(
        distribution=manifest.distribution,
        version=manifest.version,
        sdk_version=PLUGIN_SDK_VERSION,
        runtime_abi=manifest.runtime_abi,
        dependency_lock=manifest.dependency_lock,
        wheel=manifest.wheel,
        entrypoints=(PluginEntrypoint("trace_sink", "ambient", "json", "loads"),),
    )
    signed_ambient = sign_plugin_package_manifest(
        ambient,
        key_id="plugin-publisher",
        private_key=private,
    )
    with pytest.raises(PluginPackageError, match="outside its signed distribution"):
        discover_signed_plugin_package(
            signed_ambient,
            wheelhouse=wheelhouse,
            trust_store={"plugin-publisher": private.public_key()},
            sdk_version=PLUGIN_SDK_VERSION,
            host_runtime_abi=CURRENT_RUNTIME_ABI,
        )


def test_signed_plugin_discovery_rejects_dependency_drift_and_startup_pth(
    tmp_path,
    monkeypatch,
) -> None:
    manifest, wheelhouse, _installed = _fixture(tmp_path, monkeypatch)
    private = Ed25519PrivateKey.generate()
    signed = sign_plugin_package_manifest(
        manifest,
        key_id="plugin-publisher",
        private_key=private,
    )
    with zipfile.ZipFile(wheelhouse / "extra-1.0-py3-none-any.whl", "w") as archive:
        archive.writestr("extra.py", "VALUE = 1\n")
    with pytest.raises(PluginPackageError, match="signed dependency lock"):
        discover_plugin_package(
            signed,
            wheelhouse=wheelhouse,
            trust_store={"plugin-publisher": private.public_key()},
        )

    pth_manifest, pth_wheelhouse, _installed = _fixture(
        tmp_path / "pth",
        monkeypatch,
        startup_pth=True,
    )
    signed_pth = sign_plugin_package_manifest(
        pth_manifest,
        key_id="plugin-publisher",
        private_key=private,
    )
    with pytest.raises(PluginPackageError, match="startup .pth"):
        discover_plugin_package(
            signed_pth,
            wheelhouse=pth_wheelhouse,
            trust_store={"plugin-publisher": private.public_key()},
        )


def test_plugin_package_cli_signs_then_discovers_explicit_manifest(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    manifest, wheelhouse, _installed = _fixture(tmp_path, monkeypatch)
    manifest_path = tmp_path / "plugin-manifest.json"
    manifest_path.write_bytes(manifest.canonical_bytes())
    private = Ed25519PrivateKey.generate()
    private_path = tmp_path / "private.pem"
    public_path = tmp_path / "public.pem"
    private_path.write_bytes(
        private.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    public_path.write_bytes(
        private.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    statement = tmp_path / "signed-plugin.json"
    assert (
        export_main(
            [
                "sign-plugin-package",
                str(manifest_path),
                "--key-id",
                "plugin-publisher",
                "--private-key",
                str(private_path),
                "--output",
                str(statement),
            ]
        )
        == 0
    )
    assert (
        export_main(
            [
                "discover-plugin-package",
                "--statement",
                str(statement),
                "--wheelhouse",
                str(wheelhouse),
                "--trusted-key",
                f"plugin-publisher={public_path}",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "plugin package sign: PASS" in output
    assert "engine_provider:fixture" in output


def test_plugin_sdk_import_does_not_eagerly_load_cryptography() -> None:
    repo = Path(__file__).resolve().parents[1]
    script = """
import builtins
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'cryptography' or name.startswith('cryptography.'):
        raise RuntimeError('cryptography import is forbidden')
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
from enginetailor.plugin_sdk import PLUGIN_SDK_VERSION
print(PLUGIN_SDK_VERSION)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == PLUGIN_SDK_VERSION
