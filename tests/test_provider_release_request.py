from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from enginetailor.artifacts.plugin_package import (
    PluginPackageSignatureError,
    SignedPluginPackageManifest,
    verify_plugin_package_manifest,
)
from orchestrate.exporter.cli import main as export_main
from orchestrate.exporter.contract import ExportError
from orchestrate.exporter.release_request import (
    fulfill_provider_plugin_release_request,
    load_provider_plugin_release_request,
)

# The capsule-admission fixture under
# runs/qwen35-122b-a10b-fp8-sm100-tp2-p0/capsule-admission-v1/ is not bundled in the public release.
_CAPSULE = Path(__file__).parents[1] / "runs/qwen35-122b-a10b-fp8-sm100-tp2-p0/capsule-admission-v1"
if not _CAPSULE.is_dir():
    import unittest as _ut
    raise _ut.SkipTest("capsule-admission-v1 fixture is not bundled")


_SOURCE = (
    Path(__file__).parents[1]
    / "runs/qwen35-122b-a10b-fp8-sm100-tp2-p0/capsule-admission-v1"
)


def _copy_request(tmp_path: Path) -> tuple[Path, Path]:
    release = tmp_path / "target-release"
    release.mkdir()
    shutil.copy2(_SOURCE / "release-request.json", release)
    shutil.copy2(_SOURCE / "plugin-package-manifest.json", release)
    shutil.copytree(_SOURCE / "wheelhouse", release / "wheelhouse")
    return release, release / "release-request.json"


def _canonical(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode()


def _private_key(path: Path) -> Ed25519PrivateKey:
    private = Ed25519PrivateKey.generate()
    path.write_bytes(
        private.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return private


def test_loads_real_target_request_without_importing_plugin(tmp_path) -> None:
    release, request_path = _copy_request(tmp_path)

    request = load_provider_plugin_release_request(request_path)

    assert request.path == request_path.resolve()
    assert request.manifest_path == (release / "plugin-package-manifest.json").resolve()
    assert request.wheelhouse_path == (release / "wheelhouse").resolve()
    assert request.output_path == Path("provider-plugin.signed.json")
    assert request.manifest.distribution == "enginetailor-qwen35-sglang-tp2-provider"
    assert request.summary()["wheel_count"] == 1
    assert request.summary()["product_win"] is False


def test_owner_fulfills_exact_request_without_persisting_private_key(tmp_path) -> None:
    release, request_path = _copy_request(tmp_path)
    owner_private_path = tmp_path / "owner-secrets" / "provider-owner.pem"
    owner_private_path.parent.mkdir()
    private = _private_key(owner_private_path)
    output = release / "provider-plugin.signed.json"

    published, signed = fulfill_provider_plugin_release_request(
        request_path,
        key_id="provider-owner-2026",
        private_key=private,
        output=output,
    )

    assert published == output.resolve()
    decoded = SignedPluginPackageManifest.from_json_bytes(output.read_bytes())
    assert decoded == signed
    assert (
        verify_plugin_package_manifest(
            decoded,
            {"provider-owner-2026": private.public_key()},
        )
        == signed.manifest
    )
    with pytest.raises(PluginPackageSignatureError, match="not trusted"):
        verify_plugin_package_manifest(
            decoded,
            {"another-owner": Ed25519PrivateKey.generate().public_key()},
        )
    released_bytes = b"".join(
        path.read_bytes() for path in release.rglob("*") if path.is_file()
    )
    assert b"PRIVATE KEY" not in released_bytes
    assert owner_private_path.name.encode() not in released_bytes


def test_request_rejects_unknown_fields_and_noncanonical_json(tmp_path) -> None:
    _release, request_path = _copy_request(tmp_path)
    value = json.loads(request_path.read_bytes())
    value["agent_note"] = "trust me"
    request_path.write_bytes(_canonical(value))
    with pytest.raises(ExportError, match="invalid schema"):
        load_provider_plugin_release_request(request_path)

    value.pop("agent_note")
    request_path.write_text(json.dumps(value, indent=2) + "\n")
    with pytest.raises(ExportError, match="not canonical"):
        load_provider_plugin_release_request(request_path)


def test_request_cannot_claim_a_product_win(tmp_path) -> None:
    _release, request_path = _copy_request(tmp_path)
    value = json.loads(request_path.read_bytes())
    value["product_win"] = True
    request_path.write_bytes(_canonical(value))

    with pytest.raises(ExportError, match="authority fields"):
        load_provider_plugin_release_request(request_path)


@pytest.mark.parametrize("target", ["manifest", "wheel"])
def test_request_rejects_target_byte_tampering(tmp_path, target: str) -> None:
    release, request_path = _copy_request(tmp_path)
    if target == "manifest":
        changed = release / "plugin-package-manifest.json"
    else:
        changed = next((release / "wheelhouse").glob("*.whl"))
    changed.write_bytes(changed.read_bytes() + b"tamper")

    with pytest.raises(ExportError, match="manifest hash|package closure"):
        load_provider_plugin_release_request(request_path)


def test_request_rejects_symlinked_inputs_and_output_inside_wheelhouse(
    tmp_path,
) -> None:
    release, request_path = _copy_request(tmp_path)
    manifest = release / "plugin-package-manifest.json"
    real_manifest = release / "real-manifest.json"
    manifest.rename(real_manifest)
    manifest.symlink_to(real_manifest.name)
    with pytest.raises(ExportError, match="symlink"):
        load_provider_plugin_release_request(request_path)

    manifest.unlink()
    real_manifest.rename(manifest)
    value = json.loads(request_path.read_bytes())
    value["requested_signature"]["output_path"] = "wheelhouse/signed.json"
    request_path.write_bytes(_canonical(value))
    with pytest.raises(ExportError, match="locked wheelhouse"):
        load_provider_plugin_release_request(request_path)


def test_fulfillment_rejects_wrong_output_and_never_overwrites(tmp_path) -> None:
    release, request_path = _copy_request(tmp_path)
    private = Ed25519PrivateKey.generate()
    requested_output = release / "provider-plugin.signed.json"

    with pytest.raises(ExportError, match="output path differs"):
        fulfill_provider_plugin_release_request(
            request_path,
            key_id="owner",
            private_key=private,
            output=tmp_path / requested_output.name,
        )
    assert not requested_output.exists()

    with pytest.raises(ExportError, match="key placeholder"):
        fulfill_provider_plugin_release_request(
            request_path,
            key_id="<owner-assigned>",
            private_key=private,
            output=requested_output,
        )
    assert not requested_output.exists()

    requested_output.write_bytes(b"owner-existing-evidence")
    with pytest.raises(FileExistsError, match="already exists"):
        fulfill_provider_plugin_release_request(
            request_path,
            key_id="owner",
            private_key=private,
            output=requested_output,
        )
    assert requested_output.read_bytes() == b"owner-existing-evidence"


def test_provider_release_request_cli_inspects_and_fulfills(tmp_path, capsys) -> None:
    release, request_path = _copy_request(tmp_path)
    private_path = tmp_path / "owner.pem"
    private = _private_key(private_path)
    output = release / "provider-plugin.signed.json"

    assert export_main(["inspect-provider-release-request", str(request_path)]) == 0
    inspected = capsys.readouterr().out
    assert '"status": "awaiting-owner-signature"' in inspected
    assert '"private_key_policy"' in inspected
    assert (
        export_main(
            [
                "fulfill-provider-release-request",
                str(request_path),
                "--key-id",
                "provider-owner-cli",
                "--private-key",
                str(private_path),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    fulfilled = capsys.readouterr().out
    assert "provider release request fulfill: PASS" in fulfilled
    assert str(private_path) not in fulfilled
    signed = SignedPluginPackageManifest.from_json_bytes(output.read_bytes())
    assert (
        verify_plugin_package_manifest(
            signed,
            {"provider-owner-cli": private.public_key()},
        )
        == signed.manifest
    )


def test_provider_release_request_cli_rejects_private_key_symlink(
    tmp_path,
    capsys,
) -> None:
    release, request_path = _copy_request(tmp_path)
    real_private = tmp_path / "real-owner.pem"
    _private_key(real_private)
    linked_private = tmp_path / "linked-owner.pem"
    linked_private.symlink_to(real_private.name)
    output = release / "provider-plugin.signed.json"

    assert (
        export_main(
            [
                "fulfill-provider-release-request",
                str(request_path),
                "--key-id",
                "owner",
                "--private-key",
                str(linked_private),
                "--output",
                str(output),
            ]
        )
        == 1
    )
    assert "must not be a symlink" in capsys.readouterr().err
    assert not output.exists()
