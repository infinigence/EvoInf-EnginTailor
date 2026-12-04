from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from enginetailor.artifacts import SupplyChainProvenance
from enginetailor.artifacts.catalog import CapsuleCatalog
from enginetailor.control_plane import CatalogDeploymentController, DeploymentControlError
from enginetailor.runtime import DeploymentPolicy, LocalRuntimeHost
from orchestrate.exporter.artifact_materializer import (
    DockerOciArtifactTransport,
    SignedOciArtifactMaterializer,
)
from orchestrate.exporter.artifact_resolver import OciSignedArtifactResolver
from orchestrate.exporter.common import copy_regular_tree
from orchestrate.exporter.contract import ExportError
from orchestrate.exporter.supply_chain import (
    _oci_release_dockerfile,
    read_signed_supply_chain,
)
from tests.test_local_artifact_resolver import _release


class _CopyTransport:
    def __init__(self, capsule: Path, wheelhouse: Path) -> None:
        self._capsule = capsule
        self._wheelhouse = wheelhouse
        self.calls: list[tuple[str, str]] = []

    def materialize(self, *, image: str, platform: str, destination: Path) -> None:
        self.calls.append((image, platform))
        copy_regular_tree(self._capsule, destination / "capsule")
        copy_regular_tree(self._wheelhouse, destination / "wheelhouse")


def test_oci_release_image_retains_the_signed_capsule_and_wheelhouse() -> None:
    dockerfile = _oci_release_dockerfile(
        SupplyChainProvenance(
            package_index_url="https://packages.example/simple",
            base_image="registry.example/runtime@sha256:" + "f" * 64,
            image_reference="registry.example/enginetailor/release:tag",
            platform="linux/amd64",
        )
    )

    assert "COPY capsule /opt/enginetailor-release/capsule" in dockerfile
    assert "COPY wheelhouse /opt/enginetailor-release/wheelhouse" in dockerfile
    assert "rm -rf /opt/enginetailor-release" not in dockerfile
    assert "WORKDIR /opt/enginetailor-release/capsule/payload" in dockerfile


def _resolver(tmp_path, *, trusted=True):
    entry, artifact, signer = _release(tmp_path)
    signed = read_signed_supply_chain(artifact.statement)
    transport = _CopyTransport(artifact.capsule, artifact.wheelhouse)
    trust_key = (
        signer.public_key()
        if trusted
        else Ed25519PrivateKey.generate().public_key()
    )
    materializer = SignedOciArtifactMaterializer(
        cache_root=tmp_path / "artifact-cache",
        transport=transport,
        trust_store={"capsule-root": trust_key},
    )
    resolver = OciSignedArtifactResolver(
        releases={entry.descriptor.capsule_id: signed},
        model_dirs={entry.descriptor.capsule_id: artifact.model_dir},
        materializer=materializer,
        capsule_trust_store={"capsule-root": signer.public_key()},
    )
    return entry, artifact, signed, transport, materializer, resolver, signer


def test_oci_resolver_materializes_once_then_activates_through_host(tmp_path) -> None:
    entry, _artifact, _signed, transport, _materializer, resolver, signer = (
        _resolver(tmp_path)
    )
    catalog = CapsuleCatalog()
    (
        catalog.transaction()
        .register(entry)
        .bind("fixture", entry.descriptor.capsule_id)
        .commit()
    )

    class Engine:
        def close(self):
            self.closed = True

    host = LocalRuntimeHost(
        engine_factory=lambda _plan, _model_dir: Engine(),
        supply_chain_trust_store={"capsule-root": signer.public_key()},
        require_signed_capsules=True,
    )
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=resolver,
    )

    first = controller.activate("fixture", DeploymentPolicy())[0]
    assert controller.route("fixture", "tenant", DeploymentPolicy()).binding == first
    resolver.resolve(entry)
    assert transport.calls == [
        (
            entry.uri.removeprefix("oci://"),
            "linux/amd64",
        )
    ]
    assert host.unload(entry.descriptor.capsule_id)
    host.close()


def test_oci_materializer_verifies_trust_before_transport(tmp_path) -> None:
    entry, _artifact, _signed, transport, _materializer, resolver, _signer = (
        _resolver(tmp_path, trusted=False)
    )

    with pytest.raises(DeploymentControlError, match="trust verification failed"):
        resolver.resolve(entry)
    assert transport.calls == []


def test_oci_resolver_rejects_catalog_uri_before_transport(tmp_path) -> None:
    entry, _artifact, _signed, transport, _materializer, resolver, _signer = (
        _resolver(tmp_path)
    )

    with pytest.raises(DeploymentControlError, match="Catalog URI"):
        resolver.resolve(replace(entry, uri=entry.uri + "-drift"))
    assert transport.calls == []


def test_oci_materializer_fails_closed_on_corrupt_cache(tmp_path) -> None:
    entry, _artifact, signed, transport, materializer, _resolver_value, _signer = (
        _resolver(tmp_path)
    )
    cached = materializer.materialize(signed)
    wheel = next(cached.wheelhouse.glob("*.whl"))
    wheel.write_bytes(wheel.read_bytes() + b"tamper")

    with pytest.raises(ExportError, match="supply-chain verification failed"):
        materializer.materialize(signed)
    assert len(transport.calls) == 1
    assert entry.descriptor.capsule_id


def test_oci_materializer_prunes_only_bounded_unretained_entries(tmp_path) -> None:
    _entry, _artifact, signed, _transport, materializer, _resolver_value, _signer = (
        _resolver(tmp_path)
    )
    cached = materializer.materialize(signed)

    assert materializer.prune(retain_digests=set(), max_remove=0) == ()
    assert cached.cache_entry.exists()
    assert materializer.prune(retain_digests=set(), max_remove=1) == (
        signed.statement.oci_digest,
    )
    assert not cached.cache_entry.exists()


def test_docker_transport_inspects_and_extracts_with_explicit_environment(
    tmp_path,
    monkeypatch,
) -> None:
    digest = "sha256:" + "a" * 64
    image = "registry.example/enginetailor/release:tag@" + digest
    calls: list[list[str]] = []

    def run(command, **_kwargs):
        command = [str(value) for value in command]
        calls.append(command)
        if command[1:4] == ["buildx", "imagetools", "inspect"]:
            output = json.dumps(digest)
        else:
            output = ""
        return subprocess.CompletedProcess(command, 0, output)

    monkeypatch.setattr(subprocess, "run", run)
    destination = tmp_path.resolve()
    # The transport rejects a symlinked executable (`shutil.which("true")` is
    # /usr/bin/true, a symlink on ubuntu). The subprocess call is mocked here,
    # so a local regular file exercises the same code path on every platform.
    fake_docker = tmp_path / "docker"
    fake_docker.write_text("#!/bin/sh\nexit 0\n")
    fake_docker.chmod(0o755)
    DockerOciArtifactTransport(
        fake_docker,
        environment={"DOCKER_CONFIG": "/operator/credentials"},
    ).materialize(
        image=image,
        platform="linux/amd64",
        destination=destination,
    )

    assert [command[1:3] for command in calls] == [
        ["buildx", "imagetools"],
        ["buildx", "build"],
    ]
    assert calls[0][4] == image
    assert "type=local,dest=" + str(destination) in calls[1]
