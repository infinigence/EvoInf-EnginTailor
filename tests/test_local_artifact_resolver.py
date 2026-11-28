from __future__ import annotations

from dataclasses import replace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from enginetailor.artifacts import (
    CapsuleCatalogEntry,
    CapsuleStatus,
    SupplyChainProvenance,
)
from enginetailor.artifacts.catalog import CapsuleCatalog
from enginetailor.control_plane import (
    CatalogDeploymentController,
    DeploymentControlError,
)
from enginetailor.runtime import DeploymentPolicy, LocalRuntimeHost
from orchestrate.exporter.artifact_resolver import (
    LocalSignedArtifactResolver,
    LocalSignedCapsuleArtifact,
)
from orchestrate.exporter.capsule import seal_bundle, verify_capsule
from orchestrate.exporter.supply_chain import (
    publish_signed_supply_chain,
    sign_capsule_supply_chain,
)
from tests.test_export_v2_bundle import _make_v2_bundle


def _release(tmp_path):
    bundle, _plan = _make_v2_bundle(tmp_path)
    capsule = seal_bundle(bundle, tmp_path / "capsule")
    descriptor = verify_capsule(capsule)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    wheelhouse = tmp_path / "runtime-wheelhouse"
    wheelhouse.mkdir()
    (wheelhouse / "runtime-1.0-py3-none-any.whl").write_bytes(b"runtime")
    signer = Ed25519PrivateKey.generate()
    provenance = SupplyChainProvenance(
        package_index_url="https://packages.example/simple",
        base_image="registry.example/runtime@sha256:" + "a" * 64,
        image_reference="registry.example/enginetailor/fixture:release",
        platform="linux/amd64",
    )
    signed = sign_capsule_supply_chain(
        capsule,
        wheelhouse=wheelhouse,
        oci_digest="sha256:" + "b" * 64,
        key_id="capsule-root",
        private_key=signer,
        provenance=provenance,
    )
    statement = publish_signed_supply_chain(
        signed,
        tmp_path / "capsule.signed.json",
    )
    uri = f"oci://{provenance.image_reference}@{signed.statement.oci_digest}"
    entry = CapsuleCatalogEntry(
        descriptor=descriptor,
        status=CapsuleStatus.PRODUCTION,
        uri=uri,
        aliases=("fixture",),
    )
    artifact = LocalSignedCapsuleArtifact(
        capsule=capsule,
        model_dir=model_dir,
        statement=statement,
        wheelhouse=wheelhouse,
    )
    return entry, artifact, signer


def test_local_signed_artifact_resolver_joins_catalog_to_runtime_host(
    tmp_path,
) -> None:
    entry, artifact, signer = _release(tmp_path)
    resolver = LocalSignedArtifactResolver(
        artifacts={entry.descriptor.capsule_id: artifact},
        capsule_trust_store={"capsule-root": signer.public_key()},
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

    binding = controller.activate("fixture", DeploymentPolicy())[0]
    routed = controller.route("fixture", "tenant-a", DeploymentPolicy())
    assert binding.entry == entry
    assert routed.binding.instance is binding.instance
    assert host.unload(entry.descriptor.capsule_id)
    host.close()


def test_local_signed_artifact_resolver_rejects_catalog_and_trust_drift(
    tmp_path,
) -> None:
    entry, artifact, signer = _release(tmp_path)
    resolver = LocalSignedArtifactResolver(
        artifacts={entry.descriptor.capsule_id: artifact},
        capsule_trust_store={"capsule-root": signer.public_key()},
    )

    with pytest.raises(DeploymentControlError, match="Catalog URI differs"):
        resolver.resolve(replace(entry, uri=entry.uri + "-other"))
    with pytest.raises(DeploymentControlError, match="descriptor differs"):
        resolver.resolve(
            replace(
                entry,
                descriptor=replace(entry.descriptor, plan_hash="f" * 64),
            )
        )

    untrusted = LocalSignedArtifactResolver(
        artifacts={entry.descriptor.capsule_id: artifact},
        capsule_trust_store={
            "capsule-root": Ed25519PrivateKey.generate().public_key()
        },
    )
    with pytest.raises(DeploymentControlError, match="resolution failed"):
        untrusted.resolve(entry)


def test_local_signed_artifact_resolver_rejects_symlinked_operator_inputs(
    tmp_path,
) -> None:
    entry, artifact, signer = _release(tmp_path)
    linked_statement = tmp_path / "linked-statement.json"
    linked_statement.symlink_to(artifact.statement.name)
    resolver = LocalSignedArtifactResolver(
        artifacts={
            entry.descriptor.capsule_id: replace(
                artifact,
                statement=linked_statement,
            )
        },
        capsule_trust_store={"capsule-root": signer.public_key()},
    )

    with pytest.raises(DeploymentControlError, match="must not be a symlink"):
        resolver.resolve(entry)


def test_local_signed_artifact_resolver_requires_v2_oci_provenance(
    tmp_path,
) -> None:
    entry, artifact, signer = _release(tmp_path)
    unsigned_provenance = sign_capsule_supply_chain(
        artifact.capsule,
        wheelhouse=artifact.wheelhouse,
        oci_digest="sha256:" + "c" * 64,
        key_id="capsule-root",
        private_key=signer,
    )
    statement = publish_signed_supply_chain(
        unsigned_provenance,
        tmp_path / "v1-capsule.signed.json",
    )
    resolver = LocalSignedArtifactResolver(
        artifacts={
            entry.descriptor.capsule_id: replace(
                artifact,
                statement=statement,
            )
        },
        capsule_trust_store={"capsule-root": signer.public_key()},
    )

    with pytest.raises(DeploymentControlError, match="requires V2"):
        resolver.resolve(entry)
