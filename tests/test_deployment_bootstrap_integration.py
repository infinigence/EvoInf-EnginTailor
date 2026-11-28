from __future__ import annotations

import asyncio
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from cryptography.hazmat.primitives import serialization

from enginetailor.artifacts import (
    CapsuleCatalog,
    CatalogAsgiApplication,
    LocalCatalogStorage,
    LocalSignedReleaseIndex,
    ReleaseIndexAsgiApplication,
)
from enginetailor.control_plane import (
    CapsuleModelDirectory,
    DeploymentBootstrapManifest,
    DeploymentHealthConfig,
    DeploymentPolicyAsgiApplication,
    DeploymentPolicyAuthority,
    DeploymentReclamationError,
    DeploymentServiceConfig,
    LocalDeploymentPolicyStorage,
    LocalReplicaMembershipStorage,
    OciBootstrapConfig,
    RemoteAuthorityConfig,
    ReplicaClientConfig,
    ReplicaMembershipAsgiApplication,
    TrustedKeyFile,
)
from enginetailor.runtime import DeploymentPolicy
from orchestrate.deployment_bootstrap import assemble_deployment
from orchestrate.exporter.common import copy_regular_tree
from orchestrate.exporter.supply_chain import read_signed_supply_chain
from tests.test_local_artifact_resolver import _release


async def _asgi_request(app, method, path, *, headers=(), body=b""):
    received = False
    sent = []

    async def receive():
        nonlocal received
        if received:
            return {"type": "http.disconnect"}
        received = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        sent.append(message)

    await app(
        {
            "type": "http",
            "method": method,
            "path": path,
            "headers": list(headers),
        },
        receive,
        send,
    )
    start = next(item for item in sent if item["type"] == "http.response.start")
    response_body = b"".join(
        item.get("body", b"")
        for item in sent
        if item["type"] == "http.response.body"
    )
    return start["status"], response_body


def _wire_headers(headers):
    return tuple(
        (name.encode("ascii"), value.encode("utf-8"))
        for name, value in headers.items()
    )


class _CatalogAsgiTransport:
    def __init__(self, app, events) -> None:
        self.app = app
        self.events = events

    def request(self, method, url, headers, body, timeout_seconds):
        self.events.append(("catalog", method, url))
        return asyncio.run(
            _asgi_request(
                self.app,
                method,
                urlsplit(url).path,
                headers=_wire_headers(headers),
                body=b"" if body is None else body,
            )
        )


class _PolicyAsgiTransport(_CatalogAsgiTransport):
    pass


class _ReplicaMembershipAsgiTransport(_CatalogAsgiTransport):
    def request(
        self,
        method,
        url,
        headers,
        body,
        timeout_seconds,
        max_response_bytes,
    ):
        del max_response_bytes
        return super().request(method, url, headers, body, timeout_seconds)


class _ReleaseAsgiTransport:
    def __init__(self, app, events) -> None:
        self.app = app
        self.events = events

    def request(self, url, headers, timeout_seconds, max_response_bytes):
        self.events.append(("release", "GET", url))
        return asyncio.run(
            _asgi_request(
                self.app,
                "GET",
                urlsplit(url).path,
                headers=_wire_headers(headers),
            )
        )


class _CopyOciTransport:
    def __init__(self, capsule: Path, wheelhouse: Path, events) -> None:
        self.capsule = capsule
        self.wheelhouse = wheelhouse
        self.events = events
        self.calls = []

    def materialize(self, *, image, platform, destination):
        self.events.append(("oci", platform, image))
        self.calls.append((image, platform, destination))
        copy_regular_tree(self.capsule, destination / "capsule")
        copy_regular_tree(self.wheelhouse, destination / "wheelhouse")


def _write_token(path: Path, value: str) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    path.chmod(0o600)


def test_owner_bootstrap_closes_catalog_release_oci_host_and_routing_chain(
    tmp_path,
) -> None:
    release_root = tmp_path / "release"
    release_root.mkdir()
    entry, artifact, signer = _release(release_root)
    signed = read_signed_supply_chain(artifact.statement)

    catalog_token = "catalog-" + "c" * 32
    release_token = "release-" + "r" * 32
    policy_token = "policy-" + "p" * 32
    membership_token = "membership-" + "m" * 32
    gateway_token = "gateway-" + "g" * 32
    catalog_storage = LocalCatalogStorage((tmp_path / "catalog").resolve())
    catalog = CapsuleCatalog(catalog_storage)
    catalog.transaction().register(entry).commit()
    catalog_app = CatalogAsgiApplication(
        catalog_storage,
        bearer_token=catalog_token,
    )

    release_index = LocalSignedReleaseIndex(
        (tmp_path / "release-index").resolve(),
        trust_store={"capsule-root": signer.public_key()},
    )
    release_index.publish(entry, signed)
    release_app = ReleaseIndexAsgiApplication(
        release_index,
        bearer_token=release_token,
    )

    original_policy = DeploymentPolicy(
        max_queue_size=17,
        request_timeout_ms=2_000,
        drain_timeout_ms=5_000,
        priority_levels=2,
    )
    policy_storage = LocalDeploymentPolicyStorage(
        (tmp_path / "deployment-policies").resolve()
    )
    policy_authority = DeploymentPolicyAuthority(policy_storage)
    policy_authority.transaction(catalog_revision=1).bind(
        "fixture", original_policy
    ).commit()
    policy_app = DeploymentPolicyAsgiApplication(
        policy_storage,
        bearer_token=policy_token,
    )
    membership_storage = LocalReplicaMembershipStorage(
        (tmp_path / "replica-membership").resolve()
    )
    membership_app = ReplicaMembershipAsgiApplication(
        membership_storage,
        bearer_token=membership_token,
    )

    catalog_token_file = (tmp_path / "catalog.token").resolve()
    release_token_file = (tmp_path / "release.token").resolve()
    policy_token_file = (tmp_path / "policy.token").resolve()
    membership_token_file = (tmp_path / "membership.token").resolve()
    gateway_token_file = (tmp_path / "gateway.token").resolve()
    _write_token(catalog_token_file, catalog_token)
    _write_token(release_token_file, release_token)
    _write_token(policy_token_file, policy_token)
    _write_token(membership_token_file, membership_token)
    _write_token(gateway_token_file, gateway_token)

    capsule_key_file = (tmp_path / "capsule-root.pem").resolve()
    capsule_key_file.write_bytes(
        signer.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    environment_file = (tmp_path / "oci-environment.json").resolve()
    environment_file.write_bytes(b"{}\n")
    environment_file.chmod(0o600)

    manifest = DeploymentBootstrapManifest(
        catalog=RemoteAuthorityConfig(
            "https://catalog.example",
            catalog_token_file,
        ),
        release_index=RemoteAuthorityConfig(
            "https://releases.example",
            release_token_file,
            max_response_bytes=1024 * 1024,
        ),
        policy_authority=RemoteAuthorityConfig(
            "https://policies.example",
            policy_token_file,
            max_response_bytes=1024 * 1024,
        ),
        capsule_trust_keys=(
            TrustedKeyFile("capsule-root", capsule_key_file),
        ),
        provider_plugin_trust_keys=(),
        oci=OciBootstrapConfig(
            cache_root=(tmp_path / "oci-cache").resolve(),
            docker_executable=Path("/bin/true"),
            environment_file=environment_file,
            model_directories=(
                CapsuleModelDirectory(
                    entry.descriptor.capsule_id,
                    artifact.model_dir.resolve(),
                ),
            ),
        ),
        policies=(),
        service=DeploymentServiceConfig(poll_interval_ms=10),
        health=DeploymentHealthConfig(),
        replica_client=ReplicaClientConfig(
            membership_authority=RemoteAuthorityConfig(
                "https://membership.example",
                membership_token_file,
            ),
            gateway_bearer_token_file=gateway_token_file,
            poll_interval_ms=10,
        ),
    )

    events = []
    oci_transport = _CopyOciTransport(
        artifact.capsule,
        artifact.wheelhouse,
        events,
    )

    class Engine:
        policy = None
        closed = False

        def configure_deployment(self, policy):
            self.policy = policy

        def drain(self, _timeout_ms):
            if self.policy == original_policy and not old_drain_failures:
                old_drain_failures.append(True)
                raise TimeoutError("old policy generation remains busy")

        def close(self):
            self.closed = True

    engines = []
    old_drain_failures = []

    def engine_factory(_plan, _model_dir):
        engine = Engine()
        engines.append(engine)
        return engine

    def assemble():
        return assemble_deployment(
            manifest,
            catalog_transport=_CatalogAsgiTransport(catalog_app, events),
            release_transport=_ReleaseAsgiTransport(release_app, events),
            policy_transport=_PolicyAsgiTransport(policy_app, events),
            replica_membership_transport=_ReplicaMembershipAsgiTransport(
                membership_app, events
            ),
            oci_transport=oci_transport,
            engine_factory=engine_factory,
        )

    assembly = assemble()
    try:
        step = assembly.supervisor.step()
        assert step.applied
        assert step.observed_revision == 1
        assert step.observed_policy_revision == 1
        assert assembly.supervisor.state().in_sync
        assert assembly.replica_converger is not None
        assert assembly.generation_gateway is assembly.replica_converger.gateway
        assert assembly.replica_converger.status().converged
        assert assembly.controller.loaded_capsule_ids() == (
            entry.descriptor.capsule_id,
        )

        routed = assembly.controller.route("fixture", "tenant-a", original_policy)
        assert routed.binding.entry == entry
        assert routed.binding.instance.identity.capsule_id == (
            entry.descriptor.capsule_id
        )
        assert routed.binding.instance.engine is engines[0]

        release_position = next(
            index for index, event in enumerate(events) if event[0] == "release"
        )
        oci_position = next(
            index for index, event in enumerate(events) if event[0] == "oci"
        )
        assert release_position < oci_position
        assert len(oci_transport.calls) == 1
        assert oci_transport.calls[0][0] == (
            signed.statement.provenance.image_reference
            + "@"
            + signed.statement.oci_digest
        )

        no_op = assembly.supervisor.step()
        assert not no_op.applied
        assert len(oci_transport.calls) == 1

        replacement_policy = DeploymentPolicy(
            max_queue_size=31,
            request_timeout_ms=3_000,
            drain_timeout_ms=7_000,
            priority_levels=3,
        )
        policy_authority.transaction(catalog_revision=1).bind(
            "fixture", replacement_policy
        ).commit()
        with pytest.raises(DeploymentReclamationError):
            assembly.supervisor.step()

        replacement = assembly.controller.route(
            "fixture", "during-reclamation", replacement_policy
        )
        assert replacement.binding.instance is not routed.binding.instance
        assert replacement.binding.deployment_generation != (
            routed.binding.deployment_generation
        )
        metric_status, metric_body = asyncio.run(
            _asgi_request(assembly.health_app, "GET", "/metrics")
        )
        metric_text = metric_body.decode()
        assert metric_status == 200
        assert "enginetailor_deployment_observed_policy_revision 2" in metric_text
        assert "enginetailor_deployment_applied_policy_revision 1" in metric_text
        assert f'generation="{routed.binding.deployment_generation}"' in metric_text
        assert (
            f'generation="{replacement.binding.deployment_generation}"'
            in metric_text
        )
        assert 'state="active"' in metric_text
        assert 'state="retired"' in metric_text
        assert "enginetailor_deployment_reclamation_failed" in metric_text
        assert "enginetailor_replica_membership_applied_revision 0" in metric_text
        assert 'error_type="TimeoutError"' in metric_text

        retried = assembly.supervisor.step()
        assert retried.applied
        assert retried.observed_policy_revision == 2
        assert assembly.host.loaded_generations() == (
            (
                entry.descriptor.capsule_id,
                replacement.binding.deployment_generation,
            ),
        )
    finally:
        outcome = assembly.service.shutdown()

    assert outcome.unloaded_capsule_ids == (entry.descriptor.capsule_id,)
    assert all(engine.closed for engine in engines)

    restarted = assemble()
    try:
        restored = restarted.supervisor.step()
        assert restored.applied
        assert restored.observed_policy_revision == 2
        rebound = restarted.controller.route(
            "fixture", "after-restart", replacement_policy
        )
        assert rebound.binding.deployment_generation == (
            replacement.binding.deployment_generation
        )
        assert rebound.binding.instance is not replacement.binding.instance
        restarted_metrics = asyncio.run(
            _asgi_request(restarted.health_app, "GET", "/metrics")
        )[1].decode()
        assert f'generation="{rebound.binding.deployment_generation}"' in (
            restarted_metrics
        )
        assert "enginetailor_deployment_applied_policy_revision 2" in restarted_metrics
    finally:
        restarted.service.shutdown()

    assert len(oci_transport.calls) == 1
