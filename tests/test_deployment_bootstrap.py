from __future__ import annotations

import json
import os
import signal
import ssl
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from enginetailor.artifacts import CapsuleContractError, CatalogRoute, CatalogSnapshot
from enginetailor.control_plane import (
    AliasDeploymentPolicy,
    CapsuleModelDirectory,
    DeploymentBootstrapManifest,
    DeploymentControlError,
    DeploymentHealthConfig,
    DeploymentPolicySnapshot,
    DeploymentServiceConfig,
    DeploymentServiceLifecycle,
    OciBootstrapConfig,
    RemoteAuthorityConfig,
    ReplicaClientConfig,
    ReplicaGatewayAsgiApplication,
    ReplicaGatewayListenerConfig,
    ReplicaMembershipSnapshot,
    TrustedKeyFile,
)
from enginetailor.inference_listener import (
    InferenceListenerManifest,
    InferencePrincipalFile,
    InferenceTenantPolicy,
)
from enginetailor.openai_gateway import OpenAIGatewayAlias, OpenAIGatewayAsgiApplication
from enginetailor.runtime import DeploymentPolicy
from orchestrate.deployment_bootstrap import (
    UvicornDeploymentHealthServer,
    UvicornDeploymentInferenceServer,
    UvicornDeploymentReplicaGatewayServer,
    assemble_deployment,
    build_parser,
    main,
    read_deployment_bootstrap_manifest,
    read_oci_environment_file,
    run_deployment_from_manifest,
    run_deployment_process,
)
from orchestrate.exporter.common import copy_regular_tree
from orchestrate.exporter.supply_chain import read_signed_supply_chain
from tests.test_local_artifact_resolver import _release


def _manifest(tmp_path) -> DeploymentBootstrapManifest:
    catalog_token = (tmp_path / "catalog.token").resolve()
    release_token = (tmp_path / "release.token").resolve()
    capsule_key = (tmp_path / "capsule.pem").resolve()
    provider_key = (tmp_path / "provider.pem").resolve()
    model_dir = (tmp_path / "model").resolve()
    return DeploymentBootstrapManifest(
        catalog=RemoteAuthorityConfig(
            "https://catalog.example/operator",
            catalog_token,
            timeout_ms=7_000,
        ),
        release_index=RemoteAuthorityConfig(
            "https://releases.example/operator",
            release_token,
            max_response_bytes=1024 * 1024,
        ),
        capsule_trust_keys=(TrustedKeyFile("capsule-root", capsule_key),),
        provider_plugin_trust_keys=(TrustedKeyFile("provider-root", provider_key),),
        oci=OciBootstrapConfig(
            cache_root=(tmp_path / "cache").resolve(),
            docker_executable=(tmp_path / "docker").resolve(),
            environment_file=(tmp_path / "docker.env.json").resolve(),
            model_directories=(
                CapsuleModelDirectory("fixture/" + "a" * 64, model_dir),
            ),
        ),
        policies=(
            AliasDeploymentPolicy(
                "fixture-prod",
                DeploymentPolicy(
                    max_queue_size=91,
                    request_timeout_ms=1_500,
                    drain_timeout_ms=9_000,
                    priority_levels=3,
                ),
            ),
        ),
        service=DeploymentServiceConfig(
            poll_interval_ms=500,
            initial_backoff_ms=100,
            max_backoff_ms=8_000,
            jitter_ratio=0.25,
        ),
        health=DeploymentHealthConfig(),
    )


def test_bootstrap_manifest_is_canonical_roundtrippable_and_credential_free(
    tmp_path,
) -> None:
    manifest = _manifest(tmp_path)
    raw = manifest.to_json_bytes()
    assert DeploymentBootstrapManifest.from_json_bytes(raw) == manifest
    assert raw.endswith(b"\n")
    assert b"bearer_token_file" in raw
    assert b'"bearer_token"' not in raw
    assert b"BEGIN PRIVATE KEY" not in raw
    assert json.loads(raw)["schema"] == "enginetailor.deployment-bootstrap.v1"

    noncanonical = json.dumps(manifest.to_dict(), indent=2).encode()
    with pytest.raises(DeploymentControlError, match="not canonical"):
        DeploymentBootstrapManifest.from_json_bytes(noncanonical)


def test_bootstrap_manifest_rejects_unknown_inline_secret_and_schema_drift(
    tmp_path,
) -> None:
    value = _manifest(tmp_path).to_dict()
    value["catalog"] = dict(value["catalog"])
    value["catalog"].pop("bearer_token_file")
    value["catalog"]["bearer_token"] = "must-not-be-inline"
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    with pytest.raises(DeploymentControlError, match="invalid schema"):
        DeploymentBootstrapManifest.from_json_bytes(raw)

    value = _manifest(tmp_path).to_dict()
    value["schema"] = "enginetailor.deployment-bootstrap.v4"
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    with pytest.raises(DeploymentControlError, match="unsupported"):
        DeploymentBootstrapManifest.from_json_bytes(raw)


def test_bootstrap_v3_replica_config_is_canonical_and_credential_external(
    tmp_path,
) -> None:
    base = _manifest(tmp_path)
    membership = RemoteAuthorityConfig(
        "https://membership.example/operator",
        (tmp_path / "membership.token").resolve(),
    )
    client = ReplicaClientConfig(
        membership_authority=membership,
        gateway_bearer_token_file=(tmp_path / "gateway-client.token").resolve(),
        tls_ca_certificate=(tmp_path / "replica-ca.pem").resolve(),
        poll_interval_ms=250,
    )
    listener = ReplicaGatewayListenerConfig(
        listener=DeploymentHealthConfig(
            host="0.0.0.0",
            port=8445,
            tls_certificate=(tmp_path / "replica.crt").resolve(),
            tls_private_key=(tmp_path / "replica.key").resolve(),
        ),
        bearer_token_file=(tmp_path / "gateway-server.token").resolve(),
    )
    manifest = replace(
        base,
        replica_client=client,
        replica_gateway_listener=listener,
    )
    raw = manifest.to_json_bytes()
    assert json.loads(raw)["schema"] == "enginetailor.deployment-bootstrap.v3"
    assert DeploymentBootstrapManifest.from_json_bytes(raw) == manifest
    assert b"gateway-client.token" in raw
    assert b'"bearer_token":' not in raw

    value = manifest.to_dict()
    value["replica_client"]["inline_bearer_token"] = "forbidden"
    with pytest.raises(DeploymentControlError, match="invalid schema"):
        DeploymentBootstrapManifest.from_json_bytes(
            (
                json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
            ).encode()
        )
    with pytest.raises(DeploymentControlError, match="different ports"):
        replace(
            base,
            replica_gateway_listener=replace(
                listener,
                listener=replace(listener.listener, port=base.health.port),
            ),
        )


def test_bootstrap_manifest_rejects_ambiguous_or_incomplete_operator_intent(
    tmp_path,
) -> None:
    manifest = _manifest(tmp_path)
    with pytest.raises(DeploymentControlError, match="unique by key id"):
        DeploymentBootstrapManifest(
            **{
                **manifest.__dict__,
                "capsule_trust_keys": (
                    manifest.capsule_trust_keys[0],
                    manifest.capsule_trust_keys[0],
                ),
            }
        )
    with pytest.raises(DeploymentControlError, match="at least one"):
        DeploymentBootstrapManifest(**{**manifest.__dict__, "capsule_trust_keys": ()})
    with pytest.raises(DeploymentControlError, match="unique by alias"):
        DeploymentBootstrapManifest(
            **{
                **manifest.__dict__,
                "policies": (manifest.policies[0], manifest.policies[0]),
            }
        )
    with pytest.raises(DeploymentControlError, match="unique by Capsule"):
        OciBootstrapConfig(
            cache_root=manifest.oci.cache_root,
            docker_executable=manifest.oci.docker_executable,
            environment_file=manifest.oci.environment_file,
            model_directories=(
                manifest.oci.model_directories[0],
                manifest.oci.model_directories[0],
            ),
        )


def test_bootstrap_network_and_path_defaults_fail_closed(tmp_path) -> None:
    token = (tmp_path / "token").resolve()
    with pytest.raises(DeploymentControlError, match="HTTPS"):
        RemoteAuthorityConfig("http://catalog.example", token)
    assert RemoteAuthorityConfig(
        "http://127.0.0.1:8081",
        token,
        allow_insecure=True,
    ).allow_insecure
    with pytest.raises(DeploymentControlError, match="absolute"):
        TrustedKeyFile("capsule-root", tmp_path.relative_to(tmp_path) / "key.pem")
    with pytest.raises(DeploymentControlError, match="non-loopback"):
        DeploymentHealthConfig(host="0.0.0.0")
    public = DeploymentHealthConfig(
        host="0.0.0.0",
        tls_certificate=(tmp_path / "health.crt").resolve(),
        tls_private_key=(tmp_path / "health.key").resolve(),
    )
    assert public.tls_private_key is not None


def test_deployment_service_config_has_strict_wire_schema() -> None:
    config = DeploymentServiceConfig(
        poll_interval_ms=12,
        initial_backoff_ms=3,
        max_backoff_ms=99,
        jitter_ratio=0.4,
    )
    assert DeploymentServiceConfig.from_dict(config.to_dict()) == config
    with pytest.raises(DeploymentControlError, match="invalid schema"):
        DeploymentServiceConfig.from_dict(
            {**config.to_dict(), "ambient_retry_override": 1}
        )


def _write_owner_inputs(tmp_path, manifest: DeploymentBootstrapManifest) -> None:
    token_files = [
        manifest.catalog.bearer_token_file,
        manifest.release_index.bearer_token_file,
    ]
    if manifest.policy_authority is not None:
        token_files.append(manifest.policy_authority.bearer_token_file)
    if manifest.replica_client is not None:
        token_files.extend(
            (
                manifest.replica_client.membership_authority.bearer_token_file,
                manifest.replica_client.gateway_bearer_token_file,
            )
        )
    if manifest.replica_gateway_listener is not None:
        token_files.append(manifest.replica_gateway_listener.bearer_token_file)
    for token_file in token_files:
        token_file.write_text("x" * 32 + "\n", encoding="utf-8")
        token_file.chmod(0o600)
    for record in (
        *manifest.capsule_trust_keys,
        *manifest.provider_plugin_trust_keys,
    ):
        key = Ed25519PrivateKey.generate().public_key()
        record.path.write_bytes(
            key.public_bytes(
                serialization.Encoding.PEM,
                serialization.PublicFormat.SubjectPublicKeyInfo,
            )
        )
    environment = {"DOCKER_CONFIG": str((tmp_path / "docker-auth").resolve())}
    manifest.oci.environment_file.write_bytes(
        (json.dumps(environment, sort_keys=True, separators=(",", ":")) + "\n").encode()
    )
    manifest.oci.environment_file.chmod(0o600)
    for record in manifest.oci.model_directories:
        record.path.mkdir(exist_ok=True)
    manifest.oci.docker_executable.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    manifest.oci.docker_executable.chmod(0o700)


class _CatalogTransport:
    def __init__(self) -> None:
        self.calls = []
        self.snapshot = CatalogSnapshot(0, (), ())

    def request(self, method, url, headers, body, timeout_seconds):
        self.calls.append((method, url, dict(headers), body, timeout_seconds))
        snapshot = (
            CatalogSnapshot(0, (), ())
            if url.endswith("/v1/catalog/revisions/0")
            else self.snapshot
        )
        return 200, snapshot.to_json_bytes()


class _ReleaseTransport:
    def __init__(self) -> None:
        self.calls = []

    def request(self, *args):
        self.calls.append(args)
        raise AssertionError("release transport must not run during assembly")


class _PolicyTransport:
    def __init__(self) -> None:
        self.calls = []
        self.snapshot = DeploymentPolicySnapshot(0, 0, ())

    def request(self, method, url, headers, body, timeout_seconds):
        self.calls.append((method, url, dict(headers), body, timeout_seconds))
        return 200, self.snapshot.to_json_bytes()


class _OciTransport:
    def __init__(self) -> None:
        self.calls = []

    def materialize(self, **kwargs):
        self.calls.append(kwargs)
        raise AssertionError("OCI transport must not run during assembly")


class _ReplicaMembershipTransport:
    def request(
        self,
        _method,
        _url,
        _headers,
        _body,
        _timeout_seconds,
        _max_response_bytes,
    ):
        return 200, ReplicaMembershipSnapshot(0, ()).to_json_bytes()


class _UnusedReplicaGatewayTransport:
    def request(self, *_args):
        raise AssertionError("empty membership must not contact a replica")

    def open_stream(self, *_args):
        raise AssertionError("empty membership must not open a replica stream")


def test_deployment_assembly_validates_local_authority_before_network(
    tmp_path,
) -> None:
    manifest = replace(_manifest(tmp_path), policies=())
    _write_owner_inputs(tmp_path, manifest)
    manifest.capsule_trust_keys[0].path.write_text("not a public key", encoding="utf-8")
    catalog_transport = _CatalogTransport()

    with pytest.raises(DeploymentControlError, match="Capsule public key"):
        assemble_deployment(
            manifest,
            catalog_transport=catalog_transport,
            release_transport=_ReleaseTransport(),
            oci_transport=_OciTransport(),
        )
    assert catalog_transport.calls == []


def test_deployment_assembly_connects_control_plane_without_target_execution(
    tmp_path,
) -> None:
    manifest = replace(_manifest(tmp_path), policies=())
    _write_owner_inputs(tmp_path, manifest)
    catalog_transport = _CatalogTransport()
    release_transport = _ReleaseTransport()
    oci_transport = _OciTransport()
    target_calls = []

    assembly = assemble_deployment(
        manifest,
        catalog_transport=catalog_transport,
        release_transport=release_transport,
        oci_transport=oci_transport,
        engine_factory=lambda *_args: target_calls.append("executed"),
    )
    assert len(catalog_transport.calls) == 2
    assert all(
        call[2]["Authorization"] == "Bearer " + "x" * 32
        for call in catalog_transport.calls
    )
    assert release_transport.calls == []
    assert oci_transport.calls == []
    assert target_calls == []
    assert assembly.gateway.active_request_ids() == ()
    assert not assembly.service.status().ready
    assembly.service.shutdown()
    assert not assembly.host.health_snapshot().live


def test_v3_assembly_builds_remote_replica_set_without_target_execution(
    tmp_path,
) -> None:
    base = replace(_manifest(tmp_path), policies=())
    client = ReplicaClientConfig(
        membership_authority=RemoteAuthorityConfig(
            "https://membership.example/operator",
            (tmp_path / "membership.token").resolve(),
        ),
        gateway_bearer_token_file=(tmp_path / "gateway-client.token").resolve(),
        poll_interval_ms=25,
    )
    manifest = replace(base, replica_client=client)
    _write_owner_inputs(tmp_path, manifest)
    target_calls = []
    assembly = assemble_deployment(
        manifest,
        catalog_transport=_CatalogTransport(),
        release_transport=_ReleaseTransport(),
        replica_membership_transport=_ReplicaMembershipTransport(),
        replica_gateway_transport=_UnusedReplicaGatewayTransport(),
        oci_transport=_OciTransport(),
        engine_factory=lambda *_args: target_calls.append("executed"),
    )
    assert assembly.replica_converger is not None
    assert assembly.replica_converger.status().converged
    assert assembly.replica_poll_interval_ms == 25
    assert assembly.generation_gateway is assembly.replica_converger.gateway
    assert assembly.generation_gateway.active_aliases() == ()
    assert target_calls == []
    assembly.service.shutdown()


def test_v3_assembly_shares_private_ca_with_both_replica_transports(
    tmp_path,
    monkeypatch,
) -> None:
    base = replace(_manifest(tmp_path), policies=())
    ca_path = (tmp_path / "replica-ca.pem").resolve()
    client = ReplicaClientConfig(
        membership_authority=RemoteAuthorityConfig(
            "https://membership.example/operator",
            (tmp_path / "membership.token").resolve(),
        ),
        gateway_bearer_token_file=(tmp_path / "gateway-client.token").resolve(),
        tls_ca_certificate=ca_path,
    )
    manifest = replace(base, replica_client=client)
    _write_owner_inputs(tmp_path, manifest)
    ca_path.write_text("test CA placeholder\n", encoding="utf-8")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    monkeypatch.setattr(
        "orchestrate.deployment_bootstrap.ssl.create_default_context",
        lambda *, cafile: context if cafile == str(ca_path) else None,
    )
    observed = []

    class MembershipTransport(_ReplicaMembershipTransport):
        def __init__(self, *, ssl_context):
            observed.append(("membership", ssl_context))

    class GatewayTransport(_UnusedReplicaGatewayTransport):
        def __init__(self, *, ssl_context):
            observed.append(("gateway", ssl_context))

    monkeypatch.setattr(
        "orchestrate.deployment_bootstrap.UrllibReplicaMembershipTransport",
        MembershipTransport,
    )
    monkeypatch.setattr(
        "orchestrate.deployment_bootstrap.UrllibReplicaGatewayTransport",
        GatewayTransport,
    )
    assembly = assemble_deployment(
        manifest,
        catalog_transport=_CatalogTransport(),
        release_transport=_ReleaseTransport(),
        oci_transport=_OciTransport(),
    )
    try:
        assert observed == [("membership", context), ("gateway", context)]
        assert assembly.replica_converger is not None
        assert assembly.replica_converger.status().converged
    finally:
        assembly.service.shutdown()


def test_v2_bootstrap_uses_remote_versioned_policy_authority(tmp_path) -> None:
    base = _manifest(tmp_path)
    policy_config = RemoteAuthorityConfig(
        "https://policies.example/operator",
        (tmp_path / "policy.token").resolve(),
        max_response_bytes=1024 * 1024,
    )
    manifest = replace(
        base,
        policies=(),
        policy_authority=policy_config,
    )
    raw = manifest.to_json_bytes()
    assert json.loads(raw)["schema"] == "enginetailor.deployment-bootstrap.v2"
    assert DeploymentBootstrapManifest.from_json_bytes(raw) == manifest
    _write_owner_inputs(tmp_path, manifest)
    policy_transport = _PolicyTransport()

    assembly = assemble_deployment(
        manifest,
        catalog_transport=_CatalogTransport(),
        release_transport=_ReleaseTransport(),
        policy_transport=policy_transport,
        oci_transport=_OciTransport(),
    )
    assert assembly.policy_authority is not None
    assert len(policy_transport.calls) == 2
    assert all(
        call[2]["Authorization"] == "Bearer " + "x" * 32
        for call in policy_transport.calls
    )
    applied = assembly.supervisor.step()
    assert applied.applied
    assert applied.observed_policy_revision == 0
    assembly.service.shutdown()


def test_bootstrap_and_oci_environment_files_are_canonical_and_owner_only(
    tmp_path,
) -> None:
    manifest = _manifest(tmp_path)
    manifest_path = (tmp_path / "deployment.json").resolve()
    manifest_path.write_bytes(manifest.to_json_bytes())
    assert read_deployment_bootstrap_manifest(manifest_path) == manifest

    environment_path = manifest.oci.environment_file
    environment_path.write_text('{"A":"1"}\n', encoding="utf-8")
    environment_path.chmod(0o600)
    assert read_oci_environment_file(environment_path) == {"A": "1"}
    environment_path.write_text('{ "A": "1" }\n', encoding="utf-8")
    with pytest.raises(DeploymentControlError, match="not canonical"):
        read_oci_environment_file(environment_path)
    environment_path.write_text('{"A":"1"}\n', encoding="utf-8")
    os.chmod(environment_path, 0o640)
    with pytest.raises(DeploymentControlError, match="group or others"):
        read_oci_environment_file(environment_path)


def _empty_assembly(tmp_path):
    manifest = replace(_manifest(tmp_path), policies=())
    _write_owner_inputs(tmp_path, manifest)
    return (
        manifest,
        assemble_deployment(
            manifest,
            catalog_transport=_CatalogTransport(),
            release_transport=_ReleaseTransport(),
            oci_transport=_OciTransport(),
        ),
    )


def test_deployment_process_stops_host_when_health_server_exits(tmp_path) -> None:
    manifest, assembly = _empty_assembly(tmp_path)

    class ExitedServer:
        def __init__(self) -> None:
            self.stop_calls = 0

        def run(self):
            return None

        def request_stop(self):
            self.stop_calls += 1

    server = ExitedServer()
    with pytest.raises(DeploymentControlError, match="health server failed"):
        run_deployment_process(
            assembly,
            manifest.health,
            health_server=server,
        )
    assert server.stop_calls == 1
    assert assembly.service.status().lifecycle is DeploymentServiceLifecycle.STOPPED
    assert not assembly.host.health_snapshot().live


def test_deployment_process_owns_signal_and_restores_handlers(tmp_path) -> None:
    manifest, assembly = _empty_assembly(tmp_path)
    previous = signal.getsignal(signal.SIGTERM)

    class SignalServer:
        def __init__(self) -> None:
            self.stop = threading.Event()

        def run(self):
            signal.raise_signal(signal.SIGTERM)
            assert self.stop.wait(5)

        def request_stop(self):
            self.stop.set()

    outcome = run_deployment_process(
        assembly,
        manifest.health,
        health_server=SignalServer(),
    )
    assert outcome.pending_capsule_ids == ()
    assert signal.getsignal(signal.SIGTERM) is previous
    assert assembly.service.status().lifecycle is DeploymentServiceLifecycle.STOPPED


def test_deployment_process_stops_both_listeners_when_inference_fails(
    tmp_path,
) -> None:
    manifest, assembly = _empty_assembly(tmp_path)

    class WaitingServer:
        def __init__(self) -> None:
            self.stop = threading.Event()
            self.stop_calls = 0

        def run(self):
            assert self.stop.wait(5)

        def request_stop(self):
            self.stop_calls += 1
            self.stop.set()

    class BrokenInferenceServer(WaitingServer):
        def run(self):
            raise RuntimeError("listener failed")

    health = WaitingServer()
    inference = BrokenInferenceServer()
    replica = WaitingServer()
    with pytest.raises(DeploymentControlError, match="inference server failed"):
        run_deployment_process(
            assembly,
            manifest.health,
            health_server=health,
            inference_server=inference,
            replica_gateway_server=replica,
        )
    assert health.stop_calls == 1
    assert inference.stop_calls == 1
    assert replica.stop_calls == 1
    process = assembly.process_operations.snapshot()
    components = {item["name"]: item for item in process["components"]}
    assert components["inference"]["state"] == "failed"
    assert components["inference"]["failures"] == 1
    assert components["inference"]["last_error_type"] == "RuntimeError"
    assert components["health"]["state"] == "stopped"
    assert components["replica-gateway"]["state"] == "stopped"
    assert "listener failed" not in json.dumps(process)
    assert assembly.service.status().lifecycle is DeploymentServiceLifecycle.STOPPED
    assert not assembly.host.health_snapshot().live


def test_deployment_assembly_closes_host_when_catalog_startup_fails(
    tmp_path,
    monkeypatch,
) -> None:
    manifest = replace(_manifest(tmp_path), policies=())
    _write_owner_inputs(tmp_path, manifest)
    hosts = []

    class TrackingHost:
        def __init__(self, **_kwargs) -> None:
            self.closed = False
            hosts.append(self)

        def close(self):
            self.closed = True

    class BrokenCatalogTransport:
        def request(self, *_args):
            raise OSError("remote unavailable")

    monkeypatch.setattr(
        "orchestrate.deployment_bootstrap.LocalRuntimeHost",
        TrackingHost,
    )
    with pytest.raises(DeploymentControlError, match="remote Catalog"):
        assemble_deployment(
            manifest,
            catalog_transport=BrokenCatalogTransport(),
            release_transport=_ReleaseTransport(),
            oci_transport=_OciTransport(),
        )
    assert len(hosts) == 1 and hosts[0].closed


def test_deployment_bootstrap_cli_requires_manifest_and_fails_safely(
    tmp_path,
    capsys,
) -> None:
    parsed = build_parser().parse_args(
        [
            "--manifest",
            str(tmp_path / "missing.json"),
            "--inference-manifest",
            str(tmp_path / "inference.json"),
            "--log-level",
            "warning",
        ]
    )
    assert parsed.log_level == "warning"
    assert parsed.inference_manifest == tmp_path / "inference.json"
    assert main(["--manifest", str(tmp_path / "missing.json")]) == 1
    error = capsys.readouterr().err
    assert error.startswith("ENGINETAILOR deployment: FAIL")
    assert "Traceback" not in error


def test_uvicorn_health_server_uses_hardened_single_process_options(
    tmp_path,
    monkeypatch,
) -> None:
    manifest, assembly = _empty_assembly(tmp_path)
    captured = {}

    class Config:
        def __init__(self, app, **kwargs) -> None:
            captured["app"] = app
            captured.update(kwargs)

    class Server:
        def __init__(self, config) -> None:
            captured["config"] = config
            self.should_exit = False

        def run(self):
            captured["ran"] = True

    monkeypatch.setitem(
        sys.modules,
        "uvicorn",
        SimpleNamespace(Config=Config, Server=Server),
    )
    server = UvicornDeploymentHealthServer(assembly.health_app, manifest.health)
    assert captured["app"] is assembly.health_app
    assert captured["proxy_headers"] is False
    assert captured["server_header"] is False
    assert captured["date_header"] is False
    assert captured["workers"] == 1
    server.run()
    server.request_stop()
    assert captured["ran"]
    assembly.service.shutdown()


def test_uvicorn_inference_server_uses_hardened_single_process_options(
    tmp_path,
    monkeypatch,
) -> None:
    captured = {}

    class Config:
        def __init__(self, app, **kwargs) -> None:
            captured["app"] = app
            captured.update(kwargs)

    class Server:
        def __init__(self, config) -> None:
            captured["config"] = config
            self.should_exit = False

        def run(self):
            captured["ran"] = True

    monkeypatch.setitem(
        sys.modules,
        "uvicorn",
        SimpleNamespace(Config=Config, Server=Server),
    )
    app = object.__new__(OpenAIGatewayAsgiApplication)
    config = DeploymentHealthConfig(
        host="0.0.0.0",
        port=8443,
        tls_certificate=(tmp_path / "inference.crt").resolve(),
        tls_private_key=(tmp_path / "inference.key").resolve(),
    )
    server = UvicornDeploymentInferenceServer(app, config)
    assert captured["app"] is app
    assert captured["proxy_headers"] is False
    assert captured["server_header"] is False
    assert captured["date_header"] is False
    assert captured["ssl_certfile"] == str(config.tls_certificate)
    assert captured["ssl_keyfile"] == str(config.tls_private_key)
    assert captured["workers"] == 1
    server.run()
    server.request_stop()
    assert captured["ran"]


def test_uvicorn_replica_gateway_server_uses_hardened_options(
    tmp_path,
    monkeypatch,
) -> None:
    captured = {}

    class Config:
        def __init__(self, app, **kwargs) -> None:
            captured["app"] = app
            captured.update(kwargs)

    class Server:
        def __init__(self, config) -> None:
            captured["config"] = config
            self.should_exit = False

        def run(self):
            captured["ran"] = True

    monkeypatch.setitem(
        sys.modules,
        "uvicorn",
        SimpleNamespace(Config=Config, Server=Server),
    )
    app = object.__new__(ReplicaGatewayAsgiApplication)
    config = DeploymentHealthConfig(
        host="0.0.0.0",
        port=8445,
        tls_certificate=(tmp_path / "replica.crt").resolve(),
        tls_private_key=(tmp_path / "replica.key").resolve(),
    )
    server = UvicornDeploymentReplicaGatewayServer(app, config)
    assert captured["app"] is app
    assert captured["proxy_headers"] is False
    assert captured["server_header"] is False
    assert captured["date_header"] is False
    assert captured["ssl_certfile"] == str(config.tls_certificate)
    assert captured["ssl_keyfile"] == str(config.tls_private_key)
    assert captured["workers"] == 1
    server.run()
    server.request_stop()
    assert captured["ran"]


def test_run_from_manifest_closes_assembly_when_health_server_init_fails(
    tmp_path,
    monkeypatch,
) -> None:
    manifest, assembly = _empty_assembly(tmp_path)
    manifest_path = (tmp_path / "deployment.json").resolve()
    manifest_path.write_bytes(manifest.to_json_bytes())
    shutdown_calls = []
    original_shutdown = assembly.service.shutdown

    def shutdown():
        shutdown_calls.append(True)
        return original_shutdown()

    monkeypatch.setattr(assembly.service, "shutdown", shutdown)
    monkeypatch.setattr(
        "orchestrate.deployment_bootstrap.assemble_deployment",
        lambda _manifest: assembly,
    )

    class BrokenServer:
        def __init__(self, *_args, **_kwargs) -> None:
            raise DeploymentControlError("bind failed")

    monkeypatch.setattr(
        "orchestrate.deployment_bootstrap.UvicornDeploymentHealthServer",
        BrokenServer,
    )
    with pytest.raises(DeploymentControlError, match="bind failed"):
        run_deployment_from_manifest(manifest_path)
    assert shutdown_calls == [True]
    assert assembly.service.status().lifecycle is DeploymentServiceLifecycle.STOPPED


def test_run_from_manifest_validates_inference_secrets_before_remote_assembly(
    tmp_path,
    monkeypatch,
) -> None:
    deployment = _manifest(tmp_path)
    deployment_path = (tmp_path / "deployment.json").resolve()
    deployment_path.write_bytes(deployment.to_json_bytes())
    missing_token = (tmp_path / "missing-inference.token").resolve()
    inference = InferenceListenerManifest(
        aliases=(OpenAIGatewayAlias("chat", "qwen3"),),
        principals=(
            InferencePrincipalFile(
                "subject",
                "tenant-a",
                ("inference.generate",),
                missing_token,
            ),
        ),
        tenant_policies=(InferenceTenantPolicy("tenant-a", 1, 1, 1),),
        listener=DeploymentHealthConfig(port=8080),
    )
    inference_path = (tmp_path / "inference.json").resolve()
    inference_path.write_bytes(inference.to_json_bytes())
    assembly_calls = []
    monkeypatch.setattr(
        "orchestrate.deployment_bootstrap.assemble_deployment",
        lambda _manifest: assembly_calls.append(True),
    )
    with pytest.raises(CapsuleContractError, match="regular file"):
        run_deployment_from_manifest(
            deployment_path,
            inference_manifest_path=inference_path,
        )
    assert assembly_calls == []

    missing_token.write_text("i" * 32 + "\n", encoding="utf-8")
    missing_token.chmod(0o600)
    conflicting = replace(inference, listener=deployment.health)
    inference_path.write_bytes(conflicting.to_json_bytes())
    with pytest.raises(DeploymentControlError, match="different ports"):
        run_deployment_from_manifest(
            deployment_path,
            inference_manifest_path=inference_path,
        )
    assert assembly_calls == []


def test_bootstrap_wiring_reaches_target_only_after_release_and_oci_trust(
    tmp_path,
) -> None:
    release_root = tmp_path / "release"
    release_root.mkdir()
    entry, artifact, signer = _release(release_root)
    signed = read_signed_supply_chain(artifact.statement)
    base = _manifest(tmp_path)
    manifest = replace(
        base,
        capsule_trust_keys=(base.capsule_trust_keys[0],),
        provider_plugin_trust_keys=(),
        oci=replace(
            base.oci,
            model_directories=(
                CapsuleModelDirectory(
                    entry.descriptor.capsule_id,
                    artifact.model_dir.resolve(),
                ),
            ),
        ),
        policies=(AliasDeploymentPolicy("fixture", DeploymentPolicy()),),
    )
    _write_owner_inputs(tmp_path, manifest)
    manifest.capsule_trust_keys[0].path.write_bytes(
        signer.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    events = []

    class CatalogTransport(_CatalogTransport):
        def __init__(self) -> None:
            super().__init__()
            self.snapshot = CatalogSnapshot(
                1,
                (entry,),
                (CatalogRoute("fixture", entry.descriptor.capsule_id),),
            )

    class ReleaseTransport:
        def request(self, *_args):
            events.append("release")
            return 200, signed.to_json_bytes()

    class OciTransport:
        def materialize(self, *, image, platform, destination):
            events.append("oci")
            assert image == entry.uri.removeprefix("oci://")
            assert platform == "linux/amd64"
            copy_regular_tree(artifact.capsule, destination / "capsule")
            copy_regular_tree(artifact.wheelhouse, destination / "wheelhouse")

    class Engine:
        def close(self):
            events.append("close")

    def engine_factory(_plan, _model_dir):
        events.append("engine")
        return Engine()

    assembly = assemble_deployment(
        manifest,
        catalog_transport=CatalogTransport(),
        release_transport=ReleaseTransport(),
        oci_transport=OciTransport(),
        engine_factory=engine_factory,
    )
    assert events == []
    applied = assembly.supervisor.step()
    assert applied.applied and applied.observed_revision == 1
    assert events[:3] == ["release", "oci", "engine"]
    assembly.service.shutdown()
    assert events[-1] == "close"
