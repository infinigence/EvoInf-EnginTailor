from __future__ import annotations

import json
import multiprocessing
import os
import signal
import ssl
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

pytest.importorskip("uvicorn")

from enginetailor.artifacts import CatalogSnapshot
from enginetailor.control_plane import (
    DeploymentBootstrapManifest,
    DeploymentHealthConfig,
    DeploymentServiceConfig,
    HttpReplicaMembershipStorage,
    OciBootstrapConfig,
    RemoteAuthorityConfig,
    ReplicaClientConfig,
    ReplicaEndpointRecord,
    ReplicaMembershipSnapshot,
    TrustedKeyFile,
    UrllibReplicaGatewayTransport,
    UrllibReplicaMembershipTransport,
)
from enginetailor.inference_listener import (
    InferenceListenerManifest,
    InferencePrincipalFile,
    InferenceTenantPolicy,
)
from enginetailor.openai_gateway import OpenAIGatewayAlias
from tests.test_replica_multiprocess_https import _TOKEN as _GATEWAY_TOKEN
from tests.test_replica_multiprocess_https import (
    _free_port,
    _start_worker,
    _stop_worker,
    _wait_worker,
    _write_private_ca_identity,
)

_MEMBERSHIP_TOKEN = "bootstrap-membership-token-0123456789abcdef"
_INFERENCE_TOKEN = "bootstrap-inference-token-0123456789abcdef"


class _EmptyCatalogTransport:
    def request(self, _method, url, _headers, _body, _timeout_seconds):
        snapshot = CatalogSnapshot(0, (), ())
        assert url.endswith(
            ("/v1/catalog/current", "/v1/catalog/revisions/0")
        )
        return 200, snapshot.to_json_bytes()


class _NoReleaseTransport:
    def request(self, *_args):
        raise AssertionError("empty Catalog must not resolve a release")


class _NoOciTransport:
    def materialize(self, **_kwargs):
        raise AssertionError("empty Catalog must not materialize OCI content")


def _run_membership_authority(
    storage_root: str,
    token_file: str,
    port: int,
    certificate: str,
    private_key: str,
) -> None:
    from enginetailor.control_plane.replica_server import run_replica_membership_server

    run_replica_membership_server(
        storage_root,
        bearer_token_file=token_file,
        host="127.0.0.1",
        port=port,
        tls_certificate=certificate,
        tls_private_key=private_key,
        log_level="critical",
    )


def _run_edge_bootstrap(manifest_path: str, inference_path: str) -> None:
    from enginetailor.inference_listener import prepare_inference_listener
    from orchestrate.deployment_bootstrap import (
        UvicornDeploymentHealthServer,
        UvicornDeploymentInferenceServer,
        assemble_deployment,
        read_deployment_bootstrap_manifest,
        read_inference_listener_manifest,
        run_deployment_process,
    )

    manifest = read_deployment_bootstrap_manifest(manifest_path)
    prepared = prepare_inference_listener(
        read_inference_listener_manifest(inference_path)
    )
    assembly = assemble_deployment(
        manifest,
        catalog_transport=_EmptyCatalogTransport(),
        release_transport=_NoReleaseTransport(),
        oci_transport=_NoOciTransport(),
    )
    inference = prepared.bind(assembly.generation_gateway)
    try:
        run_deployment_process(
            assembly,
            manifest.health,
            health_server=UvicornDeploymentHealthServer(
                assembly.health_app,
                manifest.health,
                log_level="critical",
            ),
            inference_server=UvicornDeploymentInferenceServer(
                inference.app,
                inference.listener,
                log_level="critical",
            ),
        )
    finally:
        assembly.service.shutdown()


def _write_token(path: Path, value: str) -> Path:
    path.write_text(value + "\n", encoding="utf-8")
    path.chmod(0o600)
    return path.resolve()


def _start_process(context, target, args):
    process = context.Process(target=target, args=args, daemon=True)
    process.start()
    return process


def _stop_process(process, *, allowed_exitcodes=(0,)) -> None:
    if process.is_alive():
        os.kill(process.pid, signal.SIGTERM)
    process.join(timeout=30)
    assert not process.is_alive()
    assert process.exitcode in allowed_exitcodes


def _wait_authority(remote: HttpReplicaMembershipStorage) -> None:
    deadline = time.monotonic() + 15
    last_error = None
    while time.monotonic() < deadline:
        try:
            remote.load()
            return
        except Exception as exc:  # noqa: BLE001 - bounded startup probe
            last_error = exc
            time.sleep(0.05)
    raise AssertionError("membership authority did not become ready") from last_error


def _http_status(url: str) -> tuple[int, bytes]:
    try:
        with urlopen(url, timeout=2) as response:
            return int(response.status), response.read()
    except HTTPError as exc:
        return int(exc.code), exc.read()


def _wait_inference(port: int, expected_status: int) -> bytes:
    deadline = time.monotonic() + 20
    last_error = None
    while time.monotonic() < deadline:
        try:
            status, body = _http_status(
                f"http://127.0.0.1:{port}/health/ready"
            )
            if status == expected_status:
                return body
        except (OSError, URLError) as exc:
            last_error = exc
        time.sleep(0.05)
    raise AssertionError(
        f"inference listener did not reach HTTP {expected_status}"
    ) from last_error


def _generate(port: int, request_id: str) -> bytes:
    body = json.dumps(
        {
            "max_tokens": 2,
            "model": "chat",
            "prompt": "hello",
            "request_id": request_id,
            "stream": False,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    request = Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {_INFERENCE_TOKEN}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urlopen(request, timeout=10) as response:
        assert response.status == 200
        result = response.read()
    assert b"worker-a" in result
    return result


def _write_manifests(
    tmp_path: Path,
    *,
    authority_port: int,
    health_port: int,
    inference_port: int,
    ca: Path,
) -> tuple[Path, Path]:
    catalog_token = _write_token(tmp_path / "catalog.token", "c" * 32)
    release_token = _write_token(tmp_path / "release.token", "r" * 32)
    membership_token = _write_token(
        tmp_path / "membership.token", _MEMBERSHIP_TOKEN
    )
    gateway_token = _write_token(tmp_path / "gateway.token", _GATEWAY_TOKEN)
    inference_token = _write_token(
        tmp_path / "inference.token", _INFERENCE_TOKEN
    )
    trust_key = (tmp_path / "capsule-root.pem").resolve()
    trust_key.write_bytes(
        Ed25519PrivateKey.generate()
        .public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    environment = (tmp_path / "oci-environment.json").resolve()
    environment.write_bytes(b"{}\n")
    environment.chmod(0o600)
    manifest = DeploymentBootstrapManifest(
        catalog=RemoteAuthorityConfig(
            "https://catalog.invalid",
            catalog_token,
        ),
        release_index=RemoteAuthorityConfig(
            "https://release.invalid",
            release_token,
        ),
        capsule_trust_keys=(TrustedKeyFile("capsule-root", trust_key),),
        provider_plugin_trust_keys=(),
        oci=OciBootstrapConfig(
            cache_root=(tmp_path / "oci-cache").resolve(),
            docker_executable=Path("/bin/true"),
            environment_file=environment,
            model_directories=(),
        ),
        policies=(),
        service=DeploymentServiceConfig(poll_interval_ms=20),
        health=DeploymentHealthConfig(port=health_port),
        replica_client=ReplicaClientConfig(
            membership_authority=RemoteAuthorityConfig(
                f"https://127.0.0.1:{authority_port}",
                membership_token,
                timeout_ms=1_000,
            ),
            gateway_bearer_token_file=gateway_token,
            tls_ca_certificate=ca,
            poll_interval_ms=20,
            timeout_ms=1_000,
            circuit_failure_threshold=1,
            circuit_reset_ms=100,
        ),
    )
    deployment_path = (tmp_path / "deployment-v3.json").resolve()
    deployment_path.write_bytes(manifest.to_json_bytes())
    inference = InferenceListenerManifest(
        aliases=(OpenAIGatewayAlias("chat", "llama"),),
        principals=(
            InferencePrincipalFile(
                "bootstrap-subject",
                "bootstrap-tenant",
                ("inference.generate",),
                inference_token,
            ),
        ),
        tenant_policies=(
            InferenceTenantPolicy("bootstrap-tenant", 2, 100, 10),
        ),
        listener=DeploymentHealthConfig(port=inference_port),
        default_alias="chat",
    )
    inference_path = (tmp_path / "inference.json").resolve()
    inference_path.write_bytes(inference.to_json_bytes())
    return deployment_path, inference_path


def test_bootstrap_v3_signal_and_private_ca_authority_restart_gate(tmp_path) -> None:
    context = multiprocessing.get_context("spawn")
    ca, certificate, private_key = _write_private_ca_identity(tmp_path)
    authority_port = _free_port()
    worker_port = _free_port()
    health_port = _free_port()
    inference_port = _free_port()
    storage_root = (tmp_path / "membership-storage").resolve()
    membership_token = _write_token(
        tmp_path / "authority.token", _MEMBERSHIP_TOKEN
    )
    deployment_path, inference_path = _write_manifests(
        tmp_path,
        authority_port=authority_port,
        health_port=health_port,
        inference_port=inference_port,
        ca=ca,
    )
    ssl_context = ssl.create_default_context(cafile=str(ca))
    remote = HttpReplicaMembershipStorage(
        f"https://127.0.0.1:{authority_port}",
        bearer_token=_MEMBERSHIP_TOKEN,
        timeout_seconds=1,
        transport=UrllibReplicaMembershipTransport(ssl_context=ssl_context),
    )
    authority_args = (
        str(storage_root),
        str(membership_token),
        authority_port,
        str(certificate),
        str(private_key),
    )
    authority = _start_process(context, _run_membership_authority, authority_args)
    worker, stop_worker = _start_worker(
        context,
        "worker-a",
        worker_port,
        certificate,
        private_key,
    )
    edge = None
    try:
        _wait_authority(remote)
        gateway_transport = UrllibReplicaGatewayTransport(
            ssl_context=ssl_context
        )
        _wait_worker(f"https://127.0.0.1:{worker_port}", gateway_transport)
        worker_record = ReplicaEndpointRecord(
            "a",
            f"https://127.0.0.1:{worker_port}",
            2,
        )
        remote.compare_and_swap(
            0,
            ReplicaMembershipSnapshot(1, (worker_record,)),
        )

        edge = _start_process(
            context,
            _run_edge_bootstrap,
            (str(deployment_path), str(inference_path)),
        )
        ready = json.loads(_wait_inference(inference_port, 200))
        assert ready["ready"] and ready["aliases"] == ["chat"]
        operations_status, operations_body = _http_status(
            f"http://127.0.0.1:{health_port}/v1/operations"
        )
        assert operations_status == 200
        operations = json.loads(operations_body)
        assert operations["kind"] == "enginetailor.deployment-operations"
        assert operations["schema_version"] == 1
        assert operations["replica"]["convergence"]["lag"] == 0
        assert operations["slo_alerts"] == {
            "availability": False,
            "drain": False,
            "recovery": False,
            "saturation": False,
        }
        components = {
            item["name"]: item
            for item in operations["process"]["components"]
        }
        assert set(components) == {
            "health",
            "inference",
            "replica-convergence",
        }
        assert all(item["state"] == "running" for item in components.values())
        metrics_status, metrics_body = _http_status(
            f"http://127.0.0.1:{health_port}/metrics"
        )
        assert metrics_status == 200
        assert b"enginetailor_deployment_process_component_info" in metrics_body
        assert b'enginetailor_deployment_slo_alert{objective="availability"} 0' in (
            metrics_body
        )
        _generate(inference_port, "before-scale-zero")

        remote.compare_and_swap(1, ReplicaMembershipSnapshot(2, ()))
        unavailable = json.loads(_wait_inference(inference_port, 503))
        assert unavailable["live"] and not unavailable["ready"]
        scale_zero_operations = json.loads(
            _http_status(f"http://127.0.0.1:{health_port}/v1/operations")[1]
        )
        assert scale_zero_operations["slo_alerts"]["availability"] is True
        remote.compare_and_swap(
            2,
            ReplicaMembershipSnapshot(3, (worker_record,)),
        )
        _wait_inference(inference_port, 200)
        _generate(inference_port, "after-live-republish")

        _stop_process(edge)
        edge = None
        # The standalone authority has durable crash recovery rather than the
        # bootstrap process's joined listener ownership. Exercise that stronger
        # restart boundary with an abrupt SIGTERM exit.
        _stop_process(authority, allowed_exitcodes=(0, -signal.SIGTERM))
        authority = _start_process(
            context, _run_membership_authority, authority_args
        )
        _wait_authority(remote)
        assert remote.load().revision == 3
        assert remote.load_revision(1).records == (worker_record,)

        edge = _start_process(
            context,
            _run_edge_bootstrap,
            (str(deployment_path), str(inference_path)),
        )
        _wait_inference(inference_port, 200)
        _generate(inference_port, "after-process-restart")
        _stop_process(edge)
        edge = None
    finally:
        if edge is not None and edge.is_alive():
            _stop_process(edge)
        if authority.is_alive():
            _stop_process(authority, allowed_exitcodes=(0, -signal.SIGTERM))
        if worker.is_alive():
            _stop_worker(worker, stop_worker)
