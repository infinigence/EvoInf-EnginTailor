from __future__ import annotations

import http.client
import ipaddress
import json
import socket
import ssl
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from enginetailor.artifacts import CapsuleCatalog, CapsuleStatus
from enginetailor.control_plane import (
    CatalogDeploymentController,
    CatalogDeploymentSupervisor,
    DeploymentHealthConfig,
    DeploymentRequestGateway,
)
from enginetailor.inference_listener import (
    InferenceListenerManifest,
    InferencePrincipalFile,
    InferenceTenantPolicy,
    assemble_inference_listener,
)
from enginetailor.openai_gateway import OpenAIGatewayAlias
from enginetailor.runtime import DeploymentPolicy, LocalRuntimeHost, OutputEvent
from orchestrate.deployment_bootstrap import UvicornDeploymentInferenceServer
from tests.test_catalog_deployment_controller import _entry, _load_spec, _Resolver


class _Policies:
    def resolve(self, snapshot):
        return {route.alias: DeploymentPolicy() for route in snapshot.routes}


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _write_tls_identity(tmp_path) -> tuple[Path, Path]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    certificate_path = (tmp_path / "inference.crt").resolve()
    private_key_path = (tmp_path / "inference.key").resolve()
    certificate_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    private_key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    private_key_path.chmod(0o600)
    return certificate_path, private_key_path


def _request(
    port: int,
    context: ssl.SSLContext,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[http.client.HTTPSConnection, http.client.HTTPResponse]:
    connection = http.client.HTTPSConnection(
        "127.0.0.1",
        port,
        context=context,
        timeout=5,
    )
    connection.request(method, path, body=body, headers=headers or {})
    return connection, connection.getresponse()


def _wait_ready(port: int, context: ssl.SSLContext) -> None:
    deadline = time.monotonic() + 10
    last_error: BaseException | None = None
    while time.monotonic() < deadline:
        try:
            connection, response = _request(port, context, "GET", "/health/ready")
            try:
                response.read()
                if response.status == 200:
                    return
            finally:
                connection.close()
        except (OSError, ssl.SSLError) as exc:
            last_error = exc
        time.sleep(0.05)
    raise AssertionError("inference listener did not become ready") from last_error


def test_real_https_stream_disconnect_cleans_up_and_listener_restarts(
    tmp_path,
    request,
) -> None:
    spec = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(_entry(spec, CapsuleStatus.PRODUCTION)).bind(
        "chat", spec.descriptor.capsule_id
    ).commit()
    cancelled = threading.Event()
    release_engine = threading.Event()

    class Engine:
        def generate_request(self, request):
            yield OutputEvent(request.request_id, 0, " first")
            release_engine.wait(timeout=10)

        def cancel(self, _request_id):
            cancelled.set()
            release_engine.set()
            return True

        def close(self):
            release_engine.set()

    host = LocalRuntimeHost(engine_factory=lambda *_args: Engine())
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((spec,)),
    )
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=_Policies(),
    )
    request.addfinalizer(supervisor.shutdown)
    assert supervisor.step().applied
    gateway = DeploymentRequestGateway(controller)

    certificate_path, private_key_path = _write_tls_identity(tmp_path)
    token_path = (tmp_path / "tenant.token").resolve()
    token_path.write_text("s" * 32 + "\n", encoding="utf-8")
    token_path.chmod(0o600)
    port = _free_port()
    manifest = InferenceListenerManifest(
        aliases=(OpenAIGatewayAlias("chat", "llama"),),
        principals=(
            InferencePrincipalFile(
                "subject-a",
                "tenant-a",
                ("inference.generate",),
                token_path,
            ),
        ),
        tenant_policies=(InferenceTenantPolicy("tenant-a", 1, 100, 10),),
        listener=DeploymentHealthConfig(
            host="127.0.0.1",
            port=port,
            tls_certificate=certificate_path,
            tls_private_key=private_key_path,
        ),
        default_alias="chat",
    )
    assembly = assemble_inference_listener(manifest, gateway)
    context = ssl.create_default_context(cafile=str(certificate_path))

    def start_server():
        server = UvicornDeploymentInferenceServer(
            assembly.app,
            assembly.listener,
            log_level="critical",
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        _wait_ready(port, context)
        return server, thread

    server, thread = start_server()
    try:
        body = json.dumps(
            {
                "model": "chat",
                "prompt": "hello",
                "max_tokens": 4,
                "stream": True,
            }
        ).encode()
        connection, response = _request(
            port,
            context,
            "POST",
            "/v1/completions",
            body=body,
            headers={
                "authorization": "Bearer " + "s" * 32,
                "content-type": "application/json",
            },
        )
        assert response.status == 200
        assert b" first" in response.readline()
        response.close()
        connection.close()
        assert cancelled.wait(5)
        deadline = time.monotonic() + 5
        while gateway.active_request_count() or assembly.admission.active_requests(
            "tenant-a"
        ):
            assert time.monotonic() < deadline
            time.sleep(0.05)
    finally:
        server.request_stop()
        thread.join(timeout=10)
    assert not thread.is_alive()

    restarted, restarted_thread = start_server()
    restarted.request_stop()
    restarted_thread.join(timeout=10)
    assert not restarted_thread.is_alive()
