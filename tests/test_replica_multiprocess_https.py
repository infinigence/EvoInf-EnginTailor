from __future__ import annotations

import ipaddress
import multiprocessing
import socket
import ssl
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

pytest.importorskip("uvicorn")

from enginetailor.control_plane import (
    LocalReplicaMembershipStorage,
    RemoteReplicaEndpointResolver,
    ReplicaEndpointRecord,
    ReplicaGatewayAsgiApplication,
    ReplicaMembershipConverger,
    ReplicaMembershipSnapshot,
    ReplicaSetAdmissionError,
    UrllibReplicaGatewayTransport,
)
from enginetailor.runtime import FinishReason, GenerationRequest, OutputEvent

_TOKEN = "multiprocess-replica-token-0123456789abcdef"


class _WorkerGeneration:
    def __init__(self, worker_id, route, request, release):
        self.route = route
        self.request_id = request.request_id
        self._worker_id = worker_id
        self._release = release
        self._index = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self._index == 0:
            self._index = 1
            return OutputEvent(self.request_id, 0, self._worker_id)
        if self._index == 1 and self.request_id.startswith("hold-"):
            assert self._release.wait(10)
        if self._index == 1:
            self._index = 2
            return OutputEvent(
                self.request_id,
                1,
                "",
                finish_reason=FinishReason.STOP,
            )
        raise StopIteration

    def close(self):
        self._release.set()


class _WorkerGateway:
    def __init__(self, worker_id):
        self.worker_id = worker_id
        self._lock = threading.Lock()
        self._releases = {}

    def resolve(self, alias, routing_key):
        if alias != "chat":
            from enginetailor.control_plane import DeploymentControlError

            raise DeploymentControlError("alias unavailable")
        return alias, routing_key

    def generate_routed(self, route, request):
        release = threading.Event()
        with self._lock:
            self._releases[request.request_id] = release
        return _WorkerGeneration(self.worker_id, route, request, release)

    def cancel(self, request_id):
        with self._lock:
            release = self._releases.get(request_id)
        if release is None:
            return False
        release.set()
        return True

    def active_aliases(self):
        return ("chat",)


def _run_worker(worker_id, port, certificate, private_key, stop):
    import uvicorn

    server = uvicorn.Server(
        uvicorn.Config(
            ReplicaGatewayAsgiApplication(
                _WorkerGateway(worker_id), bearer_token=_TOKEN
            ),
            host="127.0.0.1",
            port=port,
            log_level="critical",
            access_log=False,
            lifespan="off",
            proxy_headers=False,
            server_header=False,
            date_header=False,
            ssl_certfile=certificate,
            ssl_keyfile=private_key,
            workers=1,
        )
    )

    def watch():
        stop.wait()
        server.should_exit = True

    threading.Thread(target=watch, daemon=True).start()
    server.run()


def _free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _write_private_ca_identity(tmp_path):
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "ENGINETAILOR test CA")])
    now = datetime.now(UTC)
    ca = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), True)
        .sign(ca_key, hashes.SHA256())
    )
    server_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    server_name = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")]
    )
    server = (
        x509.CertificateBuilder()
        .subject_name(server_name)
        .issuer_name(ca_name)
        .public_key(server_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
            ),
            False,
        )
        .sign(ca_key, hashes.SHA256())
    )
    ca_path = (tmp_path / "replica-ca.pem").resolve()
    certificate_path = (tmp_path / "replica.pem").resolve()
    private_key_path = (tmp_path / "replica.key").resolve()
    ca_path.write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    certificate_path.write_bytes(server.public_bytes(serialization.Encoding.PEM))
    private_key_path.write_bytes(
        server_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    private_key_path.chmod(0o600)
    return ca_path, certificate_path, private_key_path


def _start_worker(context, worker_id, port, certificate, private_key):
    stop = context.Event()
    process = context.Process(
        target=_run_worker,
        args=(worker_id, port, str(certificate), str(private_key), stop),
        daemon=True,
    )
    process.start()
    return process, stop


def _stop_worker(process, stop):
    stop.set()
    process.join(timeout=10)
    assert not process.is_alive()
    assert process.exitcode == 0


def _wait_worker(base_url, transport):
    from enginetailor.control_plane import RemoteReplicaGateway

    gateway = RemoteReplicaGateway(
        base_url,
        bearer_token=_TOKEN,
        transport=transport,
        timeout_seconds=1,
    )
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if gateway.active_aliases() == ("chat",):
            return
        time.sleep(0.05)
    raise AssertionError("replica worker did not become ready")


def test_private_ca_multiprocess_scale_drain_failure_and_restart(tmp_path) -> None:
    process_context = multiprocessing.get_context("spawn")
    ca, certificate, private_key = _write_private_ca_identity(tmp_path)
    ssl_context = ssl.create_default_context(cafile=str(ca))
    transport = UrllibReplicaGatewayTransport(ssl_context=ssl_context)
    port_a, port_b = _free_port(), _free_port()
    url_a = f"https://127.0.0.1:{port_a}"
    url_b = f"https://127.0.0.1:{port_b}"
    worker_a, stop_a = _start_worker(
        process_context, "worker-a", port_a, certificate, private_key
    )
    worker_b, stop_b = _start_worker(
        process_context, "worker-b", port_b, certificate, private_key
    )
    try:
        _wait_worker(url_a, transport)
        _wait_worker(url_b, transport)
        storage = LocalReplicaMembershipStorage(
            (tmp_path / "membership").resolve()
        )
        resolver = RemoteReplicaEndpointResolver(
            default_bearer_token=_TOKEN,
            transport=transport,
            timeout_seconds=1,
            circuit_failure_threshold=1,
            circuit_reset_seconds=0.2,
        )
        converger = ReplicaMembershipConverger(storage, resolver)

        storage.compare_and_swap(
            0,
            ReplicaMembershipSnapshot(
                1,
                (ReplicaEndpointRecord("a", url_a, 1),),
            ),
        )
        assert converger.step().converged
        held = converger.gateway.generate(
            "chat",
            "sticky-a",
            GenerationRequest("hold-request", "hello", 2),
        )
        assert next(held).text == "worker-a"

        storage.compare_and_swap(
            1,
            ReplicaMembershipSnapshot(
                2,
                (
                    ReplicaEndpointRecord("a", url_a, 1),
                    ReplicaEndpointRecord("b", url_b, 1),
                ),
            ),
        )
        assert converger.step().converged
        scaled = list(
            converger.gateway.generate(
                "chat",
                "new-tenant",
                GenerationRequest("request-b", "hello", 2),
            )
        )
        assert scaled[0].text == "worker-b"

        storage.compare_and_swap(
            2,
            ReplicaMembershipSnapshot(
                3,
                (ReplicaEndpointRecord("b", url_b, 1),),
            ),
        )
        assert converger.step().converged
        status = converger.gateway.status()
        assert [(item.replica_id, item.lifecycle.value) for item in status.members] == [
            ("a", "draining"),
            ("b", "active"),
        ]
        held.close()
        assert [item.replica_id for item in converger.gateway.status().members] == [
            "b"
        ]

        _stop_worker(worker_b, stop_b)
        with pytest.raises(ReplicaSetAdmissionError):
            converger.gateway.generate(
                "chat",
                "failed-worker",
                GenerationRequest("request-failed", "hello", 2),
            )

        worker_b, stop_b = _start_worker(
            process_context, "worker-b-restarted", port_b, certificate, private_key
        )
        _wait_worker(url_b, transport)
        time.sleep(0.25)
        restarted = list(
            converger.gateway.generate(
                "chat",
                "after-restart",
                GenerationRequest("request-restarted", "hello", 2),
            )
        )
        assert restarted[0].text == "worker-b-restarted"

        storage.compare_and_swap(3, ReplicaMembershipSnapshot(4, ()))
        assert converger.step().converged
        assert converger.gateway.active_aliases() == ()
        assert converger.gateway.status().members == ()
    finally:
        if worker_a.is_alive():
            _stop_worker(worker_a, stop_a)
        if worker_b.is_alive():
            _stop_worker(worker_b, stop_b)
