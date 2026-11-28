"""Full bootstrap-v3 process gate: separately deployed membership HTTP authority,
private-CA ReplicaGateway workers, live revision polling, inference routing,
signal-owned leak-free shutdown, and restart reconstruction.
"""

from __future__ import annotations

import ipaddress
import multiprocessing
import os
import signal
import socket
import ssl
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.request import urlopen

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

pytest.importorskip("uvicorn")
import uvicorn

from enginetailor.control_plane import (
    HttpReplicaMembershipStorage,
    LocalReplicaMembershipStorage,
    RemoteReplicaEndpointResolver,
    ReplicaEndpointRecord,
    ReplicaGatewayAsgiApplication,
    ReplicaMembershipAsgiApplication,
    ReplicaMembershipConverger,
    ReplicaMembershipSnapshot,
    ReplicaSetAdmissionError,
    UrllibReplicaGatewayTransport,
)
from enginetailor.runtime import FinishReason, GenerationRequest, OutputEvent

_TOKEN = "bootstrap-v3-membership-authority-token-0123456789abcdef"
_GATEWAY_TOKEN = "gateway-worker-token-0123456789abcdef"
_POLL_INTERVAL = 0.05  # 50 ms, matches the live bootstrap loop pattern


# ── Module-level process targets (must be picklable by spawn) ──────────


def _run_membership_authority(storage_root: str, port: int,
                               token: str, ready_port: int) -> None:
    """Run the membership HTTP authority in a subprocess."""
    storage = LocalReplicaMembershipStorage(storage_root)
    storage.load()
    app = ReplicaMembershipAsgiApplication(storage, bearer_token=token)
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="critical",
            access_log=False,
            lifespan="off",
            proxy_headers=False,
            server_header=False,
            date_header=False,
        )
    )
    # Signal readiness via TCP
    _ready(ready_port)
    # Uvicorn 0.51 replays the handled signal after orderly shutdown.  A
    # temporary no-op predecessor lets that replay return normally, so the
    # child exit code distinguishes completed shutdown from abrupt death.
    signal.signal(signal.SIGTERM, lambda _signum, _frame: None)
    server.run()


def _run_worker_gateway(worker_id: str, port: int,
                         cert_path: str, key_path: str,
                         token: str, ready_port: int) -> None:
    """Run a ReplicaGateway worker in a subprocess."""
    app = ReplicaGatewayAsgiApplication(
        _WorkerGatewayFactory(worker_id), bearer_token=token
    )
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="critical",
            access_log=False,
            lifespan="off",
            proxy_headers=False,
            server_header=False,
            date_header=False,
            ssl_certfile=cert_path,
            ssl_keyfile=key_path,
        )
    )
    _ready(ready_port)
    # Uvicorn 0.51 replays the handled signal after orderly shutdown.  A
    # temporary no-op predecessor lets that replay return normally, so the
    # child exit code distinguishes completed shutdown from abrupt death.
    signal.signal(signal.SIGTERM, lambda _signum, _frame: None)
    server.run()


def _ready(port: int) -> None:
    """Signal readiness after the parent has opened its ready-port."""
    deadline = time.monotonic() + 10
    while True:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                return
        except ConnectionRefusedError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


# ── Pickleable Gateway factory ────────────────────────────────────────


class _WorkerGatewayFactory:
    """Minimal serializable Gateway factory for test workers.

    Generates one token per request, then STOP.
    """

    def __init__(self, worker_id: str):
        self.worker_id = worker_id

    def resolve(self, alias, routing_key):
        if alias != "chat":
            from enginetailor.control_plane import DeploymentControlError
            raise DeploymentControlError("alias unavailable")
        return alias, routing_key

    def generate_routed(self, route, request):
        return _SimpleGeneration(self.worker_id, route, request)

    def cancel(self, request_id):
        return True

    def active_aliases(self):
        return ("chat",)


class _SimpleGeneration:
    """Simple generation that yields one token then STOP.

    Exposes public ``route`` and ``request_id`` attributes required by
    :class:`ReplicaGeneration` runtime-checkable protocol.
    """

    def __init__(self, worker_id, route, request):
        self._worker_id = worker_id
        self.route = route
        self.request_id = request.request_id
        self._done = False

    def __iter__(self):
        return self

    def __next__(self):
        if self._done:
            raise StopIteration
        self._done = True
        return OutputEvent(
            self.request_id, 0, self._worker_id,
            finish_reason=FinishReason.STOP,
        )

    def close(self):
        pass


# ── Private CA helpers ─────────────────────────────────────────────────


def _generate_private_ca(tmp_path: Path):
    """Generate a test CA + server cert bound to 127.0.0.1."""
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
    server_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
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
    cert_path = (tmp_path / "server.pem").resolve()
    key_path = (tmp_path / "server.key").resolve()
    ca_path = (tmp_path / "ca.pem").resolve()
    cert_path.write_bytes(server.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        server_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    ca_path.write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    key_path.chmod(0o600)
    return ca_path, cert_path, key_path


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _wait_ready_server(port: int, timeout: float = 10) -> None:
    """Wait for a process to connect to the ready-port."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", port))
    listener.listen(1)
    listener.settimeout(timeout)
    try:
        conn, _ = listener.accept()
        conn.close()
    finally:
        listener.close()


def _wait_http_ready(url: str, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            resp = urlopen(url, timeout=1)
            if resp.status == 200:
                return
        except (OSError, ValueError):
            pass
        time.sleep(0.05)
    raise AssertionError(f"endpoint {url} did not become ready")


def _wait_replica_ready(base_url: str, transport, timeout: float = 10) -> None:
    from enginetailor.control_plane import RemoteReplicaGateway
    gateway = RemoteReplicaGateway(
        base_url,
        bearer_token=_GATEWAY_TOKEN,
        transport=transport,
        timeout_seconds=1,
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if gateway.active_aliases() == ("chat",):
            return
        time.sleep(0.05)
    raise AssertionError("replica worker did not become ready")


def _wait_converged(converger: ReplicaMembershipConverger,
                     expected_revision: int,
                     timeout: float = 10) -> None:
    """Wait until the converger reports the expected revision converged."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = converger.status()
        if status.converged and status.observed_revision >= expected_revision:
            return
        time.sleep(_POLL_INTERVAL)
    status = converger.status()
    raise AssertionError(
        f"converger did not reach revision {expected_revision} "
        f"(observed={status.observed_revision}, "
        f"applied={status.applied_revision}, "
        f"converged={status.converged})"
    )


# ── Test ───────────────────────────────────────────────────────────────


def test_bootstrap_v3_membership_authority_process_gate(tmp_path) -> None:
    """Full bootstrap-v3 gate: independently deployed membership HTTP authority,
    private-CA workers, live revision polling, inference routing, signal-owned
    shutdown, and restart reconstruction.
    """
    ctx = multiprocessing.get_context("spawn")
    ca_path, cert_path, key_path = _generate_private_ca(tmp_path)
    ssl_ctx = ssl.create_default_context(cafile=str(ca_path))

    # Durable membership storage shared by the HTTP authority
    membership_root = (tmp_path / "membership").resolve()
    membership_root.mkdir(parents=True, exist_ok=True)
    local_storage = LocalReplicaMembershipStorage(membership_root)
    _ = local_storage  # initialized

    # ── Phase 1: Start the membership HTTP authority ──
    membership_port = _free_port()
    membership_ready = _free_port()
    authority_proc = ctx.Process(
        target=_run_membership_authority,
        args=(str(membership_root), membership_port, _TOKEN, membership_ready),
        daemon=True,
    )
    authority_proc.start()
    _wait_ready_server(membership_ready)
    _wait_http_ready(f"http://127.0.0.1:{membership_port}/live", timeout=10)

    try:
        # ── Phase 2: Start private-CA worker listeners ──
        transport = UrllibReplicaGatewayTransport(ssl_context=ssl_ctx)
        port_a, port_b = _free_port(), _free_port()
        url_a = f"https://127.0.0.1:{port_a}"
        url_b = f"https://127.0.0.1:{port_b}"

        ready_a = _free_port()
        ready_b = _free_port()
        worker_a = ctx.Process(
            target=_run_worker_gateway,
            args=("worker-a", port_a, str(cert_path), str(key_path),
                  _GATEWAY_TOKEN, ready_a),
            daemon=True,
        )
        worker_b = ctx.Process(
            target=_run_worker_gateway,
            args=("worker-b", port_b, str(cert_path), str(key_path),
                  _GATEWAY_TOKEN, ready_b),
            daemon=True,
        )
        worker_a.start()
        worker_b.start()
        _wait_ready_server(ready_a)
        _wait_ready_server(ready_b)
        _wait_replica_ready(url_a, transport)
        _wait_replica_ready(url_b, transport)

        try:
            # ── Phase 3: Live poller + convergence via HTTP membership authority ──
            http_storage = HttpReplicaMembershipStorage(
                f"http://127.0.0.1:{membership_port}",
                bearer_token=_TOKEN,
                timeout_seconds=5,
                allow_insecure=True,
            )
            resolver = RemoteReplicaEndpointResolver(
                default_bearer_token=_GATEWAY_TOKEN,
                transport=transport,
                timeout_seconds=1,
                circuit_failure_threshold=1,
                circuit_reset_seconds=0.2,
            )
            converger = ReplicaMembershipConverger(http_storage, resolver)

            # Bootstrap-v3 live polling: a daemon thread polls the authority
            # at _POLL_INTERVAL, matching the production loop pattern in
            # run_deployment_process (converge_membership).
            _poller_stop = threading.Event()

            def _run_poller() -> None:
                while not _poller_stop.is_set():
                    converger.step()
                    _poller_stop.wait(_POLL_INTERVAL)

            poller = threading.Thread(target=_run_poller, daemon=True)
            poller.start()

            try:
                # Revision 1: single worker A
                http_storage.compare_and_swap(
                    0,
                    ReplicaMembershipSnapshot(
                        1,
                        (ReplicaEndpointRecord("a", url_a, 1),),
                    ),
                )
                _wait_converged(converger, expected_revision=1)
                assert converger.gateway.active_aliases() == ("chat",)

                # Generate on A
                result_a = list(
                    converger.gateway.generate(
                        "chat", "tenant-a",
                        GenerationRequest("request-a", "hello", 2),
                    )
                )
                assert result_a[0].text == "worker-a"

                # Revision 2: scale to A+B
                http_storage.compare_and_swap(
                    1,
                    ReplicaMembershipSnapshot(
                        2,
                        (
                            ReplicaEndpointRecord("a", url_a, 1),
                            ReplicaEndpointRecord("b", url_b, 1),
                        ),
                    ),
                )
                _wait_converged(converger, expected_revision=2)
                scaled = list(
                    converger.gateway.generate(
                        "chat", "new-tenant",
                        GenerationRequest("request-b", "hello", 2),
                    )
                )
                assert scaled[0].text == "worker-b"

                # Revision 3: remove A (draining)
                http_storage.compare_and_swap(
                    2,
                    ReplicaMembershipSnapshot(
                        3,
                        (ReplicaEndpointRecord("b", url_b, 1),),
                    ),
                )
                _wait_converged(converger, expected_revision=3)
                status = converger.gateway.status()
                member_states = {
                    item.replica_id: item.lifecycle.value
                    for item in status.members
                }
                assert member_states == {"b": "active"}

                # A is draining (no active requests), so it should be removed
                assert [
                    item.replica_id
                    for item in converger.gateway.status().members
                ] == ["b"]

                # Revision 4: signal-owned shutdown of worker B
                # Stop B via SIGTERM, then verify resolve fails
                os.kill(worker_b.pid, signal.SIGTERM)
                worker_b.join(timeout=15)
                assert not worker_b.is_alive()
                # Uvicorn owns SIGTERM and must return normally; a negative signal
                # exit would prove process death, not coordinated shutdown.
                assert worker_b.exitcode == 0

                # Attempt to generate on stopped B -> fails at circuit
                time.sleep(0.3)  # circuit cooldown
                with pytest.raises(ReplicaSetAdmissionError):
                    converger.gateway.generate(
                        "chat", "failed-worker",
                        GenerationRequest("request-failed", "hello", 2),
                    )

                # ── Phase 5: Restart B on same endpoint ──
                ready_b2 = _free_port()
                worker_b = ctx.Process(
                    target=_run_worker_gateway,
                    args=("worker-b-restarted", port_b, str(cert_path), str(key_path),
                          _GATEWAY_TOKEN, ready_b2),
                    daemon=True,
                )
                worker_b.start()
                _wait_ready_server(ready_b2)
                _wait_replica_ready(url_b, transport)
                time.sleep(0.3)  # circuit recovery

                restarted = list(
                    converger.gateway.generate(
                        "chat", "after-restart",
                        GenerationRequest("request-restarted", "hello", 2),
                    )
                )
                assert restarted[0].text == "worker-b-restarted"

                # ── Phase 6: Scale to zero ──
                http_storage.compare_and_swap(3, ReplicaMembershipSnapshot(4, ()))
                _wait_converged(converger, expected_revision=4)
                assert converger.gateway.active_aliases() == ()
                assert converger.gateway.status().members == ()

            finally:
                # Stop the live poller thread
                _poller_stop.set()
                poller.join(timeout=5)
                assert not poller.is_alive()

        finally:
            for proc, label in [(worker_a, "worker-a"), (worker_b, "worker-b")]:
                if proc.is_alive():
                    os.kill(proc.pid, signal.SIGTERM)
                    proc.join(timeout=10)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=5)
                # A process that was already joined (worker_b after SIGTERM)
                # still has exitcode set.  For cleanup-only kills, we accept
                # any exit.
                if proc.exitcode is not None:
                    assert proc.exitcode in {
                        0, -signal.SIGTERM.value, -signal.SIGKILL.value, -9,
                    }

    finally:
        # Signal-owned shutdown of the membership authority
        os.kill(authority_proc.pid, signal.SIGTERM)
        authority_proc.join(timeout=10)
        if authority_proc.is_alive():
            authority_proc.kill()
            authority_proc.join(timeout=5)
        assert not authority_proc.is_alive()
        # The authority must consume SIGTERM and return normally.
        assert authority_proc.exitcode == 0

    # ── Phase 7: Restart reconstruction ──
    # Verify the HTTP authority survives restart with its history intact
    restarted_storage = LocalReplicaMembershipStorage(membership_root)
    recovered = restarted_storage.load()
    assert recovered.revision == 4
    assert recovered.records == ()

    # Start a fresh authority and verify convergence from scratch
    fresh_port = _free_port()
    fresh_ready = _free_port()
    fresh_proc = ctx.Process(
        target=_run_membership_authority,
        args=(str(membership_root), fresh_port, _TOKEN, fresh_ready),
        daemon=True,
    )
    fresh_proc.start()
    _wait_ready_server(fresh_ready)
    _wait_http_ready(f"http://127.0.0.1:{fresh_port}/live", timeout=10)

    try:
        fresh_http = HttpReplicaMembershipStorage(
            f"http://127.0.0.1:{fresh_port}",
            bearer_token=_TOKEN,
            timeout_seconds=5,
            allow_insecure=True,
        )
        # Verify revision 4 is the current (empty membership)
        snapshot = fresh_http.load()
        assert snapshot.revision == 4
        assert snapshot.records == ()

        # Verify revision history is accessible
        rev1 = fresh_http.load_revision(1)
        assert len(rev1.records) == 1
        assert rev1.records[0].replica_id == "a"
        rev3 = fresh_http.load_revision(3)
        assert len(rev3.records) == 1
        assert rev3.records[0].replica_id == "b"

        # Verify convergence from the fresh authority works
        fresh_resolver = RemoteReplicaEndpointResolver(
            default_bearer_token=_GATEWAY_TOKEN,
            transport=transport,
            timeout_seconds=1,
        )
        fresh_converger = ReplicaMembershipConverger(fresh_http, fresh_resolver)
        assert fresh_converger.status().converged
        assert fresh_converger.status().observed_revision == 4
    finally:
        os.kill(fresh_proc.pid, signal.SIGTERM)
        fresh_proc.join(timeout=10)
        if fresh_proc.is_alive():
            fresh_proc.kill()
            fresh_proc.join(timeout=5)
        assert not fresh_proc.is_alive()
        assert fresh_proc.exitcode == 0