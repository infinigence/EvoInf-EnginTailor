from __future__ import annotations

import hashlib
import io
import json
import socket
import threading
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from enginetailor.artifacts import CapsuleContractError
from enginetailor.control_plane.replica_authority import ReplicaEndpointRecord
from enginetailor.control_plane.replica_gateway_http import (
    RemoteReplicaEndpointResolver,
    RemoteReplicaGateway,
    RemoteReplicaGatewayError,
    ReplicaGatewayAsgiApplication,
)
from enginetailor.control_plane.replica_gateway_server import (
    read_replica_gateway_bearer_token_file,
    run_replica_gateway_server,
)
from enginetailor.runtime import FinishReason, GenerationRequest, OutputEvent

_TOKEN = "remote-replica-token-0123456789abcdef"


def _json(value) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def _request(request_id="request-1") -> GenerationRequest:
    return GenerationRequest(request_id, "hello", 4, tenant_id="tenant-a")


class _Generation:
    def __init__(self, route, request, events):
        self.route = route
        self.request_id = request.request_id
        self._events = iter(events)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._events)

    def close(self):
        self.closed = True


class _Gateway:
    def __init__(self):
        self.resolutions = []
        self.generations = []
        self.cancellations = []
        self.streams = []

    def resolve(self, alias, routing_key):
        self.resolutions.append((alias, routing_key))
        if alias == "missing":
            from enginetailor.control_plane.deployment import DeploymentControlError

            raise DeploymentControlError("not found")
        return (alias, routing_key, len(self.resolutions))

    def generate_routed(self, route, request):
        self.generations.append((route, request))
        stream = _Generation(
            route,
            request,
            (
                OutputEvent(request.request_id, 0, "ok"),
                OutputEvent(
                    request.request_id,
                    1,
                    "",
                    finish_reason=FinishReason.STOP,
                ),
            ),
        )
        self.streams.append(stream)
        return stream

    def cancel(self, request_id):
        self.cancellations.append(request_id)
        return any(
            request.request_id == request_id for _route, request in self.generations
        )

    def active_aliases(self):
        return ("chat",)


class _MemoryStream:
    def __init__(self, status, content_type, body):
        self.status = status
        self.content_type = content_type
        self._body = io.BytesIO(body)
        self.closed = False

    def readline(self, limit):
        return self._body.readline(limit)

    def close(self):
        self.closed = True
        self._body.close()


class _AsgiTransport:
    def __init__(self, app):
        self.client = TestClient(app)
        self.calls = []

    def request(
        self,
        method,
        url,
        headers,
        body,
        timeout_seconds,
        max_response_bytes,
    ):
        self.calls.append(
            (method, url, headers, body, timeout_seconds, max_response_bytes)
        )
        response = self.client.request(method, url, headers=headers, content=body)
        return response.status_code, response.content

    def open_stream(self, method, url, headers, body, timeout_seconds):
        self.calls.append((method, url, headers, body, timeout_seconds, None))
        response = self.client.request(method, url, headers=headers, content=body)
        return _MemoryStream(
            response.status_code,
            response.headers.get("content-type"),
            response.content,
        )


class _ScriptedTransport:
    def __init__(self, *, responses=(), streams=()):
        self.responses = list(responses)
        self.streams = list(streams)
        self.calls = []

    def request(
        self,
        method,
        url,
        headers,
        body,
        timeout_seconds,
        max_response_bytes,
    ):
        self.calls.append((method, url, headers, body, max_response_bytes))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def open_stream(self, method, url, headers, body, timeout_seconds):
        self.calls.append((method, url, headers, body, timeout_seconds))
        result = self.streams.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def _route_response(token="a" * 43):
    return (
        200,
        _json(
            {
                "kind": "enginetailor.replica-route",
                "route_token": token,
                "schema_version": 1,
            }
        ),
    )


def test_remote_gateway_two_phase_sse_and_one_time_route() -> None:
    local = _Gateway()
    app = ReplicaGatewayAsgiApplication(local, bearer_token=_TOKEN)
    transport = _AsgiTransport(app)
    remote = RemoteReplicaGateway(
        "http://replica.test",
        bearer_token=_TOKEN,
        transport=transport,
        allow_insecure=True,
    )

    assert remote.active_aliases() == ("chat",)
    route = remote.resolve("chat", "raw-session-key")
    assert local.generations == []
    assert local.resolutions == [
        ("chat", hashlib.sha256(b"raw-session-key").hexdigest())
    ]
    assert b"raw-session-key" not in transport.calls[-1][3]

    request = _request()
    generation = remote.generate_routed(route, request)
    assert local.generations[0][0] == local.resolutions[0] + (1,)
    assert list(generation) == [
        OutputEvent(request.request_id, 0, "ok"),
        OutputEvent(
            request.request_id,
            1,
            "",
            finish_reason=FinishReason.STOP,
        ),
    ]
    assert local.streams[0].closed
    assert local.cancellations == []

    with pytest.raises(RemoteReplicaGatewayError, match="HTTP 409"):
        remote.generate_routed(route, _request("request-2"))
    assert len(local.generations) == 1


def test_gateway_service_auth_canonical_bounds_expiry_and_capacity() -> None:
    now = [10.0]
    local = _Gateway()
    app = ReplicaGatewayAsgiApplication(
        local,
        bearer_token=_TOKEN,
        max_request_bytes=512,
        max_route_leases=1,
        route_ttl_seconds=2,
        clock=lambda: now[0],
    )
    client = TestClient(app)
    auth = {
        "Authorization": f"Bearer {_TOKEN}",
        "Content-Type": "application/json",
    }
    assert client.get("/live").status_code == 200
    assert client.get("/ready").status_code == 200
    unauthorized = client.get("/v1/replica-gateway/aliases")
    assert unauthorized.status_code == 401
    assert unauthorized.headers["www-authenticate"] == "Bearer"

    resolve_body = {
        "alias": "chat",
        "kind": "enginetailor.replica-route-resolution",
        "routing_key_sha256": "1" * 64,
        "schema_version": 1,
    }
    noncanonical = client.post(
        "/v1/replica-gateway/resolve",
        headers=auth,
        content=json.dumps(resolve_body, indent=2),
    )
    assert noncanonical.status_code == 400
    assert client.post(
        "/v1/replica-gateway/resolve",
        headers={"Authorization": f"Bearer {_TOKEN}"},
        content=_json(resolve_body),
    ).status_code == 415
    first = client.post(
        "/v1/replica-gateway/resolve",
        headers=auth,
        content=_json(resolve_body),
    )
    assert first.status_code == 200
    full = client.post(
        "/v1/replica-gateway/resolve",
        headers=auth,
        content=_json(resolve_body),
    )
    assert full.status_code == 503
    now[0] += 3
    replacement = client.post(
        "/v1/replica-gateway/resolve",
        headers=auth,
        content=_json(resolve_body),
    )
    assert replacement.status_code == 200

    expired_token = first.json()["route_token"]
    generation_body = _json(
        {
            "kind": "enginetailor.replica-generation",
            "request": _request().to_dict(),
            "route_token": expired_token,
            "schema_version": 1,
        }
    )
    assert client.post(
        "/v1/replica-gateway/generate",
        headers=auth,
        content=generation_body,
    ).status_code == 409
    assert local.generations == []

    oversized = client.post(
        "/v1/replica-gateway/resolve",
        headers=auth,
        content=b"x" * 513,
    )
    assert oversized.status_code == 413
    wrong_method = client.put("/v1/replica-gateway/resolve", headers=auth)
    assert wrong_method.status_code == 405
    assert wrong_method.headers["allow"] == "POST"


def test_remote_stream_rejects_malformed_events_and_cancels_owner() -> None:
    malformed_streams = [
        b"event: output\ndata: {}\n",
        b"event: unknown\ndata: {}\n\n",
        (
            b"event: output\ndata: "
            + _json(OutputEvent("different", 0, "x").to_dict())
            + b"\n"
        ),
    ]
    for index, body in enumerate(malformed_streams):
        cancellation = (
            200,
            _json(
                {
                    "cancelled": True,
                    "kind": "enginetailor.replica-cancellation-result",
                    "schema_version": 1,
                }
            ),
        )
        transport = _ScriptedTransport(
            responses=[_route_response(), cancellation],
            streams=[_MemoryStream(200, "text/event-stream", body)],
        )
        remote = RemoteReplicaGateway(
            "https://replica.test",
            bearer_token=_TOKEN,
            transport=transport,
        )
        route = remote.resolve("chat", "key")
        generation = remote.generate_routed(route, _request(f"request-{index}"))
        with pytest.raises((RemoteReplicaGatewayError, RuntimeError)):
            next(generation)
        assert transport.calls[-1][1].endswith("/v1/replica-gateway/cancel")


def test_remote_gateway_circuit_breaker_is_endpoint_scoped() -> None:
    now = [1.0]
    transport = _ScriptedTransport(
        responses=[
            (503, _json({"error": "unavailable"})),
            (503, _json({"error": "unavailable"})),
            _route_response(),
        ]
    )
    remote = RemoteReplicaGateway(
        "https://replica.test",
        bearer_token=_TOKEN,
        transport=transport,
        circuit_failure_threshold=2,
        circuit_reset_seconds=5,
        clock=lambda: now[0],
    )
    with pytest.raises(RemoteReplicaGatewayError, match="503"):
        remote.resolve("chat", "key")
    with pytest.raises(RemoteReplicaGatewayError, match="503"):
        remote.resolve("chat", "key")
    assert remote.status().circuit_open
    with pytest.raises(RemoteReplicaGatewayError, match="circuit is open"):
        remote.resolve("chat", "key")
    assert len(transport.calls) == 2

    now[0] += 6
    assert remote.resolve("chat", "key").route_token == "a" * 43
    assert not remote.status().circuit_open
    assert remote.status().consecutive_failures == 0


def test_remote_gateway_rejects_bad_stream_metadata_and_response_bounds() -> None:
    oversized = _ScriptedTransport(responses=[(200, b"x" * 5)])
    remote = RemoteReplicaGateway(
        "https://replica.test",
        bearer_token=_TOKEN,
        transport=oversized,
        max_response_bytes=4,
    )
    with pytest.raises(RemoteReplicaGatewayError, match="too large"):
        remote.resolve("chat", "key")

    for status, content_type in ((500, "text/event-stream"), (200, "text/plain")):
        stream = _MemoryStream(status, content_type, b"")
        transport = _ScriptedTransport(
            responses=[_route_response()], streams=[stream]
        )
        remote = RemoteReplicaGateway(
            "https://replica.test",
            bearer_token=_TOKEN,
            transport=transport,
        )
        route = remote.resolve("chat", "key")
        with pytest.raises(RemoteReplicaGatewayError, match="generation failed"):
            remote.generate_routed(route, _request())
        assert stream.closed


def test_remote_route_is_gateway_scoped_and_endpoint_resolver_reuses_identity() -> None:
    first_transport = _ScriptedTransport(responses=[_route_response()])
    first = RemoteReplicaGateway(
        "https://replica-a.test",
        bearer_token=_TOKEN,
        transport=first_transport,
    )
    second = RemoteReplicaGateway(
        "https://replica-b.test",
        bearer_token=_TOKEN,
        transport=_ScriptedTransport(),
    )
    route = first.resolve("chat", "key")
    with pytest.raises(TypeError, match="belong"):
        second.generate_routed(route, _request())

    calls = []

    def factory(base_url, *, bearer_token, marker):
        calls.append((base_url, bearer_token, marker))
        return _Gateway()

    resolver = RemoteReplicaEndpointResolver(
        {"replica-a": _TOKEN},
        gateway_factory=factory,
        marker="owner-config",
    )
    record = ReplicaEndpointRecord(
        "replica-a",
        "https://replica-a.test",
        4,
    )
    gateway = resolver(record)
    assert resolver(record) is gateway
    assert calls == [("https://replica-a.test", _TOKEN, "owner-config")]
    assert _TOKEN not in repr(resolver)
    with pytest.raises(RemoteReplicaGatewayError, match="credential is unavailable"):
        resolver(
            ReplicaEndpointRecord(
                "replica-b",
                "https://replica-b.test",
                4,
            )
        )

    shared = RemoteReplicaEndpointResolver(
        default_bearer_token=_TOKEN,
        gateway_factory=factory,
        marker="shared-cluster-token",
    )
    dynamic = shared(
        ReplicaEndpointRecord("replica-new", "https://replica-new.test", 2)
    )
    assert isinstance(dynamic, _Gateway)
    assert _TOKEN not in repr(shared)


def test_remote_gateway_real_http_stream_and_fresh_server_restart() -> None:
    uvicorn = pytest.importorskip("uvicorn")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    local = _Gateway()
    base_url = f"http://127.0.0.1:{port}"

    def start():
        server = uvicorn.Server(
            uvicorn.Config(
                ReplicaGatewayAsgiApplication(local, bearer_token=_TOKEN),
                host="127.0.0.1",
                port=port,
                log_level="critical",
                access_log=False,
                lifespan="off",
            )
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.started
        return server, thread

    for index in range(2):
        server, thread = start()
        try:
            remote = RemoteReplicaGateway(
                base_url,
                bearer_token=_TOKEN,
                allow_insecure=True,
            )
            route = remote.resolve("chat", f"tenant-{index}")
            request = _request(f"real-request-{index}")
            assert list(remote.generate_routed(route, request))[-1].terminal
        finally:
            server.should_exit = True
            thread.join(timeout=10)
        assert not thread.is_alive()


def test_replica_gateway_server_uses_external_secret_and_hardened_listener(
    tmp_path,
) -> None:
    token = (tmp_path / "replica-gateway.token").resolve()
    token.write_text(_TOKEN + "\n", encoding="utf-8")
    token.chmod(0o600)
    calls = []
    run_replica_gateway_server(
        _Gateway(),
        bearer_token_file=token,
        host="127.0.0.2",
        port=9085,
        runner=lambda app, **kwargs: calls.append((app, kwargs)),
    )
    assert read_replica_gateway_bearer_token_file(token) == _TOKEN
    assert calls[0][1] == {
        "host": "127.0.0.2",
        "port": 9085,
        "log_level": "info",
        "proxy_headers": False,
        "server_header": False,
        "date_header": False,
        "ssl_certfile": None,
        "ssl_keyfile": None,
        "workers": 1,
    }
    assert _TOKEN not in repr(calls)

    with pytest.raises(CapsuleContractError, match="require TLS"):
        run_replica_gateway_server(
            _Gateway(),
            bearer_token_file=token,
            host="0.0.0.0",
            runner=lambda *_args, **_kwargs: None,
        )
    token.chmod(0o644)
    with pytest.raises(CapsuleContractError, match="group or others"):
        read_replica_gateway_bearer_token_file(token)
