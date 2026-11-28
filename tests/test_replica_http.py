from __future__ import annotations

import json
import socket
import ssl
import threading
import time
from urllib.parse import urlsplit

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from enginetailor.artifacts import CapsuleContractError
from enginetailor.control_plane.replica_authority import (
    HttpReplicaMembershipStorage,
    LocalReplicaMembershipStorage,
    ReplicaAuthorityConflictError,
    ReplicaAuthorityError,
    ReplicaEndpointRecord,
    ReplicaMembershipSnapshot,
    UrllibReplicaMembershipTransport,
)
from enginetailor.control_plane.replica_http import ReplicaMembershipAsgiApplication
from enginetailor.control_plane.replica_server import (
    create_replica_membership_app,
    read_replica_membership_bearer_token_file,
    run_replica_membership_server,
)

_TOKEN = "replica-authority-token-0123456789abcdef"


def test_urllib_membership_transport_uses_host_ssl_context(monkeypatch) -> None:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    calls = []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, size):
            calls.append(("read", size))
            return b"ok"

    def urlopen(request, *, timeout, context):
        calls.append((request.full_url, timeout, context))
        return Response()

    monkeypatch.setattr(
        "enginetailor.control_plane.replica_authority.urlopen",
        urlopen,
    )
    transport = UrllibReplicaMembershipTransport(ssl_context=context)
    assert transport.request(
        "GET",
        "https://membership.example/current",
        {"Authorization": "Bearer token"},
        None,
        2.5,
        7,
    ) == (200, b"ok")
    assert calls == [
        ("https://membership.example/current", 2.5, context),
        ("read", 8),
    ]
    with pytest.raises(TypeError, match="SSLContext"):
        UrllibReplicaMembershipTransport(ssl_context=object())


class _Transport:
    def __init__(self, app):
        self.client = TestClient(app)

    def request(self, method, url, headers, body, _timeout, _max_response_bytes):
        response = self.client.request(
            method,
            urlsplit(url).path,
            headers=headers,
            content=body,
        )
        return response.status_code, response.content


class _ScriptedTransport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, headers, body, timeout, max_response_bytes):
        self.calls.append(
            (method, url, headers, body, timeout, max_response_bytes)
        )
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _snapshot(revision):
    return ReplicaMembershipSnapshot(
        revision,
        (ReplicaEndpointRecord("a", "https://replica.example", 4),),
    )


def _token_file(tmp_path):
    path = tmp_path / "replica.token"
    path.write_text(_TOKEN, encoding="utf-8")
    path.chmod(0o600)
    return path


def test_authenticated_replica_http_cas_history_and_client_bounds(tmp_path) -> None:
    storage = LocalReplicaMembershipStorage((tmp_path / "replicas").resolve())
    app = ReplicaMembershipAsgiApplication(storage, bearer_token=_TOKEN)
    client = TestClient(app)
    unauthorized = client.get("/v1/replica-memberships/current")
    assert unauthorized.status_code == 401
    assert unauthorized.headers["www-authenticate"] == "Bearer"
    assert client.get("/live").status_code == 200
    assert client.get("/ready").status_code == 200
    remote = HttpReplicaMembershipStorage(
        "http://authority.test",
        bearer_token=_TOKEN,
        allow_insecure=True,
        transport=_Transport(app),
    )
    assert remote.load().revision == 0
    remote.compare_and_swap(0, _snapshot(1))
    assert remote.load() == _snapshot(1)
    assert remote.load_revision(0).revision == 0
    with pytest.raises(ReplicaAuthorityConflictError):
        remote.compare_and_swap(0, ReplicaMembershipSnapshot(1, ()))

    bounded = HttpReplicaMembershipStorage(
        "http://authority.test",
        bearer_token=_TOKEN,
        allow_insecure=True,
        max_response_bytes=1,
        transport=_Transport(app),
    )
    with pytest.raises(ReplicaAuthorityError, match="too large"):
        bounded.load()


def test_replica_http_enforces_canonical_cas_and_method_contract(tmp_path) -> None:
    storage = LocalReplicaMembershipStorage((tmp_path / "replicas").resolve())
    client = TestClient(
        ReplicaMembershipAsgiApplication(
            storage,
            bearer_token=_TOKEN,
            max_request_bytes=4096,
        )
    )
    auth = {"Authorization": f"Bearer {_TOKEN}"}

    current = client.get("/v1/replica-memberships/current", headers=auth)
    assert current.status_code == 200
    assert current.headers["etag"] == '"0"'
    assert current.headers["cache-control"] == "no-store"
    assert current.headers["x-content-type-options"] == "nosniff"

    canonical = _snapshot(1).to_json_bytes()
    missing_match = client.put(
        "/v1/replica-memberships/current",
        headers={**auth, "Content-Type": "application/json"},
        content=canonical,
    )
    assert missing_match.status_code == 428
    invalid_match = client.put(
        "/v1/replica-memberships/current",
        headers={
            **auth,
            "Content-Type": "application/json",
            "If-Match": "0",
        },
        content=canonical,
    )
    assert invalid_match.status_code == 400
    wrong_media = client.put(
        "/v1/replica-memberships/current",
        headers={**auth, "Content-Type": "text/plain", "If-Match": '"0"'},
        content=canonical,
    )
    assert wrong_media.status_code == 415

    noncanonical = json.dumps(_snapshot(1).to_dict(), indent=2).encode()
    rejected = client.put(
        "/v1/replica-memberships/current",
        headers={
            **auth,
            "Content-Type": "application/json; charset=utf-8",
            "If-Match": '"0"',
        },
        content=noncanonical,
    )
    assert rejected.status_code == 400

    committed = client.put(
        "/v1/replica-memberships/current",
        headers={
            **auth,
            "Content-Type": "application/json",
            "If-Match": '"0"',
        },
        content=canonical,
    )
    assert committed.status_code == 204
    assert committed.headers["etag"] == '"1"'
    stale = client.put(
        "/v1/replica-memberships/current",
        headers={
            **auth,
            "Content-Type": "application/json",
            "If-Match": '"0"',
        },
        content=canonical,
    )
    assert stale.status_code == 412
    historical = client.get(
        "/v1/replica-memberships/revisions/0", headers=auth
    )
    assert historical.status_code == 200
    assert historical.headers["etag"] == '"0"'
    assert client.post(
        "/v1/replica-memberships/current", headers=auth
    ).headers["allow"] == "GET, PUT"
    assert client.put(
        "/v1/replica-memberships/revisions/0", headers=auth
    ).headers["allow"] == "GET"

    tiny = TestClient(
        ReplicaMembershipAsgiApplication(
            storage,
            bearer_token=_TOKEN,
            max_request_bytes=8,
        )
    )
    oversized = tiny.put(
        "/v1/replica-memberships/current",
        headers={
            **auth,
            "Content-Type": "application/json",
            "If-Match": '"1"',
        },
        content=b"{" + b"x" * 8,
    )
    assert oversized.status_code == 413


def test_replica_http_maps_storage_failures_without_detail_leaks() -> None:
    class FailedStorage:
        def load(self):
            raise ReplicaAuthorityError("sensitive backend detail")

        def load_revision(self, _revision):
            raise ReplicaAuthorityError("sensitive backend detail")

        def compare_and_swap(self, _expected, _snapshot):
            raise ReplicaAuthorityError("sensitive backend detail")

    client = TestClient(
        ReplicaMembershipAsgiApplication(FailedStorage(), bearer_token=_TOKEN)
    )
    auth = {"Authorization": f"Bearer {_TOKEN}"}
    ready = client.get("/ready")
    assert ready.status_code == 503
    assert b"sensitive" not in ready.content
    current = client.get("/v1/replica-memberships/current", headers=auth)
    assert current.status_code == 503
    assert b"sensitive" not in current.content
    commit = client.put(
        "/v1/replica-memberships/current",
        headers={
            **auth,
            "Content-Type": "application/json",
            "If-Match": '"0"',
        },
        content=_snapshot(1).to_json_bytes(),
    )
    assert commit.status_code == 503
    assert b"sensitive" not in commit.content


def test_replica_http_client_rejects_malformed_remote_responses() -> None:
    cases = [
        ((True, b""), "response is invalid"),
        ((200, "not-bytes"), "response is invalid"),
        ((200, b"12345"), "too large"),
        ((200, b"{}"), "JSON|schema"),
    ]
    for response, message in cases:
        transport = _ScriptedTransport(response)
        client = HttpReplicaMembershipStorage(
            "https://authority.test/prefix",
            bearer_token=_TOKEN,
            max_response_bytes=4,
            transport=transport,
        )
        with pytest.raises(ReplicaAuthorityError, match=message):
            client.load()
        call = transport.calls[0]
        assert call[1] == (
            "https://authority.test/prefix/v1/replica-memberships/current"
        )
        assert call[5] == 4
        assert call[2]["Authorization"] == f"Bearer {_TOKEN}"

    noncanonical = _snapshot(1).to_json_bytes().replace(b'"kind"', b' "kind"')
    client = HttpReplicaMembershipStorage(
        "https://authority.test",
        bearer_token=_TOKEN,
        transport=_ScriptedTransport((200, noncanonical)),
    )
    with pytest.raises(ReplicaAuthorityError, match="not canonical"):
        client.load()

    wrong_revision = HttpReplicaMembershipStorage(
        "https://authority.test",
        bearer_token=_TOKEN,
        transport=_ScriptedTransport((200, _snapshot(1).to_json_bytes())),
    )
    with pytest.raises(ReplicaAuthorityError, match="identity mismatch"):
        wrong_revision.load_revision(0)

    nonempty_commit = HttpReplicaMembershipStorage(
        "https://authority.test",
        bearer_token=_TOKEN,
        transport=_ScriptedTransport((204, b"unexpected")),
    )
    with pytest.raises(ReplicaAuthorityError, match="commit response is invalid"):
        nonempty_commit.compare_and_swap(0, _snapshot(1))


def test_replica_server_reuses_hardened_secret_and_listener_runtime(tmp_path) -> None:
    token = _token_file(tmp_path)
    calls = []
    run_replica_membership_server(
        (tmp_path / "storage").resolve(),
        bearer_token_file=token,
        host="127.0.0.2",
        port=9084,
        runner=lambda app, **kwargs: calls.append((app, kwargs)),
    )
    assert read_replica_membership_bearer_token_file(token) == _TOKEN
    assert calls[0][1] == {
        "host": "127.0.0.2",
        "port": 9084,
        "log_level": "info",
        "proxy_headers": False,
        "server_header": False,
        "date_header": False,
        "ssl_certfile": None,
        "ssl_keyfile": None,
        "workers": 1,
    }
    assert _TOKEN not in repr(calls[0][1])
    with pytest.raises(CapsuleContractError, match="require TLS"):
        run_replica_membership_server(
            (tmp_path / "public").resolve(),
            bearer_token_file=token,
            host="0.0.0.0",
            runner=lambda *_args, **_kwargs: None,
        )
    with pytest.raises(ReplicaAuthorityError, match="absolute"):
        create_replica_membership_app(
            "relative/replica",
            bearer_token_file=token,
        )
    root = (tmp_path / "real-storage").resolve()
    root.mkdir()
    linked = tmp_path / "linked-storage"
    linked.symlink_to(root, target_is_directory=True)
    with pytest.raises(ReplicaAuthorityError, match="symlink"):
        create_replica_membership_app(linked, bearer_token_file=token)
    token.chmod(0o644)
    with pytest.raises(CapsuleContractError, match="group or others"):
        run_replica_membership_server(
            (tmp_path / "bad-secret").resolve(),
            bearer_token_file=token,
            runner=lambda *_args, **_kwargs: None,
        )


def test_replica_authority_real_http_cas_history_and_restart(tmp_path) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    root = (tmp_path / "replicas").resolve()
    token = _token_file(tmp_path)
    base_url = f"http://127.0.0.1:{port}"

    def start():
        server = uvicorn.Server(
            uvicorn.Config(
                create_replica_membership_app(
                    root,
                    bearer_token_file=token,
                ),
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

    server, thread = start()
    try:
        remote = HttpReplicaMembershipStorage(
            base_url,
            bearer_token=_TOKEN,
            allow_insecure=True,
        )
        remote.compare_and_swap(0, _snapshot(1))
        assert remote.load_revision(0).revision == 0
        assert remote.load() == _snapshot(1)
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()

    server, thread = start()
    try:
        restarted = HttpReplicaMembershipStorage(
            base_url,
            bearer_token=_TOKEN,
            allow_insecure=True,
        )
        assert restarted.load() == _snapshot(1)
        assert restarted.load_revision(0).revision == 0
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()
