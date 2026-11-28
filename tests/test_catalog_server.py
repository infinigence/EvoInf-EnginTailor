from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from enginetailor.artifacts import CapsuleContractError, CatalogSnapshot
from enginetailor.artifacts.catalog_server import (
    create_catalog_app,
    read_bearer_token_file,
    run_catalog_server,
)

_TOKEN = "catalog-test-token-0123456789abcdef"


async def _request(app, path: str, *, token: str | None = None) -> int:
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    headers = ()
    if token is not None:
        headers = ((b"authorization", f"Bearer {token}".encode()),)
    await app(
        {"type": "http", "method": "GET", "path": path, "headers": headers},
        receive,
        send,
    )
    return sent[0]["status"]


def _token_file(tmp_path):
    token_file = tmp_path / "catalog.token"
    token_file.write_text(_TOKEN, encoding="utf-8")
    token_file.chmod(0o600)
    return token_file


def test_catalog_server_requires_owner_only_canonical_authentication(tmp_path) -> None:
    root = (tmp_path / "catalog").resolve()
    token_file = _token_file(tmp_path)
    assert read_bearer_token_file(token_file) == _TOKEN
    app = create_catalog_app(root, bearer_token_file=token_file)
    assert asyncio.run(_request(app, "/v1/catalog/current")) == 401
    assert asyncio.run(_request(app, "/v1/catalog/current", token=_TOKEN)) == 200
    assert asyncio.run(_request(app, "/live")) == 200

    token_file.chmod(0o644)
    with pytest.raises(CapsuleContractError, match="group or others"):
        read_bearer_token_file(token_file)
    token_file.chmod(0o600)
    symlink = tmp_path / "token-link"
    symlink.symlink_to(token_file)
    with pytest.raises(CapsuleContractError, match="symlink"):
        read_bearer_token_file(symlink)
    token_file.write_text("too-short", encoding="utf-8")
    with pytest.raises(CapsuleContractError, match="at least 32"):
        read_bearer_token_file(token_file)


def test_catalog_server_runner_enforces_network_and_tls_posture(tmp_path) -> None:
    token_file = _token_file(tmp_path)
    calls = []

    def runner(app, **kwargs):
        calls.append((app, kwargs))

    run_catalog_server(
        (tmp_path / "catalog").resolve(),
        bearer_token_file=token_file,
        host="127.0.0.2",
        port=9081,
        runner=runner,
    )
    assert len(calls) == 1
    app, kwargs = calls[0]
    assert kwargs == {
        "host": "127.0.0.2",
        "port": 9081,
        "log_level": "info",
        "proxy_headers": False,
        "server_header": False,
        "date_header": False,
        "ssl_certfile": None,
        "ssl_keyfile": None,
        "workers": 1,
    }
    assert _TOKEN not in repr(kwargs)
    assert asyncio.run(_request(app, "/v1/catalog/current", token=_TOKEN)) == 200

    with pytest.raises(CapsuleContractError, match="require TLS"):
        run_catalog_server(
            (tmp_path / "public").resolve(),
            bearer_token_file=token_file,
            host="0.0.0.0",
            runner=runner,
        )
    with pytest.raises(CapsuleContractError, match="supplied together"):
        run_catalog_server(
            (tmp_path / "partial-tls").resolve(),
            bearer_token_file=token_file,
            tls_certificate=tmp_path / "missing.crt",
            runner=runner,
        )

    certificate = tmp_path / "catalog.crt"
    private_key = tmp_path / "catalog.key"
    certificate.write_text("certificate", encoding="utf-8")
    private_key.write_text("private-key", encoding="utf-8")
    private_key.chmod(0o600)
    run_catalog_server(
        (tmp_path / "tls-catalog").resolve(),
        bearer_token_file=token_file,
        host="0.0.0.0",
        tls_certificate=certificate,
        tls_private_key=private_key,
        runner=runner,
    )
    assert calls[-1][1]["ssl_certfile"] == str(certificate.resolve())
    assert calls[-1][1]["ssl_keyfile"] == str(private_key.resolve())

    with pytest.raises(CapsuleContractError, match="port"):
        run_catalog_server(
            (tmp_path / "other").resolve(),
            bearer_token_file=token_file,
            port=0,
            runner=runner,
        )


def test_catalog_server_rejects_relative_or_symlinked_storage_root(tmp_path) -> None:
    token_file = _token_file(tmp_path)
    with pytest.raises(CapsuleContractError, match="must be absolute"):
        create_catalog_app("relative/catalog", bearer_token_file=token_file)
    real_root = tmp_path / "real-catalog"
    real_root.mkdir()
    linked_root = tmp_path / "linked-catalog"
    linked_root.symlink_to(real_root, target_is_directory=True)
    with pytest.raises(CapsuleContractError, match="symlink"):
        create_catalog_app(linked_root, bearer_token_file=token_file)


def test_catalog_server_real_uvicorn_restart_round_trip(tmp_path) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    token_file = _token_file(tmp_path)
    root = (tmp_path / "catalog").resolve()
    base = f"http://127.0.0.1:{port}"

    def start():
        server = uvicorn.Server(
            uvicorn.Config(
                create_catalog_app(root, bearer_token_file=token_file),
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
        assert json.loads(urlopen(base + "/live", timeout=2).read()) == {
            "status": "live"
        }
        with pytest.raises(HTTPError) as unauthorized:
            urlopen(base + "/v1/catalog/current", timeout=2)
        assert unauthorized.value.code == 401
        snapshot = CatalogSnapshot(1, (), ())
        commit = Request(
            base + "/v1/catalog/current",
            data=snapshot.to_json_bytes(),
            method="PUT",
            headers={
                "Authorization": f"Bearer {_TOKEN}",
                "Content-Type": "application/json",
                "If-Match": '"0"',
            },
        )
        with urlopen(commit, timeout=2) as response:
            assert response.status == 204
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()

    server, thread = start()
    try:
        current = Request(
            base + "/v1/catalog/current",
            headers={"Authorization": f"Bearer {_TOKEN}"},
        )
        with urlopen(current, timeout=2) as response:
            assert CatalogSnapshot.from_json_bytes(response.read()).revision == 1
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()
