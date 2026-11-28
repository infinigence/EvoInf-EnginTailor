from __future__ import annotations

import socket
import threading
import time

import pytest
from cryptography.hazmat.primitives import serialization

from enginetailor.artifacts import (
    HttpSignedReleaseStatementResolver,
    LocalSignedReleaseIndex,
    ReleaseIndexError,
)
from enginetailor.artifacts.capsule import CapsuleContractError
from enginetailor.artifacts.release_index_server import (
    create_release_index_app,
    load_release_trust_store,
    read_release_index_bearer_token_file,
    run_release_index_server,
)
from orchestrate.exporter.supply_chain import read_signed_supply_chain
from tests.test_local_artifact_resolver import _release

_TOKEN = "release-index-test-token-0123456789abcdef"


def _token_file(tmp_path):
    token_file = tmp_path / "release-index.token"
    token_file.write_text(_TOKEN, encoding="utf-8")
    token_file.chmod(0o600)
    return token_file


def _public_key_file(tmp_path, signer):
    path = tmp_path / "release-root.pem"
    path.write_bytes(
        signer.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    return path


def test_release_index_server_loads_explicit_ed25519_trust_roots(tmp_path) -> None:
    _entry, _artifact, signer = _release(tmp_path)
    public_key = _public_key_file(tmp_path, signer)
    loaded = load_release_trust_store([f"capsule-root={public_key}"])
    assert loaded["capsule-root"].public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    ) == signer.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )

    with pytest.raises(CapsuleContractError, match="at least one"):
        load_release_trust_store([])
    with pytest.raises(CapsuleContractError, match="canonical"):
        load_release_trust_store([str(public_key)])
    with pytest.raises(CapsuleContractError, match="duplicate"):
        load_release_trust_store(
            [f"capsule-root={public_key}", f"capsule-root={public_key}"]
        )
    linked = tmp_path / "linked-root.pem"
    linked.symlink_to(public_key.name)
    with pytest.raises(CapsuleContractError, match="symlink"):
        load_release_trust_store([f"capsule-root={linked}"])


def test_release_index_server_reuses_shared_token_and_listener_hardening(
    tmp_path,
) -> None:
    _entry, _artifact, signer = _release(tmp_path)
    token_file = _token_file(tmp_path)
    public_key = _public_key_file(tmp_path, signer)
    calls = []

    def runner(app, **kwargs):
        calls.append((app, kwargs))

    run_release_index_server(
        (tmp_path / "index").resolve(),
        bearer_token_file=token_file,
        trusted_key_specs=[f"capsule-root={public_key}"],
        host="127.0.0.2",
        port=9082,
        runner=runner,
    )
    assert read_release_index_bearer_token_file(token_file) == _TOKEN
    assert calls[0][1] == {
        "host": "127.0.0.2",
        "port": 9082,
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
        run_release_index_server(
            (tmp_path / "public").resolve(),
            bearer_token_file=token_file,
            trusted_key_specs=[f"capsule-root={public_key}"],
            host="0.0.0.0",
            runner=runner,
        )
    with pytest.raises(CapsuleContractError, match="supplied together"):
        run_release_index_server(
            (tmp_path / "partial-tls").resolve(),
            bearer_token_file=token_file,
            trusted_key_specs=[f"capsule-root={public_key}"],
            tls_certificate=tmp_path / "missing.crt",
            runner=runner,
        )


def test_release_index_server_rejects_relative_or_symlinked_index_root(
    tmp_path,
) -> None:
    _entry, _artifact, signer = _release(tmp_path)
    token_file = _token_file(tmp_path)
    trust_store = {"capsule-root": signer.public_key()}
    with pytest.raises(ReleaseIndexError, match="must be absolute"):
        create_release_index_app(
            "relative/index",
            bearer_token_file=token_file,
            trust_store=trust_store,
        )
    real_root = tmp_path / "real-index"
    real_root.mkdir()
    linked_root = tmp_path / "linked-index"
    linked_root.symlink_to(real_root, target_is_directory=True)
    with pytest.raises(ReleaseIndexError, match="symlink"):
        create_release_index_app(
            linked_root,
            bearer_token_file=token_file,
            trust_store=trust_store,
        )


def test_release_index_server_real_http_restart_round_trip(tmp_path) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    entry, artifact, signer = _release(tmp_path)
    signed = read_signed_supply_chain(artifact.statement)
    token_file = _token_file(tmp_path)
    root = (tmp_path / "release-index").resolve()
    trust_store = {"capsule-root": signer.public_key()}
    LocalSignedReleaseIndex(root, trust_store=trust_store).publish(entry, signed)
    base = f"http://127.0.0.1:{port}"

    def start():
        server = uvicorn.Server(
            uvicorn.Config(
                create_release_index_app(
                    root,
                    bearer_token_file=token_file,
                    trust_store=trust_store,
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

    resolver = HttpSignedReleaseStatementResolver(
        base,
        trust_store=trust_store,
        bearer_token=_TOKEN,
        allow_insecure=True,
    )
    for _restart in range(2):
        server, thread = start()
        try:
            assert resolver.resolve(entry) == signed
        finally:
            server.should_exit = True
            thread.join(timeout=10)
        assert not thread.is_alive()
