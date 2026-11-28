from __future__ import annotations

import socket
import threading
import time

import pytest

from enginetailor.artifacts import CapsuleContractError
from enginetailor.control_plane import (
    DeploymentPolicyAuthority,
    HttpDeploymentPolicyStorage,
)
from enginetailor.control_plane.policy import DeploymentPolicyError
from enginetailor.control_plane.policy_server import (
    create_policy_app,
    read_policy_bearer_token_file,
    run_policy_server,
)
from enginetailor.runtime import DeploymentPolicy

_TOKEN = "deployment-policy-test-token-0123456789abcdef"


def _token_file(tmp_path):
    path = tmp_path / "policy.token"
    path.write_text(_TOKEN, encoding="utf-8")
    path.chmod(0o600)
    return path


def test_policy_server_reuses_secret_listener_and_storage_hardening(tmp_path) -> None:
    token_file = _token_file(tmp_path)
    root = (tmp_path / "policy").resolve()
    calls = []

    run_policy_server(
        root,
        bearer_token_file=token_file,
        host="127.0.0.2",
        port=9083,
        runner=lambda app, **kwargs: calls.append((app, kwargs)),
    )
    assert read_policy_bearer_token_file(token_file) == _TOKEN
    assert calls[0][1] == {
        "host": "127.0.0.2",
        "port": 9083,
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
        run_policy_server(
            (tmp_path / "public").resolve(),
            bearer_token_file=token_file,
            host="0.0.0.0",
            runner=lambda *_args, **_kwargs: None,
        )
    with pytest.raises(DeploymentPolicyError, match="absolute"):
        create_policy_app("relative/policy", bearer_token_file=token_file)
    root.mkdir(exist_ok=True)
    linked = tmp_path / "linked-policy"
    linked.symlink_to(root, target_is_directory=True)
    with pytest.raises(DeploymentPolicyError, match="symlink"):
        create_policy_app(linked, bearer_token_file=token_file)

    token_file.chmod(0o644)
    with pytest.raises(CapsuleContractError, match="group or others"):
        read_policy_bearer_token_file(token_file)


def test_policy_server_real_http_cas_rollback_and_restart(tmp_path) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    root = (tmp_path / "policy").resolve()
    token_file = _token_file(tmp_path)
    base = f"http://127.0.0.1:{port}"

    def start():
        server = uvicorn.Server(
            uvicorn.Config(
                create_policy_app(root, bearer_token_file=token_file),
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
        remote = DeploymentPolicyAuthority(
            HttpDeploymentPolicyStorage(
                base,
                bearer_token=_TOKEN,
                allow_insecure=True,
            )
        )
        first = remote.transaction(catalog_revision=4).bind(
            "chat", DeploymentPolicy(max_queue_size=8)
        ).commit()
        second = remote.transaction(catalog_revision=4).bind(
            "chat", DeploymentPolicy(max_queue_size=16)
        ).commit()
        restored = remote.rollback(
            first.revision,
            expected_revision=second.revision,
            catalog_revision=4,
        )
        assert restored.restored_from_revision == first.revision
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()

    server, thread = start()
    try:
        restarted = DeploymentPolicyAuthority(
            HttpDeploymentPolicyStorage(
                base,
                bearer_token=_TOKEN,
                allow_insecure=True,
            )
        )
        assert restarted.snapshot() == restored
        assert restarted.snapshot().policies["chat"].max_queue_size == 8
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()
