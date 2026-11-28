from __future__ import annotations

import asyncio
import json
from urllib.parse import urlsplit

import pytest

from enginetailor.artifacts import CatalogSnapshot
from enginetailor.control_plane import (
    AuthorityDeploymentPolicyResolver,
    DeploymentPolicyAsgiApplication,
    DeploymentPolicyAuthority,
    DeploymentPolicyConflictError,
    DeploymentPolicyError,
    DeploymentPolicySnapshot,
    HttpDeploymentPolicyStorage,
    LocalDeploymentPolicyStorage,
)
from enginetailor.runtime import DeploymentPolicy, LocalRuntimeHost
from tests.test_catalog_deployment_controller import _load_spec


async def _request(app, method, path, *, headers=(), body=b""):
    messages = [{"type": "http.request", "body": body, "more_body": False}]
    sent = []

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    await app(
        {"type": "http", "method": method, "path": path, "headers": list(headers)},
        receive,
        send,
    )
    return sent[0]["status"], dict(sent[0]["headers"]), sent[1]["body"]


class _AsgiTransport:
    def __init__(self, app) -> None:
        self.app = app

    def request(self, method, url, headers, body, timeout_seconds):
        del timeout_seconds
        status, _headers, response_body = asyncio.run(
            _request(
                self.app,
                method,
                urlsplit(url).path,
                headers=tuple(
                    (name.encode("ascii"), value.encode("utf-8"))
                    for name, value in headers.items()
                ),
                body=body or b"",
            )
        )
        return status, response_body


def test_policy_snapshot_is_canonical_strict_and_catalog_bound() -> None:
    authority = DeploymentPolicyAuthority()
    snapshot = (
        authority.transaction(catalog_revision=7)
        .bind("zeta", DeploymentPolicy(max_queue_size=9))
        .bind("alpha", DeploymentPolicy(max_queue_size=3))
        .commit()
    )

    assert snapshot.revision == 1
    assert snapshot.catalog_revision == 7
    assert tuple(snapshot.policies) == ("alpha", "zeta")
    assert DeploymentPolicySnapshot.from_json_bytes(snapshot.to_json_bytes()) == snapshot
    assert snapshot.to_json_bytes().endswith(b"\n")

    parsed = json.loads(snapshot.to_json_bytes())
    parsed["unexpected"] = True
    with pytest.raises(DeploymentPolicyError, match="invalid schema"):
        DeploymentPolicySnapshot.from_json_bytes(json.dumps(parsed).encode())

def test_policy_storage_rejects_relative_root(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(DeploymentPolicyError, match="absolute"):
        LocalDeploymentPolicyStorage("relative-policy")


def test_local_policy_storage_preserves_cas_history_restart_and_rollback(
    tmp_path,
) -> None:
    root = tmp_path / "policies"
    first = DeploymentPolicyAuthority(LocalDeploymentPolicyStorage(root))
    stale = first.transaction(catalog_revision=3).bind(
        "chat", DeploymentPolicy(max_queue_size=8)
    )
    committed = first.transaction(catalog_revision=3).bind(
        "chat", DeploymentPolicy(max_queue_size=16)
    ).commit()
    assert committed.revision == 1

    with pytest.raises(DeploymentPolicyConflictError, match="revision changed"):
        stale.commit()

    restarted = DeploymentPolicyAuthority(LocalDeploymentPolicyStorage(root))
    assert restarted.snapshot() == committed
    assert LocalDeploymentPolicyStorage(root).load_revision(0) == (
        DeploymentPolicySnapshot(0, 0, ())
    )

    changed = restarted.transaction(catalog_revision=3).bind(
        "chat", DeploymentPolicy(max_queue_size=32)
    ).commit()
    restored = restarted.rollback(
        committed.revision,
        expected_revision=changed.revision,
        catalog_revision=4,
    )
    assert restored.revision == 3
    assert restored.catalog_revision == 4
    assert restored.restored_from_revision == committed.revision
    assert restored.policies == committed.policies


def test_authority_resolver_requires_exact_catalog_join_and_revision_guard() -> None:
    authority = DeploymentPolicyAuthority()
    resolver = AuthorityDeploymentPolicyResolver(authority)
    empty = CatalogSnapshot(0, (), ())

    resolution = resolver.resolve_revision(empty)
    assert resolution.policy_revision == 0
    with pytest.raises(TypeError):
        resolution.policies["mutated"] = DeploymentPolicy()
    resolver.assert_current(resolution)

    authority.transaction(catalog_revision=0).commit()
    with pytest.raises(DeploymentPolicyConflictError, match="changed"):
        resolver.assert_current(resolution)

    mismatched = CatalogSnapshot(1, (), ())
    with pytest.raises(DeploymentPolicyConflictError, match="not bound"):
        resolver.resolve_revision(mismatched)

    authority.transaction(catalog_revision=1).bind(
        "extra", DeploymentPolicy()
    ).commit()
    with pytest.raises(DeploymentPolicyError, match="exactly every"):
        resolver.resolve_revision(mismatched)


def test_authenticated_remote_policy_authority_supports_reads_and_cas(
    tmp_path,
) -> None:
    local = LocalDeploymentPolicyStorage((tmp_path / "remote-policy").resolve())
    app = DeploymentPolicyAsgiApplication(local, bearer_token="secret")
    assert asyncio.run(
        _request(app, "GET", "/v1/deployment-policies/current")
    )[0] == 401
    assert asyncio.run(_request(app, "GET", "/live"))[0] == 200
    assert asyncio.run(_request(app, "GET", "/ready"))[0] == 200

    remote = HttpDeploymentPolicyStorage(
        "http://policy.example",
        bearer_token="secret",
        allow_insecure=True,
        transport=_AsgiTransport(app),
    )
    authority = DeploymentPolicyAuthority(remote)
    committed = authority.transaction(catalog_revision=11).bind(
        "chat", DeploymentPolicy(max_queue_size=64)
    ).commit()
    assert committed.revision == 1
    assert remote.load() == committed
    assert remote.load_revision(0) == DeploymentPolicySnapshot(0, 0, ())

    stale = DeploymentPolicySnapshot(
        revision=1,
        catalog_revision=12,
        records=committed.records,
    )
    with pytest.raises(DeploymentPolicyConflictError, match="revision changed"):
        remote.compare_and_swap(0, stale)

    historical = asyncio.run(
        _request(
            app,
            "GET",
            "/v1/deployment-policies/revisions/1",
            headers=((b"authorization", b"Bearer secret"),),
        )
    )
    assert historical[0] == 200
    assert historical[1][b"etag"] == b'"1"'

    malformed = committed.to_dict()
    malformed["records"][0]["policy"]["max_queue_size"] = 0
    body = (
        json.dumps(malformed, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    rejected = asyncio.run(
        _request(
            app,
            "PUT",
            "/v1/deployment-policies/current",
            headers=(
                (b"authorization", b"Bearer secret"),
                (b"content-type", b"application/json"),
                (b"if-match", b'"1"'),
            ),
            body=body,
        )
    )
    assert rejected[0] == 400


def test_local_runtime_host_owns_parallel_generations_of_one_capsule() -> None:
    spec = _load_spec("stable")
    closed = []

    class Engine:
        def close(self):
            closed.append(True)

    host = LocalRuntimeHost(engine_factory=lambda *_args: Engine())
    old = host.load_generation(
        spec,
        DeploymentPolicy(max_queue_size=8),
        "policy-1",
    )
    new = host.load_generation(
        spec,
        DeploymentPolicy(max_queue_size=16),
        "policy-2",
    )
    assert old is not new
    assert len(host.loaded_identities()) == 2
    assert not host.unload(spec.descriptor.capsule_id)
    assert len(host.loaded_identities()) == 2

    assert host.unload_generation(
        spec.descriptor.capsule_id,
        "policy-1",
        timeout_ms=123,
    )
    assert host.get_generation(spec.descriptor.capsule_id, "policy-2") is new
    assert len(host.loaded_identities()) == 1
    host.close()
    assert len(closed) == 2
