from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from enginetailor.artifacts import (
    HttpSignedReleaseStatementResolver,
    LocalSignedReleaseIndex,
    ReleaseIndexAsgiApplication,
    ReleaseIndexError,
    ReleaseNotFoundError,
    release_id_digest,
)
from enginetailor.control_plane import DeploymentControlError
from orchestrate.exporter.artifact_materializer import SignedOciArtifactMaterializer
from orchestrate.exporter.artifact_resolver import OciSignedArtifactResolver
from orchestrate.exporter.common import copy_regular_tree
from orchestrate.exporter.supply_chain import read_signed_supply_chain
from tests.test_local_artifact_resolver import _release


async def _request(app, method, path, *, headers=()):
    messages = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)

    await app(
        {
            "type": "http",
            "method": method,
            "path": path,
            "headers": headers,
        },
        receive,
        send,
    )
    start = next(item for item in messages if item["type"] == "http.response.start")
    body = b"".join(
        item.get("body", b"")
        for item in messages
        if item["type"] == "http.response.body"
    )
    return start["status"], body


class _AsgiTransport:
    def __init__(self, app) -> None:
        self.app = app
        self.calls = []

    def request(self, url, headers, timeout_seconds, max_response_bytes):
        self.calls.append((url, dict(headers), timeout_seconds, max_response_bytes))
        status, body = asyncio.run(
            _request(
                self.app,
                "GET",
                urlsplit(url).path,
                headers=tuple(
                    (name.encode("ascii"), value.encode("utf-8"))
                    for name, value in headers.items()
                ),
            )
        )
        return status, body


class _CopyTransport:
    def __init__(self, capsule: Path, wheelhouse: Path) -> None:
        self.capsule = capsule
        self.wheelhouse = wheelhouse
        self.calls = []

    def materialize(self, *, image, platform, destination):
        self.calls.append((image, platform))
        copy_regular_tree(self.capsule, destination / "capsule")
        copy_regular_tree(self.wheelhouse, destination / "wheelhouse")


def test_local_release_index_publishes_immutable_trusted_statement(tmp_path) -> None:
    entry, artifact, signer = _release(tmp_path)
    signed = read_signed_supply_chain(artifact.statement)
    index = LocalSignedReleaseIndex(
        tmp_path / "release-index",
        trust_store={"capsule-root": signer.public_key()},
    )

    published = index.publish(entry, signed)
    assert published.name == release_id_digest(entry.descriptor.capsule_id) + ".signed.json"
    assert index.resolve(entry) == signed
    with pytest.raises(FileExistsError):
        index.publish(entry, signed)


def test_local_release_index_rejects_wrong_trust_symlink_and_identity_drift(
    tmp_path,
) -> None:
    entry, artifact, signer = _release(tmp_path)
    signed = read_signed_supply_chain(artifact.statement)
    untrusted = LocalSignedReleaseIndex(
        tmp_path / "untrusted-index",
        trust_store={"capsule-root": Ed25519PrivateKey.generate().public_key()},
    )
    with pytest.raises(ReleaseIndexError, match="trust verification failed"):
        untrusted.publish(entry, signed)

    index = LocalSignedReleaseIndex(
        tmp_path / "release-index",
        trust_store={"capsule-root": signer.public_key()},
    )
    statement_path = index.publish(entry, signed)
    other_digest = "f" * 64
    (index.root / (other_digest + ".signed.json")).symlink_to(statement_path.name)
    with pytest.raises(ReleaseIndexError, match="must not be a symlink"):
        index.read_by_id_digest(other_digest)

    wrong_path = index.root / ("e" * 64 + ".signed.json")
    wrong_path.write_bytes(signed.to_json_bytes())
    with pytest.raises(ReleaseIndexError, match="differs from its index identity"):
        index.read_by_id_digest("e" * 64)


def test_local_release_index_bounds_statement_reads_and_reports_readiness(
    tmp_path,
) -> None:
    entry, artifact, signer = _release(tmp_path)
    signed = read_signed_supply_chain(artifact.statement)
    root = tmp_path / "release-index"
    index = LocalSignedReleaseIndex(
        root,
        trust_store={"capsule-root": signer.public_key()},
    )
    index.publish(entry, signed)
    index.check_ready()

    bounded = LocalSignedReleaseIndex(
        root,
        trust_store={"capsule-root": signer.public_key()},
        max_statement_bytes=16,
    )
    with pytest.raises(ReleaseIndexError, match="too large"):
        bounded.resolve(entry)
    with pytest.raises(ReleaseIndexError, match="too large"):
        LocalSignedReleaseIndex(
            tmp_path / "small-index",
            trust_store={"capsule-root": signer.public_key()},
            max_statement_bytes=16,
        ).publish(entry, signed)


def test_http_release_index_and_authenticated_asgi_authority_interoperate(
    tmp_path,
) -> None:
    entry, artifact, signer = _release(tmp_path)
    signed = read_signed_supply_chain(artifact.statement)
    index = LocalSignedReleaseIndex(
        tmp_path / "release-index",
        trust_store={"capsule-root": signer.public_key()},
    )
    index.publish(entry, signed)
    app = ReleaseIndexAsgiApplication(index, bearer_token="secret")
    transport = _AsgiTransport(app)
    remote = HttpSignedReleaseStatementResolver(
        "https://releases.example",
        trust_store={"capsule-root": signer.public_key()},
        bearer_token="secret",
        transport=transport,
    )

    assert remote.resolve(entry) == signed
    url, headers, timeout_seconds, max_bytes = transport.calls[0]
    assert url.endswith("/" + release_id_digest(entry.descriptor.capsule_id))
    assert headers["Authorization"] == "Bearer secret"
    assert timeout_seconds == 10.0 and max_bytes == 1024 * 1024

    unauthorized = asyncio.run(
        _request(
            app,
            "GET",
            "/v1/releases/by-id-sha256/"
            + release_id_digest(entry.descriptor.capsule_id),
        )
    )
    assert unauthorized[0] == 401
    assert asyncio.run(_request(app, "GET", "/ready"))[0] == 200
    assert asyncio.run(
        _request(
            app,
            "POST",
            "/v1/releases/by-id-sha256/"
            + release_id_digest(entry.descriptor.capsule_id),
            headers=((b"authorization", b"Bearer secret"),),
        )
    )[0] == 405


@pytest.mark.parametrize(
    ("status", "body", "message"),
    [
        (404, b'{"error":"not found"}\n', "not published"),
        (503, b'{"error":"unavailable"}\n', "HTTP 503"),
        (200, b"x" * 65, "too large"),
        (200, b"{}\n", "invalid signed release"),
    ],
)
def test_http_release_index_rejects_bad_transport_responses(
    tmp_path,
    status,
    body,
    message,
) -> None:
    entry, _artifact, signer = _release(tmp_path)

    class Transport:
        def request(self, *_args):
            return status, body

    resolver = HttpSignedReleaseStatementResolver(
        "https://releases.example",
        trust_store={"capsule-root": signer.public_key()},
        max_response_bytes=64,
        transport=Transport(),
    )
    error = ReleaseNotFoundError if status == 404 else ReleaseIndexError
    with pytest.raises(error, match=message):
        resolver.resolve(entry)


def test_http_release_index_rejects_noncanonical_trust_and_catalog_drift(
    tmp_path,
) -> None:
    entry, artifact, signer = _release(tmp_path)
    signed = read_signed_supply_chain(artifact.statement)

    class Transport:
        def __init__(self, body):
            self.body = body

        def request(self, *_args):
            return 200, self.body

    noncanonical = HttpSignedReleaseStatementResolver(
        "https://releases.example",
        trust_store={"capsule-root": signer.public_key()},
        transport=Transport(signed.to_json_bytes() + b"\n"),
    )
    with pytest.raises(ReleaseIndexError, match="not canonical"):
        noncanonical.resolve(entry)

    untrusted = HttpSignedReleaseStatementResolver(
        "https://releases.example",
        trust_store={"capsule-root": Ed25519PrivateKey.generate().public_key()},
        transport=Transport(signed.to_json_bytes()),
    )
    with pytest.raises(ReleaseIndexError, match="trust verification failed"):
        untrusted.resolve(entry)

    trusted = HttpSignedReleaseStatementResolver(
        "https://releases.example",
        trust_store={"capsule-root": signer.public_key()},
        transport=Transport(signed.to_json_bytes()),
    )
    with pytest.raises(ReleaseIndexError, match="descriptor differs"):
        trusted.resolve(
            replace(
                entry,
                descriptor=replace(entry.descriptor, plan_hash="f" * 64),
            )
        )
    with pytest.raises(ReleaseIndexError, match="provenance differs"):
        trusted.resolve(replace(entry, uri=entry.uri + "-drift"))


def test_http_release_index_wraps_transport_failure_and_invalid_shape(tmp_path) -> None:
    entry, _artifact, signer = _release(tmp_path)

    class FailedTransport:
        def request(self, *_args):
            raise TimeoutError("secret endpoint detail")

    failed = HttpSignedReleaseStatementResolver(
        "https://releases.example",
        trust_store={"capsule-root": signer.public_key()},
        transport=FailedTransport(),
    )
    with pytest.raises(ReleaseIndexError, match="request failed") as failure:
        failed.resolve(entry)
    assert "secret endpoint detail" not in str(failure.value)

    class InvalidTransport:
        def request(self, *_args):
            return "not-a-response"

    invalid = HttpSignedReleaseStatementResolver(
        "https://releases.example",
        trust_store={"capsule-root": signer.public_key()},
        transport=InvalidTransport(),
    )
    with pytest.raises(ReleaseIndexError, match="invalid response"):
        invalid.resolve(entry)


def test_oci_resolver_discovers_statement_before_transport(tmp_path) -> None:
    entry, artifact, signer = _release(tmp_path)
    signed = read_signed_supply_chain(artifact.statement)
    index = LocalSignedReleaseIndex(
        tmp_path / "release-index",
        trust_store={"capsule-root": signer.public_key()},
    )
    index.publish(entry, signed)
    transport = _CopyTransport(artifact.capsule, artifact.wheelhouse)
    materializer = SignedOciArtifactMaterializer(
        cache_root=tmp_path / "artifact-cache",
        transport=transport,
        trust_store={"capsule-root": signer.public_key()},
    )
    resolver = OciSignedArtifactResolver(
        release_resolver=index,
        model_dirs={entry.descriptor.capsule_id: artifact.model_dir},
        materializer=materializer,
        capsule_trust_store={"capsule-root": signer.public_key()},
    )

    assert resolver.resolve(entry).descriptor == entry.descriptor
    assert len(transport.calls) == 1

    missing_index = LocalSignedReleaseIndex(
        tmp_path / "missing-index",
        trust_store={"capsule-root": signer.public_key()},
    )
    missing = OciSignedArtifactResolver(
        release_resolver=missing_index,
        model_dirs={entry.descriptor.capsule_id: artifact.model_dir},
        materializer=materializer,
        capsule_trust_store={"capsule-root": signer.public_key()},
    )
    with pytest.raises(ReleaseIndexError):
        missing_index.resolve(entry)
    with pytest.raises(DeploymentControlError, match="signed release discovery failed"):
        missing.resolve(entry)
    assert len(transport.calls) == 1
