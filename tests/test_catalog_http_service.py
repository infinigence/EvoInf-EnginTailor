from __future__ import annotations

import asyncio
import json
from urllib.parse import urlsplit

from enginetailor.artifacts import (
    CapsuleCatalog,
    CapsuleCatalogEntry,
    CapsuleDescriptor,
    CapsuleStatus,
    CatalogAsgiApplication,
    CatalogSnapshot,
    HttpCatalogStorage,
    LocalCatalogStorage,
)
from enginetailor.runtime import CURRENT_RUNTIME_ABI


def _entry(name: str) -> CapsuleCatalogEntry:
    digest = ("a" if name == "a" else "b") * 64
    return CapsuleCatalogEntry(
        CapsuleDescriptor(
            capsule_id=f"fixture-{name}/{digest}",
            bundle_id=f"bundle-{name}",
            manifest_sha256=digest,
            qualification_receipt_sha256=digest,
            plan_hash=digest,
            runtime_abi=CURRENT_RUNTIME_ABI,
            model="fixture",
            revision=digest,
            hardware="SM100",
            workload="serve",
            precision="bf16",
            arch="llama",
            capacity=4,
            max_len=128,
        ),
        CapsuleStatus.CANDIDATE,
        f"oci://fixture/{name}",
    )


async def _request(app, method, path, *, headers=(), body=b""):
    messages = [
        {"type": "http.request", "body": body, "more_body": False},
    ]
    sent = []

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    await app(
        {
            "type": "http",
            "method": method,
            "path": path,
            "headers": list(headers),
        },
        receive,
        send,
    )
    return sent[0]["status"], dict(sent[0]["headers"]), sent[1]["body"]


def test_catalog_asgi_service_auth_canonical_wire_and_revision_reads(
    tmp_path,
) -> None:
    storage = LocalCatalogStorage((tmp_path / "catalog").resolve())
    app = CatalogAsgiApplication(storage, bearer_token="secret")
    unauthorized = asyncio.run(_request(app, "GET", "/v1/catalog/current"))
    assert unauthorized[0] == 401
    assert asyncio.run(_request(app, "GET", "/live"))[0] == 200
    assert asyncio.run(_request(app, "GET", "/ready"))[0] == 200

    auth = ((b"authorization", b"Bearer secret"),)
    initial = asyncio.run(
        _request(app, "GET", "/v1/catalog/current", headers=auth)
    )
    assert initial[0] == 200
    assert initial[1][b"etag"] == b'"0"'
    assert CatalogSnapshot.from_json_bytes(initial[2]).revision == 0

    snapshot = CatalogSnapshot(1, (_entry("a"),), ())
    commit_headers = auth + (
        (b"content-type", b"application/json"),
        (b"if-match", b'"0"'),
    )
    committed = asyncio.run(
        _request(
            app,
            "PUT",
            "/v1/catalog/current",
            headers=commit_headers,
            body=snapshot.to_json_bytes(),
        )
    )
    assert committed[0] == 204 and committed[1][b"etag"] == b'"1"'
    historical = asyncio.run(
        _request(app, "GET", "/v1/catalog/revisions/1", headers=auth)
    )
    assert historical[0] == 200
    assert CatalogSnapshot.from_json_bytes(historical[2]) == snapshot
    assert asyncio.run(
        _request(app, "GET", "/v1/catalog/revisions/99", headers=auth)
    )[0] == 404

    storage.current.write_bytes(b"corrupt")
    assert asyncio.run(_request(app, "GET", "/live"))[0] == 200
    assert asyncio.run(_request(app, "GET", "/ready"))[0] == 503
    assert asyncio.run(_request(app, "GET", "/health", headers=auth))[0] == 503


def test_catalog_asgi_service_fails_closed_on_wire_errors_and_stale_cas(
    tmp_path,
) -> None:
    storage = LocalCatalogStorage((tmp_path / "catalog").resolve())
    app = CatalogAsgiApplication(storage, max_request_bytes=1024 * 1024)
    snapshot = CatalogSnapshot(1, (_entry("a"),), ())
    content_type = ((b"content-type", b"application/json"),)
    assert asyncio.run(
        _request(
            app,
            "PUT",
            "/v1/catalog/current",
            headers=content_type,
            body=snapshot.to_json_bytes(),
        )
    )[0] == 428
    invalid_match = content_type + ((b"if-match", b"0"),)
    assert asyncio.run(
        _request(
            app,
            "PUT",
            "/v1/catalog/current",
            headers=invalid_match,
            body=snapshot.to_json_bytes(),
        )
    )[0] == 400
    noncanonical = json.dumps(snapshot.to_dict()).encode()
    commit_headers = content_type + ((b"if-match", b'"0"'),)
    assert asyncio.run(
        _request(
            app,
            "PUT",
            "/v1/catalog/current",
            headers=commit_headers,
            body=noncanonical,
        )
    )[0] == 400

    assert asyncio.run(
        _request(
            app,
            "PUT",
            "/v1/catalog/current",
            headers=commit_headers,
            body=snapshot.to_json_bytes(),
        )
    )[0] == 204
    stale = CatalogSnapshot(1, (_entry("b"),), ())
    assert asyncio.run(
        _request(
            app,
            "PUT",
            "/v1/catalog/current",
            headers=commit_headers,
            body=stale.to_json_bytes(),
        )
    )[0] == 412


def test_catalog_asgi_service_serializes_concurrent_cas_writers(tmp_path) -> None:
    storage = LocalCatalogStorage((tmp_path / "catalog").resolve())
    app = CatalogAsgiApplication(storage)
    headers = (
        (b"content-type", b"application/json"),
        (b"if-match", b'"0"'),
    )

    async def race():
        return await asyncio.gather(
            _request(
                app,
                "PUT",
                "/v1/catalog/current",
                headers=headers,
                body=CatalogSnapshot(1, (_entry("a"),), ()).to_json_bytes(),
            ),
            _request(
                app,
                "PUT",
                "/v1/catalog/current",
                headers=headers,
                body=CatalogSnapshot(1, (_entry("b"),), ()).to_json_bytes(),
            ),
        )

    results = asyncio.run(race())
    assert sorted(result[0] for result in results) == [204, 412]
    assert storage.load().revision == 1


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


def test_http_catalog_client_and_asgi_authority_interoperate(tmp_path) -> None:
    local = LocalCatalogStorage((tmp_path / "catalog").resolve())
    app = CatalogAsgiApplication(local, bearer_token="secret")
    remote = CapsuleCatalog(
        HttpCatalogStorage(
            "https://catalog.example",
            bearer_token="secret",
            transport=_AsgiTransport(app),
        )
    )
    committed = remote.transaction().register(_entry("a")).commit()
    assert committed.revision == 1
    assert remote.snapshot() == local.load()
    restored = remote.rollback(0, expected_revision=1)
    assert restored.revision == 2 and restored.restored_from_revision == 0


def test_catalog_asgi_distinguishes_invalid_commit_from_storage_outage() -> None:
    class BrokenStorage:
        def load(self):
            return CatalogSnapshot(0, (), ())

        def load_revision(self, revision):
            assert revision == 0
            return CatalogSnapshot(0, (), ())

        def compare_and_swap(self, expected_revision, snapshot):
            del expected_revision, snapshot
            raise OSError("disk unavailable")

    app = CatalogAsgiApplication(BrokenStorage())
    headers = (
        (b"content-type", b"application/json"),
        (b"if-match", b'"0"'),
    )
    unavailable = asyncio.run(
        _request(
            app,
            "PUT",
            "/v1/catalog/current",
            headers=headers,
            body=CatalogSnapshot(1, (_entry("a"),), ()).to_json_bytes(),
        )
    )
    assert unavailable[0] == 503
    invalid = asyncio.run(
        _request(
            app,
            "PUT",
            "/v1/catalog/current",
            headers=headers,
            body=CatalogSnapshot(2, (_entry("a"),), ()).to_json_bytes(),
        )
    )
    assert invalid[0] == 400
