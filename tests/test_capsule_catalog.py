from __future__ import annotations

import json
import multiprocessing
from dataclasses import replace

import pytest

from enginetailor.artifacts import (
    CapsuleCatalog,
    CapsuleCatalogEntry,
    CapsuleContractError,
    CapsuleDescriptor,
    CapsuleStatus,
    CatalogConflictError,
    CatalogSnapshot,
    HttpCatalogStorage,
    LocalCatalogStorage,
)
from enginetailor.runtime import CURRENT_RUNTIME_ABI


def _entry(name: str, status: CapsuleStatus = CapsuleStatus.CANDIDATE):
    digest = ("a" if name == "a" else "b") * 64
    descriptor = CapsuleDescriptor(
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
    )
    return CapsuleCatalogEntry(descriptor, status, f"oci://fixture/{name}")


def _catalog_cas_process(root, snapshot_bytes, start, results) -> None:
    storage = LocalCatalogStorage(root)
    snapshot = CatalogSnapshot.from_json_bytes(snapshot_bytes)
    start.wait()
    try:
        storage.compare_and_swap(0, snapshot)
    except CatalogConflictError:
        results.put("conflict")
    else:
        results.put("committed")


def test_catalog_transaction_promotion_canary_and_deterministic_resolution() -> None:
    catalog = CapsuleCatalog()
    first = catalog.transaction().register(_entry("a")).commit()
    tx = catalog.transaction()
    tx.promote(first.entries[0].descriptor.capsule_id, CapsuleStatus.QUALIFIED)
    tx.promote(first.entries[0].descriptor.capsule_id, CapsuleStatus.STAGING)
    tx.promote(first.entries[0].descriptor.capsule_id, CapsuleStatus.PRODUCTION)
    tx.bind("stable", first.entries[0].descriptor.capsule_id)
    production = tx.commit()
    assert (
        production.entry(first.entries[0].descriptor.capsule_id).status
        is CapsuleStatus.PRODUCTION
    )

    canary = replace(_entry("b"), status=CapsuleStatus.QUALIFIED)
    routed = (
        catalog.transaction()
        .register(canary)
        .canary("stable", canary.descriptor.capsule_id, 2_500)
        .commit()
    )
    route = routed.route("stable")
    assert route.resolve("same-client") == route.resolve("same-client")
    assert {route.resolve(f"client-{index}") for index in range(100)} == {
        route.stable_capsule_id,
        route.canary_capsule_id,
    }


def test_catalog_compare_and_swap_and_rollback_are_atomic() -> None:
    catalog = CapsuleCatalog()
    stale = catalog.transaction()
    revision_one = catalog.transaction().register(_entry("a")).commit()
    with pytest.raises(CatalogConflictError):
        stale.register(_entry("b")).commit()

    catalog.transaction().register(_entry("b")).commit()
    restored = catalog.rollback(1, expected_revision=2)
    assert restored.revision == 3
    assert restored.restored_from_revision == 1
    assert [entry.descriptor.capsule_id for entry in restored.entries] == [
        revision_one.entries[0].descriptor.capsule_id
    ]
    with pytest.raises(CatalogConflictError):
        catalog.rollback(0, expected_revision=2)


def test_catalog_unbind_is_transactional_and_rollback_restores_route() -> None:
    catalog = CapsuleCatalog()
    entry = replace(_entry("a"), status=CapsuleStatus.PRODUCTION)
    bound = (
        catalog.transaction()
        .register(entry)
        .bind("stable", entry.descriptor.capsule_id)
        .commit()
    )

    retired = catalog.transaction().unbind("stable").commit()
    assert retired.revision == bound.revision + 1
    assert retired.routes == ()
    assert retired.entry(entry.descriptor.capsule_id) == entry
    with pytest.raises(CapsuleContractError, match="alias is not registered"):
        catalog.resolve("stable", "client")
    with pytest.raises(CapsuleContractError, match="alias is not registered"):
        catalog.transaction().unbind("stable")

    restored = catalog.rollback(
        bound.revision,
        expected_revision=retired.revision,
    )
    assert restored.route("stable").stable_capsule_id == entry.descriptor.capsule_id


def test_catalog_rejects_invalid_promotion_and_unqualified_canary() -> None:
    catalog = CapsuleCatalog()
    entry = _entry("a")
    catalog.transaction().register(entry).bind(
        "stable", entry.descriptor.capsule_id
    ).commit()
    with pytest.raises(CapsuleContractError, match="promotion"):
        catalog.transaction().promote(
            entry.descriptor.capsule_id, CapsuleStatus.PRODUCTION
        )
    other = _entry("b")
    tx = catalog.transaction().register(other)
    with pytest.raises(CapsuleContractError, match="qualified"):
        tx.canary("stable", other.descriptor.capsule_id, 100)


def test_catalog_snapshot_wire_contract_is_strict_and_canonical() -> None:
    catalog = CapsuleCatalog()
    snapshot = catalog.transaction().register(_entry("a")).commit()
    encoded = snapshot.to_json_bytes()
    assert CatalogSnapshot.from_json_bytes(encoded) == snapshot
    assert encoded.endswith(b"\n")

    value = snapshot.to_dict()
    value["future"] = True
    with pytest.raises(CapsuleContractError, match="invalid schema"):
        CatalogSnapshot.from_dict(value)


def test_local_catalog_storage_survives_reopen_and_rejects_stale_writer(
    tmp_path,
) -> None:
    root = (tmp_path / "catalog").resolve()
    first = CapsuleCatalog(LocalCatalogStorage(root))
    second = CapsuleCatalog(LocalCatalogStorage(root))
    stale = second.transaction()

    entry = replace(_entry("a"), aliases=("stable",))
    committed = first.transaction().register(entry).commit()
    assert committed.revision == 1
    with pytest.raises(CatalogConflictError, match="revision"):
        stale.register(_entry("b")).commit()

    reopened = CapsuleCatalog(LocalCatalogStorage(root))
    assert reopened.snapshot() == committed
    assert reopened.resolve("stable", "client").descriptor.capsule_id == (
        entry.descriptor.capsule_id
    )
    restored = reopened.rollback(0, expected_revision=1)
    assert restored.revision == 2 and restored.entries == ()
    assert CapsuleCatalog(LocalCatalogStorage(root)).snapshot() == restored


def test_local_catalog_storage_persists_unbind_and_rollback(tmp_path) -> None:
    root = (tmp_path / "catalog-retirement").resolve()
    catalog = CapsuleCatalog(LocalCatalogStorage(root))
    entry = replace(_entry("a"), status=CapsuleStatus.PRODUCTION)
    bound = (
        catalog.transaction()
        .register(entry)
        .bind("stable", entry.descriptor.capsule_id)
        .commit()
    )
    retired = catalog.transaction().unbind("stable").commit()

    reopened = CapsuleCatalog(LocalCatalogStorage(root))
    assert reopened.snapshot() == retired
    with pytest.raises(CapsuleContractError, match="alias is not registered"):
        reopened.resolve("stable", "client")
    restored = reopened.rollback(
        bound.revision,
        expected_revision=retired.revision,
    )
    assert CapsuleCatalog(LocalCatalogStorage(root)).snapshot() == restored
    assert restored.route("stable").stable_capsule_id == entry.descriptor.capsule_id


def test_local_catalog_storage_fails_closed_on_corruption(tmp_path) -> None:
    root = (tmp_path / "catalog").resolve()
    storage = LocalCatalogStorage(root)
    storage.current.write_bytes(b"not-json")
    with pytest.raises(CapsuleContractError, match="JSON is invalid"):
        storage.load()


def test_local_catalog_storage_recovers_commit_tail_and_rejects_bad_history(
    tmp_path,
) -> None:
    missing_root = (tmp_path / "missing-current").resolve()
    missing = LocalCatalogStorage(missing_root)
    missing.current.unlink()
    with pytest.raises(CapsuleContractError, match="current pointer is missing"):
        LocalCatalogStorage(missing_root)

    mismatch_root = (tmp_path / "mismatched-current").resolve()
    mismatch = LocalCatalogStorage(mismatch_root)
    CapsuleCatalog(mismatch).transaction().register(_entry("a")).commit()
    mismatch.current.write_bytes(CatalogSnapshot(1, (), ()).to_json_bytes())
    with pytest.raises(CapsuleContractError, match="differs"):
        mismatch.load()

    future_root = (tmp_path / "future-revision").resolve()
    future = LocalCatalogStorage(future_root)
    committed = CapsuleCatalog(future).transaction().register(_entry("a")).commit()
    orphan = CatalogSnapshot(2, committed.entries, committed.routes)
    (future.revisions / "00000000000000000002.json").write_bytes(orphan.to_json_bytes())
    assert LocalCatalogStorage(future_root).load() == orphan

    multiple_root = (tmp_path / "multiple-future-revisions").resolve()
    multiple = LocalCatalogStorage(multiple_root)
    revision_one = CatalogSnapshot(1, (), ())
    revision_two = CatalogSnapshot(2, (), ())
    (multiple.revisions / "00000000000000000001.json").write_bytes(
        revision_one.to_json_bytes()
    )
    (multiple.revisions / "00000000000000000002.json").write_bytes(
        revision_two.to_json_bytes()
    )
    with pytest.raises(CapsuleContractError, match="uncommitted"):
        multiple.load()

    canonical_root = (tmp_path / "noncanonical").resolve()
    canonical = LocalCatalogStorage(canonical_root)
    canonical.current.write_text(
        json.dumps(CatalogSnapshot(0, (), ()).to_dict()), encoding="utf-8"
    )
    with pytest.raises(CapsuleContractError, match="not canonical"):
        canonical.load()


def test_local_catalog_storage_recovers_crash_between_revision_and_pointer(
    tmp_path,
    monkeypatch,
) -> None:
    root = (tmp_path / "catalog").resolve()
    storage = LocalCatalogStorage(root)
    candidate = CatalogSnapshot(1, (_entry("a"),), ())
    write_atomic = storage._write_atomic

    def fail_current(path, data):
        if path == storage.current:
            raise OSError("injected pointer write crash")
        return write_atomic(path, data)

    monkeypatch.setattr(storage, "_write_atomic", fail_current)
    with pytest.raises(OSError, match="pointer write crash"):
        storage.compare_and_swap(0, candidate)

    recovered = LocalCatalogStorage(root)
    assert recovered.load() == candidate
    with pytest.raises(CatalogConflictError, match="revision"):
        recovered.compare_and_swap(0, candidate)


def test_local_catalog_storage_serializes_independent_processes(tmp_path) -> None:
    root = (tmp_path / "catalog").resolve()
    LocalCatalogStorage(root)
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    results = context.Queue()
    processes = [
        context.Process(
            target=_catalog_cas_process,
            args=(
                root,
                CatalogSnapshot(1, (_entry(name),), ()).to_json_bytes(),
                start,
                results,
            ),
        )
        for name in ("a", "b")
    ]
    for process in processes:
        process.start()
    start.set()
    for process in processes:
        process.join(timeout=20)
        assert process.exitcode == 0
    assert sorted(results.get(timeout=2) for _ in processes) == [
        "committed",
        "conflict",
    ]
    assert LocalCatalogStorage(root).load().revision == 1


class _RemoteCatalogTransport:
    def __init__(self) -> None:
        initial = CatalogSnapshot(0, (), ())
        self.current = initial
        self.revisions = {0: initial}
        self.requests = []
        self.noncanonical = False

    def request(self, method, url, headers, body, timeout_seconds):
        self.requests.append((method, url, dict(headers), body, timeout_seconds))
        if method == "GET" and url.endswith("/v1/catalog/current"):
            if self.noncanonical:
                return 200, json.dumps(self.current.to_dict()).encode()
            return 200, self.current.to_json_bytes()
        if method == "GET" and "/v1/catalog/revisions/" in url:
            revision = int(url.rsplit("/", 1)[-1])
            snapshot = self.revisions.get(revision)
            return (404, b"") if snapshot is None else (200, snapshot.to_json_bytes())
        if method == "PUT" and url.endswith("/v1/catalog/current"):
            expected = f'"{self.current.revision}"'
            if headers.get("If-Match") != expected:
                return 412, b""
            snapshot = CatalogSnapshot.from_json_bytes(body)
            self.current = snapshot
            self.revisions[snapshot.revision] = snapshot
            return 204, b""
        return 405, b""


def test_http_catalog_storage_uses_shared_wire_schema_and_remote_cas() -> None:
    transport = _RemoteCatalogTransport()
    left = CapsuleCatalog(
        HttpCatalogStorage(
            "https://catalog.example/control",
            bearer_token="secret",
            transport=transport,
        )
    )
    right = CapsuleCatalog(
        HttpCatalogStorage(
            "https://catalog.example/control",
            bearer_token="secret",
            transport=transport,
        )
    )
    stale = right.transaction()
    committed = left.transaction().register(_entry("a")).commit()
    assert committed.revision == 1
    with pytest.raises(CatalogConflictError, match="remote"):
        stale.register(_entry("b")).commit()
    assert right.snapshot() == committed
    assert any(
        request[2].get("Authorization") == "Bearer secret"
        and request[2].get("If-Match") == '"0"'
        for request in transport.requests
    )


def test_http_catalog_storage_requires_tls_and_fails_closed_on_status() -> None:
    with pytest.raises(CapsuleContractError, match="HTTPS"):
        HttpCatalogStorage("http://catalog.example")
    with pytest.raises(CapsuleContractError, match="HTTPS"):
        HttpCatalogStorage("https://user:secret@catalog.example")
    transport = _RemoteCatalogTransport()
    storage = HttpCatalogStorage("https://catalog.example", transport=transport)
    with pytest.raises(CapsuleContractError, match="does not exist"):
        storage.load_revision(99)
    transport.noncanonical = True
    with pytest.raises(CapsuleContractError, match="non-canonical"):
        storage.load()
    with pytest.raises(CapsuleContractError, match="expected Catalog revision"):
        storage.compare_and_swap(True, CatalogSnapshot(1, (), ()))


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (TimeoutError("timeout"), "request failed"),
        (("200", b"{}"), "invalid response"),
        ((200, "not-bytes"), "invalid response"),
        ((200, b"x" * 17), "too large"),
    ],
)
def test_http_catalog_storage_isolates_transport_faults(response, message) -> None:
    class FaultTransport:
        def request(self, *_args):
            if isinstance(response, BaseException):
                raise response
            return response

    storage = HttpCatalogStorage(
        "https://catalog.example",
        transport=FaultTransport(),
        max_response_bytes=16,
    )
    with pytest.raises(CapsuleContractError, match=message):
        storage.load()
