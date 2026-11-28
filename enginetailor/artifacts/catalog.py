"""Transactional control plane for immutable Engine Capsule descriptors."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from .capsule import (
    CapsuleCatalogEntry,
    CapsuleContractError,
    CapsuleStatus,
    _text,
)


class CatalogConflictError(CapsuleContractError):
    """A compare-and-swap transaction used a stale Catalog revision."""


class CatalogNotFoundError(CapsuleContractError):
    """A requested immutable Catalog revision does not exist."""


@dataclass(frozen=True)
class CatalogRoute:
    alias: str
    stable_capsule_id: str
    canary_capsule_id: str | None = None
    canary_basis_points: int = 0

    def __post_init__(self) -> None:
        _text(self.alias, "Catalog alias")
        _text(self.stable_capsule_id, "stable capsule_id")
        if self.canary_capsule_id is None:
            if self.canary_basis_points != 0:
                raise CapsuleContractError("a canary weight requires a Capsule")
        else:
            _text(self.canary_capsule_id, "canary capsule_id")
            if self.canary_capsule_id == self.stable_capsule_id:
                raise CapsuleContractError("stable and canary Capsules must differ")
            if (
                isinstance(self.canary_basis_points, bool)
                or not isinstance(self.canary_basis_points, int)
                or not 1 <= self.canary_basis_points <= 9_999
            ):
                raise CapsuleContractError(
                    "canary_basis_points must be between 1 and 9999"
                )

    def resolve(self, routing_key: str) -> str:
        _text(routing_key, "routing key")
        if self.canary_capsule_id is None:
            return self.stable_capsule_id
        digest = hashlib.sha256(f"{self.alias}\0{routing_key}".encode()).digest()
        bucket = int.from_bytes(digest[:8], "big") % 10_000
        if bucket < self.canary_basis_points:
            return self.canary_capsule_id
        return self.stable_capsule_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "alias": self.alias,
            "stable_capsule_id": self.stable_capsule_id,
            "canary_capsule_id": self.canary_capsule_id,
            "canary_basis_points": self.canary_basis_points,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CatalogRoute:
        expected = {
            "alias",
            "stable_capsule_id",
            "canary_capsule_id",
            "canary_basis_points",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise CapsuleContractError("Catalog route has an invalid schema")
        return cls(**{name: value[name] for name in expected})


@dataclass(frozen=True)
class CatalogSnapshot:
    revision: int
    entries: tuple[CapsuleCatalogEntry, ...]
    routes: tuple[CatalogRoute, ...]
    restored_from_revision: int | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.revision, bool)
            or not isinstance(self.revision, int)
            or self.revision < 0
        ):
            raise CapsuleContractError("Catalog revision must be an integer >= 0")
        if self.restored_from_revision is not None and (
            isinstance(self.restored_from_revision, bool)
            or not isinstance(self.restored_from_revision, int)
            or self.restored_from_revision < 0
            or self.restored_from_revision >= self.revision
        ):
            raise CapsuleContractError(
                "restored_from_revision must reference an older revision"
            )
        if not isinstance(self.entries, tuple) or any(
            not isinstance(entry, CapsuleCatalogEntry) for entry in self.entries
        ):
            raise CapsuleContractError("Catalog entries must be a tuple")
        if not isinstance(self.routes, tuple) or any(
            not isinstance(route, CatalogRoute) for route in self.routes
        ):
            raise CapsuleContractError("Catalog routes must be a tuple")
        entry_ids = tuple(entry.descriptor.capsule_id for entry in self.entries)
        aliases = tuple(route.alias for route in self.routes)
        if entry_ids != tuple(sorted(set(entry_ids))):
            raise CapsuleContractError("Catalog entries must be sorted and unique")
        if aliases != tuple(sorted(set(aliases))):
            raise CapsuleContractError("Catalog routes must be sorted and unique")
        known = set(entry_ids)
        for route in self.routes:
            if route.stable_capsule_id not in known or (
                route.canary_capsule_id is not None
                and route.canary_capsule_id not in known
            ):
                raise CapsuleContractError(
                    "Catalog route references an unknown Capsule"
                )

    def entry(self, capsule_id: str) -> CapsuleCatalogEntry:
        for value in self.entries:
            if value.descriptor.capsule_id == capsule_id:
                return value
        raise CapsuleContractError(f"Capsule is not registered: {capsule_id}")

    def route(self, alias: str) -> CatalogRoute:
        for value in self.routes:
            if value.alias == alias:
                return value
        raise CapsuleContractError(f"Catalog alias is not registered: {alias}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": "enginetailor.engine-catalog-snapshot",
            "revision": self.revision,
            "restored_from_revision": self.restored_from_revision,
            "entries": [entry.to_dict() for entry in self.entries],
            "routes": [route.to_dict() for route in self.routes],
        }

    def to_json_bytes(self) -> bytes:
        return (
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CatalogSnapshot:
        expected = {
            "schema_version",
            "kind",
            "revision",
            "restored_from_revision",
            "entries",
            "routes",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise CapsuleContractError("Catalog snapshot has an invalid schema")
        if (
            value["schema_version"] != 1
            or value["kind"] != "enginetailor.engine-catalog-snapshot"
            or not isinstance(value["entries"], list)
            or not isinstance(value["routes"], list)
        ):
            raise CapsuleContractError("unsupported Catalog snapshot")
        return cls(
            revision=value["revision"],
            restored_from_revision=value["restored_from_revision"],
            entries=tuple(
                CapsuleCatalogEntry.from_dict(entry) for entry in value["entries"]
            ),
            routes=tuple(CatalogRoute.from_dict(route) for route in value["routes"]),
        )

    @classmethod
    def from_json_bytes(cls, value: bytes) -> CatalogSnapshot:
        if not isinstance(value, bytes):
            raise TypeError("Catalog snapshot JSON must be bytes")
        try:
            parsed = json.loads(value)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CapsuleContractError("Catalog snapshot JSON is invalid") from exc
        return cls.from_dict(parsed)


@runtime_checkable
class CatalogStorage(Protocol):
    """CAS persistence boundary implemented by local or remote control planes."""

    def load(self) -> CatalogSnapshot: ...

    def load_revision(self, revision: int) -> CatalogSnapshot: ...

    def compare_and_swap(
        self, expected_revision: int, snapshot: CatalogSnapshot
    ) -> None: ...


class LocalCatalogStorage:
    """Durable multi-process Catalog storage using flock and atomic rename."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        if not self.root.is_absolute():
            raise CapsuleContractError("Catalog storage root must be absolute")
        self.revisions = self.root / "revisions"
        self.current = self.root / "current.json"
        self.lock_path = self.root / ".catalog.lock"
        self.revisions.mkdir(parents=True, exist_ok=True)
        with self._locked():
            if not self.current.exists():
                if any(self.revisions.glob("*.json")):
                    raise CapsuleContractError(
                        "Catalog current pointer is missing while revisions exist"
                    )
                initial = CatalogSnapshot(0, (), ())
                self._write_atomic(self._revision_path(0), initial.to_json_bytes())
                self._write_atomic(self.current, initial.to_json_bytes())
            self._recover_interrupted_commit_unlocked()
            self._validate_layout_unlocked()

    def _revision_path(self, revision: int) -> Path:
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise CapsuleContractError("Catalog revision must be an integer >= 0")
        return self.revisions / f"{revision:020d}.json"

    def _locked(self):
        class _Lock:
            def __init__(inner, path: Path) -> None:
                inner.path = path
                inner.handle = None

            def __enter__(inner):
                inner.handle = open(inner.path, "a+b")
                fcntl.flock(inner.handle.fileno(), fcntl.LOCK_EX)
                return inner

            def __exit__(inner, *_args):
                assert inner.handle is not None
                fcntl.flock(inner.handle.fileno(), fcntl.LOCK_UN)
                inner.handle.close()

        return _Lock(self.lock_path)

    def _read(self, path: Path) -> CatalogSnapshot:
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise CapsuleContractError(f"Catalog storage read failed: {path}") from exc
        snapshot = CatalogSnapshot.from_json_bytes(data)
        if data != snapshot.to_json_bytes():
            raise CapsuleContractError(
                f"Catalog snapshot is not canonical JSON: {path}"
            )
        return snapshot

    def _validate_layout_unlocked(self) -> CatalogSnapshot:
        current = self._read(self.current)
        expected_names = {
            f"{revision:020d}.json" for revision in range(current.revision + 1)
        }
        observed_names = {path.name for path in self.revisions.glob("*.json")}
        missing = sorted(expected_names - observed_names)
        future = sorted(observed_names - expected_names)
        if missing:
            raise CapsuleContractError(
                "Catalog revision history is incomplete: " + ", ".join(missing)
            )
        recoverable = f"{current.revision + 1:020d}.json"
        if future == [recoverable]:
            recovered = self._read(self.revisions / recoverable)
            if recovered.revision != current.revision + 1:
                raise CapsuleContractError(
                    "Catalog recovery revision file identity mismatch"
                )
            self._write_atomic(self.current, recovered.to_json_bytes())
            current = recovered
            expected_names.add(recoverable)
            future = []
        if future:
            raise CapsuleContractError(
                "Catalog contains an uncommitted or invalid revision: "
                + ", ".join(future)
            )
        persisted = self._read(self._revision_path(current.revision))
        if persisted != current:
            raise CapsuleContractError(
                "Catalog current pointer differs from its immutable revision"
            )
        for revision in range(current.revision):
            historical = self._read(self._revision_path(revision))
            if historical.revision != revision:
                raise CapsuleContractError("Catalog revision file identity mismatch")
        return current

    def _recover_interrupted_commit_unlocked(self) -> None:
        """Roll forward one durable revision orphaned before current.json."""
        current = self._read(self.current)
        expected_history = {
            f"{revision:020d}.json" for revision in range(current.revision + 1)
        }
        observed = {path.name for path in self.revisions.glob("*.json")}
        if expected_history - observed:
            return
        future = observed - expected_history
        next_revision = current.revision + 1
        next_name = f"{next_revision:020d}.json"
        if future != {next_name}:
            return
        candidate = self._read(self._revision_path(next_revision))
        if candidate.revision != next_revision:
            raise CapsuleContractError("Catalog revision file identity mismatch")
        self._write_atomic(self.current, candidate.to_json_bytes())

    def _write_atomic(self, path: Path, data: bytes) -> None:
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def load(self) -> CatalogSnapshot:
        with self._locked():
            self._recover_interrupted_commit_unlocked()
            return self._validate_layout_unlocked()

    def load_revision(self, revision: int) -> CatalogSnapshot:
        path = self._revision_path(revision)
        with self._locked():
            if not path.is_file():
                raise CatalogNotFoundError(
                    f"Catalog revision does not exist: {revision}"
                )
            snapshot = self._read(path)
        if snapshot.revision != revision:
            raise CapsuleContractError("Catalog revision file identity mismatch")
        return snapshot

    def compare_and_swap(
        self, expected_revision: int, snapshot: CatalogSnapshot
    ) -> None:
        if not isinstance(snapshot, CatalogSnapshot):
            raise TypeError("snapshot must be a CatalogSnapshot")
        with self._locked():
            self._recover_interrupted_commit_unlocked()
            current = self._validate_layout_unlocked()
            if current.revision != expected_revision:
                raise CatalogConflictError("Catalog storage revision changed")
            if snapshot.revision != expected_revision + 1:
                raise CapsuleContractError(
                    "Catalog commit revision must advance by exactly one"
                )
            revision_path = self._revision_path(snapshot.revision)
            if revision_path.exists():
                raise CapsuleContractError("Catalog immutable revision already exists")
            data = snapshot.to_json_bytes()
            self._write_atomic(revision_path, data)
            self._write_atomic(self.current, data)


@runtime_checkable
class CatalogHttpTransport(Protocol):
    def request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout_seconds: float,
    ) -> tuple[int, bytes]: ...


class UrllibCatalogTransport:
    def request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout_seconds: float,
    ) -> tuple[int, bytes]:
        request = Request(url, data=body, headers=dict(headers), method=method)
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                return int(response.status), response.read()
        except HTTPError as exc:
            return int(exc.code), exc.read()
        except (URLError, TimeoutError, OSError) as exc:
            raise CapsuleContractError("remote Catalog request failed") from exc


class HttpCatalogStorage:
    """Remote Catalog CAS adapter over a small versioned HTTP wire contract."""

    def __init__(
        self,
        base_url: str,
        *,
        bearer_token: str | None = None,
        timeout_seconds: float = 10.0,
        transport: CatalogHttpTransport | None = None,
        allow_insecure: bool = False,
        max_response_bytes: int = 8 * 1024 * 1024,
    ) -> None:
        _text(base_url, "Catalog base_url")
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in ({"https", "http"} if allow_insecure else {"https"})
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise CapsuleContractError(
                "Catalog base_url must be an HTTPS origin/path without query or fragment"
            )
        if bearer_token is not None:
            _text(bearer_token, "Catalog bearer token")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise CapsuleContractError("Catalog timeout_seconds must be > 0")
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes < 1
        ):
            raise CapsuleContractError(
                "Catalog max_response_bytes must be an integer >= 1"
            )
        selected = transport or UrllibCatalogTransport()
        if not isinstance(selected, CatalogHttpTransport):
            raise TypeError("transport must implement CatalogHttpTransport")
        self.base_url = base_url.rstrip("/")
        self._bearer_token = bearer_token
        self.timeout_seconds = float(timeout_seconds)
        self.max_response_bytes = max_response_bytes
        self.transport = selected

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self._bearer_token is not None:
            headers["Authorization"] = f"Bearer {self._bearer_token}"
        return headers

    def _request(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str],
        body: bytes | None,
    ) -> tuple[int, bytes]:
        try:
            result = self.transport.request(
                method,
                self.base_url + path,
                headers,
                body,
                self.timeout_seconds,
            )
        except CapsuleContractError:
            raise
        except (ConnectionError, OSError, TimeoutError) as exc:
            raise CapsuleContractError("remote Catalog request failed") from exc
        if (
            not isinstance(result, tuple)
            or len(result) != 2
            or isinstance(result[0], bool)
            or not isinstance(result[0], int)
            or not 100 <= result[0] <= 599
            or not isinstance(result[1], bytes)
        ):
            raise CapsuleContractError(
                "remote Catalog transport returned an invalid response"
            )
        if len(result[1]) > self.max_response_bytes:
            raise CapsuleContractError("remote Catalog response is too large")
        return result

    def _read(self, path: str) -> CatalogSnapshot:
        status, body = self._request("GET", path, self._headers(), None)
        if status == 404:
            raise CatalogNotFoundError("remote Catalog revision does not exist")
        if status != 200:
            raise CapsuleContractError(f"remote Catalog read failed with HTTP {status}")
        snapshot = CatalogSnapshot.from_json_bytes(body)
        if body != snapshot.to_json_bytes():
            raise CapsuleContractError(
                "remote Catalog returned non-canonical snapshot JSON"
            )
        return snapshot

    def load(self) -> CatalogSnapshot:
        return self._read("/v1/catalog/current")

    def load_revision(self, revision: int) -> CatalogSnapshot:
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise CapsuleContractError("Catalog revision must be an integer >= 0")
        snapshot = self._read("/v1/catalog/revisions/" + quote(str(revision), safe=""))
        if snapshot.revision != revision:
            raise CapsuleContractError("remote Catalog revision identity mismatch")
        return snapshot

    def compare_and_swap(
        self, expected_revision: int, snapshot: CatalogSnapshot
    ) -> None:
        if (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 0
        ):
            raise CapsuleContractError(
                "expected Catalog revision must be an integer >= 0"
            )
        if not isinstance(snapshot, CatalogSnapshot):
            raise TypeError("snapshot must be a CatalogSnapshot")
        if snapshot.revision != expected_revision + 1:
            raise CapsuleContractError(
                "Catalog commit revision must advance by exactly one"
            )
        headers = self._headers()
        headers.update(
            {
                "Content-Type": "application/json",
                "If-Match": f'"{expected_revision}"',
            }
        )
        status, _body = self._request(
            "PUT",
            "/v1/catalog/current",
            headers,
            snapshot.to_json_bytes(),
        )
        if status in {409, 412}:
            raise CatalogConflictError("remote Catalog revision changed")
        if status not in {200, 204}:
            raise CapsuleContractError(
                f"remote Catalog commit failed with HTTP {status}"
            )


_TRANSITIONS = {
    CapsuleStatus.CANDIDATE: {CapsuleStatus.QUALIFIED, CapsuleStatus.DEPRECATED},
    CapsuleStatus.QUALIFIED: {CapsuleStatus.STAGING, CapsuleStatus.DEPRECATED},
    CapsuleStatus.STAGING: {CapsuleStatus.PRODUCTION, CapsuleStatus.DEPRECATED},
    CapsuleStatus.PRODUCTION: {CapsuleStatus.DEPRECATED},
    CapsuleStatus.DEPRECATED: set(),
}


class CatalogTransaction:
    def __init__(self, catalog: CapsuleCatalog, snapshot: CatalogSnapshot) -> None:
        self._catalog = catalog
        self.base_revision = snapshot.revision
        self._entries = {
            entry.descriptor.capsule_id: entry for entry in snapshot.entries
        }
        self._routes = {route.alias: route for route in snapshot.routes}
        self._committed = False

    def _open(self) -> None:
        if self._committed:
            raise CapsuleContractError("Catalog transaction is already committed")

    def register(self, entry: CapsuleCatalogEntry) -> CatalogTransaction:
        self._open()
        if not isinstance(entry, CapsuleCatalogEntry):
            raise TypeError("entry must be a CapsuleCatalogEntry")
        capsule_id = entry.descriptor.capsule_id
        if capsule_id in self._entries:
            raise CapsuleContractError(f"Capsule is already registered: {capsule_id}")
        for alias in entry.aliases:
            if alias in self._routes:
                raise CapsuleContractError(f"Catalog alias is already bound: {alias}")
        self._entries[capsule_id] = entry
        for alias in entry.aliases:
            self._routes[alias] = CatalogRoute(alias, capsule_id)
        return self

    def promote(self, capsule_id: str, status: CapsuleStatus) -> CatalogTransaction:
        self._open()
        if not isinstance(status, CapsuleStatus):
            raise TypeError("status must be a CapsuleStatus")
        try:
            current = self._entries[capsule_id]
        except KeyError as exc:
            raise CapsuleContractError(
                f"Capsule is not registered: {capsule_id}"
            ) from exc
        if status not in _TRANSITIONS[current.status]:
            raise CapsuleContractError(
                f"invalid Capsule promotion: {current.status.value}->{status.value}"
            )
        self._entries[capsule_id] = replace(current, status=status)
        return self

    def bind(self, alias: str, capsule_id: str) -> CatalogTransaction:
        self._open()
        _text(alias, "Catalog alias")
        if capsule_id not in self._entries:
            raise CapsuleContractError(f"Capsule is not registered: {capsule_id}")
        self._routes[alias] = CatalogRoute(alias, capsule_id)
        return self

    def unbind(self, alias: str) -> CatalogTransaction:
        """Remove one alias route while retaining immutable Capsule entries."""
        self._open()
        _text(alias, "Catalog alias")
        try:
            self._routes.pop(alias)
        except KeyError as exc:
            raise CapsuleContractError(
                f"Catalog alias is not registered: {alias}"
            ) from exc
        return self

    def canary(
        self, alias: str, capsule_id: str, basis_points: int
    ) -> CatalogTransaction:
        self._open()
        if capsule_id not in self._entries:
            raise CapsuleContractError(f"Capsule is not registered: {capsule_id}")
        candidate = self._entries[capsule_id]
        if candidate.status not in {
            CapsuleStatus.QUALIFIED,
            CapsuleStatus.STAGING,
            CapsuleStatus.PRODUCTION,
        }:
            raise CapsuleContractError("canary Capsule must be qualified or promoted")
        try:
            stable = self._routes[alias]
        except KeyError as exc:
            raise CapsuleContractError(
                f"Catalog alias is not registered: {alias}"
            ) from exc
        self._routes[alias] = CatalogRoute(
            alias,
            stable.stable_capsule_id,
            capsule_id,
            basis_points,
        )
        return self

    def clear_canary(self, alias: str) -> CatalogTransaction:
        self._open()
        route = self._routes[alias]
        self._routes[alias] = CatalogRoute(alias, route.stable_capsule_id)
        return self

    def commit(self) -> CatalogSnapshot:
        self._open()
        result = self._catalog._commit(self)
        self._committed = True
        return result


class CapsuleCatalog:
    """In-memory CAS Catalog authority with immutable rollback snapshots."""

    def __init__(self, storage: CatalogStorage | None = None) -> None:
        if storage is not None and not isinstance(storage, CatalogStorage):
            raise TypeError("storage must implement CatalogStorage")
        self._storage = storage
        initial = CatalogSnapshot(0, (), ()) if storage is None else storage.load()
        self._current = initial
        self._history = {0: initial if storage is None else storage.load_revision(0)}
        self._history[initial.revision] = initial
        self._lock = threading.RLock()

    def snapshot(self) -> CatalogSnapshot:
        with self._lock:
            if self._storage is not None:
                observed = self._storage.load()
                self._current = observed
                self._history[observed.revision] = observed
            return self._current

    def transaction(self) -> CatalogTransaction:
        return CatalogTransaction(self, self.snapshot())

    def resolve(self, alias: str, routing_key: str) -> CapsuleCatalogEntry:
        snapshot = self.snapshot()
        return snapshot.entry(snapshot.route(alias).resolve(routing_key))

    def rollback(
        self, source_revision: int, *, expected_revision: int
    ) -> CatalogSnapshot:
        with self._lock:
            if self._storage is not None:
                self._current = self._storage.load()
            if expected_revision != self._current.revision:
                raise CatalogConflictError("Catalog revision changed")
            try:
                source = (
                    self._history[source_revision]
                    if source_revision in self._history
                    else self._storage.load_revision(source_revision)
                    if self._storage is not None
                    else None
                )
            except KeyError as exc:
                raise CapsuleContractError(
                    f"Catalog revision does not exist: {source_revision}"
                ) from exc
            if source is None:
                raise CapsuleContractError(
                    f"Catalog revision does not exist: {source_revision}"
                )
            restored = CatalogSnapshot(
                revision=self._current.revision + 1,
                entries=source.entries,
                routes=source.routes,
                restored_from_revision=source_revision,
            )
            if self._storage is not None:
                self._storage.compare_and_swap(expected_revision, restored)
            self._current = restored
            self._history[restored.revision] = restored
            return restored

    def _commit(self, transaction: CatalogTransaction) -> CatalogSnapshot:
        with self._lock:
            if transaction.base_revision != self._current.revision:
                raise CatalogConflictError("Catalog revision changed")
            revision = self._current.revision + 1
            snapshot = CatalogSnapshot(
                revision=revision,
                entries=tuple(
                    transaction._entries[key] for key in sorted(transaction._entries)
                ),
                routes=tuple(
                    transaction._routes[key] for key in sorted(transaction._routes)
                ),
            )
            if self._storage is not None:
                self._storage.compare_and_swap(
                    transaction.base_revision,
                    snapshot,
                )
            self._current = snapshot
            self._history[revision] = snapshot
            return snapshot
