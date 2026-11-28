"""Durable credential-free authority for ReplicaSet membership intent."""

from __future__ import annotations

import fcntl
import json
import os
import ssl
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .deployment import DeploymentControlError
from .replica_set import ReplicaGateway, ReplicaMember, ReplicaMembership


class ReplicaAuthorityError(DeploymentControlError):
    """Replica membership intent or its durable history is invalid."""


class ReplicaAuthorityConflictError(ReplicaAuthorityError):
    """A compare-and-swap observed a different current revision."""


class ReplicaAuthorityNotFoundError(ReplicaAuthorityError):
    """An immutable membership revision does not exist."""


def _revision(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ReplicaAuthorityError(f"{label} must be an integer >= 0")
    return value


@dataclass(frozen=True)
class ReplicaEndpointRecord:
    """Public endpoint and capacity intent; credentials stay in Host config."""

    replica_id: str
    base_url: str
    max_concurrent_requests: int

    def __post_init__(self) -> None:
        try:
            # Reuse the exact process-local member identifier contract without
            # manufacturing an executable Gateway.
            ReplicaMember(self.replica_id, _ValidationGateway(), 1)
        except (DeploymentControlError, TypeError) as exc:
            raise ReplicaAuthorityError("replica endpoint id is invalid") from exc
        if not isinstance(self.base_url, str) or self.base_url != self.base_url.strip():
            raise ReplicaAuthorityError("replica endpoint base_url is invalid")
        parsed = urlsplit(self.base_url)
        if (
            parsed.scheme != "https"
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ReplicaAuthorityError(
                "replica endpoint must be an HTTPS origin/path without credentials"
            )
        if (
            isinstance(self.max_concurrent_requests, bool)
            or not isinstance(self.max_concurrent_requests, int)
            or self.max_concurrent_requests < 1
        ):
            raise ReplicaAuthorityError("replica endpoint capacity is invalid")

    def to_dict(self) -> dict[str, object]:
        return {
            "base_url": self.base_url,
            "max_concurrent_requests": self.max_concurrent_requests,
            "replica_id": self.replica_id,
        }

    @classmethod
    def from_dict(cls, value: object) -> ReplicaEndpointRecord:
        if not isinstance(value, Mapping) or set(value) != {
            "base_url",
            "max_concurrent_requests",
            "replica_id",
        }:
            raise ReplicaAuthorityError("replica endpoint has an invalid schema")
        return cls(
            replica_id=value["replica_id"],
            base_url=value["base_url"],
            max_concurrent_requests=value["max_concurrent_requests"],
        )


class _ValidationGateway:
    def resolve(self, _alias, _routing_key):
        return None

    def generate_routed(self, _route, _request):
        raise NotImplementedError

    def cancel(self, _request_id):
        return False


@dataclass(frozen=True)
class ReplicaMembershipSnapshot:
    revision: int
    records: tuple[ReplicaEndpointRecord, ...]
    restored_from_revision: int | None = None

    def __post_init__(self) -> None:
        _revision(self.revision, "replica authority revision")
        if self.restored_from_revision is not None:
            _revision(self.restored_from_revision, "restored replica revision")
            if self.restored_from_revision >= self.revision:
                raise ReplicaAuthorityError("restored revision must be older")
        if not isinstance(self.records, tuple) or any(
            not isinstance(item, ReplicaEndpointRecord) for item in self.records
        ):
            raise ReplicaAuthorityError("replica records must be a tuple")
        ids = tuple(item.replica_id for item in self.records)
        if ids != tuple(sorted(set(ids))):
            raise ReplicaAuthorityError("replica records must be sorted and unique")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "enginetailor.replica-membership-snapshot",
            "records": [item.to_dict() for item in self.records],
            "restored_from_revision": self.restored_from_revision,
            "revision": self.revision,
            "schema_version": 1,
        }

    def to_json_bytes(self) -> bytes:
        return (
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()

    @classmethod
    def from_json_bytes(cls, raw: bytes) -> ReplicaMembershipSnapshot:
        if not isinstance(raw, bytes):
            raise TypeError("replica membership JSON must be bytes")
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ReplicaAuthorityError("replica membership JSON is invalid") from exc
        expected = {
            "kind",
            "records",
            "restored_from_revision",
            "revision",
            "schema_version",
        }
        if (
            not isinstance(value, Mapping)
            or set(value) != expected
            or value["kind"] != "enginetailor.replica-membership-snapshot"
            or value["schema_version"] != 1
            or not isinstance(value["records"], list)
        ):
            raise ReplicaAuthorityError("replica membership schema is unsupported")
        return cls(
            revision=value["revision"],
            records=tuple(ReplicaEndpointRecord.from_dict(x) for x in value["records"]),
            restored_from_revision=value["restored_from_revision"],
        )

    def materialize(
        self,
        resolver: Callable[[ReplicaEndpointRecord], ReplicaGateway],
    ) -> ReplicaMembership:
        if not callable(resolver):
            raise TypeError("resolver must be callable")
        return ReplicaMembership(
            self.revision,
            tuple(
                ReplicaMember(
                    item.replica_id,
                    resolver(item),
                    item.max_concurrent_requests,
                )
                for item in self.records
            ),
        )


@runtime_checkable
class ReplicaMembershipStorage(Protocol):
    def load(self) -> ReplicaMembershipSnapshot: ...
    def load_revision(self, revision: int) -> ReplicaMembershipSnapshot: ...
    def compare_and_swap(
        self, expected_revision: int, snapshot: ReplicaMembershipSnapshot
    ) -> None: ...


class LocalReplicaMembershipStorage:
    """Process-safe immutable history with one-step crash recovery."""

    def __init__(self, root: str | Path) -> None:
        candidate = Path(root).expanduser()
        if not candidate.is_absolute() or candidate.is_symlink():
            raise ReplicaAuthorityError(
                "replica storage root must be absolute/non-symlink"
            )
        self.root = candidate.parent.resolve() / candidate.name
        self.revisions = self.root / "revisions"
        self.current = self.root / "current.json"
        self.lock_path = self.root / ".replica.lock"
        self.revisions.mkdir(parents=True, exist_ok=True)
        if self.root.is_symlink() or self.revisions.is_symlink():
            raise ReplicaAuthorityError(
                "replica storage directories must not be symlinks"
            )
        with self._locked():
            if not self.current.exists():
                if any(self.revisions.glob("*.json")):
                    raise ReplicaAuthorityError("replica current pointer is missing")
                initial = ReplicaMembershipSnapshot(0, ())
                self._write(self._path(0), initial.to_json_bytes())
                self._write(self.current, initial.to_json_bytes())
            self._recover()
            self._validate()

    def _path(self, revision: int) -> Path:
        return self.revisions / f"{_revision(revision, 'revision'):020d}.json"

    def _locked(self):
        class Lock:
            def __init__(self, path):
                self.path, self.handle = path, None

            def __enter__(self):
                self.handle = self.path.open("a+b")
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX)

            def __exit__(self, *_args):
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
                self.handle.close()

        return Lock(self.lock_path)

    def _read(self, path: Path) -> ReplicaMembershipSnapshot:
        if path.is_symlink():
            raise ReplicaAuthorityError("replica snapshot must not be a symlink")
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise ReplicaAuthorityError("replica read failed") from exc
        value = ReplicaMembershipSnapshot.from_json_bytes(raw)
        if raw != value.to_json_bytes():
            raise ReplicaAuthorityError("replica snapshot is not canonical")
        return value

    def _write(self, path: Path, raw: bytes) -> None:
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", dir=path.parent
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(raw)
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

    def _recover(self) -> None:
        current = self._read(self.current)
        observed = {p.name for p in self.revisions.glob("*.json")}
        expected = {f"{i:020d}.json" for i in range(current.revision + 1)}
        next_name = f"{current.revision + 1:020d}.json"
        if observed - expected == {next_name} and not expected - observed:
            candidate = self._read(self.revisions / next_name)
            if candidate.revision != current.revision + 1:
                raise ReplicaAuthorityError("replica revision identity mismatch")
            self._write(self.current, candidate.to_json_bytes())

    def _validate(self) -> ReplicaMembershipSnapshot:
        current = self._read(self.current)
        expected = {f"{i:020d}.json" for i in range(current.revision + 1)}
        if {p.name for p in self.revisions.glob("*.json")} != expected:
            raise ReplicaAuthorityError("replica history is not contiguous")
        for revision in range(current.revision + 1):
            if self._read(self._path(revision)).revision != revision:
                raise ReplicaAuthorityError("replica revision identity mismatch")
        if self._read(self._path(current.revision)) != current:
            raise ReplicaAuthorityError("replica current pointer differs from history")
        return current

    def load(self) -> ReplicaMembershipSnapshot:
        with self._locked():
            self._recover()
            return self._validate()

    def load_revision(self, revision: int) -> ReplicaMembershipSnapshot:
        path = self._path(revision)
        with self._locked():
            if not path.is_file():
                raise ReplicaAuthorityNotFoundError("replica revision does not exist")
            value = self._read(path)
        if value.revision != revision:
            raise ReplicaAuthorityError("replica revision identity mismatch")
        return value

    def compare_and_swap(
        self, expected_revision: int, snapshot: ReplicaMembershipSnapshot
    ) -> None:
        _revision(expected_revision, "expected revision")
        if not isinstance(snapshot, ReplicaMembershipSnapshot):
            raise TypeError("snapshot must be a ReplicaMembershipSnapshot")
        with self._locked():
            self._recover()
            current = self._validate()
            if current.revision != expected_revision:
                raise ReplicaAuthorityConflictError("replica revision changed")
            if snapshot.revision != expected_revision + 1:
                raise ReplicaAuthorityError("replica revision must advance by one")
            destination = self._path(snapshot.revision)
            if destination.exists():
                raise ReplicaAuthorityError("immutable replica revision exists")
            raw = snapshot.to_json_bytes()
            self._write(destination, raw)
            self._write(self.current, raw)


@runtime_checkable
class ReplicaMembershipHttpTransport(Protocol):
    def request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout_seconds: float,
        max_response_bytes: int,
    ) -> tuple[int, bytes]: ...


class UrllibReplicaMembershipTransport:
    """stdlib HTTPS transport with optional Host-owned private-CA trust."""

    def __init__(self, *, ssl_context: ssl.SSLContext | None = None) -> None:
        if ssl_context is not None and not isinstance(ssl_context, ssl.SSLContext):
            raise TypeError("ssl_context must be an SSLContext")
        self._ssl_context = ssl_context

    def request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout_seconds: float,
        max_response_bytes: int,
    ) -> tuple[int, bytes]:
        request = Request(url, data=body, headers=dict(headers), method=method)
        try:
            with urlopen(
                request,
                timeout=timeout_seconds,
                context=self._ssl_context,
            ) as response:
                return int(response.status), response.read(max_response_bytes + 1)
        except HTTPError as exc:
            return int(exc.code), exc.read(max_response_bytes + 1)
        except (URLError, TimeoutError, OSError) as exc:
            raise ReplicaAuthorityError("remote replica authority failed") from exc


class HttpReplicaMembershipStorage:
    """Bounded authenticated client for the Replica Membership authority."""

    def __init__(
        self,
        base_url: str,
        *,
        bearer_token: str,
        timeout_seconds: float = 10,
        max_response_bytes: int = 1024 * 1024,
        transport: ReplicaMembershipHttpTransport | None = None,
        allow_insecure: bool = False,
    ) -> None:
        if (
            not isinstance(base_url, str)
            or not base_url
            or base_url != base_url.strip()
        ):
            raise ReplicaAuthorityError("replica authority URL is invalid")
        parsed = urlsplit(base_url)
        allowed = {"http", "https"} if allow_insecure else {"https"}
        if (
            parsed.scheme not in allowed
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ReplicaAuthorityError("replica authority URL must be a safe origin")
        if (
            not isinstance(bearer_token, str)
            or not bearer_token
            or bearer_token != bearer_token.strip()
        ):
            raise ReplicaAuthorityError("replica authority token is invalid")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise ReplicaAuthorityError("replica authority timeout is invalid")
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or not 1 <= max_response_bytes <= 64 * 1024 * 1024
        ):
            raise ReplicaAuthorityError("replica response bound is invalid")
        if not isinstance(allow_insecure, bool):
            raise ReplicaAuthorityError("allow_insecure must be a boolean")
        selected = transport or UrllibReplicaMembershipTransport()
        if not isinstance(selected, ReplicaMembershipHttpTransport):
            raise TypeError(
                "transport must implement ReplicaMembershipHttpTransport"
            )
        self.base_url = base_url.rstrip("/")
        self._token = bearer_token
        self.timeout_seconds = float(timeout_seconds)
        self.max_response_bytes = max_response_bytes
        self.transport = selected

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        **headers: str,
    ) -> tuple[int, bytes]:
        request_headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json",
            **headers,
        }
        try:
            result = self.transport.request(
                method,
                self.base_url + path,
                request_headers,
                body,
                self.timeout_seconds,
                self.max_response_bytes,
            )
        except ReplicaAuthorityError:
            raise
        except Exception as exc:
            raise ReplicaAuthorityError("replica authority transport failed") from exc
        if (
            not isinstance(result, tuple)
            or len(result) != 2
            or isinstance(result[0], bool)
            or not isinstance(result[0], int)
            or not 100 <= result[0] <= 599
            or not isinstance(result[1], bytes)
        ):
            raise ReplicaAuthorityError("replica authority response is invalid")
        status, response = result
        if len(response) > self.max_response_bytes:
            raise ReplicaAuthorityError("replica authority response is too large")
        return status, response

    @staticmethod
    def _snapshot(raw: bytes) -> ReplicaMembershipSnapshot:
        snapshot = ReplicaMembershipSnapshot.from_json_bytes(raw)
        if raw != snapshot.to_json_bytes():
            raise ReplicaAuthorityError("remote replica snapshot is not canonical")
        return snapshot

    def load(self) -> ReplicaMembershipSnapshot:
        status, raw = self._request("GET", "/v1/replica-memberships/current")
        if status != 200:
            raise ReplicaAuthorityError(f"replica authority read failed: {status}")
        return self._snapshot(raw)

    def load_revision(self, revision: int) -> ReplicaMembershipSnapshot:
        _revision(revision, "replica revision")
        status, raw = self._request(
            "GET", f"/v1/replica-memberships/revisions/{revision}"
        )
        if status == 404:
            raise ReplicaAuthorityNotFoundError("replica revision does not exist")
        if status != 200:
            raise ReplicaAuthorityError(f"replica authority read failed: {status}")
        snapshot = self._snapshot(raw)
        if snapshot.revision != revision:
            raise ReplicaAuthorityError("remote replica revision identity mismatch")
        return snapshot

    def compare_and_swap(
        self,
        expected_revision: int,
        snapshot: ReplicaMembershipSnapshot,
    ) -> None:
        _revision(expected_revision, "expected revision")
        if not isinstance(snapshot, ReplicaMembershipSnapshot):
            raise TypeError("snapshot must be a ReplicaMembershipSnapshot")
        if snapshot.revision != expected_revision + 1:
            raise ReplicaAuthorityError("replica revision must advance by one")
        status, raw = self._request(
            "PUT",
            "/v1/replica-memberships/current",
            snapshot.to_json_bytes(),
            **{
                "Content-Type": "application/json",
                "If-Match": f'"{expected_revision}"',
            },
        )
        if status == 412:
            raise ReplicaAuthorityConflictError("replica revision changed")
        if status != 204:
            raise ReplicaAuthorityError(f"replica authority commit failed: {status}")
        if raw:
            raise ReplicaAuthorityError("replica authority commit response is invalid")


__all__ = [
    "HttpReplicaMembershipStorage",
    "LocalReplicaMembershipStorage",
    "ReplicaAuthorityConflictError",
    "ReplicaAuthorityError",
    "ReplicaAuthorityNotFoundError",
    "ReplicaEndpointRecord",
    "ReplicaMembershipHttpTransport",
    "ReplicaMembershipSnapshot",
    "ReplicaMembershipStorage",
    "UrllibReplicaMembershipTransport",
]
