"""Versioned operator DeploymentPolicy authority.

Deployment policy is mutable platform intent, not target-generated Capsule
content. Each immutable policy snapshot is bound to one exact Catalog revision
and stored behind compare-and-swap history.
"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from ..artifacts.catalog import CatalogSnapshot
from ..runtime.contracts import DeploymentPolicy, RuntimeContractError


class DeploymentPolicyError(RuntimeContractError):
    """A policy snapshot, authority operation, or revision guard is invalid."""


class DeploymentPolicyConflictError(DeploymentPolicyError):
    """A policy compare-and-swap or publication guard observed a new revision."""


class DeploymentPolicyNotFoundError(DeploymentPolicyError):
    """A requested immutable policy revision does not exist."""


def _revision(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DeploymentPolicyError(f"{label} must be an integer >= 0")
    return value


@dataclass(frozen=True)
class AliasDeploymentPolicyRecord:
    """One exact alias policy in a snapshot."""

    alias: str
    policy: DeploymentPolicy

    def __post_init__(self) -> None:
        if not isinstance(self.alias, str) or not self.alias.strip():
            raise DeploymentPolicyError("policy alias must be a non-empty string")
        if not isinstance(self.policy, DeploymentPolicy):
            raise TypeError("policy must be a DeploymentPolicy")

    def to_dict(self) -> dict[str, object]:
        return {"alias": self.alias, "policy": self.policy.to_dict()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AliasDeploymentPolicyRecord:
        if not isinstance(value, Mapping) or set(value) != {"alias", "policy"}:
            raise DeploymentPolicyError("alias policy record has an invalid schema")
        try:
            return cls(
                alias=value["alias"],
                policy=DeploymentPolicy.from_dict(value["policy"]),
            )
        except (RuntimeContractError, TypeError) as exc:
            raise DeploymentPolicyError("alias policy record is invalid") from exc


@dataclass(frozen=True)
class DeploymentPolicySnapshot:
    """Immutable policy revision bound to an exact Catalog revision."""

    revision: int
    catalog_revision: int
    records: tuple[AliasDeploymentPolicyRecord, ...]
    restored_from_revision: int | None = None

    def __post_init__(self) -> None:
        _revision(self.revision, "policy revision")
        _revision(self.catalog_revision, "bound Catalog revision")
        if self.restored_from_revision is not None:
            _revision(self.restored_from_revision, "restored policy revision")
            if self.restored_from_revision >= self.revision:
                raise DeploymentPolicyError(
                    "restored_from_revision must reference an older policy revision"
                )
        if not isinstance(self.records, tuple) or any(
            not isinstance(record, AliasDeploymentPolicyRecord)
            for record in self.records
        ):
            raise DeploymentPolicyError("policy records must be a tuple")
        aliases = tuple(record.alias for record in self.records)
        if aliases != tuple(sorted(set(aliases))):
            raise DeploymentPolicyError("policy records must be sorted and unique")

    @property
    def policies(self) -> dict[str, DeploymentPolicy]:
        return {record.alias: record.policy for record in self.records}

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "kind": "enginetailor.deployment-policy-snapshot",
            "revision": self.revision,
            "catalog_revision": self.catalog_revision,
            "restored_from_revision": self.restored_from_revision,
            "records": [record.to_dict() for record in self.records],
        }

    def to_json_bytes(self) -> bytes:
        return (
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> DeploymentPolicySnapshot:
        expected = {
            "schema_version",
            "kind",
            "revision",
            "catalog_revision",
            "restored_from_revision",
            "records",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise DeploymentPolicyError("policy snapshot has an invalid schema")
        if (
            value["schema_version"] != 1
            or value["kind"] != "enginetailor.deployment-policy-snapshot"
            or not isinstance(value["records"], list)
        ):
            raise DeploymentPolicyError("unsupported policy snapshot")
        return cls(
            revision=value["revision"],
            catalog_revision=value["catalog_revision"],
            restored_from_revision=value["restored_from_revision"],
            records=tuple(
                AliasDeploymentPolicyRecord.from_dict(record)
                for record in value["records"]
            ),
        )

    @classmethod
    def from_json_bytes(cls, value: bytes) -> DeploymentPolicySnapshot:
        if not isinstance(value, bytes):
            raise TypeError("policy snapshot JSON must be bytes")
        try:
            parsed = json.loads(value)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DeploymentPolicyError("policy snapshot JSON is invalid") from exc
        return cls.from_dict(parsed)


@runtime_checkable
class DeploymentPolicyStorage(Protocol):
    def load(self) -> DeploymentPolicySnapshot: ...

    def load_revision(self, revision: int) -> DeploymentPolicySnapshot: ...

    def compare_and_swap(
        self, expected_revision: int, snapshot: DeploymentPolicySnapshot
    ) -> None: ...


class LocalDeploymentPolicyStorage:
    """Durable multi-process CAS policy history using flock and atomic rename."""

    def __init__(self, root: str | Path) -> None:
        candidate = Path(root).expanduser()
        if not candidate.is_absolute():
            raise DeploymentPolicyError("policy storage root must be absolute")
        if candidate.is_symlink():
            raise DeploymentPolicyError("policy storage root must not be a symlink")
        self.root = candidate.parent.resolve() / candidate.name
        if not self.root.is_absolute():
            raise DeploymentPolicyError("policy storage root must be absolute")
        self.revisions = self.root / "revisions"
        self.current = self.root / "current.json"
        self.lock_path = self.root / ".policy.lock"
        self.revisions.mkdir(parents=True, exist_ok=True)
        if self.root.is_symlink() or self.revisions.is_symlink():
            raise DeploymentPolicyError("policy storage directories must not be symlinks")
        with self._locked():
            if not self.current.exists():
                if any(self.revisions.glob("*.json")):
                    raise DeploymentPolicyError(
                        "policy current pointer is missing while revisions exist"
                    )
                initial = DeploymentPolicySnapshot(0, 0, ())
                self._write_atomic(self._revision_path(0), initial.to_json_bytes())
                self._write_atomic(self.current, initial.to_json_bytes())
            self._recover_unlocked()
            self._validate_unlocked()

    def _revision_path(self, revision: int) -> Path:
        return self.revisions / f"{_revision(revision, 'policy revision'):020d}.json"

    def _locked(self):
        class _Lock:
            def __init__(inner, path: Path) -> None:
                inner.path = path
                inner.handle = None

            def __enter__(inner):
                inner.handle = inner.path.open("a+b")
                fcntl.flock(inner.handle.fileno(), fcntl.LOCK_EX)

            def __exit__(inner, *_args):
                assert inner.handle is not None
                fcntl.flock(inner.handle.fileno(), fcntl.LOCK_UN)
                inner.handle.close()

        return _Lock(self.lock_path)

    def _read(self, path: Path) -> DeploymentPolicySnapshot:
        if path.is_symlink():
            raise DeploymentPolicyError("policy snapshot must not be a symlink")
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise DeploymentPolicyError("policy storage read failed") from exc
        snapshot = DeploymentPolicySnapshot.from_json_bytes(raw)
        if raw != snapshot.to_json_bytes():
            raise DeploymentPolicyError("policy snapshot is not canonical JSON")
        return snapshot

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

    def _recover_unlocked(self) -> None:
        current = self._read(self.current)
        observed = {path.name for path in self.revisions.glob("*.json")}
        expected = {
            f"{revision:020d}.json" for revision in range(current.revision + 1)
        }
        next_name = f"{current.revision + 1:020d}.json"
        if observed - expected == {next_name} and not expected - observed:
            candidate = self._read(self.revisions / next_name)
            if candidate.revision != current.revision + 1:
                raise DeploymentPolicyError("policy revision file identity mismatch")
            self._write_atomic(self.current, candidate.to_json_bytes())

    def _validate_unlocked(self) -> DeploymentPolicySnapshot:
        current = self._read(self.current)
        expected = {
            f"{revision:020d}.json" for revision in range(current.revision + 1)
        }
        observed = {path.name for path in self.revisions.glob("*.json")}
        if observed != expected:
            raise DeploymentPolicyError("policy revision history is not contiguous")
        persisted = self._read(self._revision_path(current.revision))
        if persisted != current:
            raise DeploymentPolicyError(
                "policy current pointer differs from its immutable revision"
            )
        for revision in range(current.revision):
            if self._read(self._revision_path(revision)).revision != revision:
                raise DeploymentPolicyError("policy revision file identity mismatch")
        return current

    def load(self) -> DeploymentPolicySnapshot:
        with self._locked():
            self._recover_unlocked()
            return self._validate_unlocked()

    def load_revision(self, revision: int) -> DeploymentPolicySnapshot:
        path = self._revision_path(revision)
        with self._locked():
            if not path.is_file():
                raise DeploymentPolicyNotFoundError(
                    f"policy revision does not exist: {revision}"
                )
            snapshot = self._read(path)
        if snapshot.revision != revision:
            raise DeploymentPolicyError("policy revision file identity mismatch")
        return snapshot

    def compare_and_swap(
        self, expected_revision: int, snapshot: DeploymentPolicySnapshot
    ) -> None:
        _revision(expected_revision, "expected policy revision")
        if not isinstance(snapshot, DeploymentPolicySnapshot):
            raise TypeError("snapshot must be a DeploymentPolicySnapshot")
        with self._locked():
            self._recover_unlocked()
            current = self._validate_unlocked()
            if current.revision != expected_revision:
                raise DeploymentPolicyConflictError("policy storage revision changed")
            if snapshot.revision != expected_revision + 1:
                raise DeploymentPolicyError(
                    "policy commit revision must advance by exactly one"
                )
            destination = self._revision_path(snapshot.revision)
            if destination.exists():
                raise DeploymentPolicyError("immutable policy revision already exists")
            raw = snapshot.to_json_bytes()
            self._write_atomic(destination, raw)
            self._write_atomic(self.current, raw)


@runtime_checkable
class DeploymentPolicyHttpTransport(Protocol):
    def request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout_seconds: float,
    ) -> tuple[int, bytes]: ...


class UrllibDeploymentPolicyTransport:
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
            raise DeploymentPolicyError("remote policy request failed") from exc


class HttpDeploymentPolicyStorage:
    """Remote policy CAS adapter over the versioned authenticated wire API."""

    def __init__(
        self,
        base_url: str,
        *,
        bearer_token: str | None = None,
        timeout_seconds: float = 10.0,
        transport: DeploymentPolicyHttpTransport | None = None,
        allow_insecure: bool = False,
        max_response_bytes: int = 1024 * 1024,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise DeploymentPolicyError("policy base_url must be a non-empty string")
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in ({"https", "http"} if allow_insecure else {"https"})
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise DeploymentPolicyError(
                "policy base_url must be an HTTPS origin/path without query or fragment"
            )
        if bearer_token is not None and (
            not isinstance(bearer_token, str) or not bearer_token.strip()
        ):
            raise DeploymentPolicyError("policy bearer token must be non-empty")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise DeploymentPolicyError("policy timeout_seconds must be > 0")
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes < 1
        ):
            raise DeploymentPolicyError(
                "policy max_response_bytes must be an integer >= 1"
            )
        selected = transport or UrllibDeploymentPolicyTransport()
        if not isinstance(selected, DeploymentPolicyHttpTransport):
            raise TypeError("transport must implement DeploymentPolicyHttpTransport")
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
        except DeploymentPolicyError:
            raise
        except (ConnectionError, OSError, TimeoutError) as exc:
            raise DeploymentPolicyError("remote policy request failed") from exc
        if (
            not isinstance(result, tuple)
            or len(result) != 2
            or isinstance(result[0], bool)
            or not isinstance(result[0], int)
            or not 100 <= result[0] <= 599
            or not isinstance(result[1], bytes)
        ):
            raise DeploymentPolicyError(
                "remote policy transport returned an invalid response"
            )
        if len(result[1]) > self.max_response_bytes:
            raise DeploymentPolicyError("remote policy response is too large")
        return result

    def _read(self, path: str) -> DeploymentPolicySnapshot:
        status, body = self._request("GET", path, self._headers(), None)
        if status == 404:
            raise DeploymentPolicyNotFoundError(
                "remote policy revision does not exist"
            )
        if status != 200:
            raise DeploymentPolicyError(
                f"remote policy read failed with HTTP {status}"
            )
        snapshot = DeploymentPolicySnapshot.from_json_bytes(body)
        if body != snapshot.to_json_bytes():
            raise DeploymentPolicyError(
                "remote policy authority returned non-canonical snapshot JSON"
            )
        return snapshot

    def load(self) -> DeploymentPolicySnapshot:
        return self._read("/v1/deployment-policies/current")

    def load_revision(self, revision: int) -> DeploymentPolicySnapshot:
        _revision(revision, "policy revision")
        snapshot = self._read(
            "/v1/deployment-policies/revisions/" + quote(str(revision), safe="")
        )
        if snapshot.revision != revision:
            raise DeploymentPolicyError("remote policy revision identity mismatch")
        return snapshot

    def compare_and_swap(
        self, expected_revision: int, snapshot: DeploymentPolicySnapshot
    ) -> None:
        _revision(expected_revision, "expected policy revision")
        if not isinstance(snapshot, DeploymentPolicySnapshot):
            raise TypeError("snapshot must be a DeploymentPolicySnapshot")
        if snapshot.revision != expected_revision + 1:
            raise DeploymentPolicyError(
                "policy commit revision must advance by exactly one"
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
            "/v1/deployment-policies/current",
            headers,
            snapshot.to_json_bytes(),
        )
        if status in {409, 412}:
            raise DeploymentPolicyConflictError("remote policy revision changed")
        if status not in {200, 204}:
            raise DeploymentPolicyError(
                f"remote policy commit failed with HTTP {status}"
            )


class DeploymentPolicyTransaction:
    def __init__(
        self,
        authority: DeploymentPolicyAuthority,
        snapshot: DeploymentPolicySnapshot,
        catalog_revision: int,
    ) -> None:
        self._authority = authority
        self.base_revision = snapshot.revision
        self.catalog_revision = _revision(catalog_revision, "bound Catalog revision")
        self._policies = snapshot.policies
        self._committed = False

    def _open(self) -> None:
        if self._committed:
            raise DeploymentPolicyError("policy transaction is already committed")

    def bind(
        self, alias: str, policy: DeploymentPolicy
    ) -> DeploymentPolicyTransaction:
        self._open()
        record = AliasDeploymentPolicyRecord(alias, policy)
        self._policies[record.alias] = record.policy
        return self

    def unbind(self, alias: str) -> DeploymentPolicyTransaction:
        self._open()
        if not isinstance(alias, str) or not alias.strip():
            raise DeploymentPolicyError("policy alias must be a non-empty string")
        try:
            del self._policies[alias]
        except KeyError as exc:
            raise DeploymentPolicyError(f"policy alias is not bound: {alias}") from exc
        return self

    def replace_all(
        self, policies: Mapping[str, DeploymentPolicy]
    ) -> DeploymentPolicyTransaction:
        self._open()
        if not isinstance(policies, Mapping):
            raise TypeError("policies must be a mapping")
        records = [AliasDeploymentPolicyRecord(alias, policy) for alias, policy in policies.items()]
        self._policies = {record.alias: record.policy for record in records}
        return self

    def commit(self) -> DeploymentPolicySnapshot:
        self._open()
        result = self._authority._commit(self)
        self._committed = True
        return result


class DeploymentPolicyAuthority:
    """CAS authority with immutable policy audit history and rollback."""

    def __init__(self, storage: DeploymentPolicyStorage | None = None) -> None:
        if storage is not None and not isinstance(storage, DeploymentPolicyStorage):
            raise TypeError("storage must implement DeploymentPolicyStorage")
        self._storage = storage
        initial = DeploymentPolicySnapshot(0, 0, ()) if storage is None else storage.load()
        self._current = initial
        self._history = {0: initial if storage is None else storage.load_revision(0)}
        self._history[initial.revision] = initial
        self._lock = threading.RLock()

    def snapshot(self) -> DeploymentPolicySnapshot:
        with self._lock:
            if self._storage is not None:
                self._current = self._storage.load()
                self._history[self._current.revision] = self._current
            return self._current

    def transaction(self, *, catalog_revision: int) -> DeploymentPolicyTransaction:
        return DeploymentPolicyTransaction(self, self.snapshot(), catalog_revision)

    def rollback(
        self,
        source_revision: int,
        *,
        expected_revision: int,
        catalog_revision: int,
    ) -> DeploymentPolicySnapshot:
        _revision(source_revision, "source policy revision")
        _revision(expected_revision, "expected policy revision")
        _revision(catalog_revision, "bound Catalog revision")
        with self._lock:
            if self._storage is not None:
                self._current = self._storage.load()
            if self._current.revision != expected_revision:
                raise DeploymentPolicyConflictError("policy revision changed")
            try:
                source = self._history.get(source_revision)
                if source is None and self._storage is not None:
                    source = self._storage.load_revision(source_revision)
            except DeploymentPolicyNotFoundError as exc:
                raise DeploymentPolicyError(
                    f"policy revision does not exist: {source_revision}"
                ) from exc
            if source is None:
                raise DeploymentPolicyError(
                    f"policy revision does not exist: {source_revision}"
                )
            restored = DeploymentPolicySnapshot(
                revision=expected_revision + 1,
                catalog_revision=catalog_revision,
                records=source.records,
                restored_from_revision=source_revision,
            )
            if self._storage is not None:
                self._storage.compare_and_swap(expected_revision, restored)
            self._current = restored
            self._history[restored.revision] = restored
            return restored

    def _commit(
        self, transaction: DeploymentPolicyTransaction
    ) -> DeploymentPolicySnapshot:
        with self._lock:
            if self._storage is not None:
                self._current = self._storage.load()
            if transaction.base_revision != self._current.revision:
                raise DeploymentPolicyConflictError("policy revision changed")
            snapshot = DeploymentPolicySnapshot(
                revision=self._current.revision + 1,
                catalog_revision=transaction.catalog_revision,
                records=tuple(
                    AliasDeploymentPolicyRecord(alias, policy)
                    for alias, policy in sorted(transaction._policies.items())
                ),
            )
            if self._storage is not None:
                self._storage.compare_and_swap(transaction.base_revision, snapshot)
            self._current = snapshot
            self._history[snapshot.revision] = snapshot
            return snapshot


@dataclass(frozen=True)
class DeploymentPolicyResolution:
    """One admitted policy snapshot used for a deployment publication."""

    policy_revision: int
    catalog_revision: int
    policies: Mapping[str, DeploymentPolicy]

    def __post_init__(self) -> None:
        _revision(self.policy_revision, "policy revision")
        _revision(self.catalog_revision, "bound Catalog revision")
        if not isinstance(self.policies, Mapping) or any(
            not isinstance(alias, str)
            or not alias.strip()
            or not isinstance(policy, DeploymentPolicy)
            for alias, policy in self.policies.items()
        ):
            raise DeploymentPolicyError("resolved policies are invalid")
        object.__setattr__(self, "policies", MappingProxyType(dict(self.policies)))


@runtime_checkable
class RevisionedDeploymentPolicyResolver(Protocol):
    def resolve_revision(
        self, snapshot: CatalogSnapshot
    ) -> DeploymentPolicyResolution: ...

    def assert_current(self, resolution: DeploymentPolicyResolution) -> None: ...


class AuthorityDeploymentPolicyResolver:
    """Join current policy intent to an exact Catalog snapshot."""

    def __init__(self, authority: DeploymentPolicyAuthority) -> None:
        if not isinstance(authority, DeploymentPolicyAuthority):
            raise TypeError("authority must be a DeploymentPolicyAuthority")
        self._authority = authority

    def resolve_revision(
        self, snapshot: CatalogSnapshot
    ) -> DeploymentPolicyResolution:
        if not isinstance(snapshot, CatalogSnapshot):
            raise TypeError("snapshot must be a CatalogSnapshot")
        policy_snapshot = self._authority.snapshot()
        if policy_snapshot.catalog_revision != snapshot.revision:
            raise DeploymentPolicyConflictError(
                "policy snapshot is not bound to the observed Catalog revision"
            )
        aliases = tuple(route.alias for route in snapshot.routes)
        policies = policy_snapshot.policies
        if tuple(sorted(policies)) != aliases:
            raise DeploymentPolicyError(
                "policy snapshot must cover exactly every Catalog alias"
            )
        return DeploymentPolicyResolution(
            policy_revision=policy_snapshot.revision,
            catalog_revision=policy_snapshot.catalog_revision,
            policies=policies,
        )

    def assert_current(self, resolution: DeploymentPolicyResolution) -> None:
        if not isinstance(resolution, DeploymentPolicyResolution):
            raise TypeError("resolution must be a DeploymentPolicyResolution")
        current = self._authority.snapshot()
        if (
            current.revision != resolution.policy_revision
            or current.catalog_revision != resolution.catalog_revision
        ):
            raise DeploymentPolicyConflictError(
                "policy revision changed before deployment publication"
            )


__all__ = [
    "AliasDeploymentPolicyRecord",
    "AuthorityDeploymentPolicyResolver",
    "DeploymentPolicyAuthority",
    "DeploymentPolicyConflictError",
    "DeploymentPolicyError",
    "DeploymentPolicyHttpTransport",
    "DeploymentPolicyNotFoundError",
    "DeploymentPolicyResolution",
    "DeploymentPolicySnapshot",
    "DeploymentPolicyStorage",
    "DeploymentPolicyTransaction",
    "HttpDeploymentPolicyStorage",
    "LocalDeploymentPolicyStorage",
    "RevisionedDeploymentPolicyResolver",
    "UrllibDeploymentPolicyTransport",
]
