"""Trusted discovery plane for signed immutable Capsule release statements."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import hmac
import os
import re
import tempfile
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .capsule import CapsuleCatalogEntry, _text
from .supply_chain import (
    SignedSupplyChainStatement,
    SupplyChainError,
    verify_supply_chain_statement,
)

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

_ID_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_RELEASE_PATH = re.compile(r"/v1/releases/by-id-sha256/([0-9a-f]{64})\Z")


class ReleaseIndexError(SupplyChainError):
    """A signed release statement cannot be discovered or admitted."""


class ReleaseNotFoundError(ReleaseIndexError):
    """No signed statement is published for a requested Capsule identity."""


def release_id_digest(capsule_id: str) -> str:
    _text(capsule_id, "Capsule id")
    return hashlib.sha256(capsule_id.encode("utf-8")).hexdigest()


def _release_uri(signed: SignedSupplyChainStatement) -> str:
    provenance = signed.statement.provenance
    if provenance is None:
        raise ReleaseIndexError("release index requires V2 supply-chain provenance")
    return f"oci://{provenance.image_reference}@{signed.statement.oci_digest}"


def _admit(
    raw: bytes,
    *,
    trust_store: Mapping[str, Ed25519PublicKey],
    entry: CapsuleCatalogEntry | None = None,
    expected_id_digest: str | None = None,
) -> SignedSupplyChainStatement:
    try:
        signed = SignedSupplyChainStatement.from_json_bytes(raw)
    except SupplyChainError as exc:
        raise ReleaseIndexError(f"invalid signed release statement: {exc}") from exc
    if raw != signed.to_json_bytes():
        raise ReleaseIndexError("release index statement is not canonical JSON")
    try:
        statement = verify_supply_chain_statement(signed, trust_store)
    except SupplyChainError as exc:
        raise ReleaseIndexError(f"release statement trust verification failed: {exc}") from exc
    capsule_id = statement.descriptor.capsule_id
    if (
        expected_id_digest is not None
        and release_id_digest(capsule_id) != expected_id_digest
    ):
        raise ReleaseIndexError("release statement differs from its index identity")
    if entry is not None:
        if statement.descriptor != entry.descriptor:
            raise ReleaseIndexError(
                "release statement descriptor differs from the Catalog entry"
            )
        if _release_uri(signed) != entry.uri:
            raise ReleaseIndexError(
                "release statement OCI provenance differs from the Catalog URI"
            )
    else:
        _release_uri(signed)
    return signed


@runtime_checkable
class SignedReleaseStatementResolver(Protocol):
    """Discover and admit the signed release statement for one Catalog entry."""

    def resolve(self, entry: CapsuleCatalogEntry) -> SignedSupplyChainStatement: ...


class MappingSignedReleaseStatementResolver:
    """Compatibility adapter for an explicit operator-owned in-memory map."""

    def __init__(
        self,
        releases: Mapping[str, SignedSupplyChainStatement],
        *,
        trust_store: Mapping[str, Ed25519PublicKey],
    ) -> None:
        if not isinstance(releases, Mapping) or any(
            not isinstance(capsule_id, str)
            or not capsule_id.strip()
            or not isinstance(signed, SignedSupplyChainStatement)
            for capsule_id, signed in releases.items()
        ):
            raise TypeError("releases must map Capsule ids to signed statements")
        if not isinstance(trust_store, Mapping) or not trust_store:
            raise TypeError("trust_store must be a non-empty mapping")
        self._releases = dict(releases)
        self._trust_store = dict(trust_store)

    def resolve(self, entry: CapsuleCatalogEntry) -> SignedSupplyChainStatement:
        if not isinstance(entry, CapsuleCatalogEntry):
            raise TypeError("entry must be a CapsuleCatalogEntry")
        try:
            signed = self._releases[entry.descriptor.capsule_id]
        except KeyError as exc:
            raise ReleaseNotFoundError(
                "no signed release statement is registered for Capsule: "
                + entry.descriptor.capsule_id
            ) from exc
        return _admit(
            signed.to_json_bytes(),
            trust_store=self._trust_store,
            entry=entry,
        )


class LocalSignedReleaseIndex:
    """Durable, no-overwrite signed release statement index."""

    def __init__(
        self,
        root: str | Path,
        *,
        trust_store: Mapping[str, Ed25519PublicKey],
        max_statement_bytes: int = 1024 * 1024,
    ) -> None:
        candidate = Path(root).expanduser()
        if candidate.is_symlink():
            raise ReleaseIndexError(f"release index root must not be a symlink: {candidate}")
        self.root = candidate.parent.resolve() / candidate.name
        if not self.root.is_absolute():
            raise ReleaseIndexError("release index root must be absolute")
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.is_symlink() or not self.root.is_dir():
            raise ReleaseIndexError("release index root is not a regular directory")
        if not isinstance(trust_store, Mapping) or not trust_store:
            raise TypeError("trust_store must be a non-empty mapping")
        if (
            isinstance(max_statement_bytes, bool)
            or not isinstance(max_statement_bytes, int)
            or max_statement_bytes < 1
        ):
            raise ReleaseIndexError(
                "max_statement_bytes must be an integer >= 1"
            )
        self._trust_store = dict(trust_store)
        self.max_statement_bytes = max_statement_bytes
        self._lock_path = self.root / ".release-index.lock"

    def _path(self, id_digest: str) -> Path:
        if not isinstance(id_digest, str) or _ID_DIGEST.fullmatch(id_digest) is None:
            raise ReleaseIndexError("release index identity must be a SHA-256 digest")
        return self.root / (id_digest + ".signed.json")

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

        return _Lock(self._lock_path)

    def read_by_id_digest(self, id_digest: str) -> SignedSupplyChainStatement:
        path = self._path(id_digest)
        with self._locked():
            if path.is_symlink():
                raise ReleaseIndexError("release index statement must not be a symlink")
            if not path.is_file():
                raise ReleaseNotFoundError("signed release statement is not published")
            try:
                if path.stat().st_size > self.max_statement_bytes:
                    raise ReleaseIndexError("signed release statement is too large")
                raw = path.read_bytes()
            except OSError as exc:
                raise ReleaseIndexError("cannot read signed release statement") from exc
        return _admit(
            raw,
            trust_store=self._trust_store,
            expected_id_digest=id_digest,
        )

    def resolve(self, entry: CapsuleCatalogEntry) -> SignedSupplyChainStatement:
        if not isinstance(entry, CapsuleCatalogEntry):
            raise TypeError("entry must be a CapsuleCatalogEntry")
        signed = self.read_by_id_digest(
            release_id_digest(entry.descriptor.capsule_id)
        )
        return _admit(
            signed.to_json_bytes(),
            trust_store=self._trust_store,
            entry=entry,
        )

    def publish(
        self,
        entry: CapsuleCatalogEntry,
        signed: SignedSupplyChainStatement,
    ) -> Path:
        if not isinstance(entry, CapsuleCatalogEntry):
            raise TypeError("entry must be a CapsuleCatalogEntry")
        if not isinstance(signed, SignedSupplyChainStatement):
            raise TypeError("signed must be a SignedSupplyChainStatement")
        raw = signed.to_json_bytes()
        if len(raw) > self.max_statement_bytes:
            raise ReleaseIndexError("signed release statement is too large")
        admitted = _admit(
            raw,
            trust_store=self._trust_store,
            entry=entry,
        )
        destination = self._path(release_id_digest(entry.descriptor.capsule_id))
        with self._locked():
            if os.path.lexists(destination):
                raise FileExistsError(f"release statement already exists: {destination}")
            descriptor, temporary = tempfile.mkstemp(
                prefix=".release-statement-",
                suffix=".tmp",
                dir=self.root,
            )
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(admitted.to_json_bytes())
                    handle.flush()
                    os.fsync(handle.fileno())
                os.link(temporary, destination)
                directory = os.open(self.root, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        return destination

    def check_ready(self) -> None:
        if self.root.is_symlink() or not self.root.is_dir():
            raise ReleaseIndexError("release index root is unavailable")
        if self._lock_path.is_symlink():
            raise ReleaseIndexError("release index lock must not be a symlink")
        with self._locked():
            return


@runtime_checkable
class ReleaseIndexHttpTransport(Protocol):
    def request(
        self,
        url: str,
        headers: Mapping[str, str],
        timeout_seconds: float,
        max_response_bytes: int,
    ) -> tuple[int, bytes]: ...


class UrllibReleaseIndexTransport:
    def request(
        self,
        url: str,
        headers: Mapping[str, str],
        timeout_seconds: float,
        max_response_bytes: int,
    ) -> tuple[int, bytes]:
        request = Request(url, headers=dict(headers), method="GET")
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                return int(response.status), response.read(max_response_bytes + 1)
        except HTTPError as exc:
            return int(exc.code), exc.read(max_response_bytes + 1)
        except (URLError, TimeoutError, OSError) as exc:
            raise ReleaseIndexError("remote release index request failed") from exc


class HttpSignedReleaseStatementResolver:
    """HTTPS/Bearer client for an operator-owned signed release index."""

    def __init__(
        self,
        base_url: str,
        *,
        trust_store: Mapping[str, Ed25519PublicKey],
        bearer_token: str | None = None,
        timeout_seconds: float = 10.0,
        max_response_bytes: int = 1024 * 1024,
        transport: ReleaseIndexHttpTransport | None = None,
        allow_insecure: bool = False,
    ) -> None:
        _text(base_url, "release index base_url")
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in ({"https", "http"} if allow_insecure else {"https"})
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ReleaseIndexError(
                "release index base_url must be an HTTPS origin/path without query or fragment"
            )
        if bearer_token is not None:
            _text(bearer_token, "release index bearer token")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise ReleaseIndexError("release index timeout_seconds must be > 0")
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes < 1
        ):
            raise ReleaseIndexError(
                "release index max_response_bytes must be an integer >= 1"
            )
        if not isinstance(trust_store, Mapping) or not trust_store:
            raise TypeError("trust_store must be a non-empty mapping")
        selected = transport or UrllibReleaseIndexTransport()
        if not isinstance(selected, ReleaseIndexHttpTransport):
            raise TypeError("transport must implement ReleaseIndexHttpTransport")
        self.base_url = base_url.rstrip("/")
        self._trust_store = dict(trust_store)
        self._bearer_token = bearer_token
        self.timeout_seconds = float(timeout_seconds)
        self.max_response_bytes = max_response_bytes
        self.transport = selected

    def resolve(self, entry: CapsuleCatalogEntry) -> SignedSupplyChainStatement:
        if not isinstance(entry, CapsuleCatalogEntry):
            raise TypeError("entry must be a CapsuleCatalogEntry")
        id_digest = release_id_digest(entry.descriptor.capsule_id)
        headers = {"Accept": "application/json"}
        if self._bearer_token is not None:
            headers["Authorization"] = f"Bearer {self._bearer_token}"
        try:
            result = self.transport.request(
                self.base_url + "/v1/releases/by-id-sha256/" + id_digest,
                headers,
                self.timeout_seconds,
                self.max_response_bytes,
            )
        except ReleaseIndexError:
            raise
        except (ConnectionError, OSError, TimeoutError) as exc:
            raise ReleaseIndexError("remote release index request failed") from exc
        if (
            not isinstance(result, tuple)
            or len(result) != 2
            or isinstance(result[0], bool)
            or not isinstance(result[0], int)
            or not 100 <= result[0] <= 599
            or not isinstance(result[1], bytes)
        ):
            raise ReleaseIndexError("remote release index returned an invalid response")
        status, body = result
        if len(body) > self.max_response_bytes:
            raise ReleaseIndexError("remote release index response is too large")
        if status == 404:
            raise ReleaseNotFoundError("signed release statement is not published")
        if status != 200:
            raise ReleaseIndexError(
                f"remote release index read failed with HTTP {status}"
            )
        return _admit(body, trust_store=self._trust_store, entry=entry)


class ReleaseIndexAsgiApplication:
    """Dependency-free authenticated read authority for a local release index."""

    def __init__(
        self,
        index: LocalSignedReleaseIndex,
        *,
        bearer_token: str | None = None,
    ) -> None:
        if not isinstance(index, LocalSignedReleaseIndex):
            raise TypeError("index must be a LocalSignedReleaseIndex")
        if bearer_token is not None:
            _text(bearer_token, "release index bearer token")
        self.index = index
        self._bearer_token = bearer_token

    async def __call__(
        self,
        scope: Mapping[str, Any],
        receive: Callable[[], Awaitable[Mapping[str, Any]]],
        send: Callable[[Mapping[str, Any]], Awaitable[None]],
    ) -> None:
        del receive
        if scope.get("type") != "http":
            raise RuntimeError("ReleaseIndexAsgiApplication only supports ASGI HTTP")
        method = scope.get("method")
        path = scope.get("path")
        if method == "GET" and path == "/live":
            await self._respond(send, 200, b'{"status":"live"}\n')
            return
        if method == "GET" and path == "/ready":
            try:
                await asyncio.to_thread(self.index.check_ready)
            except (ReleaseIndexError, OSError):
                await self._respond(send, 503, b'{"status":"unavailable"}\n')
                return
            await self._respond(send, 200, b'{"status":"ready"}\n')
            return
        headers = self._headers(scope.get("headers", ()))
        if not self._authorized(headers):
            await self._respond(
                send,
                401,
                b'{"error":"unauthorized"}\n',
                ((b"www-authenticate", b"Bearer"),),
            )
            return
        match = _RELEASE_PATH.fullmatch(path or "")
        if match and method == "GET":
            try:
                signed = await asyncio.to_thread(
                    self.index.read_by_id_digest,
                    match.group(1),
                )
            except ReleaseNotFoundError:
                await self._respond(send, 404, b'{"error":"not found"}\n')
                return
            except (ReleaseIndexError, OSError):
                await self._respond(send, 503, b'{"error":"index unavailable"}\n')
                return
            await self._respond(send, 200, signed.to_json_bytes())
            return
        if match:
            await self._respond(
                send,
                405,
                b'{"error":"method not allowed"}\n',
                ((b"allow", b"GET"),),
            )
            return
        await self._respond(send, 404, b'{"error":"not found"}\n')

    @staticmethod
    def _headers(raw_headers: object) -> dict[bytes, list[bytes]]:
        result: dict[bytes, list[bytes]] = {}
        if not isinstance(raw_headers, (list, tuple)):
            return result
        for item in raw_headers:
            if (
                not isinstance(item, (list, tuple))
                or len(item) != 2
                or not isinstance(item[0], bytes)
                or not isinstance(item[1], bytes)
            ):
                continue
            result.setdefault(item[0].lower(), []).append(item[1])
        return result

    def _authorized(self, headers: Mapping[bytes, list[bytes]]) -> bool:
        if self._bearer_token is None:
            return True
        values = headers.get(b"authorization", [])
        if len(values) != 1:
            return False
        expected = f"Bearer {self._bearer_token}".encode()
        return hmac.compare_digest(values[0], expected)

    @staticmethod
    async def _respond(
        send,
        status: int,
        body: bytes,
        headers: tuple[tuple[bytes, bytes], ...] = (),
    ) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": (
                    (b"content-type", b"application/json"),
                    (b"cache-control", b"no-store"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    *headers,
                ),
            }
        )
        await send({"type": "http.response.body", "body": body})


__all__ = [
    "HttpSignedReleaseStatementResolver",
    "LocalSignedReleaseIndex",
    "MappingSignedReleaseStatementResolver",
    "ReleaseIndexAsgiApplication",
    "ReleaseIndexError",
    "ReleaseIndexHttpTransport",
    "ReleaseNotFoundError",
    "SignedReleaseStatementResolver",
    "UrllibReleaseIndexTransport",
    "release_id_digest",
]
