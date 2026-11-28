"""One dependency-free ASGI protocol for versioned snapshot authorities.

Domain modules own snapshot schemas, storage, and error types. This module owns
the repeated wire protocol: bearer authentication, liveness/readiness, canonical
JSON reads, ETag-guarded compare-and-swap, bounded bodies, and safe responses.
"""

from __future__ import annotations

import asyncio
import hmac
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

_ETAG = re.compile(r'"(0|[1-9][0-9]*)"')
_REVISION = r"(0|[1-9][0-9]*)"


class VersionedSnapshotAsgiApplication:
    """Deep transport module configured by a thin domain subclass."""

    current_path: str
    revision_prefix: str
    snapshot_type: type
    snapshot_error: type[Exception]
    conflict_error: type[Exception]
    not_found_error: type[Exception]
    storage_errors: tuple[type[Exception], ...]
    scope_error: str
    read_unavailable: tuple[int, bytes]
    commit_unavailable: tuple[int, bytes]

    def __init__(
        self,
        storage: Any,
        *,
        bearer_token: str | None,
        max_request_bytes: int,
    ) -> None:
        self.storage = storage
        self._bearer_token = bearer_token
        self.max_request_bytes = max_request_bytes
        self._revision_path = re.compile(
            re.escape(self.revision_prefix) + _REVISION
        )

    async def __call__(
        self,
        scope: Mapping[str, Any],
        receive: Callable[[], Awaitable[Mapping[str, Any]]],
        send: Callable[[Mapping[str, Any]], Awaitable[None]],
    ) -> None:
        if scope.get("type") != "http":
            raise RuntimeError(self.scope_error)
        method = scope.get("method")
        path = scope.get("path")
        if method == "GET" and path == "/live":
            await self._respond(send, 200, b'{"status":"live"}\n')
            return
        if method == "GET" and path == "/ready":
            await self._readiness(send)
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
        if method == "GET" and path == "/health":
            await self._readiness(send)
            return
        if method == "GET" and path == self.current_path:
            await self._read_snapshot(send, None)
            return
        revision_match = self._revision_path.fullmatch(path or "")
        if method == "GET" and revision_match:
            await self._read_snapshot(send, int(revision_match.group(1)))
            return
        if method == "PUT" and path == self.current_path:
            await self._commit(headers, receive, send)
            return
        if path == self.current_path or revision_match:
            allow = b"GET, PUT" if path == self.current_path else b"GET"
            await self._respond(
                send,
                405,
                b'{"error":"method not allowed"}\n',
                ((b"allow", allow),),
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
                isinstance(item, (list, tuple))
                and len(item) == 2
                and isinstance(item[0], bytes)
                and isinstance(item[1], bytes)
            ):
                result.setdefault(item[0].lower(), []).append(item[1])
        return result

    def _authorized(self, headers: Mapping[bytes, list[bytes]]) -> bool:
        if self._bearer_token is None:
            return True
        values = headers.get(b"authorization", [])
        return len(values) == 1 and hmac.compare_digest(
            values[0], f"Bearer {self._bearer_token}".encode()
        )

    async def _readiness(self, send) -> None:
        try:
            await asyncio.to_thread(self.storage.load)
        except self.storage_errors:
            await self._respond(send, 503, b'{"status":"unavailable"}\n')
            return
        await self._respond(send, 200, b'{"status":"ready"}\n')

    async def _read_snapshot(self, send, revision: int | None) -> None:
        try:
            if revision is None:
                snapshot = await asyncio.to_thread(self.storage.load)
            else:
                snapshot = await asyncio.to_thread(
                    self.storage.load_revision, revision
                )
        except self.not_found_error:
            await self._respond(send, 404, b'{"error":"revision not found"}\n')
            return
        except self.storage_errors:
            status, body = self.read_unavailable
            await self._respond(send, status, body)
            return
        await self._respond(
            send,
            200,
            snapshot.to_json_bytes(),
            ((b"etag", f'"{snapshot.revision}"'.encode("ascii")),),
        )

    async def _commit(self, headers, receive, send) -> None:
        matches = headers.get(b"if-match", [])
        if len(matches) != 1:
            await self._respond(send, 428, b'{"error":"If-Match required"}\n')
            return
        try:
            parsed_match = _ETAG.fullmatch(matches[0].decode("ascii"))
        except UnicodeDecodeError:
            parsed_match = None
        if parsed_match is None:
            await self._respond(send, 400, b'{"error":"invalid If-Match"}\n')
            return
        content_types = headers.get(b"content-type", [])
        if (
            len(content_types) != 1
            or content_types[0].split(b";", 1)[0].strip().lower()
            != b"application/json"
        ):
            await self._respond(send, 415, b'{"error":"application/json required"}\n')
            return
        try:
            body = await self._body(receive)
        except OverflowError:
            await self._respond(send, 413, b'{"error":"request too large"}\n')
            return
        except ConnectionError:
            return
        try:
            snapshot = self.snapshot_type.from_json_bytes(body)
            if body != snapshot.to_json_bytes():
                raise self.snapshot_error("snapshot JSON is not canonical")
        except self.snapshot_error:
            await self._respond(send, 400, b'{"error":"invalid snapshot"}\n')
            return
        expected = int(parsed_match.group(1))
        if snapshot.revision != expected + 1:
            await self._respond(send, 400, b'{"error":"invalid commit"}\n')
            return
        try:
            await asyncio.to_thread(
                self.storage.compare_and_swap,
                expected,
                snapshot,
            )
        except self.conflict_error:
            await self._respond(send, 412, b'{"error":"revision changed"}\n')
            return
        except self.storage_errors:
            status, response_body = self.commit_unavailable
            await self._respond(send, status, response_body)
            return
        await self._respond(
            send,
            204,
            b"",
            ((b"etag", f'"{snapshot.revision}"'.encode("ascii")),),
        )

    async def _body(self, receive) -> bytes:
        body = bytearray()
        while True:
            message = await receive()
            if message.get("type") == "http.disconnect":
                raise ConnectionError("client disconnected")
            if message.get("type") != "http.request":
                raise ConnectionError("invalid ASGI request")
            chunk = message.get("body", b"")
            if not isinstance(chunk, bytes):
                raise ConnectionError("invalid ASGI body")
            body.extend(chunk)
            if len(body) > self.max_request_bytes:
                raise OverflowError("request is too large")
            if not message.get("more_body", False):
                return bytes(body)

    @staticmethod
    async def _respond(send, status: int, body: bytes, extra_headers=()) -> None:
        headers = [
            (b"content-type", b"application/json"),
            (b"cache-control", b"no-store"),
            (b"x-content-type-options", b"nosniff"),
            *extra_headers,
        ]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})


__all__ = ["VersionedSnapshotAsgiApplication"]
