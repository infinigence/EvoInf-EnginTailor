"""Authenticated bounded two-phase HTTP transport for :mod:`replica_set`.

The wire service leases an already-resolved route before any Engine work and
atomically consumes that opaque lease when generation starts.  Callers may
fail over only while resolving; a generation stream is never replayed.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import json
import re
import secrets
import ssl
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Protocol, runtime_checkable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from ..runtime import GenerationRequest, OutputEvent, RuntimeContractError
from .deployment import DeploymentControlError
from .replica_authority import ReplicaEndpointRecord
from .replica_set import ReplicaGateway, ReplicaGeneration

_ROUTE_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
_ROUTING_DIGEST = re.compile(r"[0-9a-f]{64}")
_MAX_WIRE_BYTES = 64 * 1024 * 1024


class RemoteReplicaGatewayError(DeploymentControlError):
    """The remote replica protocol or endpoint failed closed."""


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _canonical_object(raw: bytes, *, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RemoteReplicaGatewayError(f"{label} JSON is invalid") from exc
    if not isinstance(value, Mapping) or raw != _canonical_json(value):
        raise RemoteReplicaGatewayError(f"{label} JSON is not canonical")
    return value


def _positive_bound(value: object, label: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value <= _MAX_WIRE_BYTES
    ):
        raise RemoteReplicaGatewayError(f"{label} must be in [1, {_MAX_WIRE_BYTES}]")
    return value


@runtime_checkable
class ReplicaGatewayHttpStream(Protocol):
    status: int
    content_type: str | None

    def readline(self, limit: int) -> bytes: ...
    def close(self) -> None: ...


@runtime_checkable
class ReplicaGatewayHttpTransport(Protocol):
    def request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout_seconds: float,
        max_response_bytes: int,
    ) -> tuple[int, bytes]: ...

    def open_stream(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes,
        timeout_seconds: float,
    ) -> ReplicaGatewayHttpStream: ...


class _UrllibStream:
    def __init__(
        self,
        status: int,
        content_type: str | None,
        handle: BinaryIO,
    ) -> None:
        self.status = status
        self.content_type = content_type
        self._handle = handle

    def readline(self, limit: int) -> bytes:
        return self._handle.readline(limit)

    def close(self) -> None:
        self._handle.close()


class UrllibReplicaGatewayTransport:
    """stdlib HTTPS transport; custom trust remains external Host config."""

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
            raise RemoteReplicaGatewayError("remote replica request failed") from exc

    def open_stream(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes,
        timeout_seconds: float,
    ) -> ReplicaGatewayHttpStream:
        request = Request(url, data=body, headers=dict(headers), method=method)
        try:
            response = urlopen(
                request,
                timeout=timeout_seconds,
                context=self._ssl_context,
            )
            return _UrllibStream(
                int(response.status),
                response.headers.get("content-type"),
                response,
            )
        except HTTPError as exc:
            content_type = exc.headers.get("content-type") if exc.headers else None
            return _UrllibStream(
                int(exc.code),
                content_type,
                io.BytesIO(exc.read(4097)),
            )
        except (URLError, TimeoutError, OSError) as exc:
            raise RemoteReplicaGatewayError("remote replica stream failed") from exc


@dataclass(frozen=True)
class RemoteReplicaRoute:
    route_token: str
    _owner: object | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.route_token, str) or not _ROUTE_TOKEN.fullmatch(
            self.route_token
        ):
            raise RemoteReplicaGatewayError("remote route token is invalid")


@dataclass(frozen=True)
class RemoteReplicaGatewayStatus:
    circuit_open: bool
    consecutive_failures: int


class RemoteReplicaGeneration(Iterator[OutputEvent]):
    """One admitted SSE stream pinned to one remote replica."""

    def __init__(
        self,
        *,
        gateway: RemoteReplicaGateway,
        route: RemoteReplicaRoute,
        request_id: str,
        stream: ReplicaGatewayHttpStream,
        max_event_bytes: int,
        max_stream_bytes: int,
    ) -> None:
        self.route = route
        self.request_id = request_id
        self._gateway = gateway
        self._stream = stream
        self._max_event_bytes = max_event_bytes
        self._max_stream_bytes = max_stream_bytes
        self._observed_bytes = 0
        self._closed = False
        self._complete = False
        self._lock = threading.Lock()

    def __iter__(self) -> RemoteReplicaGeneration:
        return self

    def _line(self) -> bytes:
        line = self._stream.readline(self._max_event_bytes + 1)
        self._observed_bytes += len(line)
        if len(line) > self._max_event_bytes:
            raise RemoteReplicaGatewayError("remote replica SSE event is too large")
        if self._observed_bytes > self._max_stream_bytes:
            raise RemoteReplicaGatewayError("remote replica SSE stream is too large")
        return line

    def __next__(self) -> OutputEvent:
        with self._lock:
            if self._closed or self._complete:
                raise StopIteration
        try:
            event_line = self._line()
            if not event_line:
                raise RemoteReplicaGatewayError("remote replica SSE ended unexpectedly")
            data_line = self._line()
            terminator = self._line()
            if not event_line.endswith(b"\n") or terminator not in {b"\n", b"\r\n"}:
                raise RemoteReplicaGatewayError("remote replica SSE frame is invalid")
            event_name = event_line.rstrip(b"\r\n")
            if not data_line.startswith(b"data: ") or not data_line.endswith(b"\n"):
                raise RemoteReplicaGatewayError("remote replica SSE data is invalid")
            raw = data_line[6:].rstrip(b"\r\n") + b"\n"
            value = _canonical_object(raw, label="remote replica SSE")
            if event_name == b"event: done" and value == {}:
                self._complete = True
                self._gateway._record_endpoint_success()
                self._stream.close()
                raise StopIteration
            if event_name == b"event: error" and value == {
                "error": "generation failed"
            }:
                self._complete = True
                self._stream.close()
                raise RuntimeContractError("remote replica generation failed")
            if event_name != b"event: output":
                raise RemoteReplicaGatewayError("remote replica SSE event is invalid")
            event = OutputEvent.from_dict(value)
            if event.request_id != self.request_id:
                raise RemoteReplicaGatewayError("remote output request_id changed")
            if event.terminal:
                self._complete = True
                self._gateway._record_endpoint_success()
                self._stream.close()
            return event
        except StopIteration:
            raise
        except Exception:
            self._gateway._record_endpoint_failure()
            try:
                self.close()
            except RemoteReplicaGatewayError:
                self._gateway._record_endpoint_failure()
            raise

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            cancel = not self._complete
        try:
            self._stream.close()
        finally:
            if cancel:
                try:
                    self._gateway.cancel(self.request_id)
                except RemoteReplicaGatewayError:
                    self._gateway._record_endpoint_failure()
                    raise


class RemoteReplicaGateway:
    """Host-owned authenticated adapter implementing the ReplicaGateway protocol."""

    def __init__(
        self,
        base_url: str,
        *,
        bearer_token: str,
        transport: ReplicaGatewayHttpTransport | None = None,
        timeout_seconds: float = 10.0,
        max_response_bytes: int = 1024 * 1024,
        max_event_bytes: int = 1024 * 1024,
        max_stream_bytes: int = 64 * 1024 * 1024,
        circuit_failure_threshold: int = 3,
        circuit_reset_seconds: float = 5.0,
        allow_insecure: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(base_url, str) or base_url != base_url.strip():
            raise RemoteReplicaGatewayError("remote replica URL is invalid")
        parsed = urlsplit(base_url)
        allowed = {"https", "http"} if allow_insecure else {"https"}
        if (
            parsed.scheme not in allowed
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise RemoteReplicaGatewayError(
                "remote replica URL must be an HTTPS origin/path without credentials"
            )
        if not isinstance(allow_insecure, bool):
            raise RemoteReplicaGatewayError("allow_insecure must be a boolean")
        if (
            not isinstance(bearer_token, str)
            or not bearer_token
            or bearer_token != bearer_token.strip()
        ):
            raise RemoteReplicaGatewayError("remote replica bearer token is invalid")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise RemoteReplicaGatewayError("remote replica timeout is invalid")
        self.max_response_bytes = _positive_bound(
            max_response_bytes, "max_response_bytes"
        )
        self.max_event_bytes = _positive_bound(max_event_bytes, "max_event_bytes")
        self.max_stream_bytes = _positive_bound(
            max_stream_bytes, "max_stream_bytes"
        )
        if (
            isinstance(circuit_failure_threshold, bool)
            or not isinstance(circuit_failure_threshold, int)
            or not 1 <= circuit_failure_threshold <= 1_000_000
        ):
            raise RemoteReplicaGatewayError("circuit failure threshold is invalid")
        if (
            isinstance(circuit_reset_seconds, bool)
            or not isinstance(circuit_reset_seconds, (int, float))
            or circuit_reset_seconds <= 0
        ):
            raise RemoteReplicaGatewayError("circuit reset interval is invalid")
        if not callable(clock):
            raise TypeError("clock must be callable")
        selected = transport or UrllibReplicaGatewayTransport()
        if not isinstance(selected, ReplicaGatewayHttpTransport):
            raise TypeError("transport must implement ReplicaGatewayHttpTransport")
        self.base_url = base_url.rstrip("/")
        self._bearer_token = bearer_token
        self.transport = selected
        self.timeout_seconds = float(timeout_seconds)
        self._threshold = circuit_failure_threshold
        self._reset_seconds = float(circuit_reset_seconds)
        self._clock = clock
        self._route_owner = object()
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at: float | None = None

    def _headers(self, *, stream: bool = False) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._bearer_token}",
            "Accept": "text/event-stream" if stream else "application/json",
            "Content-Type": "application/json",
        }

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
    ) -> tuple[int, bytes]:
        try:
            result = self.transport.request(
                method,
                self.base_url + path,
                self._headers(),
                body,
                self.timeout_seconds,
                self.max_response_bytes,
            )
        except RemoteReplicaGatewayError:
            raise
        except Exception as exc:
            raise RemoteReplicaGatewayError("remote replica transport failed") from exc
        if (
            not isinstance(result, tuple)
            or len(result) != 2
            or isinstance(result[0], bool)
            or not isinstance(result[0], int)
            or not 100 <= result[0] <= 599
            or not isinstance(result[1], bytes)
        ):
            raise RemoteReplicaGatewayError("remote replica response is invalid")
        if len(result[1]) > self.max_response_bytes:
            raise RemoteReplicaGatewayError("remote replica response is too large")
        return result

    def _circuit_available(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return True
            if self._clock() - self._opened_at < self._reset_seconds:
                return False
            self._opened_at = None
            self._failures = 0
            return True

    def _record_endpoint_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self._threshold:
                self._opened_at = self._clock()

    def _record_endpoint_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def resolve(self, alias: str, routing_key: str) -> RemoteReplicaRoute:
        if not isinstance(alias, str) or not alias.strip():
            raise RemoteReplicaGatewayError("alias must be non-empty")
        if not isinstance(routing_key, str) or not routing_key:
            raise RemoteReplicaGatewayError("routing_key must be non-empty")
        if not self._circuit_available():
            raise RemoteReplicaGatewayError("remote replica circuit is open")
        body = _canonical_json(
            {
                "alias": alias,
                "kind": "enginetailor.replica-route-resolution",
                "routing_key_sha256": hashlib.sha256(
                    routing_key.encode("utf-8")
                ).hexdigest(),
                "schema_version": 1,
            }
        )
        try:
            status, raw = self._request(
                "POST", "/v1/replica-gateway/resolve", body
            )
        except RemoteReplicaGatewayError:
            self._record_endpoint_failure()
            raise
        if status != 200:
            if status >= 500:
                self._record_endpoint_failure()
            else:
                self._record_endpoint_success()
            raise RemoteReplicaGatewayError(
                f"remote replica resolution failed with HTTP {status}"
            )
        try:
            value = _canonical_object(raw, label="remote route response")
            if set(value) != {"kind", "route_token", "schema_version"} or (
                value["kind"] != "enginetailor.replica-route"
                or value["schema_version"] != 1
            ):
                raise RemoteReplicaGatewayError(
                    "remote route response schema is invalid"
                )
            route = RemoteReplicaRoute(value["route_token"], self._route_owner)
        except RemoteReplicaGatewayError:
            self._record_endpoint_failure()
            raise
        self._record_endpoint_success()
        return route

    def generate_routed(
        self,
        route: Any,
        request: GenerationRequest,
    ) -> RemoteReplicaGeneration:
        if (
            not isinstance(route, RemoteReplicaRoute)
            or route._owner is not self._route_owner
        ):
            raise TypeError("route must belong to this RemoteReplicaGateway")
        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest")
        body = _canonical_json(
            {
                "kind": "enginetailor.replica-generation",
                "request": request.to_dict(),
                "route_token": route.route_token,
                "schema_version": 1,
            }
        )
        try:
            stream = self.transport.open_stream(
                "POST",
                self.base_url + "/v1/replica-gateway/generate",
                self._headers(stream=True),
                body,
                self.timeout_seconds,
            )
        except RemoteReplicaGatewayError:
            self._record_endpoint_failure()
            raise
        except Exception as exc:
            self._record_endpoint_failure()
            raise RemoteReplicaGatewayError("remote replica stream failed") from exc
        if not isinstance(stream, ReplicaGatewayHttpStream):
            self._record_endpoint_failure()
            raise RemoteReplicaGatewayError("remote replica stream is invalid")
        if (
            isinstance(stream.status, bool)
            or not isinstance(stream.status, int)
            or not 100 <= stream.status <= 599
        ):
            stream.close()
            self._record_endpoint_failure()
            raise RemoteReplicaGatewayError("remote replica stream status is invalid")
        if stream.status != 200 or (
            stream.content_type is None
            or stream.content_type.split(";", 1)[0].strip().lower()
            != "text/event-stream"
        ):
            stream.close()
            if stream.status >= 500 or stream.status == 200:
                self._record_endpoint_failure()
            raise RemoteReplicaGatewayError(
                f"remote replica generation failed with HTTP {stream.status}"
            )
        return RemoteReplicaGeneration(
            gateway=self,
            route=route,
            request_id=request.request_id,
            stream=stream,
            max_event_bytes=self.max_event_bytes,
            max_stream_bytes=self.max_stream_bytes,
        )

    def cancel(self, request_id: str) -> bool:
        if not isinstance(request_id, str) or not request_id:
            raise RemoteReplicaGatewayError("request_id must be non-empty")
        try:
            status, raw = self._request(
                "POST",
                "/v1/replica-gateway/cancel",
                _canonical_json(
                    {
                        "kind": "enginetailor.replica-cancellation",
                        "request_id": request_id,
                        "schema_version": 1,
                    }
                ),
            )
        except RemoteReplicaGatewayError:
            self._record_endpoint_failure()
            raise
        if status != 200:
            if status >= 500:
                self._record_endpoint_failure()
            raise RemoteReplicaGatewayError(
                f"remote replica cancellation failed with HTTP {status}"
            )
        try:
            value = _canonical_object(raw, label="remote cancellation response")
            if set(value) != {"cancelled", "kind", "schema_version"} or (
                value["kind"] != "enginetailor.replica-cancellation-result"
                or value["schema_version"] != 1
                or not isinstance(value["cancelled"], bool)
            ):
                raise RemoteReplicaGatewayError(
                    "remote cancellation response schema is invalid"
                )
        except RemoteReplicaGatewayError:
            self._record_endpoint_failure()
            raise
        return value["cancelled"]

    def active_aliases(self) -> tuple[str, ...]:
        if not self._circuit_available():
            return ()
        try:
            status, raw = self._request("GET", "/v1/replica-gateway/aliases")
            if status != 200:
                if status >= 500:
                    self._record_endpoint_failure()
                return ()
            value = _canonical_object(raw, label="remote alias response")
            aliases = value.get("aliases")
            if (
                set(value) != {"aliases", "kind", "schema_version"}
                or value["kind"] != "enginetailor.replica-aliases"
                or value["schema_version"] != 1
                or not isinstance(aliases, list)
                or any(not isinstance(item, str) or not item for item in aliases)
                or aliases != sorted(set(aliases))
            ):
                raise RemoteReplicaGatewayError("remote alias response is invalid")
        except RemoteReplicaGatewayError:
            self._record_endpoint_failure()
            return ()
        self._record_endpoint_success()
        return tuple(aliases)

    def status(self) -> RemoteReplicaGatewayStatus:
        with self._lock:
            opened = self._opened_at
            return RemoteReplicaGatewayStatus(
                circuit_open=(
                    opened is not None
                    and self._clock() - opened < self._reset_seconds
                ),
                consecutive_failures=self._failures,
            )


class RemoteReplicaEndpointResolver:
    """Join credential-free endpoint records to external Host credentials."""

    def __init__(
        self,
        bearer_tokens: Mapping[str, str] | None = None,
        *,
        default_bearer_token: str | None = None,
        gateway_factory: Callable[..., ReplicaGateway] = RemoteReplicaGateway,
        **gateway_options,
    ) -> None:
        if bearer_tokens is None:
            bearer_tokens = {}
        if not isinstance(bearer_tokens, Mapping) or any(
            not isinstance(replica_id, str)
            or not replica_id
            or not isinstance(token, str)
            or not token
            or token != token.strip()
            for replica_id, token in bearer_tokens.items()
        ):
            raise RemoteReplicaGatewayError(
                "remote replica endpoint credentials are invalid"
            )
        if default_bearer_token is not None and (
            not isinstance(default_bearer_token, str)
            or not default_bearer_token
            or default_bearer_token != default_bearer_token.strip()
        ):
            raise RemoteReplicaGatewayError(
                "default remote replica endpoint credential is invalid"
            )
        if not bearer_tokens and default_bearer_token is None:
            raise RemoteReplicaGatewayError(
                "remote replica endpoint credential is unavailable"
            )
        if not callable(gateway_factory):
            raise TypeError("gateway_factory must be callable")
        self._tokens = dict(bearer_tokens)
        self._default_token = default_bearer_token
        self._gateway_factory = gateway_factory
        self._gateway_options = dict(gateway_options)
        self._gateways: dict[tuple[str, str], ReplicaGateway] = {}
        self._lock = threading.Lock()

    def __call__(self, record: ReplicaEndpointRecord) -> ReplicaGateway:
        if not isinstance(record, ReplicaEndpointRecord):
            raise TypeError("record must be a ReplicaEndpointRecord")
        token = self._tokens.get(record.replica_id, self._default_token)
        if token is None:
            raise RemoteReplicaGatewayError(
                "remote replica endpoint credential is unavailable"
            )
        key = (record.replica_id, record.base_url)
        with self._lock:
            gateway = self._gateways.get(key)
            if gateway is None:
                gateway = self._gateway_factory(
                    record.base_url,
                    bearer_token=token,
                    **self._gateway_options,
                )
                if not isinstance(gateway, ReplicaGateway):
                    raise RemoteReplicaGatewayError(
                        "remote replica factory returned an invalid gateway"
                    )
                self._gateways[key] = gateway
            return gateway

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(configured_replicas="
            f"{tuple(sorted(self._tokens))!r}, has_default="
            f"{self._default_token is not None!r})"
        )


@dataclass(frozen=True)
class _RouteLease:
    route: Any
    expires_at: float


def _next_event(stream: ReplicaGeneration) -> tuple[bool, OutputEvent | None]:
    try:
        return True, next(stream)
    except StopIteration:
        return False, None


class ReplicaGatewayAsgiApplication:
    """Internal authenticated data-plane service over one local ReplicaGateway."""

    def __init__(
        self,
        gateway: ReplicaGateway,
        *,
        bearer_token: str,
        max_request_bytes: int = 1024 * 1024,
        max_event_bytes: int = 1024 * 1024,
        max_stream_bytes: int = 64 * 1024 * 1024,
        max_route_leases: int = 65_536,
        route_ttl_seconds: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(gateway, ReplicaGateway):
            raise TypeError("gateway must implement ReplicaGateway")
        if (
            not isinstance(bearer_token, str)
            or not bearer_token
            or bearer_token != bearer_token.strip()
        ):
            raise RemoteReplicaGatewayError("replica gateway token is invalid")
        self.max_request_bytes = _positive_bound(
            max_request_bytes, "max_request_bytes"
        )
        self.max_event_bytes = _positive_bound(max_event_bytes, "max_event_bytes")
        self.max_stream_bytes = _positive_bound(
            max_stream_bytes, "max_stream_bytes"
        )
        if (
            isinstance(max_route_leases, bool)
            or not isinstance(max_route_leases, int)
            or not 1 <= max_route_leases <= 1_000_000
        ):
            raise RemoteReplicaGatewayError("max_route_leases is invalid")
        if (
            isinstance(route_ttl_seconds, bool)
            or not isinstance(route_ttl_seconds, (int, float))
            or route_ttl_seconds <= 0
        ):
            raise RemoteReplicaGatewayError("route_ttl_seconds is invalid")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.gateway = gateway
        self._bearer_token = bearer_token
        self._max_route_leases = max_route_leases
        self._route_ttl_seconds = float(route_ttl_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._leases: OrderedDict[str, _RouteLease] = OrderedDict()

    async def __call__(
        self,
        scope: Mapping[str, Any],
        receive: Callable[[], Awaitable[Mapping[str, Any]]],
        send: Callable[[Mapping[str, Any]], Awaitable[None]],
    ) -> None:
        if scope.get("type") != "http":
            raise RuntimeError("ReplicaGatewayAsgiApplication requires ASGI HTTP")
        method = scope.get("method")
        path = scope.get("path")
        if method == "GET" and path == "/live":
            await self._json(send, 200, {"status": "live"})
            return
        if method == "GET" and path == "/ready":
            aliases = self._aliases()
            await self._json(send, 200 if aliases else 503, {
                "status": "ready" if aliases else "unavailable"
            })
            return
        headers = self._headers(scope.get("headers", ()))
        if not self._authorized(headers):
            await self._json(
                send,
                401,
                {"error": "unauthorized"},
                ((b"www-authenticate", b"Bearer"),),
            )
            return
        if method == "POST" and not self._json_content_type(headers):
            await self._json(send, 415, {"error": "application/json required"})
            return
        if method == "GET" and path == "/v1/replica-gateway/aliases":
            await self._json(
                send,
                200,
                {
                    "aliases": list(self._aliases()),
                    "kind": "enginetailor.replica-aliases",
                    "schema_version": 1,
                },
            )
            return
        if method == "POST" and path in {
            "/v1/replica-gateway/resolve",
            "/v1/replica-gateway/generate",
            "/v1/replica-gateway/cancel",
        }:
            try:
                raw = await self._body(receive)
                value = _canonical_object(raw, label="replica gateway request")
            except OverflowError:
                await self._json(send, 413, {"error": "request too large"})
                return
            except (ConnectionError, RemoteReplicaGatewayError):
                await self._json(send, 400, {"error": "invalid request"})
                return
            if path.endswith("/resolve"):
                await self._resolve(value, send)
            elif path.endswith("/cancel"):
                await self._cancel(value, send)
            else:
                await self._generate(value, receive, send)
            return
        known = {
            "/v1/replica-gateway/aliases",
            "/v1/replica-gateway/resolve",
            "/v1/replica-gateway/generate",
            "/v1/replica-gateway/cancel",
        }
        if path in known:
            allow = b"GET" if path.endswith("/aliases") else b"POST"
            await self._json(
                send,
                405,
                {"error": "method not allowed"},
                ((b"allow", allow),),
            )
            return
        await self._json(send, 404, {"error": "not found"})

    def _aliases(self) -> tuple[str, ...]:
        getter = getattr(self.gateway, "active_aliases", None)
        if not callable(getter):
            return ()
        try:
            aliases = getter()
        except Exception:  # noqa: BLE001 - sanitize local gateway failures
            return ()
        if not isinstance(aliases, tuple) or any(
            not isinstance(item, str) or not item for item in aliases
        ):
            return ()
        return tuple(sorted(set(aliases)))

    async def _resolve(self, value, send) -> None:
        if set(value) != {
            "alias",
            "kind",
            "routing_key_sha256",
            "schema_version",
        } or (
            value["kind"] != "enginetailor.replica-route-resolution"
            or value["schema_version"] != 1
            or not isinstance(value["alias"], str)
            or not value["alias"]
            or not isinstance(value["routing_key_sha256"], str)
            or not _ROUTING_DIGEST.fullmatch(value["routing_key_sha256"])
        ):
            await self._json(send, 400, {"error": "invalid request"})
            return
        try:
            route = await asyncio.to_thread(
                self.gateway.resolve,
                value["alias"],
                value["routing_key_sha256"],
            )
        except Exception:  # noqa: BLE001 - sanitize local resolution failures
            await self._json(send, 409, {"error": "alias unavailable"})
            return
        with self._lock:
            now = self._clock()
            self._purge_expired_locked(now)
            if len(self._leases) >= self._max_route_leases:
                token = None
            else:
                token = secrets.token_urlsafe(32)
                while token in self._leases:
                    token = secrets.token_urlsafe(32)
                self._leases[token] = _RouteLease(
                    route=route,
                    expires_at=now + self._route_ttl_seconds,
                )
        if token is None:
            await self._json(send, 503, {"error": "route capacity reached"})
            return
        await self._json(
            send,
            200,
            {
                "kind": "enginetailor.replica-route",
                "route_token": token,
                "schema_version": 1,
            },
        )

    async def _cancel(self, value, send) -> None:
        if set(value) != {"kind", "request_id", "schema_version"} or (
            value["kind"] != "enginetailor.replica-cancellation"
            or value["schema_version"] != 1
            or not isinstance(value["request_id"], str)
            or not value["request_id"]
        ):
            await self._json(send, 400, {"error": "invalid request"})
            return
        try:
            cancelled = await asyncio.to_thread(
                self.gateway.cancel, value["request_id"]
            )
        except Exception:  # noqa: BLE001 - sanitize local cancellation failures
            await self._json(send, 503, {"error": "cancellation failed"})
            return
        if not isinstance(cancelled, bool):
            await self._json(send, 503, {"error": "cancellation failed"})
            return
        await self._json(
            send,
            200,
            {
                "cancelled": cancelled,
                "kind": "enginetailor.replica-cancellation-result",
                "schema_version": 1,
            },
        )

    async def _generate(self, value, receive, send) -> None:
        if set(value) != {"kind", "request", "route_token", "schema_version"} or (
            value["kind"] != "enginetailor.replica-generation"
            or value["schema_version"] != 1
            or not isinstance(value["route_token"], str)
            or not _ROUTE_TOKEN.fullmatch(value["route_token"])
        ):
            await self._json(send, 400, {"error": "invalid request"})
            return
        try:
            request = GenerationRequest.from_dict(value["request"])
        except RuntimeContractError:
            await self._json(send, 400, {"error": "invalid request"})
            return
        with self._lock:
            now = self._clock()
            self._purge_expired_locked(now)
            lease = self._leases.pop(value["route_token"], None)
        if lease is None:
            await self._json(send, 409, {"error": "route unavailable"})
            return
        try:
            stream = await asyncio.to_thread(
                self.gateway.generate_routed,
                lease.route,
                request,
            )
            if not isinstance(stream, ReplicaGeneration):
                raise DeploymentControlError("invalid replica generation")
        except Exception:  # noqa: BLE001 - sanitize generation admission failures
            await self._json(send, 409, {"error": "generation rejected"})
            return
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"text/event-stream"),
                    (b"cache-control", b"no-store"),
                    (b"x-accel-buffering", b"no"),
                    (b"x-content-type-options", b"nosniff"),
                ],
            }
        )
        disconnected = False
        streamed_bytes = 0
        disconnect_task = asyncio.create_task(receive())
        try:
            while True:
                next_task = asyncio.create_task(asyncio.to_thread(_next_event, stream))
                done, _pending = await asyncio.wait(
                    {next_task, disconnect_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if disconnect_task in done:
                    message = disconnect_task.result()
                    if message.get("type") == "http.disconnect":
                        disconnected = True
                        await asyncio.to_thread(self.gateway.cancel, request.request_id)
                        await next_task
                        break
                    disconnect_task = asyncio.create_task(receive())
                has_event, event = await next_task
                if not has_event:
                    break
                if not isinstance(event, OutputEvent):
                    raise RuntimeContractError("gateway emitted an invalid OutputEvent")
                frame = (
                    b"event: output\n"
                    + b"data: "
                    + _canonical_json(event.to_dict())
                    + b"\n"
                )
                streamed_bytes += len(frame)
                if (
                    len(frame) > self.max_event_bytes
                    or streamed_bytes > self.max_stream_bytes
                ):
                    raise RuntimeContractError("gateway output exceeds wire bounds")
                await send(
                    {
                        "type": "http.response.body",
                        "body": frame,
                        "more_body": True,
                    }
                )
                if event.terminal:
                    break
            if not disconnected:
                await send(
                    {
                        "type": "http.response.body",
                        "body": b"event: done\ndata: {}\n\n",
                        "more_body": False,
                    }
                )
        except Exception:  # noqa: BLE001 - sanitize stream and transport failures
            await asyncio.to_thread(self.gateway.cancel, request.request_id)
            if not disconnected:
                try:
                    await send(
                        {
                            "type": "http.response.body",
                            "body": (
                                b"event: error\n"
                                b'data: {"error":"generation failed"}\n\n'
                            ),
                            "more_body": False,
                        }
                    )
                except (ConnectionError, RuntimeError, OSError):
                    disconnected = True
        finally:
            if not disconnect_task.done():
                disconnect_task.cancel()
            await asyncio.to_thread(stream.close)

    def _purge_expired_locked(self, now: float) -> None:
        for token, lease in tuple(self._leases.items()):
            if lease.expires_at > now:
                continue
            self._leases.pop(token, None)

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
        values = headers.get(b"authorization", [])
        return len(values) == 1 and hmac.compare_digest(
            values[0], f"Bearer {self._bearer_token}".encode()
        )

    @staticmethod
    def _json_content_type(headers: Mapping[bytes, list[bytes]]) -> bool:
        values = headers.get(b"content-type", [])
        return (
            len(values) == 1
            and values[0].split(b";", 1)[0].strip().lower()
            == b"application/json"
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
                raise OverflowError("replica gateway request is too large")
            if not message.get("more_body", False):
                return bytes(body)

    @staticmethod
    async def _json(send, status, value, extra_headers=()) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"),
                    *extra_headers,
                ],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": _canonical_json(value),
            }
        )


__all__ = [
    "RemoteReplicaEndpointResolver",
    "RemoteReplicaGateway",
    "RemoteReplicaGatewayError",
    "RemoteReplicaGatewayStatus",
    "RemoteReplicaGeneration",
    "RemoteReplicaRoute",
    "ReplicaGatewayAsgiApplication",
    "ReplicaGatewayHttpStream",
    "ReplicaGatewayHttpTransport",
    "UrllibReplicaGatewayTransport",
]
