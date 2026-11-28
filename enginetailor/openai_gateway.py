"""OpenAI-compatible protocol adapter for the deployment request gateway.

This module owns HTTP representation only. It never resolves artifacts,
reconciles Catalog state, accepts DeploymentPolicy, or executes target code
before host-owned tenant admission succeeds.
"""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .runtime import (
    GenerationRequest,
    RuntimeContractError,
    TenantAdmissionController,
)


class OpenAIGatewayError(RuntimeContractError):
    """The protocol adapter configuration or request is invalid."""


@runtime_checkable
class OpenAIGenerationGateway(Protocol):
    """Host-owned generation and sanitized operations surface."""

    def generate(
        self,
        alias: str,
        routing_key: str,
        request: GenerationRequest,
    ) -> Any: ...

    def cancel(self, request_id: str) -> bool: ...

    def active_aliases(self) -> tuple[str, ...]: ...

    def active_request_count(self) -> int: ...

    def live(self) -> bool: ...


@dataclass(frozen=True)
class OpenAIGatewayAlias:
    """Host-owned protocol rendering configuration for one Catalog alias."""

    alias: str
    architecture: str

    def __post_init__(self) -> None:
        if not isinstance(self.alias, str) or not self.alias.strip():
            raise OpenAIGatewayError("gateway alias must be a non-empty string")
        if self.architecture not in {"llama", "qwen3"}:
            raise OpenAIGatewayError(
                "gateway architecture must be 'llama' or 'qwen3'"
            )

    def to_dict(self) -> dict[str, str]:
        return {"alias": self.alias, "architecture": self.architecture}

    @classmethod
    def from_dict(cls, value: object) -> OpenAIGatewayAlias:
        if not isinstance(value, Mapping) or set(value) != {
            "alias",
            "architecture",
        }:
            raise OpenAIGatewayError("gateway alias has an invalid schema")
        return cls(alias=value["alias"], architecture=value["architecture"])


class _ProtocolEngineView:
    """Minimum target-free view consumed by the retained HTTP formatter."""

    cbatch = object()
    capacity = 0
    execution_plan = None

    def __init__(self, config: OpenAIGatewayAlias) -> None:
        self.arch = config.architecture
        self.model_id = config.alias

    @staticmethod
    def path_metrics() -> dict[str, str]:
        return {"serve_path": "deployment_gateway"}


class _GatewayRuntime:
    def __init__(
        self,
        gateway: OpenAIGenerationGateway,
        config: OpenAIGatewayAlias,
    ) -> None:
        self.engine = _ProtocolEngineView(config)
        self._gateway = gateway
        self._alias = config.alias

    def generate(self, request: GenerationRequest):
        if request.tenant_id is None:
            raise OpenAIGatewayError(
                "gateway generation requires an admitted tenant routing key"
            )
        return self._gateway.generate(self._alias, request.tenant_id, request)

    def cancel(self, request_id: str) -> bool:
        return self._gateway.cancel(request_id)


class OpenAIGatewayAsgiApplication:
    """Bounded multi-alias dispatcher over the existing OpenAI HTTP adapter."""

    def __init__(
        self,
        gateway: OpenAIGenerationGateway,
        *,
        aliases: tuple[OpenAIGatewayAlias, ...],
        admission: TenantAdmissionController,
        default_alias: str | None = None,
        max_request_bytes: int = 1024 * 1024,
    ) -> None:
        if not isinstance(gateway, OpenAIGenerationGateway):
            raise TypeError("gateway must implement OpenAIGenerationGateway")
        if (
            not isinstance(aliases, tuple)
            or not aliases
            or any(not isinstance(item, OpenAIGatewayAlias) for item in aliases)
        ):
            raise OpenAIGatewayError(
                "aliases must be a non-empty tuple of OpenAIGatewayAlias"
            )
        configured = {item.alias: item for item in aliases}
        if len(configured) != len(aliases):
            raise OpenAIGatewayError("gateway aliases must be unique")
        if not isinstance(admission, TenantAdmissionController):
            raise TypeError("admission must be a TenantAdmissionController")
        if default_alias is None and len(configured) == 1:
            default_alias = next(iter(configured))
        if default_alias is not None and default_alias not in configured:
            raise OpenAIGatewayError("default_alias must name a configured alias")
        if (
            isinstance(max_request_bytes, bool)
            or not isinstance(max_request_bytes, int)
            or max_request_bytes < 1
        ):
            raise OpenAIGatewayError("max_request_bytes must be an integer >= 1")

        # Importing the legacy adapter pulls optional HTTP/model dependencies;
        # keep that cost out of control-plane imports and deployment assembly.
        from .serve_openai import build_app

        self._gateway = gateway
        self._aliases = configured
        self._default_alias = default_alias
        self._max_request_bytes = max_request_bytes
        self._apps = {
            alias: build_app(_GatewayRuntime(gateway, config), admission=admission)
            for alias, config in configured.items()
        }

    async def __call__(
        self,
        scope: Mapping[str, Any],
        receive: Callable[[], Awaitable[Mapping[str, Any]]],
        send: Callable[[Mapping[str, Any]], Awaitable[None]],
    ) -> None:
        if scope.get("type") != "http":
            raise RuntimeError("OpenAIGatewayAsgiApplication requires ASGI HTTP")
        method = scope.get("method")
        path = scope.get("path")
        if method == "GET" and path == "/v1/models":
            await self._json(
                send,
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": alias,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "enginetailor",
                        }
                        for alias in sorted(self._aliases)
                    ],
                },
            )
            return
        if method == "GET" and path in {"/health", "/health/live", "/health/ready"}:
            await self._health(path, send)
            return
        if method == "GET" and path == "/metrics":
            await self._metrics(send)
            return
        if path not in {"/v1/completions", "/v1/chat/completions"}:
            await self._json(send, 404, {"error": "not found"})
            return
        if method != "POST":
            await self._json(
                send,
                405,
                {"error": "method not allowed"},
                ((b"allow", b"POST"),),
            )
            return
        try:
            body = await self._body(receive)
        except OverflowError:
            await self._json(send, 413, {"error": "request too large"})
            return
        except ConnectionError:
            return
        try:
            parsed = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            await self._json(send, 400, {"error": "invalid JSON"})
            return
        if not isinstance(parsed, dict):
            await self._json(send, 400, {"error": "request body must be an object"})
            return
        headers = self._headers(scope.get("headers", ()))
        body_alias = parsed.get("model")
        header_alias = headers.get(b"x-enginetailor-alias")
        if body_alias is not None and not isinstance(body_alias, str):
            await self._json(send, 400, {"error": "model must be a string"})
            return
        if header_alias is not None:
            try:
                decoded_header_alias = header_alias.decode("utf-8")
            except UnicodeDecodeError:
                decoded_header_alias = ""
        else:
            decoded_header_alias = None
        if (
            body_alias is not None
            and decoded_header_alias is not None
            and body_alias != decoded_header_alias
        ):
            await self._json(send, 400, {"error": "model and alias header differ"})
            return
        selected = body_alias or decoded_header_alias or self._default_alias
        if selected not in self._aliases:
            await self._json(send, 404, {"error": "unknown model alias"})
            return

        delivered = False

        async def replay_receive() -> Mapping[str, Any]:
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self._apps[selected](scope, replay_receive, send)

    async def _health(self, path: str, send) -> None:
        active = set(self._gateway.active_aliases())
        live = self._gateway.live()
        ready = live and set(self._aliases).issubset(active)
        selected = live if path == "/health/live" else ready
        await self._json(
            send,
            200 if selected else 503,
            {
                "status": "ready" if ready else ("live" if live else "closed"),
                "live": live,
                "ready": ready,
                "aliases": sorted(self._aliases),
                "active_requests": self._gateway.active_request_count(),
            },
        )

    async def _metrics(self, send) -> None:
        active = set(self._gateway.active_aliases())
        live = self._gateway.live()
        ready = live and set(self._aliases).issubset(active)
        body = (
            "# TYPE enginetailor_gateway_live gauge\n"
            f"enginetailor_gateway_live {int(live)}\n"
            "# TYPE enginetailor_gateway_ready gauge\n"
            f"enginetailor_gateway_ready {int(ready)}\n"
            "# TYPE enginetailor_gateway_active_requests gauge\n"
            f"enginetailor_gateway_active_requests {self._gateway.active_request_count()}\n"
        )
        replica_metrics = getattr(self._gateway, "render_metrics", None)
        if callable(replica_metrics):
            body += replica_metrics()
        await self._respond(
            send,
            200,
            body.encode(),
            b"text/plain; version=0.0.4; charset=utf-8",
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
                raise ConnectionError("invalid ASGI request body")
            body.extend(chunk)
            if len(body) > self._max_request_bytes:
                raise OverflowError("request is too large")
            if not message.get("more_body", False):
                return bytes(body)

    @staticmethod
    def _headers(raw: object) -> dict[bytes, bytes]:
        result: dict[bytes, bytes] = {}
        if not isinstance(raw, (tuple, list)):
            return result
        for item in raw:
            if (
                isinstance(item, (tuple, list))
                and len(item) == 2
                and isinstance(item[0], bytes)
                and isinstance(item[1], bytes)
                and item[0].lower() not in result
            ):
                result[item[0].lower()] = item[1]
        return result

    @classmethod
    async def _json(
        cls,
        send,
        status: int,
        value: Mapping[str, Any],
        extra_headers: tuple[tuple[bytes, bytes], ...] = (),
    ) -> None:
        body = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
        await cls._respond(send, status, body, b"application/json", extra_headers)

    @staticmethod
    async def _respond(
        send,
        status: int,
        body: bytes,
        content_type: bytes,
        extra_headers: tuple[tuple[bytes, bytes], ...] = (),
    ) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", content_type),
                    (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"),
                    *extra_headers,
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


__all__ = [
    "OpenAIGatewayAlias",
    "OpenAIGatewayAsgiApplication",
    "OpenAIGatewayError",
    "OpenAIGenerationGateway",
]
