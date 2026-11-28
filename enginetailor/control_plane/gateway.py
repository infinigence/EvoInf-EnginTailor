"""Protocol-neutral request routing over published deployment bindings."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import dataclass

from ..runtime import GenerationRequest, OutputEvent, RuntimeContractError
from ..runtime.contracts import EngineInstance
from .deployment import (
    CatalogDeploymentController,
    DeploymentControlError,
    RoutedEngine,
)


@dataclass
class _RequestOwner:
    instance: EngineInstance
    stream: RoutedGeneration | None = None
    cancel_requested: bool = False


class RoutedGeneration(Iterator[OutputEvent]):
    """One request pinned to the EngineInstance selected at admission."""

    def __init__(
        self,
        *,
        gateway: DeploymentRequestGateway,
        route: RoutedEngine,
        request_id: str,
        stream: Iterator[OutputEvent],
    ) -> None:
        self.route = route
        self.request_id = request_id
        self._gateway = gateway
        self._stream = stream
        self._closed = False
        self._lock = threading.Lock()

    def __iter__(self) -> RoutedGeneration:
        return self

    def __next__(self) -> OutputEvent:
        with self._lock:
            if self._closed:
                raise StopIteration
        try:
            event = next(self._stream)
        except StopIteration:
            self._finish(cancel=False)
            raise
        except BaseException:
            self._finish(cancel=False)
            raise
        if not isinstance(event, OutputEvent):
            self._finish(cancel=True)
            raise RuntimeContractError("EngineInstance emitted a non-OutputEvent")
        if event.terminal:
            self._finish(cancel=False)
        return event

    def close(self) -> None:
        """Cancel an abandoned request and release its pinned gateway owner."""
        self._finish(cancel=True)

    def _finish(self, *, cancel: bool) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._gateway._release(
            self.request_id,
            self,
            cancel=cancel,
        )
        close = getattr(self._stream, "close", None)
        if callable(close):
            close()


class DeploymentRequestGateway:
    """Route normalized requests without owning Catalog or policy mutation."""

    def __init__(self, controller: CatalogDeploymentController) -> None:
        if not isinstance(controller, CatalogDeploymentController):
            raise TypeError("controller must be a CatalogDeploymentController")
        self._controller = controller
        self._lock = threading.RLock()
        self._active: dict[str, _RequestOwner] = {}

    def generate(
        self,
        alias: str,
        routing_key: str,
        request: GenerationRequest,
    ) -> RoutedGeneration:
        return self.generate_routed(
            self.resolve(alias, routing_key),
            request,
        )

    def resolve(self, alias: str, routing_key: str) -> RoutedEngine:
        """Resolve one published binding before protocol-specific compilation."""
        return self._controller.route_active(alias, routing_key)

    def generate_routed(
        self,
        route: RoutedEngine,
        request: GenerationRequest,
    ) -> RoutedGeneration:
        """Admit against an exact previously resolved immutable binding."""
        if not isinstance(route, RoutedEngine):
            raise TypeError("route must be a RoutedEngine")
        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest")
        instance = route.binding.instance
        owner = _RequestOwner(instance)
        with self._lock:
            if request.request_id in self._active:
                raise DeploymentControlError(
                    f"request_id is already active: {request.request_id}"
                )
            self._active[request.request_id] = owner
        try:
            stream = instance.generate(request)
            if not isinstance(stream, Iterator):
                raise RuntimeContractError(
                    "EngineInstance.generate must return an iterator"
                )
            routed = RoutedGeneration(
                gateway=self,
                route=route,
                request_id=request.request_id,
                stream=stream,
            )
            with self._lock:
                current = self._active.get(request.request_id)
                if current is not owner or owner.stream is not None:
                    raise DeploymentControlError(
                        "request ownership changed during admission"
                    )
                owner.stream = routed
                replay_cancel = owner.cancel_requested
            if replay_cancel:
                instance.cancel(request.request_id)
            return routed
        except BaseException:
            with self._lock:
                if self._active.get(request.request_id) is owner:
                    self._active.pop(request.request_id, None)
            raise

    def cancel(self, request_id: str) -> bool:
        if not isinstance(request_id, str) or not request_id:
            raise DeploymentControlError("request_id must be a non-empty string")
        with self._lock:
            owner = self._active.get(request_id)
            if owner is None:
                return False
            owner.cancel_requested = True
            instance = owner.instance
        instance.cancel(request_id)
        return True

    def active_request_ids(self) -> tuple[str, ...]:
        """Sanitized ownership inventory; request payload and routing key are absent."""
        with self._lock:
            return tuple(sorted(self._active))

    def active_aliases(self) -> tuple[str, ...]:
        return self._controller.active_aliases()

    def active_request_count(self) -> int:
        with self._lock:
            return len(self._active)

    def live(self) -> bool:
        return (
            self._controller.deployment_status().lifecycle.value != "closed"
        )

    def deployment_status(self):
        """Expose the Controller's sanitized non-executable operations view."""
        return self._controller.deployment_status()

    def _release(
        self,
        request_id: str,
        owner: RoutedGeneration,
        *,
        cancel: bool,
    ) -> None:
        with self._lock:
            active = self._active.get(request_id)
            if active is None or active.stream is not owner:
                return
            instance = active.instance
            self._active.pop(request_id, None)
        if cancel:
            instance.cancel(request_id)


__all__ = ["DeploymentRequestGateway", "RoutedGeneration"]
