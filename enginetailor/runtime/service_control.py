"""Transport-neutral authentication, tenant, and rate-limit control plane."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from .contracts import RuntimeContractError


class ServiceAccessError(RuntimeContractError):
    status_code = 403


AdmissionError = ServiceAccessError


class AuthenticationError(ServiceAccessError):
    status_code = 401


class TenantAccessError(ServiceAccessError):
    status_code = 403


class RateLimitExceeded(ServiceAccessError):
    status_code = 429


class RateLimitError(RateLimitExceeded):
    def __init__(self, message: str, *, retry_after_ms: int) -> None:
        super().__init__(message)
        self.retry_after_ms = retry_after_ms


@dataclass(frozen=True)
class AdmissionContext:
    credential: str | None = field(default=None, repr=False)
    requested_tenant: str | None = None
    cost: int = 1

    def __post_init__(self) -> None:
        for name in ("credential", "requested_tenant"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise RuntimeContractError(f"{name} must be non-empty or null")
        if (
            isinstance(self.cost, bool)
            or not isinstance(self.cost, int)
            or self.cost < 1
        ):
            raise RuntimeContractError("admission cost must be an integer >= 1")


@dataclass(frozen=True)
class Principal:
    subject: str
    tenants: tuple[str, ...]
    default_tenant: str

    def __post_init__(self) -> None:
        if not isinstance(self.subject, str) or not self.subject:
            raise RuntimeContractError("principal subject must be non-empty")
        if (
            not isinstance(self.tenants, tuple)
            or not self.tenants
            or any(not isinstance(item, str) or not item for item in self.tenants)
            or len(set(self.tenants)) != len(self.tenants)
        ):
            raise RuntimeContractError("principal tenants must be non-empty and unique")
        if self.default_tenant not in self.tenants:
            raise RuntimeContractError("default_tenant must be an allowed tenant")


@dataclass(frozen=True)
class AdmissionGrant:
    subject: str
    tenant_id: str


@runtime_checkable
class AuthAdapter(Protocol):
    def authenticate(self, credential: str | None) -> Principal: ...


@runtime_checkable
class RateLimitAdapter(Protocol):
    def allow(self, subject: str, tenant_id: str, cost: int) -> bool: ...


class AnonymousAuth:
    def __init__(self, tenant_id: str = "default") -> None:
        self._principal = Principal("anonymous", (tenant_id,), tenant_id)

    def authenticate(self, credential: str | None) -> Principal:
        if credential is not None:
            raise AuthenticationError("credentials are not accepted")
        return self._principal


class StaticBearerAuth:
    """Reference adapter; production identity providers implement AuthAdapter."""

    def __init__(self, principals: Mapping[str, Principal]) -> None:
        if not isinstance(principals, Mapping) or not principals:
            raise RuntimeContractError("bearer principal map must be non-empty")
        self._principals = dict(principals)
        if any(
            not isinstance(token, str)
            or not token
            or not isinstance(principal, Principal)
            for token, principal in self._principals.items()
        ):
            raise RuntimeContractError("bearer principal map is invalid")

    def authenticate(self, credential: str | None) -> Principal:
        if credential is None:
            raise AuthenticationError("missing bearer credential")
        token = credential.removeprefix("Bearer ")
        try:
            return self._principals[token]
        except KeyError as exc:
            raise AuthenticationError("invalid bearer credential") from exc


class FixedWindowRateLimiter:
    """Thread-safe reference limiter keyed by subject and tenant."""

    def __init__(
        self,
        limit: int,
        window_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise RuntimeContractError("rate limit must be an integer >= 1")
        if (
            isinstance(window_seconds, bool)
            or not isinstance(window_seconds, (int, float))
            or window_seconds <= 0
        ):
            raise RuntimeContractError("rate window_seconds must be > 0")
        if not callable(clock):
            raise RuntimeContractError("rate-limit clock must be callable")
        self.limit = limit
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._windows: dict[tuple[str, str], tuple[float, int]] = {}
        self._lock = threading.Lock()

    def allow(self, subject: str, tenant_id: str, cost: int) -> bool:
        key = (subject, tenant_id)
        now = self._clock()
        with self._lock:
            start, used = self._windows.get(key, (now, 0))
            if now - start >= self.window_seconds:
                start, used = now, 0
            if used + cost > self.limit:
                self._windows[key] = (start, used)
                return False
            self._windows[key] = (start, used + cost)
            return True


class AdmissionPipeline:
    def __init__(
        self,
        auth: AuthAdapter,
        rate_limiter: RateLimitAdapter | None = None,
    ) -> None:
        if not isinstance(auth, AuthAdapter):
            raise RuntimeContractError("auth must implement AuthAdapter")
        if rate_limiter is not None and not isinstance(rate_limiter, RateLimitAdapter):
            raise RuntimeContractError("rate_limiter must implement RateLimitAdapter")
        self.auth = auth
        self.rate_limiter = rate_limiter

    def admit(self, context: AdmissionContext) -> AdmissionGrant:
        if not isinstance(context, AdmissionContext):
            raise TypeError("context must be AdmissionContext")
        principal = self.auth.authenticate(context.credential)
        tenant = context.requested_tenant or principal.default_tenant
        if tenant not in principal.tenants:
            raise TenantAccessError("principal is not authorized for tenant")
        if self.rate_limiter is not None and not self.rate_limiter.allow(
            principal.subject, tenant, context.cost
        ):
            raise RateLimitExceeded("tenant request budget exceeded")
        return AdmissionGrant(subject=principal.subject, tenant_id=tenant)


@dataclass(frozen=True)
class ServiceRequestContext:
    request_id: str
    credential: str | None = None
    requested_tenant_id: str | None = None
    client_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("request_id", "credential", "requested_tenant_id", "client_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise RuntimeContractError(f"{name} must be non-empty")


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    subject: str
    tenant_id: str
    scopes: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("subject", "tenant_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise RuntimeContractError(f"principal {name} must be non-empty")
        if not isinstance(self.scopes, frozenset) or any(
            not isinstance(scope, str) or not scope for scope in self.scopes
        ):
            raise RuntimeContractError("principal scopes must be non-empty strings")


@runtime_checkable
class Authenticator(Protocol):
    def __call__(self, context: ServiceRequestContext) -> AuthenticatedPrincipal: ...


class StaticTokenAuthenticator:
    """Reference adapter; production identity providers implement Authenticator."""

    def __init__(self, credentials: Mapping[str, AuthenticatedPrincipal]) -> None:
        if not isinstance(credentials, Mapping) or not credentials:
            raise RuntimeContractError("credentials must be a non-empty mapping")
        self._credentials = dict(credentials)

    def __call__(self, context: ServiceRequestContext) -> AuthenticatedPrincipal:
        if context.credential is None:
            raise AuthenticationError("authentication credential is required")
        token = context.credential.removeprefix("Bearer ")
        principal = self._credentials.get(token)
        if principal is None:
            raise AuthenticationError("authentication credential is invalid")
        return principal


@dataclass(frozen=True)
class TenantPolicy:
    max_concurrent_requests: int
    requests_per_second: float
    burst: int
    required_scope: str = "inference.generate"

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_concurrent_requests, bool)
            or not isinstance(self.max_concurrent_requests, int)
            or self.max_concurrent_requests < 1
        ):
            raise RuntimeContractError("max_concurrent_requests must be >= 1")
        rate = self.requests_per_second
        if (
            isinstance(rate, bool)
            or not isinstance(rate, (int, float))
            or not math.isfinite(float(rate))
            or rate <= 0
        ):
            raise RuntimeContractError("requests_per_second must be finite and > 0")
        if (
            isinstance(self.burst, bool)
            or not isinstance(self.burst, int)
            or self.burst < 1
        ):
            raise RuntimeContractError("burst must be an integer >= 1")
        if not isinstance(self.required_scope, str) or not self.required_scope:
            raise RuntimeContractError("required_scope must be non-empty")


@dataclass(frozen=True)
class AdmissionPermit:
    request_id: str
    principal: AuthenticatedPrincipal
    admitted_at_ns: int


@dataclass
class _TenantState:
    tokens: float
    updated_ns: int
    active_request_ids: set[str]


class TenantAdmissionController:
    """Atomic auth, scope, tenant, rate, and concurrency admission."""

    def __init__(
        self,
        *,
        authenticator: Authenticator,
        policies: Mapping[str, TenantPolicy],
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        if not callable(authenticator):
            raise RuntimeContractError("authenticator must be callable")
        if not policies:
            raise RuntimeContractError("tenant policies must be non-empty")
        self._authenticator = authenticator
        self._policies = dict(policies)
        if any(
            not isinstance(name, str)
            or not name
            or not isinstance(policy, TenantPolicy)
            for name, policy in self._policies.items()
        ):
            raise RuntimeContractError("tenant policy mapping is invalid")
        self._clock_ns = clock_ns
        now = clock_ns()
        self._states = {
            name: _TenantState(float(policy.burst), now, set())
            for name, policy in self._policies.items()
        }
        self._lock = threading.Lock()

    def admit(self, context: ServiceRequestContext) -> AdmissionPermit:
        principal = self._authenticator(context)
        if not isinstance(principal, AuthenticatedPrincipal):
            raise RuntimeContractError("authenticator returned an invalid principal")
        if (
            context.requested_tenant_id is not None
            and context.requested_tenant_id != principal.tenant_id
        ):
            raise TenantAccessError("credential cannot access the requested tenant")
        policy = self._policies.get(principal.tenant_id)
        if policy is None:
            raise TenantAccessError("tenant has no serving policy")
        if policy.required_scope not in principal.scopes:
            raise TenantAccessError("principal lacks the required serving scope")
        now = self._clock_ns()
        with self._lock:
            state = self._states[principal.tenant_id]
            elapsed = max(0, now - state.updated_ns) / 1_000_000_000
            state.tokens = min(
                float(policy.burst),
                state.tokens + elapsed * policy.requests_per_second,
            )
            state.updated_ns = now
            if context.request_id in state.active_request_ids:
                raise TenantAccessError("request_id is already active for tenant")
            if len(state.active_request_ids) >= policy.max_concurrent_requests:
                raise RateLimitError(
                    "tenant concurrent-request limit exceeded", retry_after_ms=1
                )
            if state.tokens < 1:
                wait = (1 - state.tokens) / policy.requests_per_second
                raise RateLimitError(
                    "tenant request rate exceeded",
                    retry_after_ms=max(1, math.ceil(wait * 1000)),
                )
            state.tokens -= 1
            state.active_request_ids.add(context.request_id)
        return AdmissionPermit(context.request_id, principal, now)

    def release(self, permit: AdmissionPermit) -> bool:
        if not isinstance(permit, AdmissionPermit):
            raise TypeError("permit must be AdmissionPermit")
        with self._lock:
            state = self._states.get(permit.principal.tenant_id)
            if state is None or permit.request_id not in state.active_request_ids:
                return False
            state.active_request_ids.remove(permit.request_id)
            return True

    def active_requests(self, tenant_id: str) -> int:
        with self._lock:
            try:
                return len(self._states[tenant_id].active_request_ids)
            except KeyError as exc:
                raise TenantAccessError("tenant has no serving policy") from exc
