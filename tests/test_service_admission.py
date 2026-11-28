from __future__ import annotations

import pytest

from enginetailor.runtime import (
    AuthenticatedPrincipal,
    AuthenticationError,
    RateLimitError,
    ServiceRequestContext,
    StaticTokenAuthenticator,
    TenantAccessError,
    TenantAdmissionController,
    TenantPolicy,
)


def test_auth_tenant_rate_and_concurrency_pipeline() -> None:
    now = [1_000_000_000]
    principal = AuthenticatedPrincipal(
        "service-a",
        "tenant-a",
        frozenset({"inference.generate"}),
    )
    controller = TenantAdmissionController(
        authenticator=StaticTokenAuthenticator({"secret-a": principal}),
        policies={"tenant-a": TenantPolicy(1, 2, 1)},
        clock_ns=lambda: now[0],
    )

    with pytest.raises(AuthenticationError):
        controller.admit(ServiceRequestContext("missing"))
    with pytest.raises(TenantAccessError):
        controller.admit(ServiceRequestContext("wrong", "secret-a", "tenant-b"))

    first = controller.admit(ServiceRequestContext("first", "secret-a"))
    with pytest.raises(RateLimitError, match="concurrent"):
        controller.admit(ServiceRequestContext("second", "secret-a"))
    assert controller.release(first)
    assert not controller.release(first)

    with pytest.raises(RateLimitError, match="rate") as limited:
        controller.admit(ServiceRequestContext("third", "secret-a"))
    assert limited.value.retry_after_ms == 500
    now[0] += 500_000_000
    assert controller.release(
        controller.admit(ServiceRequestContext("third", "Bearer secret-a"))
    )


def test_admission_requires_scope_and_known_policy() -> None:
    auth = StaticTokenAuthenticator(
        {
            "no-scope": AuthenticatedPrincipal("subject", "tenant-a"),
            "unknown": AuthenticatedPrincipal(
                "subject",
                "tenant-b",
                frozenset({"inference.generate"}),
            ),
        }
    )
    controller = TenantAdmissionController(
        authenticator=auth,
        policies={"tenant-a": TenantPolicy(1, 1, 1)},
    )
    with pytest.raises(TenantAccessError, match="scope"):
        controller.admit(ServiceRequestContext("scope", "no-scope"))
    with pytest.raises(TenantAccessError, match="no serving policy"):
        controller.admit(ServiceRequestContext("unknown", "unknown"))
