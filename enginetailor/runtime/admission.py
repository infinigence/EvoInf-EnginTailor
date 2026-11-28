"""Compatibility exports for the canonical service-control admission contracts."""

from .service_control import (
    AdmissionContext,
    AdmissionError,
    AdmissionGrant,
    AdmissionPipeline,
    AnonymousAuth,
    AuthAdapter,
    AuthenticationError,
    FixedWindowRateLimiter,
    Principal,
    RateLimitAdapter,
    RateLimitExceeded,
    StaticBearerAuth,
    TenantAccessError,
)

__all__ = [
    "AdmissionContext",
    "AdmissionError",
    "AdmissionGrant",
    "AdmissionPipeline",
    "AnonymousAuth",
    "AuthAdapter",
    "AuthenticationError",
    "FixedWindowRateLimiter",
    "Principal",
    "RateLimitAdapter",
    "RateLimitExceeded",
    "StaticBearerAuth",
    "TenantAccessError",
]
