"""Public engine-provider boundary for target-driven external executors."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..engine_plan import ExecutionPlan, ParallelExecutionPlan
from .contracts import RuntimeContractError

ENGINE_PROVIDER_API = "enginetailor.engine-provider/1.0"


@runtime_checkable
class EngineProviderPlugin(Protocol):
    """Construct one plan-bound executable, potentially across several ranks."""

    name: str
    api_version: str

    def supports(self, plan: ExecutionPlan) -> bool: ...

    def create(self, plan: ExecutionPlan, model_dir: str) -> Any: ...


def validate_engine_provider(
    provider: EngineProviderPlugin,
    *,
    expected_name: str | None = None,
) -> None:
    if not isinstance(provider, EngineProviderPlugin):
        raise RuntimeContractError(
            "engine provider does not implement EngineProviderPlugin"
        )
    if (
        not isinstance(provider.name, str)
        or not provider.name
        or provider.name != provider.name.strip()
    ):
        raise RuntimeContractError("engine provider name is not canonical")
    if expected_name is not None and provider.name != expected_name:
        raise RuntimeContractError("engine provider registry key differs from plugin")
    if provider.name == "local":
        raise RuntimeContractError("the local engine provider name is reserved")
    if provider.api_version != ENGINE_PROVIDER_API:
        raise RuntimeContractError(
            f"unsupported engine provider API: {provider.api_version!r}"
        )


def require_engine_provider_support(
    provider: EngineProviderPlugin,
    plan: ExecutionPlan,
) -> None:
    validate_engine_provider(provider, expected_name=plan.parallel.provider)
    supported = provider.supports(plan)
    if not isinstance(supported, bool):
        raise RuntimeContractError("engine provider supports() must return boolean")
    if not supported:
        parallel: ParallelExecutionPlan = plan.parallel
        raise RuntimeContractError(
            "engine provider does not support the requested execution cell: "
            f"provider={parallel.provider}, world_size={parallel.world_size}, "
            f"tensor_parallel_size={parallel.tensor_parallel_size}, "
            f"collective_backend={parallel.collective_backend}"
        )


__all__ = [
    "ENGINE_PROVIDER_API",
    "EngineProviderPlugin",
    "require_engine_provider_support",
    "validate_engine_provider",
]
