from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class _VariantSpec:
    name: str
    verdict: str
    description: str
    device: str = "gcu"


_VARIANT_PUBLIC = _VariantSpec(
    name="public",
    verdict="accepted",
    description="torch_gcu public backend, device='gcu', no candidate patching",
)

_VARIANT_TOPS_MALLOC = _VariantSpec(
    name="tops-malloc-async",
    verdict="prospective",
    description="public backend with PYTORCH_GCU_ALLOC_CONF=backend:topsMallocAsync",
)

REGISTRY: dict[str, _VariantSpec] = {
    spec.name: spec
    for spec in (_VARIANT_PUBLIC, _VARIANT_TOPS_MALLOC)
}

DEFAULT_GCU_VARIANT = "public"


def resolve_variant(name: str) -> _VariantSpec:
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown gcu variant {name!r}; available: {sorted(REGISTRY)}") from None


def accepted_names() -> tuple[str, ...]:
    return tuple(sorted(name for name, spec in REGISTRY.items() if spec.verdict == "accepted"))
