"""Registered paged-decode backends behind one storage-neutral contract."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

from .paged_kv import BlockTable, PagedKVError, _positive_int


@dataclass(frozen=True)
class PagedDecodeConfig:
    device: str | torch.device
    dtype: torch.dtype
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    max_pages: int

    def __post_init__(self) -> None:
        if not isinstance(self.dtype, torch.dtype):
            raise PagedKVError("paged-decode dtype must be a torch dtype")
        for name in (
            "num_qo_heads",
            "num_kv_heads",
            "head_dim",
            "page_size",
            "max_pages",
        ):
            _positive_int(getattr(self, name), name)
        if self.num_qo_heads % self.num_kv_heads:
            raise PagedKVError("query heads must be divisible by KV heads")


@runtime_checkable
class PagedDecodeBackend(Protocol):
    name: str
    config: PagedDecodeConfig

    def run(
        self,
        storage: object,
        layer: int,
        query: torch.Tensor,
        table: BlockTable,
        *,
        scale: float | None = None,
    ) -> torch.Tensor: ...


PagedDecodeFactory = Callable[[PagedDecodeConfig], PagedDecodeBackend]
_BACKENDS: dict[str, PagedDecodeFactory] = {}


def register_paged_decode_backend(
    name: str,
    factory: PagedDecodeFactory,
) -> None:
    if not isinstance(name, str) or not name or name != name.strip():
        raise PagedKVError("paged-decode backend name must be canonical")
    if not callable(factory):
        raise PagedKVError("paged-decode backend factory must be callable")
    existing = _BACKENDS.get(name)
    if existing is not None and existing is not factory:
        raise PagedKVError(f"paged-decode backend is already registered: {name}")
    _BACKENDS[name] = factory


def known_paged_decode_backends() -> frozenset[str]:
    return frozenset(_BACKENDS)


def create_paged_decode_backend(
    name: str,
    config: PagedDecodeConfig,
) -> PagedDecodeBackend:
    if not isinstance(config, PagedDecodeConfig):
        raise TypeError("config must be a PagedDecodeConfig")
    try:
        factory = _BACKENDS[name]
    except KeyError as exc:
        choices = ", ".join(sorted(_BACKENDS)) or "<none>"
        raise PagedKVError(
            f"unknown paged-decode backend {name!r}; registered: {choices}"
        ) from exc
    backend = factory(config)
    if (
        not isinstance(backend, PagedDecodeBackend)
        or backend.name != name
        or backend.config != config
    ):
        raise PagedKVError(f"paged-decode backend {name!r} violates its contract")
    return backend


class ReferencePagedDecode:
    """Correctness-first online-softmax backend over physical pages."""

    name = "reference"

    def __init__(self, config: PagedDecodeConfig) -> None:
        self.config = config

    def run(
        self,
        storage: object,
        layer: int,
        query: torch.Tensor,
        table: BlockTable,
        *,
        scale: float | None = None,
    ) -> torch.Tensor:
        decode = getattr(storage, "decode_attention", None)
        if not callable(decode):
            raise PagedKVError("page storage lacks decode_attention()")
        return decode(layer, table, query, scale=scale)


def _flashinfer_factory(config: PagedDecodeConfig) -> PagedDecodeBackend:
    from .flashinfer_paged import FlashInferPagedDecodeBackend

    return FlashInferPagedDecodeBackend(config)


class CompatibilityPagedDecode(ReferencePagedDecode):
    """Registry alias for correctness-first paged attention."""

    name = "compatibility"

register_paged_decode_backend("compatibility", CompatibilityPagedDecode)
register_paged_decode_backend("reference", ReferencePagedDecode)
register_paged_decode_backend("flashinfer", _flashinfer_factory)


__all__ = [
    "CompatibilityPagedDecode",
    "PagedDecodeBackend",
    "PagedDecodeConfig",
    "ReferencePagedDecode",
    "create_paged_decode_backend",
    "known_paged_decode_backends",
    "register_paged_decode_backend",
]
