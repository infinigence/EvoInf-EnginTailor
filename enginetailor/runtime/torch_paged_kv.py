"""Fixed-address Torch storage for the paged-KV ownership runtime."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from .paged_attention import PagedDecodeConfig, create_paged_decode_backend
from .paged_kv import BlockTable, PagedKVError, PagedKVRuntime, _positive_int


class TorchKVPageStorage:
    """One fixed tensor pool with ``[layer, page, K/V, token, head, dim]`` layout."""

    def __init__(
        self,
        *,
        n_layers: int,
        total_pages: int,
        page_size: int,
        n_kv_heads: int,
        head_dim: int,
        device: str | torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.n_layers = _positive_int(n_layers, "n_layers")
        self.total_pages = _positive_int(total_pages, "total_pages")
        self.page_size = _positive_int(page_size, "page_size")
        self.n_kv_heads = _positive_int(n_kv_heads, "n_kv_heads")
        self.head_dim = _positive_int(head_dim, "head_dim")
        if not isinstance(dtype, torch.dtype):
            raise TypeError("dtype must be a torch dtype")
        self.data = torch.empty(
            self.n_layers,
            self.total_pages,
            2,
            self.page_size,
            self.n_kv_heads,
            self.head_dim,
            device=device,
            dtype=dtype,
        )

    def _page(self, page_id: Any) -> int:
        if (
            isinstance(page_id, bool)
            or not isinstance(page_id, int)
            or not 0 <= page_id < self.total_pages
        ):
            raise PagedKVError(f"invalid storage page id: {page_id!r}")
        return page_id

    def _layer(self, layer: Any) -> int:
        if (
            isinstance(layer, bool)
            or not isinstance(layer, int)
            or not 0 <= layer < self.n_layers
        ):
            raise PagedKVError(f"invalid layer: {layer!r}")
        return layer

    def prepare_page(self, page_id: int) -> None:
        """Clear a recycled page before assigning it to another request."""
        self.data[:, self._page(page_id)].zero_()

    def copy_page(self, source: int, target: int, valid_tokens: int) -> None:
        source = self._page(source)
        target = self._page(target)
        if (
            isinstance(valid_tokens, bool)
            or not isinstance(valid_tokens, int)
            or not 0 <= valid_tokens <= self.page_size
        ):
            raise PagedKVError("valid_tokens is outside the page")
        if valid_tokens:
            self.data[:, target, :, :valid_tokens].copy_(
                self.data[:, source, :, :valid_tokens]
            )

    def write(
        self,
        layer: int,
        table: BlockTable,
        token_start: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        layer = self._layer(layer)
        token_count = self.validate_kv(key, value)
        if not isinstance(table, BlockTable) or table.pool.page_size != self.page_size:
            raise PagedKVError("block table does not match page storage")
        if (
            isinstance(token_start, bool)
            or not isinstance(token_start, int)
            or token_start < 0
            or token_start + token_count > table.length
        ):
            raise PagedKVError("write range is outside the block table")
        consumed = 0
        while consumed < token_count:
            logical = token_start + consumed
            page_id, offset = table.physical_location(logical)
            take = min(token_count - consumed, self.page_size - offset)
            self.data[layer, page_id, 0, offset : offset + take].copy_(
                key[consumed : consumed + take]
            )
            self.data[layer, page_id, 1, offset : offset + take].copy_(
                value[consumed : consumed + take]
            )
            consumed += take

    def validate_kv(self, key: torch.Tensor, value: torch.Tensor) -> int:
        if not isinstance(key, torch.Tensor) or not isinstance(value, torch.Tensor):
            raise PagedKVError("key/value must be torch tensors")
        if key.shape != value.shape or key.ndim != 3:
            raise PagedKVError("key/value must share [tokens, heads, dim] shape")
        expected_tail = (self.n_kv_heads, self.head_dim)
        if tuple(key.shape[1:]) != expected_tail:
            raise PagedKVError(
                f"key/value tail {tuple(key.shape[1:])} != {expected_tail}"
            )
        if key.device != self.data.device or value.device != self.data.device:
            raise PagedKVError("key/value device differs from page storage")
        if key.dtype != self.data.dtype or value.dtype != self.data.dtype:
            raise PagedKVError("key/value dtype differs from page storage")
        return int(key.shape[0])

    def read(
        self,
        layer: int,
        table: BlockTable,
        *,
        length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialize contiguous K/V for compatibility and conformance gates."""
        layer = self._layer(layer)
        selected = table.length if length is None else length
        if (
            isinstance(selected, bool)
            or not isinstance(selected, int)
            or not 0 <= selected <= table.length
        ):
            raise PagedKVError("read length is outside the block table")
        if selected == 0:
            shape = (0, self.n_kv_heads, self.head_dim)
            empty = torch.empty(shape, device=self.data.device, dtype=self.data.dtype)
            return empty, empty.clone()
        keys = []
        values = []
        remaining = selected
        for page_id in table.pages:
            take = min(remaining, self.page_size)
            keys.append(self.data[layer, page_id, 0, :take])
            values.append(self.data[layer, page_id, 1, :take])
            remaining -= take
            if not remaining:
                break
        return torch.cat(keys), torch.cat(values)

    def materialize_block_table(
        self,
        table: BlockTable,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Update a preallocated int32 page table without changing its address."""
        if (
            output.device != self.data.device
            or output.dtype != torch.int32
            or output.ndim != 1
            or output.numel() < len(table.pages)
        ):
            raise PagedKVError(
                "block-table output must be a matching 1D int32 device tensor"
            )
        output.fill_(-1)
        if table.pages:
            output[: len(table.pages)].copy_(
                torch.tensor(
                    table.pages,
                    device=output.device,
                    dtype=torch.int32,
                )
            )
        return output

    def decode_attention(
        self,
        layer: int,
        table: BlockTable,
        query: torch.Tensor,
        *,
        scale: float | None = None,
    ) -> torch.Tensor:
        """Reference GQA decode attention that consumes physical pages directly.

        The implementation uses an online softmax across pages, so it never
        materializes contiguous K/V. Optimized paged-attention plugins must
        conform to this result for the same block table.
        """
        layer = self._layer(layer)
        if table.length < 1:
            raise PagedKVError("decode attention requires at least one KV token")
        had_time_axis = query.ndim == 3
        if had_time_axis:
            if query.shape[0] != 1:
                raise PagedKVError("decode query must contain exactly one token")
            query = query[0]
        if query.ndim != 2 or query.shape[1] != self.head_dim:
            raise PagedKVError("decode query must have shape [heads, head_dim]")
        query_heads = int(query.shape[0])
        if query_heads % self.n_kv_heads:
            raise PagedKVError("query heads must be divisible by KV heads")
        if query.device != self.data.device or query.dtype != self.data.dtype:
            raise PagedKVError("query device/dtype differs from page storage")
        selected_scale = self.head_dim**-0.5 if scale is None else scale
        if (
            isinstance(selected_scale, bool)
            or not isinstance(selected_scale, (int, float))
            or not math.isfinite(float(selected_scale))
            or selected_scale <= 0
        ):
            raise PagedKVError("attention scale must be finite and positive")

        query_f = query.float()
        running_max = torch.full(
            (query_heads,),
            -torch.inf,
            device=query.device,
            dtype=torch.float32,
        )
        denominator = torch.zeros_like(running_max)
        accumulator = torch.zeros(
            query_heads,
            self.head_dim,
            device=query.device,
            dtype=torch.float32,
        )
        remaining = table.length
        repetitions = query_heads // self.n_kv_heads
        for page_id in table.pages:
            take = min(remaining, self.page_size)
            key = self.data[layer, page_id, 0, :take].float()
            value = self.data[layer, page_id, 1, :take].float()
            if repetitions != 1:
                key = key.repeat_interleave(repetitions, dim=1)
                value = value.repeat_interleave(repetitions, dim=1)
            scores = torch.einsum("hd,thd->ht", query_f, key)
            scores.mul_(float(selected_scale))
            block_max = scores.amax(dim=1)
            next_max = torch.maximum(running_max, block_max)
            old_weight = torch.exp(running_max - next_max)
            probabilities = torch.exp(scores - next_max[:, None])
            accumulator.mul_(old_weight[:, None]).add_(
                torch.einsum("ht,thd->hd", probabilities, value)
            )
            denominator.mul_(old_weight).add_(probabilities.sum(dim=1))
            running_max = next_max
            remaining -= take
            if not remaining:
                break
        output = (accumulator / denominator[:, None]).to(query.dtype)
        return output.unsqueeze(0) if had_time_axis else output


class TorchPagedKVRuntime(PagedKVRuntime):
    """Paged ownership runtime backed by a fixed-address Torch K/V tensor."""

    def __init__(self, **storage_options: Any) -> None:
        storage = TorchKVPageStorage(**storage_options)
        super().__init__(
            storage.total_pages,
            storage.page_size,
            copy_page=storage.copy_page,
            prepare_page=storage.prepare_page,
        )
        self.storage = storage


@dataclass(frozen=True)
class PagedDecodeKVView:
    """A one-layer page view consumed directly by candidate decode attention."""

    owner: TorchPagedKVStorage
    layer: int
    block_table: BlockTable

    def decode_attention(
        self,
        query: torch.Tensor,
        *,
        scale: float,
    ) -> torch.Tensor:
        return self.owner.decode_attention(
            self.layer,
            self.block_table,
            query,
            scale=scale,
        )


class TorchPagedKVCache:
    """Layer-by-layer append adapter matching the existing ``KVCache`` rhythm."""

    def __init__(
        self,
        owner: TorchPagedKVStorage,
        block_table: BlockTable,
    ) -> None:
        self.owner = owner
        self.block_table = block_table
        self.len = block_table.length
        self._pending_start: int | None = None
        self._pending_tokens = 0
        self._written_layers: set[int] = set()
        self._closed = False

    def _require_open(self) -> None:
        if self._closed:
            raise PagedKVError("paged KV cache is closed")

    def append(
        self,
        layer: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor | PagedDecodeKVView, torch.Tensor | PagedDecodeKVView]:
        self._require_open()
        self.owner.pages._layer(layer)
        token_count = self.owner.pages.validate_kv(key, value)
        if self._pending_start is None:
            mutation = self.owner.runtime.append(
                self.block_table.request_id,
                token_count,
            )
            self._pending_start = mutation.old_length
            self._pending_tokens = token_count
        elif token_count != self._pending_tokens:
            raise PagedKVError("all layers must append the same token count")
        if layer in self._written_layers:
            raise PagedKVError(f"layer {layer} was appended twice before advance")
        self.owner.pages.write(
            layer,
            self.block_table,
            self._pending_start,
            key,
            value,
        )
        self._written_layers.add(layer)
        if (
            self.owner.direct_decode or self.owner.decode_backend is not None
        ) and token_count == 1:
            view = PagedDecodeKVView(
                self.owner,
                layer,
                self.block_table,
            )
            return view, view
        return self.materialize(layer)

    def advance(self, token_count: int) -> None:
        self._require_open()
        if self._pending_start is None or token_count != self._pending_tokens:
            raise PagedKVError("advance does not match the pending append")
        expected_layers = set(range(self.owner.pages.n_layers))
        if self._written_layers != expected_layers:
            missing = sorted(expected_layers - self._written_layers)
            raise PagedKVError(f"advance before all layers were written: {missing}")
        self.len = self.block_table.length
        self._pending_start = None
        self._pending_tokens = 0
        self._written_layers.clear()

    def materialize(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        self._require_open()
        selected = (
            self.block_table.length if self._pending_start is not None else self.len
        )
        return self.owner.pages.read(layer, self.block_table, length=selected)

    def fork(self, request_id: str) -> TorchPagedKVCache:
        self._require_open()
        if self._pending_start is not None:
            raise PagedKVError("cannot fork while a layer append is pending")
        child = self.owner.runtime.fork(self.block_table.request_id, request_id)
        return TorchPagedKVCache(self.owner, child)

    def close(self) -> None:
        if self._closed:
            return
        self.owner.runtime.release(self.block_table.request_id)
        self._closed = True


class TorchPagedKVStorage:
    """Own fixed device pages and create KVCache-style per-request adapters."""

    def __init__(
        self,
        *,
        n_layers: int,
        capacity_pages: int,
        page_size: int,
        n_kv_heads: int,
        head_dim: int,
        device: str | torch.device,
        dtype: torch.dtype,
        direct_decode: bool = False,
    ) -> None:
        if not isinstance(direct_decode, bool):
            raise TypeError("direct_decode must be a boolean")
        self.direct_decode = direct_decode
        self.pages = TorchKVPageStorage(
            n_layers=n_layers,
            total_pages=capacity_pages,
            page_size=page_size,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            device=device,
            dtype=dtype,
        )
        self.runtime = PagedKVRuntime(
            capacity_pages,
            page_size,
            copy_page=self.pages.copy_page,
            prepare_page=self.pages.prepare_page,
        )
        self.pool = self.runtime.pool
        self.decode_backend = None

    def bind_decode_backend(
        self,
        name: str,
        *,
        num_qo_heads: int,
        max_pages: int,
    ) -> None:
        self.decode_backend = create_paged_decode_backend(
            name,
            PagedDecodeConfig(
                device=self.pages.data.device,
                dtype=self.pages.data.dtype,
                num_qo_heads=num_qo_heads,
                num_kv_heads=self.pages.n_kv_heads,
                head_dim=self.pages.head_dim,
                page_size=self.pages.page_size,
                max_pages=max_pages,
            ),
        )

    def decode_attention(
        self,
        layer: int,
        table: BlockTable,
        query: torch.Tensor,
        *,
        scale: float | None = None,
    ) -> torch.Tensor:
        if not isinstance(table, BlockTable) or table.pool is not self.pool:
            raise PagedKVError("block table belongs to another page storage")
        if self.decode_backend is None:
            return self.pages.decode_attention(layer, table, query, scale=scale)
        config = self.decode_backend.config
        expected = (1, config.num_qo_heads, config.head_dim)
        if not isinstance(query, torch.Tensor) or tuple(query.shape) != expected:
            raise PagedKVError(
                f"paged-decode query shape must be {expected}, got "
                f"{getattr(query, 'shape', None)}"
            )
        if (
            query.device != self.pages.data.device
            or query.dtype != self.pages.data.dtype
        ):
            raise PagedKVError("paged-decode query device/dtype differs from storage")
        output = self.decode_backend.run(
            self.pages,
            layer,
            query,
            table,
            scale=scale,
        )
        if not isinstance(output, torch.Tensor):
            raise PagedKVError("paged-decode backend returned a non-tensor result")
        if (
            tuple(output.shape) != expected
            or output.device != query.device
            or output.dtype != query.dtype
        ):
            raise PagedKVError(
                "paged-decode backend returned an incompatible shape/device/dtype"
            )
        return output

    def new_cache(
        self,
        request_id: str,
        *,
        prefix_tokens: tuple[int, ...] | None = None,
    ) -> TorchPagedKVCache:
        return TorchPagedKVCache(
            self,
            self.runtime.create(request_id, prefix_tokens=prefix_tokens),
        )

    def cache_prefix(
        self,
        cache: TorchPagedKVCache,
        tokens: tuple[int, ...],
    ) -> None:
        if cache.owner is not self or cache._pending_start is not None:
            raise PagedKVError("cache is not ready for prefix publication")
        self.runtime.cache_prefix(cache.block_table.request_id, tokens)

    def close(self) -> None:
        self.runtime.close()
