"""FlashInfer adapter for ENGINETAILOR block tables and fixed paged-KV storage."""

from __future__ import annotations

import math

import torch

from .paged_attention import PagedDecodeConfig
from .paged_kv import BlockTable, PagedKVError, _positive_int


class FlashInferPagedDecode:
    """Single-request paged decode with explicit plan/run metadata binding."""

    def __init__(
        self,
        *,
        device: str | torch.device,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        max_pages: int,
        dtype: torch.dtype,
        workspace_bytes: int = 32 * 1024 * 1024,
        backend: str = "auto",
        use_cuda_graph: bool = True,
    ) -> None:
        self.num_qo_heads = _positive_int(num_qo_heads, "num_qo_heads")
        self.num_kv_heads = _positive_int(num_kv_heads, "num_kv_heads")
        self.head_dim = _positive_int(head_dim, "head_dim")
        self.page_size = _positive_int(page_size, "page_size")
        self.max_pages = _positive_int(max_pages, "max_pages")
        if not isinstance(dtype, torch.dtype):
            raise PagedKVError("FlashInfer dtype must be a torch dtype")
        workspace_bytes = _positive_int(workspace_bytes, "workspace_bytes")
        if self.num_qo_heads % self.num_kv_heads:
            raise PagedKVError("query heads must be divisible by KV heads")
        if not isinstance(backend, str) or not backend:
            raise PagedKVError("FlashInfer backend must be a non-empty string")
        if not isinstance(use_cuda_graph, bool):
            raise TypeError("use_cuda_graph must be a boolean")
        try:
            import flashinfer
        except ModuleNotFoundError as exc:
            raise PagedKVError(
                "FlashInfer paged attention was selected but flashinfer is unavailable"
            ) from exc
        self.workspace = torch.empty(
            workspace_bytes,
            dtype=torch.uint8,
            device=device,
        )
        self.indices = torch.full(
            (self.max_pages,),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.indptr = torch.tensor((0, 0), dtype=torch.int32, device=device)
        self.last_page_len = torch.zeros(1, dtype=torch.int32, device=device)
        self.wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            self.workspace,
            kv_layout="NHD",
            use_cuda_graph=use_cuda_graph,
            paged_kv_indptr_buffer=self.indptr if use_cuda_graph else None,
            paged_kv_indices_buffer=self.indices if use_cuda_graph else None,
            paged_kv_last_page_len_buffer=(
                self.last_page_len if use_cuda_graph else None
            ),
            backend=backend,
        )
        self.output = torch.empty(
            1,
            self.num_qo_heads,
            self.head_dim,
            dtype=dtype,
            device=device,
        )
        self._prepared = False

    def _validate_tensors(
        self,
        query: torch.Tensor,
        paged_kv: torch.Tensor,
    ) -> None:
        if (
            query.ndim != 3
            or tuple(query.shape[1:])
            != (
                self.num_qo_heads,
                self.head_dim,
            )
            or query.shape[0] != 1
        ):
            raise PagedKVError(
                "FlashInfer decode query must have shape [1, qo_heads, head_dim]"
            )
        if (
            paged_kv.ndim != 5
            or paged_kv.shape[1] != 2
            or tuple(paged_kv.shape[2:])
            != (self.page_size, self.num_kv_heads, self.head_dim)
        ):
            raise PagedKVError(
                "FlashInfer paged KV must have shape "
                "[pages, 2, page_size, kv_heads, head_dim]"
            )
        if query.device != paged_kv.device or query.dtype != paged_kv.dtype:
            raise PagedKVError("query and paged KV device/dtype must match")

    def prepare(
        self,
        table: BlockTable,
        *,
        scale: float | None = None,
    ) -> None:
        """Refresh metadata and plan outside a CUDA graph capture."""
        if not isinstance(table, BlockTable):
            raise TypeError("table must be a BlockTable")
        if table.length < 1 or not table.pages:
            raise PagedKVError("FlashInfer decode requires a non-empty block table")
        page_count = len(table.pages)
        if page_count > self.max_pages:
            raise PagedKVError("block table exceeds FlashInfer max_pages")
        selected_scale = self.head_dim**-0.5 if scale is None else scale
        if (
            isinstance(selected_scale, bool)
            or not isinstance(selected_scale, (int, float))
            or not math.isfinite(float(selected_scale))
            or selected_scale <= 0
        ):
            raise PagedKVError("attention scale must be finite and positive")
        self.indices.fill_(-1)
        self.indices[:page_count].copy_(
            torch.tensor(
                table.pages,
                dtype=torch.int32,
                device=self.indices.device,
            )
        )
        self.indptr[1] = page_count
        self.last_page_len[0] = (table.length - 1) % self.page_size + 1
        self.wrapper.plan(
            self.indptr,
            self.indices[:page_count],
            self.last_page_len,
            self.num_qo_heads,
            self.num_kv_heads,
            self.head_dim,
            self.page_size,
            pos_encoding_mode="NONE",
            q_data_type=self.output.dtype,
            kv_data_type=self.output.dtype,
            sm_scale=float(selected_scale),
            disable_split_kv=True,
        )
        self._prepared = True

    def run_prepared(
        self,
        query: torch.Tensor,
        paged_kv: torch.Tensor,
    ) -> torch.Tensor:
        """Launch only fixed-address work; this phase may be CUDA-captured."""
        if not self._prepared:
            raise PagedKVError("FlashInfer decode must be prepared before run")
        self._validate_tensors(query, paged_kv)
        if query.dtype != self.output.dtype:
            raise PagedKVError("query dtype differs from the configured backend dtype")
        return self.wrapper.run(query, paged_kv, out=self.output)

    def run(
        self,
        query: torch.Tensor,
        paged_kv: torch.Tensor,
        table: BlockTable,
        *,
        scale: float | None = None,
    ) -> torch.Tensor:
        self._validate_tensors(query, paged_kv)
        self.prepare(table, scale=scale)
        return self.run_prepared(query, paged_kv)


class FlashInferPagedDecodeBackend:
    """Registry adapter binding FlashInfer to the common paged-decode API."""

    name = "flashinfer"

    def __init__(self, config: PagedDecodeConfig) -> None:
        self.config = config
        self.decoder = FlashInferPagedDecode(
            device=config.device,
            num_qo_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            head_dim=config.head_dim,
            page_size=config.page_size,
            max_pages=config.max_pages,
            dtype=config.dtype,
        )

    def run(
        self,
        storage: object,
        layer: int,
        query: torch.Tensor,
        table: BlockTable,
        *,
        scale: float | None = None,
    ) -> torch.Tensor:
        data = getattr(storage, "data", None)
        if not isinstance(data, torch.Tensor):
            raise PagedKVError("FlashInfer backend requires Torch page storage")
        if (
            isinstance(layer, bool)
            or not isinstance(layer, int)
            or not 0 <= layer < data.shape[0]
        ):
            raise PagedKVError("FlashInfer layer is outside page storage")
        return self.decoder.run(query, data[layer], table, scale=scale)
