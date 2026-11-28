"""Per-request MLX cache and lazy execution ownership.

A session owns one cache; its caller chooses raw logits or synchronized top-1.
This module imports no optional framework at import time.
"""
from __future__ import annotations

import time
from typing import Any, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from .runner import MlxRunner


class MlxSession:
    """One independent B=1 cache with raw-logit and synchronized top-1 APIs."""

    def __init__(self, runner: MlxRunner):
        self.runner = runner
        self.mx = runner.mx
        self.cache = runner._make_prompt_cache(runner.model)
        self.tokens_seen = 0

    def _cache_state(self) -> list[Any]:
        return [entry.state for entry in self.cache]

    def _call(self, token_ids: Sequence[int]):
        if not token_ids:
            raise ValueError("token_ids must not be empty")
        x = self.mx.array([[int(x) for x in token_ids]], dtype=self.mx.uint32)
        logits = self.runner.model(x, cache=self.cache)
        self.tokens_seen += len(token_ids)
        return logits[0, -1, :]

    def append_logits(self, token_ids: Sequence[int], chunk_size: int = 512):
        """Append tokens and return lazy raw logits for the final token.

        All preceding tokens are evaluated cache-only in chunks, matching the
        public ``mlx-lm.generate_step`` low-memory prefill pattern.  The caller
        chooses whether to evaluate the returned raw logits or only its top-1.
        """

        ids = [int(x) for x in token_ids]
        if not ids:
            raise ValueError("token_ids must not be empty")
        pos = 0
        while len(ids) - pos > 1:
            n = min(chunk_size, len(ids) - pos - 1)
            self._call(ids[pos : pos + n])
            self.mx.eval(self._cache_state())
            self.mx.synchronize()
            self.mx.clear_cache()
            pos += n
        return self._call(ids[pos:])

    def prefill_logits(self, token_ids: Sequence[int], chunk_size: int = 512):
        if self.tokens_seen:
            raise RuntimeError("prefill_logits requires a fresh session")
        return self.append_logits(token_ids, chunk_size=chunk_size)

    def decode_logits(self, token_id: int):
        if not self.tokens_seen:
            raise RuntimeError("decode_logits requires prefill first")
        return self._call([int(token_id)])

    def materialize_logits(self, logits: Any):
        self.mx.eval(logits, self._cache_state())
        self.mx.synchronize()
        return logits

    def top1(self, logits: Any, *, corrupt: bool = False) -> int:
        pred = self.mx.argmax(logits, axis=-1)
        if corrupt:
            pred = (pred + 1) % int(logits.shape[-1])
        # mx.synchronize alone does not force a lazy graph.  mx.eval triggers
        # both logits and mutated cache state; the explicit synchronize makes
        # the timing contract visible rather than relying on .item() implicitly.
        self.mx.eval(pred, self._cache_state())
        self.mx.synchronize()
        return int(pred.item())

    def prefill_top1(self, token_ids: Sequence[int], *, corrupt: bool = False) -> int:
        return self.top1(self.prefill_logits(token_ids), corrupt=corrupt)

    def append_top1(self, token_ids: Sequence[int], *, corrupt: bool = False) -> int:
        return self.top1(self.append_logits(token_ids), corrupt=corrupt)

    def decode_top1(self, token_id: int, *, corrupt: bool = False) -> int:
        return self.top1(self.decode_logits(token_id), corrupt=corrupt)

    def profile_decode_top1(self, token_id: int) -> tuple[int, dict[str, float]]:
        """Barriered diagnostic decomposition; not the production benchmark."""

        t0 = time.perf_counter()
        logits = self.decode_logits(token_id)
        t1 = time.perf_counter()
        pred = self.mx.argmax(logits, axis=-1)
        t2 = time.perf_counter()
        self.mx.async_eval(pred, self._cache_state())
        t3 = time.perf_counter()
        self.mx.synchronize()
        t4 = time.perf_counter()
        value = int(pred.item())
        t5 = time.perf_counter()
        return value, {
            "lazy_graph_build_ms": (t1 - t0) * 1e3,
            "argmax_graph_build_ms": (t2 - t1) * 1e3,
            "async_schedule_ms": (t3 - t2) * 1e3,
            "sync_wait_ms": (t4 - t3) * 1e3,
            "scalar_control_ms": (t5 - t4) * 1e3,
            "total_ms": (t5 - t0) * 1e3,
        }
