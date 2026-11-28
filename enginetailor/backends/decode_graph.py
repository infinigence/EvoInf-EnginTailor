"""One CUDA capture/replay mechanism, independent of any model or scheduler.

The caller owns cache capacity/layout, finite masked tails, weight and buffer
identity, stream ordering, and the authoritative sequence length. Capture never
commits a token; replay returns borrowed output and never advances a length.
The callback and its referenced storage must remain stable until close().
"""

from __future__ import annotations

from collections.abc import Callable

import torch


class DecodeGraph:
    def __init__(
        self,
        run_static: Callable[[], torch.Tensor],
        *,
        input_id: torch.Tensor,
        position: torch.Tensor,
        capacity: int,
        warmup: int = 3,
    ):
        if not callable(run_static):
            raise TypeError("run_static must be callable")
        for name, tensor in (("input_id", input_id), ("position", position)):
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != (1,)
                or tensor.dtype != torch.long
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    f"{name} must be a contiguous int64 tensor of shape [1]"
                )
        if input_id.device != position.device:
            raise ValueError("input_id and position must be on the same device")
        if input_id.data_ptr() == position.data_ptr():
            raise ValueError("input_id and position must not alias")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
            raise ValueError("warmup must be a nonnegative integer")
        self._run_static = run_static
        self.input_id = input_id
        self.position = position
        self.capacity = capacity
        self.warmup = warmup
        self.graph = None
        self.static_logits = None
        self._last_stream = None
        self._closed = False
        self._failed = False

    def _check_position(self, value):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("position must be a host integer")
        if not 0 <= value < self.capacity:
            raise ValueError(f"position {value} is outside capacity {self.capacity}")

    def _check_open(self):
        if self._closed:
            raise RuntimeError("decode graph is closed")
        if self._failed:
            raise RuntimeError("decode graph failed; discard its request state")

    def _copy_token(self, token):
        if isinstance(token, torch.Tensor):
            if (
                token.numel() != 1
                or token.dtype != torch.long
                or token.device != self.input_id.device
            ):
                raise ValueError("token must be one int64 value on the graph device")
            self.input_id.copy_(token.reshape_as(self.input_id))
        else:
            if isinstance(token, bool) or not isinstance(token, int):
                raise TypeError("token must be an integer or one int64 tensor")
            self.input_id[0] = token

    @torch.inference_mode()
    def capture(self, token, *, position: int, warmup_position: int | None = None):
        """Warm at an uncommitted scratch row, then capture without replaying.

        The caller guarantees that the warmup row is outside the committed
        prefix. No callback write may require moving/replacing its storage.
        The first output is valid only after an explicit replay.
        """
        self._check_open()
        self._check_position(position)
        scratch = self.capacity - 1 if warmup_position is None else warmup_position
        self._check_position(scratch)
        if scratch < position:
            raise ValueError("warmup row must not overwrite the committed prefix")
        if self.graph is not None:
            raise RuntimeError(
                "capture already exists; close it before replacing the binding"
            )
        if not self.input_id.is_cuda:
            raise RuntimeError("CUDA graph capture requires CUDA tensors")
        self._copy_token(token)
        try:
            with torch.cuda.device(self.input_id.device):
                stream = torch.cuda.current_stream(self.input_id.device)
                self._last_stream = stream
                # Enqueue both input copies before the side stream waits;
                # otherwise warmup can read a stale index and overwrite KV.
                self.position[0] = scratch
                warmup_stream = torch.cuda.Stream(device=self.input_id.device)
                warmup_stream.wait_stream(stream)
                with torch.cuda.stream(warmup_stream):
                    for _ in range(self.warmup):
                        self._run_static()
                stream.wait_stream(warmup_stream)
                self.position[0] = position
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = self._run_static()
                if not isinstance(output, torch.Tensor):
                    raise TypeError("static callback must return one tensor")
                self.static_logits = output
                self.graph = graph
        except BaseException:
            self._failed = True
            self.graph = None
            self.static_logits = None
            raise

    @torch.inference_mode()
    def replay(self, token, *, position: int):
        """Replay at caller-supplied position; the returned tensor is borrowed."""
        self._check_open()
        self._check_position(position)
        if self.graph is None:
            raise RuntimeError("capture must complete before replay")
        self._copy_token(token)
        self.position[0] = position
        try:
            self._last_stream = torch.cuda.current_stream(self.input_id.device)
            self.graph.replay()
        except BaseException:
            self._failed = True
            raise
        return self.static_logits

    def close(self):
        """Finish known in-flight work before releasing captured references.

        There is no implicit synchronization in capture/replay. Callers must
        serialize their own work and retain borrowed outputs they still use.
        """
        if self._closed:
            return
        try:
            if self._last_stream is not None:
                self._last_stream.synchronize()
        except BaseException:
            # Keep references alive while work may still be in flight. Calls
            # are invalidated, but close can be retried after the error clears.
            self._failed = True
            raise
        self._closed = True
        self.graph = None
        self.static_logits = None
        self._run_static = None
