"""Qwen fixed two-graph serving scenario.

Graph A is one B=1/T=64 fixed-envelope admit/prefill CUDA graph.  Graph B is
the existing B=16/K=256 context-scaled decode graph owned by
``BatchedGraphDecoder``.  This module never creates another decode graph and
never changes the generic G>=2 or contract-miss paths.
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

import torch


_TRUE_MODES = {"1", "auto"}
_VALID_MODES = {"0", *_TRUE_MODES}


def normalize_mode(value: str | None) -> str:
    """Normalize the public 0|1|auto selector; invalid values fail closed."""
    mode = str(value or "0").strip().lower()
    return mode if mode in _VALID_MODES else mode


class _QwenT64PrefillGraph:
    """Address-stable Graph A over decoder-owned serve KV.

    VERDICT (MERGED, task qwen3-4b-sm100-serve-two-graph-r2): the no-product-edit
    discriminator measured the full current singleton consumer at 37.555 ms
    weighted wall versus 3.430 ms for this T=64 replay, including real-last-
    logit gather and masked direct-to-slot KV materialization.  The valid
    opposite-order c16 retry measured OFF->ON 3101.704->4660.262 (+50.25%) and
    ON->OFF 4635.005->3055.413 (+51.70%), with +51.20% pooled, 98.4% gate
    agreement, and exact mode-0 rollback.  Default-auto is limited to the
    checked Qwen/BF16/c16/T64+K256 contract; every miss remains on the old path.
    """

    width = 64

    def __init__(self, model, decoder):
        self.model = model
        self.decoder = decoder
        self.attn = (
            decoder._batched_prefill_attn(self.width, 1, cache=True)
            if getattr(decoder, "graph_plan", None) is not None
            else None
        )
        dev = model.device
        self.static_ids = torch.zeros(1, self.width, dtype=torch.long, device=dev)
        self.static_length = torch.ones(1, dtype=torch.long, device=dev)
        self.static_slot = torch.zeros(1, dtype=torch.long, device=dev)
        self.positions = torch.arange(self.width, device=dev).view(
            1, self.width, 1, 1
        )
        self.tmp_k = [
            torch.zeros(
                1,
                self.width,
                model.n_kv,
                model.head_dim,
                device=dev,
                dtype=model.dtype,
            )
            for _ in range(model.n_layers)
        ]
        self.tmp_v = [torch.zeros_like(tensor) for tensor in self.tmp_k]
        self.graph = torch.cuda.CUDAGraph()
        self.logits: torch.Tensor
        self.first: torch.Tensor
        self.warmup_wall_ms = 0.0
        self.capture_wall_ms = 0.0
        self._capture()

    def _run(self) -> tuple[torch.Tensor, torch.Tensor]:
        # All capture-time decisions use fixed Python constants.  Dynamic facts
        # are only the three stable device inputs below.
        logits = self.model.forward_prefill_batched(
            self.static_ids,
            self.tmp_k,
            self.tmp_v,
            attn=self.attn,
            lengths=self.static_length,
        )
        valid = self.positions < self.static_length.view(1, 1, 1, 1)
        for layer in range(self.model.n_layers):
            dst_k = self.decoder.k_buf[layer][:, : self.width]
            dst_v = self.decoder.v_buf[layer][:, : self.width]
            old_k = dst_k.index_select(0, self.static_slot)
            old_v = dst_v.index_select(0, self.static_slot)
            dst_k.index_copy_(
                0,
                self.static_slot,
                torch.where(valid, self.tmp_k[layer], old_k),
            )
            dst_v.index_copy_(
                0,
                self.static_slot,
                torch.where(valid, self.tmp_v[layer], old_v),
            )
        return logits, logits.argmax(dim=-1)

    def _capture(self) -> None:
        self.static_ids.copy_(
            (torch.arange(self.width, device=self.model.device) % 32000).view(1, -1)
        )
        self.static_length.fill_(self.width - 2)
        self.static_slot.fill_(0)
        torch.cuda.synchronize()
        started = time.perf_counter()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._run()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self.warmup_wall_ms = (time.perf_counter() - started) * 1e3

        started = time.perf_counter()
        with torch.cuda.graph(self.graph):
            self.logits, self.first = self._run()
        torch.cuda.synchronize()
        self.capture_wall_ms = (time.perf_counter() - started) * 1e3

    def replay(self, slot: int, prompt_ids: torch.Tensor) -> tuple[int, int]:
        length = int(prompt_ids.numel())
        self.static_ids.zero_()
        self.static_ids[0, :length].copy_(prompt_ids.reshape(-1))
        self.static_length.fill_(length)
        self.static_slot.fill_(slot)
        self.graph.replay()
        return length, int(self.first.item())

    def storage(self) -> dict[str, Any]:
        return {
            "token_ptr": self.static_ids.data_ptr(),
            "length_ptr": self.static_length.data_ptr(),
            "slot_ptr": self.static_slot.data_ptr(),
            "logits_ptr": self.logits.data_ptr(),
            "first_ptr": self.first.data_ptr(),
            "tmp_k_ptrs": [tensor.data_ptr() for tensor in self.tmp_k],
            "tmp_v_ptrs": [tensor.data_ptr() for tensor in self.tmp_v],
        }


class QwenTwoGraphRuntime:
    """Fail-closed scenario dispatcher and health/counter owner."""

    graph_a_key = {"phase": "admit_prefill", "batch": 1, "token_bucket": 64}
    graph_b_key = {"phase": "decode", "batch": 16, "context_bucket": 256}

    def __init__(self, model, decoder, requested_mode: str):
        self.requested_mode = normalize_mode(requested_mode)
        self.effective_mode = "0"
        self.reason = "disabled"
        self.capture_count = 0
        self.replay_count = 0
        self.fallback_count = 0
        self.failure_count = 0
        self.contract_miss_count = 0
        self.observed_lengths: Counter[int] = Counter()
        self.observed_slots: Counter[int] = Counter()
        self._graph: _QwenT64PrefillGraph | None = None
        self._decoder = decoder

        if self.requested_mode not in _VALID_MODES:
            self.reason = f"unsupported_mode:{self.requested_mode}"
            return
        if self.requested_mode == "0":
            return
        missing = self._unsupported_reasons(model, decoder)
        if missing:
            self.reason = "unsupported_contract:" + ",".join(missing)
            return
        try:
            self._graph = _QwenT64PrefillGraph(model, decoder)
        except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
            self.failure_count += 1
            self.reason = f"capture_failure:{type(exc).__name__}:{exc}"
            self._graph = None
            return
        self.capture_count = 1
        self.effective_mode = "1"
        self.reason = "active"

    @staticmethod
    def _unsupported_reasons(model, decoder) -> list[str]:
        reasons = []
        if type(model).__name__ != "Qwen3":
            reasons.append("arch")
        if getattr(model, "dtype", None) != torch.bfloat16:
            reasons.append("dtype")
        if str(getattr(model, "device", "")).split(":")[0] != "cuda":
            reasons.append("device")
        if int(getattr(decoder, "B", -1)) != 16:
            reasons.append("capacity")
        if int(getattr(decoder, "max_len", -1)) != 2048:
            reasons.append("max_len")
        decode_keys = [
            int(width) for width, _graph in getattr(decoder, "attn_scale_graphs", [])
        ]
        if 256 not in decode_keys:
            reasons.append("graph_b_256")
        return reasons

    def try_prefill(
        self, slot: int, prompt_ids: torch.Tensor
    ) -> tuple[int, int] | None:
        length = int(prompt_ids.numel())
        slot = int(slot)
        self.observed_lengths[length] += 1
        self.observed_slots[slot] += 1
        graph = self._graph
        if (
            graph is None
            or not 1 <= length <= graph.width
            or not 0 <= slot < int(getattr(self._decoder, "B", 0))
            or prompt_ids.device != graph.static_ids.device
            or prompt_ids.dtype != torch.long
        ):
            self.fallback_count += 1
            if graph is not None:
                self.contract_miss_count += 1
            return None
        try:
            result = graph.replay(slot, prompt_ids)
        except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
            self.failure_count += 1
            self.fallback_count += 1
            self.effective_mode = "0"
            self.reason = f"replay_failure:{type(exc).__name__}:{exc}"
            self._graph = None
            return None
        self.replay_count += 1
        return result

    def health(self) -> dict[str, Any]:
        decode_keys = [
            int(width)
            for width, _graph in getattr(self._decoder, "attn_scale_graphs", [])
        ]
        graph = self._graph
        observed_slot_reuses = sum(
            max(0, count - 1) for count in self.observed_slots.values()
        )
        return {
            "requested_mode": self.requested_mode,
            "effective_mode": self.effective_mode,
            "reason": self.reason,
            "fast_scenario_graph_count": 2 if graph is not None else 1,
            "graph_a_key": self.graph_a_key if graph is not None else None,
            "graph_b_key": self.graph_b_key,
            "general_decode_fallback_keys": [
                key for key in decode_keys if key != 256
            ],
            "capture_count": self.capture_count,
            "replay_count": self.replay_count,
            "fallback_count": self.fallback_count,
            "failure_count": self.failure_count,
            "contract_miss_count": self.contract_miss_count,
            "contract": {
                "arch": "qwen3",
                "precision": "bf16",
                "capacity": 16,
                "max_len": 2048,
                "batch": 1,
                "token_bucket": 64,
                "context_bucket": 256,
                "append_only_padding": True,
                "real_last_logits": True,
                "masked_direct_to_slot_kv": True,
            },
            "observed": {
                "length_histogram": {
                    str(key): value
                    for key, value in sorted(self.observed_lengths.items())
                },
                "slot_histogram": {
                    str(key): value for key, value in sorted(self.observed_slots.items())
                },
                "slot_reuses": observed_slot_reuses,
            },
            "capture": (
                {
                    "warmup_wall_ms": graph.warmup_wall_ms,
                    "capture_wall_ms": graph.capture_wall_ms,
                    "storage": graph.storage(),
                }
                if graph is not None
                else None
            ),
        }
