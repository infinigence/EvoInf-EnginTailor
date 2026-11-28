"""Lazy, observation-only routing replay overlay for pinned SGLang.

The production ``flashinfer_trtllm`` MoE path performs expert selection inside
the fused FlashInfer kernel.  FlashInfer can write those exact selected expert
IDs through ``routing_replay_out`` without changing the routing algorithm.  A
small sitecustomize shim installs this module before SGLang starts; imports are
patched lazily so tokenizer and control-plane processes do not eagerly import
Torch, SGLang, or FlashInfer.

This overlay is intentionally inactive unless ``ENGINETAILOR_SGLANG_ROUTING_REPLAY``
is exactly ``1``.  It does not patch the pinned provider checkout or wheel.
"""

from __future__ import annotations

import contextvars
import importlib.abc
import importlib.machinery
import os
import sys
from types import ModuleType
from typing import Any

_ENABLED = os.environ.get("ENGINETAILOR_SGLANG_ROUTING_REPLAY") == "1"
_CURRENT_LAYER: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "enginetailor_sglang_routing_replay_layer", default=None
)
_PATCHED: set[str] = set()

_FP8_MODULE = "sglang.srt.layers.quantization.fp8"
_RUNNER_MODULE = "sglang.srt.layers.moe.moe_runner.runner"
_FLASHINFER_MODULE = "flashinfer.fused_moe"
_TARGETS = frozenset({_FP8_MODULE, _RUNNER_MODULE, _FLASHINFER_MODULE})


def _patch_fp8(module: ModuleType) -> None:
    cls = module.Fp8MoEMethod
    original = cls.create_moe_runner
    if getattr(original, "_enginetailor_routing_replay_patch", False):
        return

    def create_moe_runner(self: Any, layer: Any, moe_runner_config: Any) -> Any:
        result = original(self, layer, moe_runner_config)
        runner = getattr(self, "runner", None)
        layer_id = getattr(layer, "layer_id", None)
        if runner is not None and isinstance(layer_id, int) and not isinstance(
            layer_id, bool
        ):
            runner._enginetailor_routing_replay_layer_id = layer_id
        return result

    create_moe_runner._enginetailor_routing_replay_patch = True  # type: ignore[attr-defined]
    cls.create_moe_runner = create_moe_runner


def _patch_runner(module: ModuleType) -> None:
    cls = module.MoeRunner
    original = cls.run
    if getattr(original, "_enginetailor_routing_replay_patch", False):
        return

    def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        layer_id = getattr(self, "_enginetailor_routing_replay_layer_id", None)
        if layer_id is None:
            return original(self, *args, **kwargs)
        token = _CURRENT_LAYER.set(layer_id)
        try:
            return original(self, *args, **kwargs)
        finally:
            _CURRENT_LAYER.reset(token)

    run._enginetailor_routing_replay_patch = True  # type: ignore[attr-defined]
    cls.run = run


def _patch_flashinfer(module: ModuleType) -> None:
    original = module.trtllm_fp8_block_scale_moe
    if getattr(original, "_enginetailor_routing_replay_patch", False):
        return

    def trtllm_fp8_block_scale_moe(*args: Any, **kwargs: Any) -> Any:
        layer_id = _CURRENT_LAYER.get()
        if layer_id is None or kwargs.get("routing_replay_out") is not None:
            return original(*args, **kwargs)

        from sglang.srt.state_capturer.routed_experts import (
            get_global_experts_capturer,
        )

        capturer = get_global_experts_capturer()
        if capturer is None:
            return original(*args, **kwargs)

        import torch

        hidden_states = kwargs.get("hidden_states")
        top_k = kwargs.get("top_k")
        if hidden_states is None or not isinstance(top_k, int) or isinstance(top_k, bool):
            raise RuntimeError("EngineTailor routing replay cannot bind hidden_states/top_k")
        if layer_id < 0 or layer_id >= capturer.num_layers:
            raise RuntimeError(
                f"EngineTailor routing replay layer {layer_id} is outside capturer bounds"
            )
        if top_k != capturer.topk_size:
            raise RuntimeError(
                f"EngineTailor routing replay top_k={top_k} differs from capturer "
                f"topk_size={capturer.topk_size}"
            )

        replay = torch.empty(
            (hidden_states.shape[0], top_k),
            dtype=torch.int16,
            device=hidden_states.device,
        )
        observed_kwargs = dict(kwargs)
        observed_kwargs["routing_replay_out"] = replay
        result = original(*args, **observed_kwargs)
        # FlashInfer writes replay in the same fused production call.  The
        # capturer copy is enqueued after that call on the same CUDA stream and
        # casts int16 IDs into SGLang's existing int32 response buffer.
        capturer.capture(layer_id, replay)
        return result

    trtllm_fp8_block_scale_moe._enginetailor_routing_replay_patch = True  # type: ignore[attr-defined]
    trtllm_fp8_block_scale_moe._enginetailor_routing_replay_original = original  # type: ignore[attr-defined]
    module.trtllm_fp8_block_scale_moe = trtllm_fp8_block_scale_moe


def _patch_module(fullname: str, module: ModuleType) -> None:
    if fullname in _PATCHED:
        return
    if fullname == _FP8_MODULE:
        _patch_fp8(module)
    elif fullname == _RUNNER_MODULE:
        _patch_runner(module)
    elif fullname == _FLASHINFER_MODULE:
        _patch_flashinfer(module)
    else:  # pragma: no cover - guarded by the finder target set
        return
    _PATCHED.add(fullname)


class _PatchLoader(importlib.abc.Loader):
    def __init__(self, fullname: str, wrapped: importlib.abc.Loader):
        self.fullname = fullname
        self.wrapped = wrapped

    def create_module(self, spec: Any) -> ModuleType | None:
        create = getattr(self.wrapped, "create_module", None)
        return None if create is None else create(spec)

    def exec_module(self, module: ModuleType) -> None:
        self.wrapped.exec_module(module)  # type: ignore[attr-defined]
        _patch_module(self.fullname, module)


class _PatchFinder(importlib.abc.MetaPathFinder):
    def find_spec(
        self, fullname: str, path: Any = None, target: ModuleType | None = None
    ) -> Any:
        if fullname not in _TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None or isinstance(spec.loader, _PatchLoader):
            return spec
        spec.loader = _PatchLoader(fullname, spec.loader)
        return spec


def install() -> None:
    """Install the lazy import patches exactly once in this process."""

    if not _ENABLED:
        return
    for fullname in _TARGETS:
        module = sys.modules.get(fullname)
        if module is not None:
            _patch_module(fullname, module)
    if not any(isinstance(finder, _PatchFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _PatchFinder())

