"""Fixed Qwen3-0.6B BF16 runner with owned caches and private compiled blocks.

Model loading, parameter census, session ownership and class restoration derive
from the qualified MLX runner at 4074f5f8d87d813bb56a61de6cd4e2f55eab9f07.
The two selections are the accepted engine and its required public reference.
"""
from __future__ import annotations

import os
import time
from collections import Counter
from typing import Any, Callable

from ..contracts import DEFAULT_MODEL, DEFAULT_REVISION, Snapshot
from .runtime import MlxSession
from .prefill_schedule import LazyPrefillSession
from . import kernels

DEFAULT_MLX_VARIANT = "fusion"
SUPPORTED_VARIANTS = ("fusion", "public")


def mlx_parameter_dtype_summary(model: Any) -> dict[str, int]:
    """Return loaded MLX parameter dtype counts for provenance checks."""

    from mlx.utils import tree_flatten

    counts: Counter[str] = Counter()
    for _name, value in tree_flatten(model.parameters()):
        dtype = getattr(value, "dtype", None)
        if dtype is not None:
            counts[str(dtype).rsplit(".", 1)[-1].lower()] += 1
    if not counts:
        raise ValueError("MLX model exposed no typed parameters")
    return dict(sorted(counts.items()))

class MlxRunner:
    """One pinned BF16 model; each session owns an independent native KV cache."""

    def __init__(
        self,
        snapshot: Snapshot,
        *,
        variant: str = DEFAULT_MLX_VARIANT,
    ):
        if variant not in SUPPORTED_VARIANTS:
            raise ValueError(f"unsupported M4 selection {variant!r}; choose {SUPPORTED_VARIANTS}")
        if snapshot.repo != DEFAULT_MODEL or snapshot.revision != DEFAULT_REVISION:
            raise ValueError("this engine requires the pinned Qwen3-0.6B snapshot")

        import mlx.core as mx
        from mlx_lm import load as mlx_lm_load
        from mlx_lm.models.cache import make_prompt_cache

        self.mx = mx
        self.snapshot = snapshot
        self.variant = variant
        self._lazy_prefill = (
            variant == "fusion"
            and os.environ.get("ENGINETAILOR_MLX_LAZY_PREFILL", "1") != "0"
        )
        self._instance_class_restores: list[tuple[Any, type]] = []
        self._external_candidate_cleanup: Callable[[], Any] | None = None
        self._make_prompt_cache = make_prompt_cache
        before = self.memory_stats()
        t0 = time.perf_counter()
        model, _tokenizer, config = mlx_lm_load(
            str(snapshot.path),
            lazy=False,
            return_config=True,
        )
        mx.eval(model.parameters())
        mx.synchronize()
        self.load_seconds = time.perf_counter() - t0
        self.model = model
        self.config = config
        self.weight_dtypes = mlx_parameter_dtype_summary(self.model)
        if set(self.weight_dtypes) != {"bfloat16"}:
            raise ValueError(
                "this trusted target requires MLX-loaded BF16 parameters; "
                f"observed {self.weight_dtypes}"
            )
        try:
            self._install_variant()
        except BaseException:
            # _install_variant restores every per-instance class before
            # propagating. Release the otherwise unreachable loaded model too.
            self.model = None
            mx.synchronize()
            mx.clear_cache()
            raise
        self.memory_before_load = before
        self.memory_after_load = self.memory_stats()

    def _install_variant(self) -> None:
        """Keep public oracle seams beneath the selected private compilation.

        VERDICT: public is the required ordered reference/rollback selection.
        Fusion retains the accepted M4 decoder-block ENABLE (2.095172% median
        paired gain, 220/222 gate); this extraction makes no new speed claim.
        Only fusion installs the selected compiled seams and decoder blocks.
        """
        try:
            self._install_public_seams()
            if self.variant == "fusion":
                self._external_candidate_cleanup = kernels.install(self)
        except BaseException:
            try:
                self._cleanup_external_candidate()
            finally:
                self._restore_variant_classes()
            raise

    def _install_public_seams(self) -> None:
        """Install the same instance-private ordered seams as public selection."""
        if not getattr(self.model, "layers", None):
            raise ValueError("the M4 engine requires a Qwen3 model with layers")
        for norm in kernels._norm_instances(self.model):
            norm_class = type(norm)
            private_class = type(
                f"EngineTailorOracleRmsNorm_{norm_class.__name__}_{id(norm):x}",
                (norm_class,),
                {"__call__": kernels._oracle_ordered_rmsnorm,
                 "__module__": norm_class.__module__},
            )
            self._instance_class_restores.append((norm, norm_class))
            norm.__class__ = private_class
        for layer in self.model.layers:
            rope = layer.self_attn.rope
            rope_class = type(rope)
            private_class = type(
                f"EngineTailorOracleRope_{rope_class.__name__}_{id(rope):x}",
                (rope_class,),
                {"__call__": kernels._oracle_ordered_rope,
                 "__module__": rope_class.__module__},
            )
            self._instance_class_restores.append((rope, rope_class))
            rope.__class__ = private_class


    def install_private_call(
        self,
        instance: Any,
        call: Callable[..., Any],
        label: str,
    ) -> None:
        """Install ``call`` on one object without mutating its public class.

        Repeated installation retains every prior class and restores them in
        strict reverse order. No public mlx-lm class is modified.
        """

        if not callable(call):
            raise TypeError("private candidate call must be callable")
        if (
            not isinstance(label, str)
            or not label
            or len(label) > 64
            or any(
                not (character.isalnum() or character in "_-")
                for character in label
            )
        ):
            raise ValueError(
                "private candidate label must be 1-64 alphanumeric, "
                "'_' or '-' characters"
            )
        original_class = type(instance)
        safe_label = label.replace("-", "_")
        private_class = type(
            f"EngineTailorCandidate_{safe_label}_{original_class.__name__}_{id(instance):x}",
            (original_class,),
            {
                "__call__": call,
                "__module__": original_class.__module__,
            },
        )
        restore = (instance, original_class)
        self._instance_class_restores.append(restore)
        try:
            instance.__class__ = private_class
        except BaseException:
            registered_instance, registered_class = (
                self._instance_class_restores.pop()
            )
            if (
                registered_instance is not instance
                or registered_class is not original_class
            ):
                raise RuntimeError(
                    "private class restore stack changed during installation"
                )
            if type(instance) is not original_class:
                instance.__class__ = original_class
            raise

    def _cleanup_external_candidate(self) -> None:
        cleanup = getattr(self, "_external_candidate_cleanup", None)
        self._external_candidate_cleanup = None
        if cleanup is not None:
            cleanup()

    def new_session(self) -> "MlxSession":
        if getattr(self, "_lazy_prefill", False):
            return LazyPrefillSession(self)
        return MlxSession(self)

    def memory_stats(self) -> dict[str, int | None]:
        mx = self.mx

        def read(name: str) -> int | None:
            fn = getattr(mx, name, None)
            if fn is None:
                return None
            try:
                return int(fn())
            except Exception:
                return None

        return {
            "active_bytes": read("get_active_memory"),
            "cache_bytes": read("get_cache_memory"),
            "peak_bytes": read("get_peak_memory"),
        }

    def reset_peak_memory(self) -> None:
        fn = getattr(self.mx, "reset_peak_memory", None)
        if fn is not None:
            fn()

    def _restore_variant_classes(self) -> None:
        for instance, original_class in reversed(self._instance_class_restores):
            instance.__class__ = original_class
        self._instance_class_restores.clear()

    def close(self) -> None:
        try:
            self._cleanup_external_candidate()
        finally:
            try:
                self._restore_variant_classes()
            finally:
                self.model = None
                self.mx.synchronize()
                self.mx.clear_cache()
