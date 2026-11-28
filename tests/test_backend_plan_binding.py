from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch

from enginetailor.models.qwen3 import model as model_module
from enginetailor.backends import (
    dg_swiglu,
    fp8_gemm,
    fused_add_rmsnorm_quant,
    sgl_jit_ops,
    sgl_jit_runtime,
)


class _CudaGateUp:
    shape = (2, 8)
    is_cuda = True
    device = "cuda:0"

    def chunk(self, chunks: int, dim: int = -1):
        assert chunks == 2
        assert dim == -1
        return torch.ones((2, 4)), torch.ones((2, 4))


class _KernelProbe:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def __getitem__(self, grid):
        assert grid == (2,)
        return self._launch

    def _launch(self, *args, **kwargs) -> None:
        self.calls.append((args, kwargs))


@pytest.mark.parametrize("backend", ["sgl", "torch"])
def test_plan_bound_swiglu_quant_does_not_leak_to_triton(
    backend: str,
) -> None:
    probe = _KernelProbe()
    expected = (object(), object())
    with (
        mock.patch.object(fp8_gemm, "_HAS_TRITON", True),
        mock.patch.object(fp8_gemm, "_swiglu_quant_kernel", probe),
        mock.patch.object(
            fp8_gemm,
            "quantize_act",
            return_value=expected,
        ) as quantize,
    ):
        result = fp8_gemm.swiglu_quant_act(
            _CudaGateUp(),
            act_quant_backend=backend,
        )

    assert result == expected
    assert probe.calls == []
    quantize.assert_called_once()
    assert quantize.call_args.kwargs == {"backend": backend}


def test_legacy_swiglu_quant_keeps_fused_triton_precedence() -> None:
    probe = _KernelProbe()
    outputs = (object(), object())
    with (
        mock.patch.object(fp8_gemm, "_HAS_TRITON", True),
        mock.patch.object(fp8_gemm, "_swiglu_quant_kernel", probe),
        mock.patch.object(fp8_gemm.torch, "empty", side_effect=outputs),
        mock.patch.object(fp8_gemm, "quantize_act") as quantize,
    ):
        result = fp8_gemm.swiglu_quant_act(_CudaGateUp())

    assert result == outputs
    assert len(probe.calls) == 1
    quantize.assert_not_called()


def test_plan_selected_deepgemm_hot_path_ignores_later_env_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = object()
    quantize = mock.Mock(return_value=expected)
    monkeypatch.setattr(fp8_gemm, "_DG", (object(), quantize))
    monkeypatch.setenv("ENGINETAILOR_FP8_GEMM", "rowwise")

    assert fp8_gemm.dg_quantize_act(object()) is expected
    quantize.assert_called_once()
    assert quantize.call_args.kwargs == {
        "group_size": 128,
        "column_major_scales": True,
        "scale_tma_aligned": True,
        "scale_ue8m0": True,
        "fuse_silu_and_mul": False,
    }

    # The dynamic choice remains confined to the named legacy/startup probe.
    assert fp8_gemm._load_dg() is False


def test_plan_bound_triton_swiglu_fails_when_unavailable() -> None:
    with (
        mock.patch.object(fp8_gemm, "_HAS_TRITON", False),
        pytest.raises(RuntimeError, match="binds.*Triton.*unavailable"),
    ):
        fp8_gemm.swiglu_quant_act(
            _CudaGateUp(),
            act_quant_backend="triton",
        )


@pytest.fixture
def isolated_dg_binding():
    saved = (
        dg_swiglu._dg,
        dg_swiglu._BOUND_IMPL,
        dg_swiglu._LOADED_IMPL,
    )
    dg_swiglu._dg = None
    dg_swiglu._BOUND_IMPL = None
    dg_swiglu._LOADED_IMPL = None
    try:
        yield
    finally:
        (
            dg_swiglu._dg,
            dg_swiglu._BOUND_IMPL,
            dg_swiglu._LOADED_IMPL,
        ) = saved


def test_bind_impl_rejects_an_already_loaded_different_impl(
    isolated_dg_binding,
) -> None:
    dg_swiglu._dg = object()
    dg_swiglu._LOADED_IMPL = 1

    with pytest.raises(RuntimeError, match=r"loaded=1, requested=2"):
        dg_swiglu.bind_impl(2)

    assert dg_swiglu._BOUND_IMPL is None


def test_bind_impl_accepts_the_loaded_impl(isolated_dg_binding) -> None:
    loaded = object()
    dg_swiglu._dg = loaded
    dg_swiglu._LOADED_IMPL = 2

    dg_swiglu.bind_impl(2)

    assert dg_swiglu._BOUND_IMPL == 2
    assert dg_swiglu.load() is loaded


def test_load_records_the_impl_selected_before_import(
    isolated_dg_binding,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = ModuleType("deep_gemm_enginetailor")
    vendor = str(dg_swiglu._VENDOR)
    monkeypatch.setattr(dg_swiglu, "build", lambda: dg_swiglu._PKG)
    monkeypatch.setitem(sys.modules, "deep_gemm_enginetailor", loaded)
    monkeypatch.setattr(sys, "path", [vendor, *sys.path])

    dg_swiglu.bind_impl(2)

    assert dg_swiglu.load() is loaded
    assert dg_swiglu._LOADED_IMPL == 2


def test_load_fails_closed_on_inconsistent_bound_state(
    isolated_dg_binding,
) -> None:
    dg_swiglu._dg = object()
    dg_swiglu._LOADED_IMPL = 1
    dg_swiglu._BOUND_IMPL = 2

    with pytest.raises(RuntimeError, match=r"loaded=1, requested=2"):
        dg_swiglu.load()


def test_unused_source_swiglu_plan_does_not_claim_global_impl() -> None:
    backend = SimpleNamespace(bind_impl=mock.Mock())
    plan = SimpleNamespace(
        kind="qwen3",
        attention_backend="sdpa",
        norm_backend="reference",
        rope_backend="reference",
        mlp_backend="torch",
        prefill_mlp_backend="torch",
        qk_backend="separate",
        fp8_act_quant_backend="disabled",
        source_swiglu_enabled=False,
        source_swiglu_impl=1,
        source_swiglu_min_tokens=2048,
        source_swiglu_shape_fallback=True,
    )

    with (
        mock.patch.object(model_module, "dg_swiglu", backend),
        mock.patch.object(model_module, "_HAS_SGLANG_JIT", False),
        pytest.raises(KeyError, match="num_hidden_layers"),
    ):
        model_module.Qwen3({}, {}, "cpu", model_plan=plan)

    backend.bind_impl.assert_not_called()


def test_sgl_plan_compatibility_binds_legacy_arms_and_jit_root() -> None:
    resolver = mock.Mock()
    with (
        mock.patch.object(
            sgl_jit_ops,
            "bind_kernel_path_for_plan",
            resolver,
        ),
        mock.patch.object(
            sgl_jit_ops.native_rmsnorm_a,
            "_flag_on",
            return_value=False,
        ),
        mock.patch.object(
            sgl_jit_ops.rmsnorm_native_b,
            "_flag_on",
            return_value=False,
        ),
        mock.patch.object(
            sgl_jit_ops.native_qknorm,
            "_flag_on",
            return_value=False,
        ),
        mock.patch.object(
            sgl_jit_ops.native_rope_store,
            "_flag_on",
            return_value=False,
        ),
        mock.patch.object(
            sgl_jit_ops.native_kvstore,
            "_flag_on",
            return_value=False,
        ),
        mock.patch.object(
            sgl_jit_ops.sgl_jit_aot,
            "_flag_on",
            return_value=False,
        ),
    ):
        sgl_jit_ops.bind_plan_compatibility(require_jit_assets=True)

    resolver.assert_called_once_with()


def test_plan_jit_root_rejects_a_stale_legacy_resolution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    legacy = tmp_path / "legacy"
    planned = tmp_path / "planned"
    monkeypatch.setattr(sgl_jit_runtime, "_LEGACY_KERNEL_PATH", legacy)
    monkeypatch.setattr(sgl_jit_runtime, "_PLAN_KERNEL_PATH", None)
    monkeypatch.setattr(
        sgl_jit_runtime,
        "_find_kernel_path",
        lambda: planned,
    )

    with pytest.raises(RuntimeError, match="conflicts with the path"):
        sgl_jit_runtime.bind_kernel_path_for_plan()


def test_plan_jit_root_does_not_rescan_environment_after_binding(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    planned = tmp_path / "planned"
    resolver = mock.Mock(return_value=planned)
    monkeypatch.setattr(sgl_jit_runtime, "_LEGACY_KERNEL_PATH", None)
    monkeypatch.setattr(sgl_jit_runtime, "_PLAN_KERNEL_PATH", None)
    monkeypatch.setattr(sgl_jit_runtime, "_find_kernel_path", resolver)

    assert sgl_jit_runtime.bind_kernel_path_for_plan() == planned
    assert sgl_jit_runtime._resolve_kernel_path() == planned
    assert resolver.call_count == 1


def test_plan_jit_preflight_materializes_every_auto_mode_arm() -> None:
    with (
        mock.patch.object(sgl_jit_ops, "_qknorm_module") as qknorm,
        mock.patch.object(sgl_jit_ops, "_rope_module") as rope,
        mock.patch.object(sgl_jit_ops, "_kvcache_module") as kvcache,
    ):
        assert sgl_jit_ops.preflight_qk_rope_store(
            "auto",
            head_dim=128,
            kv_row_bytes=2048,
            dtype=torch.bfloat16,
        )

    qknorm.assert_called_once_with(128, torch.bfloat16)
    rope.assert_called_once_with(True, 128, torch.bfloat16)
    kvcache.assert_not_called()


def test_fused_norm_quant_preflight_requires_deepgemm_packer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deepgemm = SimpleNamespace(
        get_mn_major_tma_aligned_packed_ue8m0_tensor=None,
    )
    monkeypatch.setitem(sys.modules, "deep_gemm", deepgemm)
    compiler = mock.Mock()
    monkeypatch.setattr(fused_add_rmsnorm_quant, "_module", compiler)

    assert not fused_add_rmsnorm_quant.can_use(torch.bfloat16, 2560)
    compiler.assert_not_called()


def test_sgl_plan_compatibility_rejects_prebound_legacy_arm() -> None:
    with (
        mock.patch.object(
            sgl_jit_ops.native_rmsnorm_a,
            "_flag_on",
            return_value=True,
        ),
        mock.patch.object(
            sgl_jit_ops.rmsnorm_native_b,
            "_flag_on",
            return_value=False,
        ),
        mock.patch.object(
            sgl_jit_ops.native_qknorm,
            "_flag_on",
            return_value=False,
        ),
        mock.patch.object(
            sgl_jit_ops.native_rope_store,
            "_flag_on",
            return_value=False,
        ),
        mock.patch.object(
            sgl_jit_ops.native_kvstore,
            "_flag_on",
            return_value=False,
        ),
        mock.patch.object(
            sgl_jit_ops.sgl_jit_aot,
            "_flag_on",
            return_value=False,
        ),
        pytest.raises(RuntimeError, match="ENGINETAILOR_RMSNORM_NATIVE_A"),
    ):
        sgl_jit_ops.bind_plan_compatibility(require_jit_assets=False)
