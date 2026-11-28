from __future__ import annotations

import types

import pytest

pytest.importorskip("torch")

from enginetailor import engine_plan
from enginetailor.backends import dg_swiglu, fp8_gemm
from enginetailor.engine_plan import (
    DEEPGEMM_FP8_FEATURE,
    DEEPGEMM_SOURCE_SWIGLU_FEATURE,
    CapabilitySnapshot,
)


def test_capability_detection_always_records_deepgemm_feature_markers(
    monkeypatch,
) -> None:
    monkeypatch.setattr(engine_plan, "_module_available", lambda _name: False)
    monkeypatch.setattr(
        engine_plan,
        "_deepgemm_fp8_prerequisites_available",
        lambda: True,
    )
    monkeypatch.setattr(
        engine_plan,
        "_deepgemm_source_swiglu_prerequisites_available",
        lambda: True,
    )
    monkeypatch.setattr(
        engine_plan,
        "_sglang_jit_prerequisites_available",
        lambda: False,
    )

    cuda = CapabilitySnapshot.detect("cuda")
    assert cuda.deepgemm
    assert dict(cuda.attributes) == {
        DEEPGEMM_FP8_FEATURE: "1",
        DEEPGEMM_SOURCE_SWIGLU_FEATURE: "1",
    }

    def unexpected_probe() -> bool:
        raise AssertionError("non-CUDA detection must not probe CUDA backends")

    monkeypatch.setattr(
        engine_plan,
        "_deepgemm_fp8_prerequisites_available",
        unexpected_probe,
    )
    monkeypatch.setattr(
        engine_plan,
        "_deepgemm_source_swiglu_prerequisites_available",
        unexpected_probe,
    )
    cpu = CapabilitySnapshot.detect("cpu")
    assert dict(cpu.attributes) == {
        DEEPGEMM_FP8_FEATURE: "0",
        DEEPGEMM_SOURCE_SWIGLU_FEATURE: "0",
    }


def test_sglang_jit_capability_uses_the_exact_prerequisite_probe(
    monkeypatch,
) -> None:
    monkeypatch.setattr(engine_plan, "_module_available", lambda _name: False)
    monkeypatch.setattr(
        engine_plan,
        "_deepgemm_fp8_prerequisites_available",
        lambda: False,
    )
    monkeypatch.setattr(
        engine_plan,
        "_deepgemm_source_swiglu_prerequisites_available",
        lambda: False,
    )
    probes = []

    def available() -> bool:
        probes.append("sgl-jit")
        return True

    monkeypatch.setattr(
        engine_plan,
        "_sglang_jit_prerequisites_available",
        available,
    )

    assert CapabilitySnapshot.detect("cuda").sglang_jit
    assert probes == ["sgl-jit"]

    probes.clear()
    assert not CapabilitySnapshot.detect("cpu").sglang_jit
    assert probes == []


def test_fp8_prerequisite_probe_does_not_mutate_backend_cache(monkeypatch) -> None:
    cached = object()
    monkeypatch.setattr(fp8_gemm, "_DG", cached)
    modules = {
        "deep_gemm": types.SimpleNamespace(
            fp8_gemm_nt=lambda: None,
            transform_sf_into_required_layout=lambda: None,
            get_mn_major_tma_aligned_packed_ue8m0_tensor=lambda: None,
        ),
        "deep_gemm.utils.math": types.SimpleNamespace(
            per_block_cast_to_fp8=lambda: None,
        ),
        "sglang.srt.layers.quantization.fp8_kernel": types.SimpleNamespace(
            sglang_per_token_group_quant_fp8=lambda: None,
        ),
    }
    monkeypatch.setattr(
        fp8_gemm.importlib,
        "import_module",
        lambda name: modules[name],
    )

    assert fp8_gemm.deepgemm_fp8_prerequisites_available()
    assert fp8_gemm._DG is cached

    modules["deep_gemm"].get_mn_major_tma_aligned_packed_ue8m0_tensor = None
    assert not fp8_gemm.deepgemm_fp8_prerequisites_available()
    assert fp8_gemm._DG is cached


def test_source_probe_accepts_complete_read_only_materialized_package(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(dg_swiglu, "_BOUND_IMPL", None)
    monkeypatch.delenv("ENGINETAILOR_BP_SRC_SWIGLU_IMPL", raising=False)
    patch_dir = tmp_path / "patch"
    package = tmp_path / "vendor" / "deep_gemm_enginetailor"
    patch_dir.mkdir()
    patch = f"// fixture\n{dg_swiglu._IMPL_ANCHOR}\n"
    (patch_dir / "sm100_store_cd_swiglu.cuh").write_text(patch)
    required = (
        package / "__init__.py",
        package / "include" / "deep_gemm" / "impls" / "sm100_bf16_gemm.cuh",
        package
        / "include"
        / "deep_gemm"
        / "epilogue"
        / "sm100_store_cd_swiglu.cuh",
    )
    for path in required:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// fixture\n")
    (package / ".enginetailor-swiglu-stamp").write_text(
        dg_swiglu._stamp_key(dg_swiglu._apply_impl(patch))
    )

    cached = object()
    monkeypatch.setattr(dg_swiglu, "_PATCH_DIR", patch_dir)
    monkeypatch.setattr(dg_swiglu, "_VENDOR", package.parent)
    monkeypatch.setattr(dg_swiglu, "_PKG", package)
    monkeypatch.setattr(dg_swiglu, "_dg", cached)
    monkeypatch.setattr(dg_swiglu.os, "access", lambda *_args: False)

    def unexpected_import(_name: str):
        raise AssertionError("a valid materialized package must not need stock")

    monkeypatch.setattr(dg_swiglu.importlib, "import_module", unexpected_import)

    assert dg_swiglu.source_swiglu_prerequisites_available()
    assert dg_swiglu._dg is cached

    required[0].unlink()
    assert not dg_swiglu.source_swiglu_prerequisites_available()
    assert dg_swiglu._dg is cached
