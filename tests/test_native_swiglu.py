"""Oracle-tolerance correctness + torch-free linkage for the standalone native
SwiGLU activation operator (FINAL / 12-of-12 native-engine campaign op).

SwiGLU is a pointwise activation with transcendentals, so correctness is
ORACLE-JUDGED within a stated bf16 tolerance (NOT bitwise vs FlashInfer/SGL --
an independent kernel has its own sigmoid/rounding path):

  1. **Oracle tolerance**: native ``silu(gate)*up`` (fp32 sigmoid/silu, single
     final bf16 round) vs an fp32-accumulated reference
     ``(F.silu(gate.float()) * up.float()).to(bf16)`` across the real Qwen3-4B /
     c16 shapes (inter = intermediate_size = 9728; token counts 1/16/64 decode +
     2048 static-batched), for both CONTIGUOUS and ROW-STRIDED gate_up. The max
     abs / rel error must sit in the <=~1-bf16-ULP faithful class, well inside the
     stated tolerance.
  2. **Fallback semantics**: an unsupported shape/dtype raises NativeUnavailable
     so the seam falls back rather than corrupting output; CALL_COUNT proves a
     real native dispatch.
  3. **Torch-free linkage**: the built ``.so``'s DT_NEEDED and undefined dynamic
     symbols contain NO torch / c10 / tvm-ffi / flashinfer / sgl -- only libcudart
     + libc/libstdc++/libgcc_s. This is the whole point of the operator.

    python -m unittest tests.test_native_swiglu   # or: python tests/test_native_swiglu.py
"""

from __future__ import annotations

import pathlib
import subprocess
import unittest

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from enginetailor.backends import native_swiglu as native  # noqa: E402

INTER = 9728          # Retained Qwen3-4B intermediate width.
# Real c16 token counts: decode B in {1,16,64}, static-batched N up to a few k.
TOKENS = [1, 16, 64, 2048]

# Stated bf16 tolerance (validated empirically in this test; both the kernel and
# the reference round the SAME fp32 product to bf16, so the only divergence is the
# device-vs-torch sigmoid, i.e. a rare last-bit flip).
STATED_RTOL = 2.0 ** -7   # 0.0078125
STATED_ATOL = 2.0 ** -6   # 0.015625

_ARTIFACT = native._artifact_path()
_SM100_ARTIFACT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "native" / "swiglu" / "prebuilt" / "sm_100" / "libenginetailor_swiglu.so"
)
_FORBIDDEN = ("torch", "c10", "tvm_ffi", "tvm-ffi", "flashinfer", "sgl", "cublas",
              "cudnn", "nvrtc", "triton")


def ref_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """fp32-accumulated silu(gate)*up reference, single final bf16 round."""
    inter = gate_up.shape[-1] // 2
    g = gate_up[..., :inter].float()
    u = gate_up[..., inter:].float()
    return (F.silu(g) * u).to(torch.bfloat16)


@unittest.skipUnless(
    _ARTIFACT.is_file(), "prebuilt .so is not bundled in the public release"
)
class Linkage(unittest.TestCase):
    """The runtime .so must link only libcudart + libc/libstdc++/libgcc_s."""

    def test_artifact_present(self):
        self.assertTrue(_ARTIFACT.is_file(), f"missing artifact {_ARTIFACT}")
        self.assertTrue(
            _SM100_ARTIFACT.is_file(),
            "the retained SM100 artifact must remain usable",
        )

    def test_artifact_matches_live_capability(self):
        if not torch.cuda.is_available():
            self.skipTest("needs CUDA capability")
        major, minor = torch.cuda.get_device_capability()
        self.assertEqual(_ARTIFACT.parent.name, f"sm_{major}{minor}")

    def test_dt_needed_is_torch_free(self):
        out = subprocess.check_output(["objdump", "-p", str(_ARTIFACT)], text=True)
        needed = [ln.split()[1] for ln in out.splitlines() if "NEEDED" in ln]
        self.assertTrue(needed, "no DT_NEEDED entries parsed")
        self.assertTrue(any("libcudart" in n for n in needed), needed)
        for n in needed:
            for bad in _FORBIDDEN:
                self.assertNotIn(bad, n.lower(), f"forbidden DT_NEEDED {n}")

    def test_undefined_symbols_are_torch_free(self):
        out = subprocess.check_output(["nm", "-D", "-u", str(_ARTIFACT)], text=True)
        low = out.lower()
        for bad in _FORBIDDEN:
            self.assertNotIn(bad, low, f"forbidden undefined symbol referencing {bad}")
        self.assertIn("cudart", low)  # device-runtime syms resolve to libcudart


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class Swiglu(unittest.TestCase):
    """Oracle-tolerance activation + fallback semantics."""

    def setUp(self):
        torch.manual_seed(0)

    def test_abi_version(self):
        self.assertEqual(native._lib().enginetailor_swiglu_abi_version(), native._ABI_VERSION)

    def _check(self, gate_up, label):
        before = native.CALL_COUNT
        out = native.swiglu(gate_up)
        self.assertEqual(native.CALL_COUNT, before + 1, "native was not dispatched")
        ref = ref_swiglu(gate_up)
        self.assertEqual(out.shape, ref.shape)
        self.assertEqual(out.dtype, torch.bfloat16)
        of, rf = out.float(), ref.float()
        max_abs = (of - rf).abs().max().item()
        denom = rf.abs().clamp_min(1e-3)
        max_rel = ((of - rf).abs() / denom).max().item()
        ok = torch.isclose(of, rf, rtol=STATED_RTOL, atol=STATED_ATOL)
        frac_bad = (~ok).float().mean().item()
        self.assertTrue(
            torch.allclose(of, rf, rtol=STATED_RTOL, atol=STATED_ATOL),
            f"{label}: max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
            f"frac_outside_tol={frac_bad:.2e}",
        )
        return max_abs, max_rel

    def test_contiguous_real_shapes(self):
        worst_abs = worst_rel = 0.0
        for n in TOKENS:
            gate_up = torch.randn(n, 2 * INTER, device="cuda", dtype=torch.bfloat16)
            a, r = self._check(gate_up, f"contig n={n}")
            worst_abs, worst_rel = max(worst_abs, a), max(worst_rel, r)
        print(f"\n[contiguous] worst max_abs={worst_abs:.3e} max_rel={worst_rel:.3e} "
              f"(rtol={STATED_RTOL:.3e} atol={STATED_ATOL:.3e})")

    def test_walloss_exact_reached_shapes(self):
        for rows, inter in ((2048, 3456), (606, 11008), (32, 2048)):
            gate_up = torch.randn(
                rows, 2 * inter, device="cuda", dtype=torch.bfloat16
            )
            self._check(gate_up, f"walloss rows={rows} inter={inter}")

    def test_1d_single_row(self):
        gate_up = torch.randn(2 * INTER, device="cuda", dtype=torch.bfloat16)
        self._check(gate_up, "1d")

    def test_strided_rows(self):
        # A row-strided gate_up view (leading dim strided): slice every other row
        # out of a 2x-tall contiguous buffer so stride(0) = 2*(2*INTER).
        n = 16
        big = torch.randn(2 * n, 2 * INTER, device="cuda", dtype=torch.bfloat16)
        gate_up = big[::2]                       # (n, 2*INTER), row stride = 2*2*INTER
        self.assertNotEqual(gate_up.stride(0), 2 * INTER)
        self.assertEqual(gate_up.stride(-1), 1)  # last dim still unit-stride
        self._check(gate_up, "strided rows")

    def test_3d_leading_dims(self):
        gate_up = torch.randn(4, 8, 2 * INTER, device="cuda", dtype=torch.bfloat16)
        out = native.swiglu(gate_up)
        self.assertEqual(out.shape, (4, 8, INTER))
        torch.testing.assert_close(
            out.float(), ref_swiglu(gate_up).float(),
            rtol=STATED_RTOL, atol=STATED_ATOL,
        )

    def test_fallback_on_non_bf16(self):
        gate_up = torch.randn(16, 2 * INTER, device="cuda", dtype=torch.float16)
        with self.assertRaises(native.NativeUnavailable):
            native.swiglu(gate_up)

    def test_fallback_on_non_unit_last_stride(self):
        # Transpose-like: make the last dim strided => must fall back.
        base = torch.randn(2 * INTER, 16, device="cuda", dtype=torch.bfloat16)
        gate_up = base.t()  # (16, 2*INTER) with last-dim stride = 16
        self.assertNotEqual(gate_up.stride(-1), 1)
        with self.assertRaises(native.NativeUnavailable):
            native.swiglu(gate_up)

    def test_fallback_on_cpu(self):
        gate_up = torch.randn(4, 2 * INTER, dtype=torch.bfloat16)
        with self.assertRaises(native.NativeUnavailable):
            native.swiglu(gate_up)


if __name__ == "__main__":
    unittest.main(verbosity=2)
