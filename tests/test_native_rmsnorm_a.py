"""Per-op oracle correctness + torch-free linkage for the standalone native
fused add-RMSNorm operator (candidate A).

Three bars, all judged against the enginetailor reference oracle
(``enginetailor/ops/rmsnorm.py``) — NOT bitwise against any SGL/FlashInfer kernel, since a
self-developed implementation has its own fp32 reduction order:

  1. **Per-op correctness**: across the real Qwen3-4B / c16 bf16 shapes (hidden
     2560; token counts 1/16/64 decode + 2048/8192 batched-prefill), the normed
     output matches ``add_reference`` within a stated BF16 tolerance (<= 2 bf16
     ULP; measured worst ~1 ULP, i.e. ~1.6e-2, ~4x tighter than the accepted
     FlashInfer path's ~6.25e-2).
  2. **In-place add-then-norm contract**: the residual written back is BIT-EXACT
     to the reference ``residual + delta`` (bf16 add), so nothing accumulates
     across layers; the normed projection input is left in the ``input`` buffer.
  3. **Torch-free linkage**: the built ``.so``'s DT_NEEDED and undefined dynamic
     symbols contain NO torch / c10 / tvm-ffi / flashinfer / sgl — only libcudart
     + libc/libstdc++/libgcc_s. This is the whole point of the operator.

    python -m unittest tests.test_native_rmsnorm_a   # or: python tests/test_native_rmsnorm_a.py
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import unittest

os.environ.setdefault("ENGINETAILOR_RMSNORM_NATIVE_A", "0")  # tests call the adapter directly

import torch  # noqa: E402

from enginetailor.backends import native_rmsnorm_a as native  # noqa: E402
from enginetailor.ops import rmsnorm as R  # noqa: E402

HIDDEN = 2560
EPS = 1e-6
# Real c16 add-RMSNorm token counts: decode B in {1,16,64}, batched-prefill N=B*T.
SHAPES = [(1, HIDDEN), (16, HIDDEN), (64, HIDDEN), (2048, HIDDEN), (8192, HIDDEN)]
# Stated BF16 tolerance: <= 2 bf16 ULP at unit magnitude (2 * 2^-6). Measured worst
# is ~1 ULP (1.5625e-2); the accepted FlashInfer path is ~6.25e-2 vs the same oracle.
ATOL = 3.2e-2

_ARTIFACT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "native" / "rmsnorm_a" / "prebuilt" / "sm_100" / "libenginetailor_rmsnorm_a.so"
)
_FORBIDDEN = ("torch", "c10", "tvm_ffi", "tvm-ffi", "flashinfer", "sgl", "cublas",
              "cudnn", "nvrtc", "triton")


@unittest.skipUnless(
    _ARTIFACT.is_file(), "prebuilt .so is not bundled in the public release"
)
class Linkage(unittest.TestCase):
    """The runtime .so must link only libcudart + libc/libstdc++/libgcc_s."""

    def test_artifact_present(self):
        self.assertTrue(_ARTIFACT.is_file(), f"missing artifact {_ARTIFACT}")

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
        # every device-runtime symbol should resolve against libcudart, not torch.
        self.assertIn("cudart", low)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class OracleCorrectness(unittest.TestCase):
    """Per-op vs the fp32 reference oracle + the in-place add-then-norm contract."""

    @classmethod
    def setUpClass(cls):
        # Force the load early so an arch/ABI mismatch is a clean failure.
        native._lib()  # noqa: SLF001 — intentional: assert the .so loads

    def test_abi_version(self):
        self.assertEqual(native._lib().enginetailor_rmsnorm_a_abi_version(), 1)  # noqa: SLF001

    def _run(self, n, d, seed):
        torch.manual_seed(seed)
        residual = torch.randn(n, d, device="cuda", dtype=torch.bfloat16)
        delta = torch.randn(n, d, device="cuda", dtype=torch.bfloat16) * 0.3
        weight = torch.randn(d, device="cuda", dtype=torch.bfloat16)
        new_res_ref = residual + delta               # bf16 add
        y_ref = R.reference(new_res_ref, weight, EPS)  # add_reference == reference(res+delta)
        din, rin = delta.clone(), residual.clone()
        native.fused_add_rmsnorm(din, rin, weight, EPS)
        return din, rin, y_ref, new_res_ref

    def test_residual_bit_exact(self):
        # The residual stream MUST be bit-exact to the reference add (no drift).
        for n, d in SHAPES:
            din, rin, y_ref, new_res_ref = self._run(n, d, seed=n)
            self.assertTrue(
                torch.equal(rin, new_res_ref),
                f"residual not bit-exact at shape {(n, d)}",
            )

    def test_normed_within_tolerance(self):
        for n, d in SHAPES:
            din, rin, y_ref, _ = self._run(n, d, seed=n)
            maxabs = (din.float() - y_ref.float()).abs().max().item()
            self.assertLessEqual(
                maxabs, ATOL, f"normed maxabs {maxabs:.3e} > {ATOL:.3e} at {(n, d)}"
            )

    def test_faithful_class_beats_flashinfer(self):
        # Sanity: candidate A is at least as faithful to the oracle as the accepted
        # FlashInfer path (both are <=1-ULP-class; ours is tighter). Skips if FI absent.
        try:
            import flashinfer  # noqa: F401
        except Exception:  # noqa: BLE001
            self.skipTest("flashinfer not importable")
        n, d = 2048, HIDDEN
        torch.manual_seed(7)
        residual = torch.randn(n, d, device="cuda", dtype=torch.bfloat16)
        delta = torch.randn(n, d, device="cuda", dtype=torch.bfloat16) * 0.3
        weight = torch.randn(d, device="cuda", dtype=torch.bfloat16)
        y_ref = R.reference(residual + delta, weight, EPS)
        dn, rn = delta.clone(), residual.clone()
        native.fused_add_rmsnorm(dn, rn, weight, EPS)
        df, rf = delta.clone(), residual.clone()
        import flashinfer
        flashinfer.norm.fused_add_rmsnorm(df, rf, weight, EPS)
        na = (dn.float() - y_ref.float()).abs().max().item()
        fi = (df.float() - y_ref.float()).abs().max().item()
        self.assertLessEqual(na, fi + 1e-9, f"native {na:.3e} worse than flashinfer {fi:.3e}")

    def test_fallback_on_unsupported(self):
        # fp32 input / non-contiguous / cast flag must raise NativeUnavailable so
        # the seam falls back — never a wrong-dtype launch.
        x = torch.randn(4, HIDDEN, device="cuda", dtype=torch.float32)
        r = torch.randn(4, HIDDEN, device="cuda", dtype=torch.float32)
        w = torch.randn(HIDDEN, device="cuda", dtype=torch.float32)
        with self.assertRaises(native.NativeUnavailable):
            native.fused_add_rmsnorm(x, r, w, EPS)
        xb = torch.randn(4, HIDDEN, device="cuda", dtype=torch.bfloat16)
        rb = torch.randn(4, HIDDEN, device="cuda", dtype=torch.bfloat16)
        wb = torch.randn(HIDDEN, device="cuda", dtype=torch.bfloat16)
        # a column slice of a wider tensor: col-stride 1 but row-stride != cols,
        # so torch reports it non-contiguous -> the adapter must fall back.
        noncontig = torch.randn(4, HIDDEN + 8, device="cuda", dtype=torch.bfloat16)[:, :HIDDEN]
        self.assertFalse(noncontig.is_contiguous())
        with self.assertRaises(native.NativeUnavailable):
            native.fused_add_rmsnorm(noncontig, rb, wb, EPS)
        with self.assertRaises(native.NativeUnavailable):
            native.fused_add_rmsnorm(xb, rb, wb, EPS, cast_x_before_out_mul=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
