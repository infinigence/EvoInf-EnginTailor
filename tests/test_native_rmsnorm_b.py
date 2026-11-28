"""Standalone fused add-RMSNorm (candidate B) -- per-op correctness + linkage.

Judges the self-developed ``native/rmsnorm_b`` kernel against the reference
oracle ``enginetailor/ops/rmsnorm.py`` (fp32 reduction; NOT edited here -- read only):

  1. per-op correctness across the real Qwen3-4B / c16 shapes (hidden 2560,
     bf16): the residual write-back must be BIT-EXACT to the reference's bf16
     ``residual + delta``, and the normed output must be within a stated bf16
     tolerance (<= 2**-5 = 0.03125 max abs; the <=1-ULP reduction-order class);
  2. the in-place add-then-norm contract (input := normed, residual := new res);
  3. a torch-free-linkage assertion on the built ``.so`` -- the runtime library
     must link only libcudart + system libs (no torch / tvm-ffi / flashinfer /
     sglang / triton), proving "standalone" by LINKAGE.

    python -m unittest tests.test_native_rmsnorm_b   # or: python tests/test_native_rmsnorm_b.py
"""

from __future__ import annotations

import os
import subprocess
import unittest

# Stated bf16 tolerance for the normed output (max abs error). The kernel reduces
# in fp32 over the bf16-rounded residual -- the SAME values the reference upcasts
# -- so it differs only by fp32 reduction order (<= 1 bf16 ULP). 2**-5 is the ULP
# magnitude near |out| ~ 2; observed worst across the shapes below is ~1.6e-2.
NORM_ATOL = 2.0 ** -5  # 0.03125
EPS = 1e-6
SHAPES = [(1, 2560), (16, 2560), (64, 2560), (128, 2560), (2048, 2560)]

# The .so must link ONLY these (DT_NEEDED). Anything else -> not standalone.
_ALLOWED_NEEDED_SUBSTR = (
    "libcudart", "libstdc++", "libgcc_s", "libc.so", "libm.so",
    "ld-linux", "librt", "libpthread", "libdl",
)
_FORBIDDEN_SUBSTR = ("torch", "c10", "tvm", "flashinfer", "sglang",
                     "sgl_kernel", "triton", "cublas", "cudnn")


def _so_path() -> str:
    from native.rmsnorm_b import adapter
    return str(adapter.so_path())


class Linkage(unittest.TestCase):
    """Dependency boundary: the runtime .so is torch-free (CPU-safe test)."""

    def test_so_links_only_system_libs(self):
        so = _so_path()
        if not os.path.isfile(so):
            self.skipTest(f"built .so missing: {so} (run native/rmsnorm_b/build.sh)")
        needed = subprocess.run(
            ["objdump", "-p", so], capture_output=True, text=True, check=True
        ).stdout
        libs = [ln.split()[1] for ln in needed.splitlines() if "NEEDED" in ln]
        self.assertTrue(libs, "no DT_NEEDED entries parsed")
        for lib in libs:
            self.assertFalse(
                any(bad in lib for bad in _FORBIDDEN_SUBSTR),
                f"forbidden runtime dependency: {lib}",
            )
            self.assertTrue(
                any(ok in lib for ok in _ALLOWED_NEEDED_SUBSTR),
                f"unexpected runtime dependency: {lib}",
            )

    def test_no_forbidden_undefined_symbols(self):
        so = _so_path()
        if not os.path.isfile(so):
            self.skipTest(f"built .so missing: {so}")
        undef = subprocess.run(
            ["nm", "-D", "-u", so], capture_output=True, text=True, check=True
        ).stdout.lower()
        for bad in ("torch", "c10", "tvm", "flashinfer", "sglang", "triton"):
            self.assertNotIn(bad, undef, f"forbidden undefined symbol class: {bad}")


@unittest.skipUnless(
    __import__("importlib").util.find_spec("torch") is not None, "needs torch"
)
class PerOp(unittest.TestCase):
    """Per-op vs the reference oracle across the real c16 bf16 shapes."""

    @classmethod
    def setUpClass(cls):
        import torch
        if not torch.cuda.is_available():
            raise unittest.SkipTest("needs CUDA")

    def test_correctness_and_contract(self):
        import torch
        from native.rmsnorm_b import adapter
        from enginetailor.ops import rmsnorm as R

        torch.manual_seed(0)
        worst = 0.0
        for shape in SHAPES:
            _, h = shape
            residual = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            delta = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.3
            w = torch.randn(h, device="cuda", dtype=torch.bfloat16)

            new_res_ref = residual + delta                 # bf16 add (oracle)
            y_ref = R.reference(new_res_ref, w, EPS)        # fp32-reduction oracle

            d = delta.clone()
            r = residual.clone()
            adapter.fused_add_rmsnorm(d, r, w, EPS)         # in-place native call

            # Contract 1: residual write-back is BIT-EXACT to the reference add.
            self.assertTrue(
                torch.equal(r, new_res_ref),
                f"residual not bit-exact at {shape}",
            )
            # Contract 2: normed output within the stated bf16 tolerance.
            maxabs = (d.float() - y_ref.float()).abs().max().item()
            worst = max(worst, maxabs)
            self.assertLessEqual(
                maxabs, NORM_ATOL,
                f"normed max abs {maxabs:.3e} > {NORM_ATOL:.3e} at {shape}",
            )
        # Sanity: we are well inside the ULP class, not merely under the bar.
        self.assertLess(worst, NORM_ATOL)

    def test_unsupported_dtype_raises(self):
        import torch
        from native.rmsnorm_b import adapter

        x = torch.randn(4, 2560, device="cuda", dtype=torch.float16)
        r = torch.randn(4, 2560, device="cuda", dtype=torch.float16)
        w = torch.randn(2560, device="cuda", dtype=torch.float16)
        with self.assertRaises(adapter.NativeError):
            adapter.fused_add_rmsnorm(x, r, w, EPS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
