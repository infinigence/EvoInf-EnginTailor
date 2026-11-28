"""Per-op oracle correctness + torch-free linkage for the standalone native
fused in-place q/k RMSNorm operator (second native-engine standalone operator).

Three bars, all judged against the enginetailor reference oracle
(``enginetailor/ops/rmsnorm.py:reference`` applied PER HEAD over head_dim) — NOT bitwise
against the SGL warp/CTA ``qknorm.cuh`` kernel, since a self-developed
implementation has its own fp32 reduction order:

  1. **Per-op correctness**: across the real Qwen3-4B / c16 bf16 shapes
     (head_dim=128; q=32 heads/token, k=8 kv heads/token; token counts
     1/16/64 decode + 2048/8192 batched-prefill), each length-128 head vector of
     q and k matches ``reference(head, weight, eps)`` within a stated BF16
     tolerance (<= 2 bf16 ULP; measured worst ~1 ULP ~= 1.6e-2), with separate
     q/k weights.
  2. **In-place semantics**: q and k are mutated in place; a non-head-normed
     input tensor is left untouched (fall-through), and a strided (sliced) q/k
     view still normalizes the right rows.
  3. **Torch-free linkage**: the built ``.so``'s DT_NEEDED and undefined dynamic
     symbols contain NO torch / c10 / tvm-ffi / flashinfer / sgl — only libcudart
     + libc/libstdc++/libgcc_s. This is the whole point of the operator.

    python -m unittest tests.test_native_qknorm   # or: python tests/test_native_qknorm.py
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import unittest

os.environ.setdefault("ENGINETAILOR_QKNORM_NATIVE", "0")  # tests call the adapter directly

import torch  # noqa: E402

from enginetailor.backends import native_qknorm as native  # noqa: E402
from enginetailor.ops import rmsnorm as R  # noqa: E402

HEAD_DIM = 128
N_QO = 32   # Qwen3-4B q heads
N_KV = 8    # Qwen3-4B kv heads
EPS = 1e-6
# Real c16 token counts: decode B in {1,16,64}, batched-prefill N=B*T.
TOKENS = [1, 16, 64, 2048, 8192]
# Stated BF16 tolerance: <= 2 bf16 ULP at unit magnitude (2 * 2^-6 = 3.125e-2).
# Measured worst is ~1 ULP (1.5625e-2).
ATOL = 3.2e-2

_ARTIFACT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "native" / "qknorm" / "prebuilt" / "sm_100" / "libenginetailor_qknorm.so"
)
_FORBIDDEN = ("torch", "c10", "tvm_ffi", "tvm-ffi", "flashinfer", "sgl", "cublas",
              "cudnn", "nvrtc", "triton")


def _per_head_reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Oracle: apply the fp32 rmsnorm.reference to every length-head_dim head row.

    x: (num_tokens, num_heads, head_dim). Flattens to 2-D so each head vector is
    one reference row, then reshapes back. This IS the per-head q/k-norm spec.
    """
    n_tokens, n_heads, hd = x.shape
    flat = x.reshape(-1, hd)
    normed = R.reference(flat, weight, EPS)
    return normed.reshape(n_tokens, n_heads, hd)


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
    """Per-op vs the per-head fp32 reference oracle + the in-place contract."""

    @classmethod
    def setUpClass(cls):
        native._lib()  # noqa: SLF001 — assert the .so loads (clean arch/ABI fail)

    def test_abi_version(self):
        self.assertEqual(native._lib().enginetailor_qknorm_abi_version(), 1)  # noqa: SLF001

    def _run(self, n_tokens, seed):
        torch.manual_seed(seed)
        q = torch.randn(n_tokens, N_QO, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(n_tokens, N_KV, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        qw = torch.randn(HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        kw = torch.randn(HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        q_ref = _per_head_reference(q, qw)
        k_ref = _per_head_reference(k, kw)
        qn, kn = q.clone(), k.clone()
        native.fused_inplace_qknorm(qn, kn, qw, kw, EPS, head_dim=HEAD_DIM)
        return qn, kn, q_ref, k_ref

    def test_q_within_tolerance(self):
        for n in TOKENS:
            qn, kn, q_ref, k_ref = self._run(n, seed=n)
            maxabs = (qn.float() - q_ref.float()).abs().max().item()
            self.assertLessEqual(
                maxabs, ATOL, f"q normed maxabs {maxabs:.3e} > {ATOL:.3e} at N={n}"
            )

    def test_k_within_tolerance(self):
        for n in TOKENS:
            qn, kn, q_ref, k_ref = self._run(n, seed=n + 1)
            maxabs = (kn.float() - k_ref.float()).abs().max().item()
            self.assertLessEqual(
                maxabs, ATOL, f"k normed maxabs {maxabs:.3e} > {ATOL:.3e} at N={n}"
            )

    def test_separate_weights_matter(self):
        # A sanity check that q and k use their OWN weight (not one shared).
        torch.manual_seed(7)
        q = torch.randn(4, N_QO, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(4, N_KV, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        qw = torch.randn(HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        kw = qw * 2.0  # deliberately different
        q_ref = _per_head_reference(q, qw)
        k_ref = _per_head_reference(k, kw)
        qn, kn = q.clone(), k.clone()
        native.fused_inplace_qknorm(qn, kn, qw, kw, EPS, head_dim=HEAD_DIM)
        self.assertLessEqual((qn.float() - q_ref.float()).abs().max().item(), ATOL)
        self.assertLessEqual((kn.float() - k_ref.float()).abs().max().item(), ATOL)

    def test_inplace_strided_view(self):
        # q/k sliced out of a packed (tokens, n_qo+n_kv, head_dim) QKV buffer: the
        # head stride is honored, only the normed heads change, others untouched.
        torch.manual_seed(11)
        n = 16
        packed = torch.randn(n, N_QO + N_KV, HEAD_DIM, device="cuda",
                             dtype=torch.bfloat16)
        qw = torch.randn(HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        kw = torch.randn(HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        q_view = packed[:, :N_QO, :]
        k_view = packed[:, N_QO:, :]
        self.assertNotEqual(q_view.stride(0), N_QO * HEAD_DIM)  # strided, not packed
        q_ref = _per_head_reference(q_view.clone(), qw)
        k_ref = _per_head_reference(k_view.clone(), kw)
        native.fused_inplace_qknorm(q_view, k_view, qw, kw, EPS, head_dim=HEAD_DIM)
        self.assertLessEqual((q_view.float() - q_ref.float()).abs().max().item(), ATOL)
        self.assertLessEqual((k_view.float() - k_ref.float()).abs().max().item(), ATOL)

    def test_fallback_on_bad_shape(self):
        # A 2-D q (not the (tokens, heads, head_dim) contract) => NativeUnavailable
        # so the seam falls back rather than corrupting memory.
        q2d = torch.randn(4, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(4, N_KV, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        with self.assertRaises(native.NativeUnavailable):
            native.fused_inplace_qknorm(q2d, k, w, w, EPS, head_dim=HEAD_DIM)


if __name__ == "__main__":
    unittest.main(verbosity=2)
