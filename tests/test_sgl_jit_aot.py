"""Per-op byte-identity: the AOT path must be *bitwise-identical* to the JIT path.

This is the correctness bar for the Phase-1 AOT bring-up (a build/load MECHANISM
change): for each of the four SGL JIT ops, across the real Qwen3-4B / c16 shapes
(hidden_size 2560, head_dim 128, 32 q-heads, 8 kv-heads, kv_size 1024), we run the
runtime-JIT kernel and the AOT kernel on *identical* inputs and assert ``torch.equal``
on every output — including the in-place residual / KV-store side effects. A top-1
match is NOT sufficient here; the outputs must be equal to the bit.

The JIT reference is invoked through the normal ``sgl_jit_ops`` surface with the AOT
flag OFF; the AOT kernel is invoked directly through ``torch.ops.enginetailor_sgl_jit_aot``.
Both libraries are loaded in the same process, which also exercises the
``-Wl,-Bsymbolic`` stream isolation (the AOT ``.so`` must use its own
``TVMFFIEnvGetStream`` even with ``libtvm_ffi`` resident). We always run the JIT path
FIRST so a bad shape surfaces as a clean Python error rather than the AOT shim's abort.

    python -m unittest tests.test_sgl_jit_aot        # or: python tests/test_sgl_jit_aot.py
"""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("ENGINETAILOR_SGL_JIT_AOT", "0")

import torch  # noqa: E402

from enginetailor.backends import sgl_jit_aot as aot  # noqa: E402
from enginetailor.backends import sgl_jit_ops as ops  # noqa: E402

HIDDEN = 2560
HEAD_DIM = 128
N_HEADS = 32
N_KV = 8
KV_SIZE = N_KV * HEAD_DIM  # 1024
EPS = 1e-6


def _bf16(*shape) -> torch.Tensor:
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def _rope_cache(p: int) -> torch.Tensor:
    # SGL/vLLM cache is fp32 [P, head_dim] = [cos_half | sin_half].
    return torch.randn(p, HEAD_DIM, device="cuda", dtype=torch.float32)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class ByteIdentity(unittest.TestCase):
    """AOT kernels must be bitwise-identical to the JIT kernels on the c16 shapes."""

    @classmethod
    def setUpClass(cls):
        assert aot._load(), "AOT prebuilt library failed to load"
        assert hasattr(torch.ops, "enginetailor_sgl_jit_aot")

    def _equal(self, name, a, b):
        self.assertTrue(
            torch.equal(a, b),
            f"{name}: AOT not bitwise-identical to JIT "
            f"(max|Δ|={(a.float() - b.float()).abs().max().item():.3e}, "
            f"mismatched={(a != b).sum().item()}/{a.numel()})",
        )

    def test_fused_add_rmsnorm(self):
        for n in (16, 128, 4096):
            with self.subTest(n=n):
                torch.manual_seed(1234 + n)
                inp, res, w = _bf16(n, HIDDEN), _bf16(n, HIDDEN), _bf16(HIDDEN)

                in_j, res_j = inp.clone(), res.clone()
                ops.fused_add_rmsnorm(in_j, res_j, w, EPS)  # JIT (flag off)

                in_a, res_a = inp.clone(), res.clone()
                torch.ops.enginetailor_sgl_jit_aot.fused_add_rmsnorm(in_a, res_a, w, EPS)

                self._equal(f"rmsnorm.input(n={n})", in_j, in_a)
                self._equal(f"rmsnorm.residual(n={n})", res_j, res_a)

    def test_qknorm(self):
        for n in (16, 128):
            with self.subTest(n=n):
                torch.manual_seed(2345 + n)
                q, k = _bf16(n, N_HEADS, HEAD_DIM), _bf16(n, N_KV, HEAD_DIM)
                qw, kw = _bf16(HEAD_DIM), _bf16(HEAD_DIM)

                q_j, k_j = q.clone(), k.clone()
                ops.fused_inplace_qknorm(q_j, k_j, qw, kw, EPS, head_dim=HEAD_DIM)

                q_a, k_a = q.clone(), k.clone()
                torch.ops.enginetailor_sgl_jit_aot.qknorm(q_a, k_a, qw, kw, EPS)

                self._equal(f"qknorm.q(n={n})", q_j, q_a)
                self._equal(f"qknorm.k(n={n})", k_j, k_a)

    def test_rope(self):
        for n in (16, 128):
            with self.subTest(n=n):
                torch.manual_seed(3456 + n)
                q, k = _bf16(n, N_HEADS, HEAD_DIM), _bf16(n, N_KV, HEAD_DIM)
                cache = _rope_cache(4096)
                positions = torch.randint(0, 4096, (n,), device="cuda", dtype=torch.int32)

                q_j, k_j = q.clone(), k.clone()
                ops.apply_rope_inplace(q_j, k_j, cache, positions, is_neox=True, rope_dim=HEAD_DIM)

                q_a, k_a = q.clone(), k.clone()
                torch.ops.enginetailor_sgl_jit_aot.rope(q_a, k_a, cache, positions)

                self._equal(f"rope.q(n={n})", q_j, q_a)
                self._equal(f"rope.k(n={n})", k_j, k_a)

    def test_rope_store(self):
        for n in (16, 128):
            with self.subTest(n=n):
                torch.manual_seed(4567 + n)
                slots = 4096
                q, k, v = _bf16(n, N_HEADS, HEAD_DIM), _bf16(n, N_KV, HEAD_DIM), _bf16(n, N_KV, HEAD_DIM)
                cache = _rope_cache(4096)
                positions = torch.randint(0, 4096, (n,), device="cuda", dtype=torch.int32)
                out_loc = torch.randperm(slots, device="cuda", dtype=torch.int32)[:n].contiguous()
                kc0, vc0 = _bf16(slots, KV_SIZE), _bf16(slots, KV_SIZE)

                q_j, k_j, v_j = q.clone(), k.clone(), v.clone()
                kc_j, vc_j = kc0.clone(), vc0.clone()
                ops.apply_rope_inplace_with_kvcache(
                    q_j, k_j, v_j, kc_j, vc_j, cache, positions, out_loc,
                    is_neox=True, rope_dim=HEAD_DIM,
                )

                q_a, k_a, v_a = q.clone(), k.clone(), v.clone()
                kc_a, vc_a = kc0.clone(), vc0.clone()
                torch.ops.enginetailor_sgl_jit_aot.rope_store(
                    q_a, k_a, v_a.view_as(k_a), kc_a, vc_a, cache, positions, out_loc
                )

                self._equal(f"rope_store.q(n={n})", q_j, q_a)
                self._equal(f"rope_store.k(n={n})", k_j, k_a)
                self._equal(f"rope_store.k_cache(n={n})", kc_j, kc_a)
                self._equal(f"rope_store.v_cache(n={n})", vc_j, vc_a)

    def test_store_cache(self):
        for n in (16, 128):
            with self.subTest(n=n):
                torch.manual_seed(5678 + n)
                slots = 4096
                k = _bf16(n, KV_SIZE).contiguous()
                v = _bf16(n, KV_SIZE).contiguous()
                indices = torch.randperm(slots, device="cuda", dtype=torch.int32)[:n].contiguous()
                kc0, vc0 = _bf16(slots, KV_SIZE), _bf16(slots, KV_SIZE)

                kc_j, vc_j = kc0.clone(), vc0.clone()
                ops.store_cache(k, v, kc_j, vc_j, indices)

                row_bytes = k.shape[-1] * k.element_size()
                num_split = 4 if row_bytes % 2048 == 0 else (2 if row_bytes % 1024 == 0 else 1)
                kc_a, vc_a = kc0.clone(), vc0.clone()
                torch.ops.enginetailor_sgl_jit_aot.store_cache(k, v, kc_a, vc_a, indices, num_split, slots)

                self._equal(f"store_cache.k_cache(n={n})", kc_j, kc_a)
                self._equal(f"store_cache.v_cache(n={n})", vc_j, vc_a)

    def test_wrapper_flag_on_matches_jit(self):
        """The sgl_jit_ops wrapper with the AOT path enabled must equal the JIT path."""
        torch.manual_seed(9999)
        n = 64
        inp, res, w = _bf16(n, HIDDEN), _bf16(n, HIDDEN), _bf16(HIDDEN)

        in_j, res_j = inp.clone(), res.clone()
        ops.fused_add_rmsnorm(in_j, res_j, w, EPS)  # JIT (flag off)

        original = aot.enabled
        aot.enabled = lambda: True  # force AOT dispatch through the wrapper
        try:
            in_a, res_a = inp.clone(), res.clone()
            ops.fused_add_rmsnorm(in_a, res_a, w, EPS)  # routes to AOT
        finally:
            aot.enabled = original

        self._equal("wrapper.input", in_j, in_a)
        self._equal("wrapper.residual", res_j, res_a)


if __name__ == "__main__":
    unittest.main(verbosity=2)
