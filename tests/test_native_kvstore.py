"""Bitwise KV-scatter correctness + torch-free linkage for the standalone native
KV store_cache (scatter) operator (FOURTH / LAST native-engine standalone seam
operator).

store_cache is a PURE SCATTER (no math), so there is exactly one correctness
class and it is BITWISE-exact (``torch.equal``), never a tolerance:

  1. **KV-cache write (BITWISE-exact)**: for every source row t,
     ``k_cache[indices[t]]`` equals ``k[t]`` byte-for-byte and
     ``v_cache[indices[t]]`` equals ``v[t]`` byte-for-byte, across the real
     Qwen3-4B / c16 shapes (row_width = num_kv_heads*head_dim = 8*128 = 1024 bf16;
     token counts 1/16/64 decode + 2048/8192 batched-prefill) and varied index
     patterns: contiguous, scattered/out-of-order, high (near size_limit), and
     reused-slot (a fresh call overwriting a prior write).
  2. **Untouched rows**: every cache slot NOT addressed by ``indices`` keeps its
     prior (sentinel) content -- the scatter writes only the addressed rows.
  3. **Fallback semantics**: a bad shape/dtype raises NativeUnavailable so the
     seam falls back rather than corrupting memory; int32 and int64 indices both
     work; CALL_COUNT proves a real native dispatch.
  4. **Torch-free linkage**: the built ``.so``'s DT_NEEDED and undefined dynamic
     symbols contain NO torch / c10 / tvm-ffi / flashinfer / sgl -- only libcudart
     + libc/libstdc++/libgcc_s. This is the whole point of the operator.

    python -m unittest tests.test_native_kvstore   # or: python tests/test_native_kvstore.py
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import unittest

os.environ.setdefault("ENGINETAILOR_KVSTORE_NATIVE", "0")  # tests call the adapter directly

import torch  # noqa: E402

from enginetailor.backends import native_kvstore as native  # noqa: E402

HEAD_DIM = 128
N_KV = 8            # Qwen3-4B kv (== v) heads
WIDTH = N_KV * HEAD_DIM  # 1024 bf16 elements per row (row_bytes = 2048)
# Real c16 token counts: decode B in {1,16,64}, batched-prefill N=B*T.
TOKENS = [1, 16, 64, 2048, 8192]

_ARTIFACT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "native" / "kvstore" / "prebuilt" / "sm_100" / "libenginetailor_kvstore.so"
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
        self.assertIn("cudart", low)  # device-runtime syms resolve to libcudart


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class Scatter(unittest.TestCase):
    """Bitwise-exact KV write + untouched rows + fallback semantics."""

    @classmethod
    def setUpClass(cls):
        native._lib()  # noqa: SLF001 -- assert the .so loads (clean arch/ABI fail)

    def test_abi_version(self):
        self.assertEqual(native._lib().enginetailor_kvstore_abi_version(), 1)  # noqa: SLF001

    def _make(self, n, seed, slots=None, indices=None):
        torch.manual_seed(seed)
        dev = "cuda"
        k = torch.randn(n, WIDTH, device=dev, dtype=torch.bfloat16)
        v = torch.randn(n, WIDTH, device=dev, dtype=torch.bfloat16)
        if slots is None:
            slots = n + 8
        if indices is None:
            indices = torch.arange(n, device=dev, dtype=torch.int32)
        kc = torch.zeros(slots, WIDTH, device=dev, dtype=torch.bfloat16)
        vc = torch.zeros(slots, WIDTH, device=dev, dtype=torch.bfloat16)
        return k, v, kc, vc, indices

    # --- Part 1: bitwise-exact scatter across token counts & index patterns ----
    def test_bitwise_contiguous(self):
        for n in TOKENS:
            k, v, kc, vc, idx = self._make(n, seed=n)
            native.store_cache(k, v, kc, vc, idx)
            loc = idx.long()
            self.assertTrue(torch.equal(kc[loc], k), f"k not bitwise at N={n}")
            self.assertTrue(torch.equal(vc[loc], v), f"v not bitwise at N={n}")

    def test_bitwise_scattered_and_high(self):
        # Distinct, out-of-order, high (near size_limit) slots.
        dev = "cuda"
        for n in [16, 64, 2048]:
            slots = n + 16
            perm = torch.randperm(slots, device=dev)[:n].to(torch.int32)
            k, v, kc, vc, idx = self._make(n, seed=n + 1, slots=slots, indices=perm)
            native.store_cache(k, v, kc, vc, idx)
            loc = idx.long()
            self.assertTrue(torch.equal(kc[loc], k), f"k scattered N={n}")
            self.assertTrue(torch.equal(vc[loc], v), f"v scattered N={n}")

    def test_reused_slot_overwrite(self):
        # A later call to the same slot must overwrite it byte-for-byte.
        n = 32
        k1, v1, kc, vc, idx = self._make(n, seed=7)
        native.store_cache(k1, v1, kc, vc, idx)
        k2 = torch.randn(n, WIDTH, device="cuda", dtype=torch.bfloat16)
        v2 = torch.randn(n, WIDTH, device="cuda", dtype=torch.bfloat16)
        native.store_cache(k2, v2, kc, vc, idx)
        loc = idx.long()
        self.assertTrue(torch.equal(kc[loc], k2))
        self.assertTrue(torch.equal(vc[loc], v2))

    def test_untouched_rows(self):
        # Distinct, nonzero, high, out-of-order slots into a sentinel-filled
        # cache: only the written slots change; every other slot is untouched.
        dev = "cuda"
        n, slots = 6, 32
        indices = torch.tensor([10, 3, 31, 17, 0, 25], device=dev, dtype=torch.int32)
        k, v, kc, vc, idx = self._make(n, seed=13, slots=slots, indices=indices)
        kc.fill_(-7.0)
        vc.fill_(-7.0)
        sentinel = torch.full((WIDTH,), -7.0, device=dev, dtype=torch.bfloat16)
        native.store_cache(k, v, kc, vc, idx)
        written = set(idx.tolist())
        for s in range(slots):
            if s not in written:
                self.assertTrue(torch.equal(kc[s], sentinel), f"k slot {s} touched")
                self.assertTrue(torch.equal(vc[s], sentinel), f"v slot {s} touched")
        for t in range(n):
            s = int(idx[t].item())
            self.assertTrue(torch.equal(kc[s], k[t]), f"slot {s} k mismatch")
            self.assertTrue(torch.equal(vc[s], v[t]), f"slot {s} v mismatch")

    # --- Part 2: index dtype + call-count proof -------------------------------
    def test_int64_indices(self):
        dev = "cuda"
        n = 40
        idx = torch.randperm(n + 8, device=dev)[:n].to(torch.int64)
        k, v, kc, vc, idx = self._make(n, seed=5, slots=n + 8, indices=idx)
        before = native.CALL_COUNT
        native.store_cache(k, v, kc, vc, idx)
        self.assertEqual(native.CALL_COUNT, before + 1)  # a real native dispatch
        self.assertTrue(torch.equal(kc[idx.long()], k))
        self.assertTrue(torch.equal(vc[idx.long()], v))

    # --- Part 3: fallback semantics -------------------------------------------
    def test_fallback_on_shape_mismatch(self):
        dev = "cuda"
        n = 4
        k = torch.randn(n, WIDTH, device=dev, dtype=torch.bfloat16)
        v = torch.randn(n, WIDTH + 8, device=dev, dtype=torch.bfloat16)  # width != k
        kc = torch.zeros(n, WIDTH, device=dev, dtype=torch.bfloat16)
        vc = torch.zeros(n, WIDTH, device=dev, dtype=torch.bfloat16)
        idx = torch.arange(n, device=dev, dtype=torch.int32)
        with self.assertRaises(native.NativeUnavailable):
            native.store_cache(k, v, kc, vc, idx)

    def test_fallback_on_bad_index_dtype(self):
        dev = "cuda"
        n = 4
        k = torch.randn(n, WIDTH, device=dev, dtype=torch.bfloat16)
        v = torch.randn(n, WIDTH, device=dev, dtype=torch.bfloat16)
        kc = torch.zeros(n, WIDTH, device=dev, dtype=torch.bfloat16)
        vc = torch.zeros(n, WIDTH, device=dev, dtype=torch.bfloat16)
        idx = torch.arange(n, device=dev, dtype=torch.float32)  # not int32/int64
        with self.assertRaises(native.NativeUnavailable):
            native.store_cache(k, v, kc, vc, idx)

    def test_fallback_on_mismatched_cache_stride(self):
        # k_cache and v_cache with different row strides must fall back (the ABI
        # carries a single shared cache_row_stride, as in the SGL contract).
        dev = "cuda"
        n = 4
        k = torch.randn(n, WIDTH, device=dev, dtype=torch.bfloat16)
        v = torch.randn(n, WIDTH, device=dev, dtype=torch.bfloat16)
        kc = torch.zeros(n, WIDTH, device=dev, dtype=torch.bfloat16)
        vc_wide = torch.zeros(n, WIDTH + 4, device=dev, dtype=torch.bfloat16)
        vc = vc_wide[:, :WIDTH]  # row stride WIDTH+4 != kc's WIDTH
        idx = torch.arange(n, device=dev, dtype=torch.int32)
        with self.assertRaises(native.NativeUnavailable):
            native.store_cache(k, v, kc, vc, idx)


if __name__ == "__main__":
    unittest.main(verbosity=2)
