"""Per-op oracle correctness (RoPE) + bitwise KV-store + torch-free linkage for
the standalone native fused NeoX RoPE + KV-store operator (THIRD native-engine
standalone operator).

Bars, split by the two correctness parts the TASK fixes:

  1. **RoPE rotation (oracle-judged, NOT bitwise)**: across the real Qwen3-4B /
     c16 bf16 shapes (rope_dim=128; q=32 heads, k=v=8 kv heads; token counts
     1/16/64 decode + 2048/8192 batched-prefill; varied positions incl. 0), each
     length-128 head vector of the in-place-rotated q and k matches
     ``enginetailor/ops/rope.py:qk_reference`` within a stated BF16 tolerance (<= 2 bf16
     ULP; measured worst ~1 ULP ~= 1.6e-2). cos/sin come from the SAME shared
     float32 cos_sin_cache the model builds (``cat(cos(freqs), sin(freqs))``).
  2. **KV-cache write (BITWISE-exact)**: ``k_cache[out_loc]`` equals the rotated
     k this kernel produced (byte-for-byte), ``v_cache[out_loc]`` equals v
     byte-for-byte, and NO other cache row is touched -- across nonzero / reused /
     high out_loc slots.
  3. **In-place / fallback semantics**: q/k mutated in place; a bad shape/dtype
     raises NativeUnavailable so the seam falls back rather than corrupting memory.
  4. **Torch-free linkage**: the built ``.so``'s DT_NEEDED and undefined dynamic
     symbols contain NO torch / c10 / tvm-ffi / flashinfer / sgl -- only libcudart
     + libc/libstdc++/libgcc_s. This is the whole point of the operator.

    python -m unittest tests.test_native_rope_store   # or: python tests/test_native_rope_store.py
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import unittest

os.environ.setdefault("ENGINETAILOR_ROPE_STORE_NATIVE", "0")  # tests call the adapter directly

import torch  # noqa: E402

from enginetailor.backends import native_rope_store as native  # noqa: E402
from enginetailor.ops import rope as R  # noqa: E402

HEAD_DIM = 128
N_QO = 32   # Qwen3-4B q heads
N_KV = 8    # Qwen3-4B kv (== v) heads
THETA = 1_000_000.0  # Qwen3-4B rope_theta
# Real c16 token counts: decode B in {1,16,64}, batched-prefill N=B*T.
TOKENS = [1, 16, 64, 2048, 8192]
# Stated BF16 tolerance: <= 2 bf16 ULP at unit magnitude (2 * 2^-6 = 3.125e-2).
# Measured worst is ~1 ULP (1.5625e-2), consistent with rope_selftest.
ATOL = 3.2e-2

_ARTIFACT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "native" / "rope_store" / "prebuilt" / "sm_100" / "libenginetailor_rope_store.so"
)
_FORBIDDEN = ("torch", "c10", "tvm_ffi", "tvm-ffi", "flashinfer", "sgl", "cublas",
              "cudnn", "nvrtc", "triton")


def _cos_sin_cache(max_pos: int, device) -> torch.Tensor:
    """The SGL/enginetailor shared float32 cos/sin cache, exactly as
    ``model._sgl_rope_cache``: ``cat(cos(freqs), sin(freqs))`` (T, 128)."""
    inv_freq = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2, device=device).float() / HEAD_DIM))
    pos = torch.arange(max_pos, device=device)
    freqs = pos[:, None].float() * inv_freq[None, :]           # (T, 64)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous()  # (T, 128) f32


def _rope_reference(x: torch.Tensor, cache: torch.Tensor,
                    positions: torch.Tensor) -> torch.Tensor:
    """Oracle: NeoX rotate_half rotation (rope.reference) on each head row, using
    the full-length cos/sin reconstructed from the shared half-cache.

    x: (T, H, 128). cache[pos, :64]=cos(freqs), cache[pos, 64:]=sin(freqs). The
    reference uses cos_full=cat(cos,cos), sin_full=cat(sin,sin) (identical halves),
    computed in fp32 then compared against the kernel's bf16 output.
    """
    half = HEAD_DIM // 2
    rows = cache[positions.long()]                    # (T, 128) f32
    cos_h, sin_h = rows[:, :half], rows[:, half:]     # (T, 64) each
    cos_full = torch.cat((cos_h, cos_h), dim=-1)      # (T, 128); reference unsqueeze(1)s
    sin_full = torch.cat((sin_h, sin_h), dim=-1)
    xf = x.float()
    return R.reference(xf, cos_full, sin_full)        # q*cos + rotate_half(q)*sin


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
class OracleAndStore(unittest.TestCase):
    """RoPE vs the fp32 reference oracle + bitwise KV write + untouched rows."""

    @classmethod
    def setUpClass(cls):
        native._lib()  # noqa: SLF001 -- assert the .so loads (clean arch/ABI fail)

    def test_abi_version(self):
        self.assertEqual(native._lib().enginetailor_rope_store_abi_version(), 1)  # noqa: SLF001

    def _make(self, n_tokens, seed, positions=None, out_loc=None, slots=None):
        torch.manual_seed(seed)
        dev = "cuda"
        q = torch.randn(n_tokens, N_QO, HEAD_DIM, device=dev, dtype=torch.bfloat16)
        k = torch.randn(n_tokens, N_KV, HEAD_DIM, device=dev, dtype=torch.bfloat16)
        v = torch.randn(n_tokens, N_KV, HEAD_DIM, device=dev, dtype=torch.bfloat16)
        if positions is None:
            positions = torch.arange(n_tokens, device=dev, dtype=torch.int32)
        max_pos = int(positions.max().item()) + 1
        cache = _cos_sin_cache(max(max_pos, 2), dev)
        if slots is None:
            slots = n_tokens + 4
        if out_loc is None:
            out_loc = torch.arange(n_tokens, device=dev, dtype=torch.int32)
        kc = torch.zeros(slots, N_KV * HEAD_DIM, device=dev, dtype=torch.bfloat16)
        vc = torch.zeros(slots, N_KV * HEAD_DIM, device=dev, dtype=torch.bfloat16)
        return q, k, v, cache, positions, out_loc, kc, vc

    def _run(self, n_tokens, seed, **kw):
        q, k, v, cache, positions, out_loc, kc, vc = self._make(n_tokens, seed, **kw)
        q_ref = _rope_reference(q, cache, positions)
        k_ref = _rope_reference(k, cache, positions)
        v_in = v.clone()
        native.apply_rope_inplace_with_kvcache(
            q, k, v, kc, vc, cache, positions, out_loc, is_neox=True, rope_dim=HEAD_DIM)
        return q, k, v_in, kc, vc, out_loc, q_ref, k_ref

    # --- Part 1: RoPE oracle tolerance (q and k, across token counts) ---------
    def test_q_rope_within_tolerance(self):
        for n in TOKENS:
            q, k, *_rest, q_ref, k_ref = self._run(n, seed=n)
            maxabs = (q.float() - q_ref.float()).abs().max().item()
            self.assertLessEqual(maxabs, ATOL, f"q rope maxabs {maxabs:.3e} at N={n}")

    def test_k_rope_within_tolerance(self):
        for n in TOKENS:
            q, k, *_rest, q_ref, k_ref = self._run(n, seed=n + 100)
            maxabs = (k.float() - k_ref.float()).abs().max().item()
            self.assertLessEqual(maxabs, ATOL, f"k rope maxabs {maxabs:.3e} at N={n}")

    def test_varied_positions(self):
        # Position 0 (identity rotation) + arbitrary large positions.
        dev = "cuda"
        pos = torch.tensor([0, 37, 255, 4095, 8191, 1, 2, 3], device=dev, dtype=torch.int32)
        n = pos.numel()
        q, k, v_in, kc, vc, out_loc, q_ref, k_ref = self._run(n, seed=7, positions=pos)
        self.assertLessEqual((q.float() - q_ref.float()).abs().max().item(), ATOL)
        self.assertLessEqual((k.float() - k_ref.float()).abs().max().item(), ATOL)
        # position 0 must be an EXACT identity (cos=1, sin=0) -> bitwise unchanged
        # is not guaranteed (fp round of x*1-y*0), but within tolerance already checked.

    # --- Part 2: KV-cache write is BITWISE-exact ------------------------------
    def test_kv_write_bitwise(self):
        for n in [1, 16, 64]:
            q, k, v_in, kc, vc, out_loc, q_ref, k_ref = self._run(n, seed=n + 200)
            k_flat = k.reshape(n, N_KV * HEAD_DIM)     # rotated k, kernel's own bytes
            v_flat = v_in.reshape(n, N_KV * HEAD_DIM)
            loc = out_loc.long()
            # k_cache[out_loc] must be byte-identical to the in-place rotated k.
            self.assertTrue(torch.equal(kc[loc], k_flat),
                            f"k_cache write not bitwise-exact at N={n}")
            self.assertTrue(torch.equal(vc[loc], v_flat),
                            f"v_cache write not bitwise-exact at N={n}")

    def test_untouched_rows_and_high_reused_loc(self):
        # Nonzero / high / DISTINCT out_loc into a sentinel-filled cache: only the
        # written slots change (bitwise-exact); every other slot keeps its prior
        # content untouched. (Duplicate out_loc within one call is a data race in
        # BOTH this and the SGL kernel and never occurs in real decode/prefill --
        # out_loc rows are distinct -- so it is deliberately not asserted.)
        dev = "cuda"
        n = 6
        slots = 24
        # distinct, nonzero, high, and out-of-order slots
        out_loc = torch.tensor([10, 3, 23, 17, 0, 15], device=dev, dtype=torch.int32)
        pos = torch.tensor([1, 2, 3, 4, 5, 6], device=dev, dtype=torch.int32)
        q, k, v, cache, positions, out_loc, kc, vc = self._make(
            n, seed=13, positions=pos, out_loc=out_loc, slots=slots)
        # sentinel prior content so "untouched" is a real check (not just zeros)
        kc.fill_(-7.0)
        vc.fill_(-7.0)
        sentinel = torch.full((N_KV * HEAD_DIM,), -7.0, device=dev, dtype=torch.bfloat16)
        v_in = v.clone()
        native.apply_rope_inplace_with_kvcache(
            q, k, v, kc, vc, cache, positions, out_loc, is_neox=True, rope_dim=HEAD_DIM)
        k_flat = k.reshape(n, N_KV * HEAD_DIM)
        v_flat = v_in.reshape(n, N_KV * HEAD_DIM)
        written = set(out_loc.tolist())
        for s in range(slots):
            if s not in written:
                self.assertTrue(torch.equal(kc[s], sentinel), f"k slot {s} touched")
                self.assertTrue(torch.equal(vc[s], sentinel), f"v slot {s} touched")
        for t in range(n):
            s = int(out_loc[t].item())
            self.assertTrue(torch.equal(kc[s], k_flat[t]), f"slot {s} k mismatch")
            self.assertTrue(torch.equal(vc[s], v_flat[t]), f"slot {s} v mismatch")

    # --- Part 3: in-place + fallback ------------------------------------------
    def test_int64_indices(self):
        dev = "cuda"
        n = 8
        pos = torch.arange(n, device=dev, dtype=torch.int64)
        out_loc = torch.arange(n, device=dev, dtype=torch.int64)
        q, k, v_in, kc, vc, out_loc, q_ref, k_ref = self._run(
            n, seed=5, positions=pos, out_loc=out_loc)
        self.assertLessEqual((q.float() - q_ref.float()).abs().max().item(), ATOL)
        self.assertTrue(torch.equal(kc[out_loc.long()], k.reshape(n, N_KV * HEAD_DIM)))

    def test_fallback_on_bad_dtype(self):
        dev = "cuda"
        n = 4
        q = torch.randn(n, N_QO, HEAD_DIM, device=dev, dtype=torch.float16)  # not bf16
        k = torch.randn(n, N_KV, HEAD_DIM, device=dev, dtype=torch.float16)
        v = torch.randn(n, N_KV, HEAD_DIM, device=dev, dtype=torch.float16)
        cache = _cos_sin_cache(n, dev)
        pos = torch.arange(n, device=dev, dtype=torch.int32)
        kc = torch.zeros(n, N_KV * HEAD_DIM, device=dev, dtype=torch.float16)
        vc = torch.zeros(n, N_KV * HEAD_DIM, device=dev, dtype=torch.float16)
        with self.assertRaises(native.NativeUnavailable):
            native.apply_rope_inplace_with_kvcache(
                q, k, v, kc, vc, cache, pos, pos, is_neox=True, rope_dim=HEAD_DIM)

    def test_fallback_on_non_neox(self):
        q, k, v, cache, pos, out_loc, kc, vc = self._make(4, seed=1)
        with self.assertRaises(native.NativeUnavailable):
            native.apply_rope_inplace_with_kvcache(
                q, k, v, kc, vc, cache, pos, out_loc, is_neox=False, rope_dim=HEAD_DIM)


if __name__ == "__main__":
    unittest.main(verbosity=2)
