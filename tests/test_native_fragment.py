"""Focused tests for the native partial-fragment assembly harness
(``enginetailor/tools/native_fragment.py``).

The harness is an additive, default-OFF measurement surface; these tests prove it
(1) links only torch-free native ``.so``s (CPU-safe), (2) actually dispatches all
six native C-ABI operators and validates each against its accepted correctness
class, failing CLOSED on any fallback, and (3) reports a coherent composed
fragment. The slow model-level reachability probe is opt-in
(``ENGINETAILOR_FRAGMENT_SLOW=1``) so the default suite stays fast.

    python -m unittest tests.test_native_fragment
    ENGINETAILOR_FRAGMENT_SLOW=1 python -m unittest tests.test_native_fragment  # + reachability
"""

from __future__ import annotations

import os
import unittest

import torch

from enginetailor.tools import native_fragment as NF


@unittest.skipUnless(
    all(get().is_file() for get in NF._SO_PATHS.values()),
    "prebuilt .so are not bundled in the public release",
)
class Linkage(unittest.TestCase):
    """Every native runtime .so is present and torch-free (CPU-safe)."""

    def test_all_six_so_torch_free(self):
        for name, get in NF._SO_PATHS.items():
            info = NF._linkage(get())
            self.assertTrue(info["present"], f"{name}: missing .so {info['so']}")
            self.assertTrue(info["links_libcudart"], f"{name}: does not link libcudart")
            self.assertTrue(
                info["torch_free"],
                f"{name}: not torch-free, forbidden hits {info.get('forbidden_hits')}",
            )


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA (sm_100)")
class Fragment(unittest.TestCase):
    """The assembled fragment dispatches all six native ops and is correct."""

    @classmethod
    def setUpClass(cls):
        cls.rep = NF.run_fragment(repeats=3)

    def test_all_six_ops_present(self):
        names = {o["name"] for o in self.rep["ops"]}
        self.assertEqual(
            names,
            {"rmsnorm_a", "rmsnorm_b", "qknorm", "rope_store", "kvstore", "swiglu"},
        )

    def test_all_native_dispatched(self):
        # every op reports exactly one real C-ABI dispatch (no silent fallback)
        self.assertTrue(self.rep["all_native_dispatched"], self.rep["call_counts"])
        self.assertTrue(all(v == 1 for v in self.rep["call_counts"].values()))

    def test_all_correct_vs_oracle(self):
        for o in self.rep["ops"]:
            self.assertTrue(o["ok"], f"{o['name']} failed its correctness class: {o}")

    def test_all_torch_free(self):
        self.assertTrue(self.rep["all_torch_free"])

    def test_composed_fragment_measured(self):
        cf = self.rep["composed_fragment"]
        self.assertGreater(cf["cuda_ms_median"], 0.0)
        self.assertGreaterEqual(cf["launches"], 6)  # >=1 launch per op

    def test_per_op_time_and_bytes(self):
        for o in self.rep["ops"]:
            self.assertGreater(o["cuda_ms_median"], 0.0)
            self.assertGreater(o["launches"], 0)
            self.assertGreater(o["in_bytes"], 0)
            self.assertGreater(o["out_bytes"], 0)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA (sm_100)")
class FailClosed(unittest.TestCase):
    """A native op that cannot serve the request raises NativeUnavailable — the
    harness relies on this to fail closed rather than count a fallback."""

    def test_swiglu_fail_closed_on_fp16(self):
        gate_up = torch.randn(NF.B, 2 * NF.INTER, device="cuda", dtype=torch.float16)
        with self.assertRaises(NF.native_swiglu.NativeUnavailable):
            NF.native_swiglu.swiglu(gate_up)

    def test_qknorm_fail_closed_on_2d(self):
        q2d = torch.randn(4, NF.HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(4, NF.N_KV, NF.HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(NF.HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        with self.assertRaises(NF.native_qknorm.NativeUnavailable):
            NF.native_qknorm.fused_inplace_qknorm(q2d, k, w, w, NF.EPS, head_dim=NF.HEAD_DIM)


@unittest.skipUnless(
    torch.cuda.is_available() and os.environ.get("ENGINETAILOR_FRAGMENT_SLOW") == "1",
    "slow model-level probe; set ENGINETAILOR_FRAGMENT_SLOW=1 to run",
)
class Reachability(unittest.TestCase):
    """All-native-ON: only native-swiglu is baked into the graph-decode body; the
    other five are batched-prefill-seam only (empirical, current tip)."""

    @classmethod
    def setUpClass(cls):
        cls.rep = NF.run_reachability()

    def test_swiglu_is_graph_decode(self):
        r = self.rep["reachability"]["swiglu"]
        self.assertTrue(r["reached_by_graph_decode"])

    def test_prefill_seams_not_in_graph_decode(self):
        for name in ("rmsnorm_a", "rmsnorm_b", "qknorm", "rope_store", "kvstore"):
            r = self.rep["reachability"][name]
            self.assertFalse(r["reached_by_graph_decode"], f"{name} unexpectedly in decode")
            self.assertTrue(r["reached_by_prefill_seam"], f"{name} never reached in prefill")


if __name__ == "__main__":
    unittest.main(verbosity=2)
