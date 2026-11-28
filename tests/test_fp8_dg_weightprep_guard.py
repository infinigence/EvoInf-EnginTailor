"""Unit tests for the 8 GB-class DeepGEMM weight-prep VRAM guard
(task prefill-fp8-board-pin-rowwise-guard, cell 7 / C5).

``dg_weightprep_allowed`` must refuse the +4 GB block-scaled fp8 weight copy
when either (a) ``deep_gemm`` is unimportable OR (b) free VRAM is below
``ENGINETAILOR_FP8_DG_MIN_FREE_GB`` — so the declared prefill-fp8 board falls back to the
no-extra-weights rowwise ``_scaled_mm`` path instead of thrashing an 8 GB card,
while a large card (SM100/SM90, free >> threshold) keeps DeepGEMM (no regression).
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

from enginetailor.backends import fp8_gemm


class TestDgWeightprepGuard(unittest.TestCase):
    def setUp(self):
        # snapshot + reset module state / env the guard reads
        self._saved_dg = fp8_gemm._DG
        self._saved_warn = fp8_gemm._DG_VRAM_WARNED
        self._saved_env = {
            k: os.environ.get(k)
            for k in ("ENGINETAILOR_FP8_GEMM", "ENGINETAILOR_FP8_DG_MIN_FREE_GB")
        }
        fp8_gemm._DG_VRAM_WARNED = False

    def tearDown(self):
        fp8_gemm._DG = self._saved_dg
        fp8_gemm._DG_VRAM_WARNED = self._saved_warn
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_cpu_device_never_allowed(self):
        self.assertFalse(fp8_gemm.dg_weightprep_allowed("cpu"))

    def test_dg_unimportable_forces_false(self):
        # dg_available() False (deep_gemm absent) -> guard False regardless of VRAM
        with mock.patch.object(fp8_gemm, "dg_available", return_value=False):
            self.assertFalse(fp8_gemm.dg_weightprep_allowed("cuda"))

    def test_low_vram_downgrades_even_when_importable(self):
        # deep_gemm "importable" but only 7 GB free, threshold 12 GB -> rowwise
        with mock.patch.object(fp8_gemm, "dg_available", return_value=True), \
             mock.patch.object(fp8_gemm.torch.cuda, "is_available", return_value=True), \
             mock.patch.object(fp8_gemm.torch.cuda, "mem_get_info",
                               return_value=(7 * 10**9, 8 * 10**9)):
            os.environ["ENGINETAILOR_FP8_DG_MIN_FREE_GB"] = "12.0"
            self.assertFalse(fp8_gemm.dg_weightprep_allowed("cuda"))

    def test_ample_vram_keeps_deepgemm(self):
        # SM100-class: 180 GB free, threshold 12 GB -> DeepGEMM stays on
        with mock.patch.object(fp8_gemm, "dg_available", return_value=True), \
             mock.patch.object(fp8_gemm.torch.cuda, "is_available", return_value=True), \
             mock.patch.object(fp8_gemm.torch.cuda, "mem_get_info",
                               return_value=(180 * 10**9, 192 * 10**9)):
            os.environ["ENGINETAILOR_FP8_DG_MIN_FREE_GB"] = "12.0"
            self.assertTrue(fp8_gemm.dg_weightprep_allowed("cuda"))

    def test_vram_guard_opt_out_with_zero(self):
        # ENGINETAILOR_FP8_DG_MIN_FREE_GB=0 disables the VRAM guard (import guard remains)
        with mock.patch.object(fp8_gemm, "dg_available", return_value=True), \
             mock.patch.object(fp8_gemm.torch.cuda, "is_available", return_value=True), \
             mock.patch.object(fp8_gemm.torch.cuda, "mem_get_info",
                               return_value=(1 * 10**9, 8 * 10**9)):
            os.environ["ENGINETAILOR_FP8_DG_MIN_FREE_GB"] = "0"
            self.assertTrue(fp8_gemm.dg_weightprep_allowed("cuda"))


if __name__ == "__main__":
    unittest.main()
