from __future__ import annotations

import os
import unittest
from unittest import mock

import torch

import pytest

import importlib.util as _ilu
import unittest as _ut
if _ilu.find_spec("vendor") is None:  # vendor/ is not bundled in the public release
    raise _ut.SkipTest("vendor/ is not bundled in the public release")

from vendor.walloss_fixed_index import pointwise_portfolio


class PointwisePortfolioCPU(unittest.TestCase):
    def test_kill_switch(self):
        with mock.patch.dict(os.environ, {pointwise_portfolio.ENV: "0"}):
            self.assertFalse(pointwise_portfolio.enabled())
        with mock.patch.dict(os.environ, {pointwise_portfolio.ENV: "1"}):
            self.assertTrue(pointwise_portfolio.enabled())

    def test_source_hash_is_stable_sha256(self):
        digest = pointwise_portfolio.source_sha256()
        self.assertEqual(len(digest), 64)
        int(digest, 16)

    def test_fp32_weight_contract(self):
        class Norm:
            dense = None
            variance_epsilon = 1e-6

            def __init__(self, dtype):
                self.weight = torch.ones(1024, dtype=dtype)

        weight, epsilon = pointwise_portfolio._regular_norm_parameters(
            Norm(torch.float32), 1024
        )
        self.assertEqual(weight.dtype, torch.float32)
        self.assertEqual(epsilon, 1e-6)
        with self.assertRaises(RuntimeError):
            pointwise_portfolio._regular_norm_parameters(
                Norm(torch.bfloat16), 1024
            )


if __name__ == "__main__":
    unittest.main()
