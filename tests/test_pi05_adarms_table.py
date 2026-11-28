"""Unit tests for the π₀.₅ AdaRMS modulation-table precompute
(task pi05-enginetailor-orin-adarms-mod-table, beat-PhyAI #2).

The lever hoists the per-step ``self.dense(cond)`` AdaRMS projection out of the
denoise loop by projecting the whole deterministic ``(num_steps, cond)`` table ONCE
and indexing it per step. Faithfulness is the whole point: because ``table[i]`` is
built by the *same* linear on the *same* ``cond[i]`` the oracle uses, the cached row
must equal a fresh recompute to the **bit**. These CPU tests pin that invariant plus
the candidate-only swap/restore and the default-OFF env gate — no GPU / model load.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import torch
import torch.nn as nn

from enginetailor.backends.pi05_adarms_table import (
    _CachedModulationDense,
    adarms_table_enabled,
    install_modulation_tables,
)


class _FakeNorm(nn.Module):
    """Minimal stand-in for a patched GemmaRMSNorm adarms site: it owns a
    ``dense`` (cond_dim -> 3*dim) and applies it in ``forward`` like the real one."""

    def __init__(self, cond_dim, dim):
        super().__init__()
        self.dense = nn.Linear(cond_dim, dim * 3)
        nn.init.normal_(self.dense.weight, std=0.02)
        nn.init.normal_(self.dense.bias, std=0.02)

    def forward(self, cond):
        return self.dense(cond)


def _build(sites, all_conds):
    num_steps = all_conds.shape[0]
    with torch.no_grad():
        return [
            (s, s.dense,
             torch.cat([s.dense(all_conds[i:i + 1]) for i in range(num_steps)], dim=0).contiguous())
            for s in sites
        ]


class TestAdarmsModulationTable(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cond_dim, self.dim, self.num_steps = 16, 8, 10
        self.sites = [_FakeNorm(self.cond_dim, self.dim) for _ in range(4)]
        self.all_conds = torch.randn(self.num_steps, self.cond_dim)

    def test_cached_row_is_bit_identical_to_recompute(self):
        """The cached indexer returns exactly what a fresh dense(cond) computes,
        for every (site, step). max|Δ| must be 0.0 — a deterministic linear."""
        built = _build(self.sites, self.all_conds)
        step_idx = torch.zeros(1, dtype=torch.long)
        maxdiff = 0.0
        with torch.no_grad():
            for site, orig, table in built:
                cached = _CachedModulationDense(table, step_idx)
                for i in range(self.num_steps):
                    step_idx.fill_(i)
                    got = cached(self.all_conds[i:i + 1])
                    ref = orig(self.all_conds[i:i + 1])
                    self.assertTrue(torch.equal(got, ref))  # bit-identical
                    maxdiff = max(maxdiff, (got - ref).abs().max().item())
        self.assertEqual(maxdiff, 0.0)

    def test_cached_shape_and_dtype_match_dense(self):
        built = _build(self.sites, self.all_conds)
        step_idx = torch.zeros(1, dtype=torch.long)
        site, orig, table = built[0]
        cached = _CachedModulationDense(table, step_idx)
        step_idx.fill_(3)
        got = cached(self.all_conds[3:4])
        ref = orig(self.all_conds[3:4])
        self.assertEqual(tuple(got.shape), tuple(ref.shape))   # (1, 3*dim)
        self.assertEqual(got.dtype, ref.dtype)
        self.assertEqual(got.shape[-1], self.dim * 3)

    def test_step_index_selects_the_right_row(self):
        """Advancing step_idx must pick the matching precomputed step, not row 0."""
        built = _build(self.sites, self.all_conds)
        step_idx = torch.zeros(1, dtype=torch.long)
        site, orig, table = built[0]
        cached = _CachedModulationDense(table, step_idx)
        with torch.no_grad():
            for i in (0, 4, 9, 1):
                step_idx.fill_(i)
                self.assertTrue(torch.equal(cached(self.all_conds[i:i + 1]),
                                            orig(self.all_conds[i:i + 1])))

    def test_install_swaps_and_restores(self):
        """install_modulation_tables swaps dense -> cached for the block and restores
        the exact original modules after (candidate-only, oracle byte-identical)."""
        built = _build(self.sites, self.all_conds)
        step_idx = torch.zeros(1, dtype=torch.long)
        originals = [s.dense for s in self.sites]
        with install_modulation_tables(built, step_idx):
            for s in self.sites:
                self.assertIsInstance(s.dense, _CachedModulationDense)
        for s, orig in zip(self.sites, originals):
            self.assertIs(s.dense, orig)  # restored to the identical object

    def test_install_restores_on_exception(self):
        built = _build(self.sites, self.all_conds)
        step_idx = torch.zeros(1, dtype=torch.long)
        originals = [s.dense for s in self.sites]
        with self.assertRaises(RuntimeError):
            with install_modulation_tables(built, step_idx):
                raise RuntimeError("boom")
        for s, orig in zip(self.sites, originals):
            self.assertIs(s.dense, orig)

    def test_env_gate_default_on(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ENGINETAILOR_PI05_ADARMS_TABLE", None)
            self.assertTrue(adarms_table_enabled())
        for off in ("0", "off", "false", "no", ""):
            with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_ADARMS_TABLE": off}):
                self.assertFalse(adarms_table_enabled())
        for on in ("1", "on", "true", "yes"):
            with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_ADARMS_TABLE": on}):
                self.assertTrue(adarms_table_enabled())


if __name__ == "__main__":
    unittest.main()
