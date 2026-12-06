"""CPU tests for the decision rules. Run: python3 -m pytest -q scripts/test_rank_stats.py"""
import math, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank_stats

WEIGHTS = {'small': 135, 'large': 136, 'guard': 0}
BASE = {'small': 60.0, 'large': 120.0, 'guard': 550.0}


def blocks(speedup, n=20, seed=0, noise=0.01, outlier=None):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        order = rng.choice(['ABBA', 'BAAB'])
        calls = [{c: t * (1.0 if arm == 'A' else 1 / (1 + speedup)) * (1 + rng.gauss(0, noise)) for c, t in BASE.items()}
                 for arm in order]
        if outlier is not None and i == outlier:
            calls[order.index('B')] = {c: t * 10 for c, t in calls[order.index('B')].items()}
        out.append({'order': order, 'calls': calls})
    return out


def test_wilcoxon_exact_small_case():
    assert rank_stats.wilcoxon_greater([1, -2, 3, 4, 5]) == 3 / 32
    assert rank_stats.wilcoxon_greater([0.1] * 10) == 1 / 1024


def test_two_percent_gain_admitted_with_absolute_latencies():
    v = rank_stats.timing_verdict(blocks(0.02), WEIGHTS)
    assert v['admitted'] and abs(v['workload_gain'] - 0.02) < 0.01
    guard = v['cells']['guard']
    assert abs(guard['baseline_ms'] - 550) < 10 and 0 < guard['baseline_cv'] < 0.05


def test_one_pathological_block_does_not_flip_verdict():
    assert rank_stats.timing_verdict(blocks(0.02, outlier=3), WEIGHTS)['admitted']


def test_aa_is_usable_and_never_admitted():
    assert rank_stats.timing_verdict(blocks(0.0, seed=7), WEIGHTS, calibration=True)['usable']
    assert not rank_stats.timing_verdict(blocks(0.0, seed=7), WEIGHTS)['admitted']


def test_guard_regression_blocks_admission():
    bs = blocks(0.02)
    for b in bs:
        for arm, call in zip(b['order'], b['calls']):
            if arm == 'B':
                call['guard'] *= 1.05
    v = rank_stats.timing_verdict(bs, WEIGHTS)
    assert not v['no_cell_regression'] and not v['admitted']


def test_invalidation_is_arm_blind():
    calm = {'swapins': 5, 'swapouts': 9, 'swap_used': 100}
    assert not rank_stats.contaminated(calm, dict(calm))
    assert not rank_stats.contaminated(calm, {**calm, 'swapins': 50})
    assert rank_stats.contaminated(calm, {**calm, 'thermal': 1})
    assert rank_stats.contaminated({**calm, 'thermal': 2}, calm)


def test_invalidation_tolerates_bounded_background_paging():
    # A 16 GiB host running a ~11 GB model pages idle desktop memory every block.
    # The 2026-10-30 M4 DLite bench measured +11k..+59k swap-outs and +29..+130 MB
    # swap growth per block with within-arm spread under 3.1 %; it all voided.
    page = rank_stats.SWAP_PAGE_BYTES
    calm = {'swapouts': 1000, 'swap_used': 1766.0}
    within = rank_stats.MAX_BLOCK_SWAPOUT_MB * (1 << 20) // page
    assert not rank_stats.contaminated(calm, {**calm, 'swapouts': 1000 + within,
                                              'swap_used': 1766.0 + rank_stats.MAX_BLOCK_SWAP_GROWTH_MB})
    assert not rank_stats.contaminated(calm, {**calm, 'swap_used': 1700.0})
    assert rank_stats.contaminated(calm, {**calm, 'swapouts': 1001 + within})
    assert rank_stats.contaminated(calm, {**calm, 'swap_used': 1766.1 + rank_stats.MAX_BLOCK_SWAP_GROWTH_MB})


def test_invalidation_still_voids_the_measured_thrash_block():
    # Block 1 of the same bench: +457.8 MB swap growth, within-arm spread 3.9 %.
    assert rank_stats.contaminated({'swapouts': 25850086, 'swap_used': 1765.94},
                                   {'swapouts': 25889110, 'swap_used': 2223.69})


def test_budget_accepts_accepted_rounding_and_rejects_doubled_error():
    base, stock = {'l2': 1.0, 'worst_token_l2': 0.2}, {'l2': 1.1, 'worst_token_l2': 0.19}
    budget = rank_stats.quality_budget(base, stock)
    assert rank_stats.within_budget(base, budget) and rank_stats.within_budget(stock, budget)
    assert not rank_stats.within_budget({'l2': 2.2, 'worst_token_l2': 0.4}, budget)
