"""Decision rules for operator/layer timing and correctness. Stdlib only.

Blocks: each block runs every cell once per call in ABBA or BAAB order, where A is
the baseline (current frontier) and B the candidate. A block's workload time per
arm is sum(weight * geometric-mean cell time). Admission uses the exact one-sided
Wilcoxon signed-rank test on per-block log(A/B), which a few pathological calls
cannot dominate, plus a per-cell guard against significant regressions. Quality
compares errors against a frozen higher-precision oracle, never against one
implementation's rounding.

Block format: {'order': 'ABBA'|'BAAB', 'calls': [{cell: ms}, ... four dicts]}.
Copy this file into a judge and pin it by hash; it has no project imports.
"""
import math
from functools import lru_cache

ALPHA = 0.05
MAX_CELL_SLOWDOWN = 0.01      # a cell regresses if significantly slower by more than 1%
QUALITY_SLACK = 0.05          # error budget = 1.05 * worst accepted implementation


def cv(values):
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) / mean


def median(values):
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


@lru_cache(maxsize=None)
def _null_counts(ranks):
    """Number of sign assignments reaching each W+ for a multiset of doubled ranks."""
    counts = {0: 1}
    for r in ranks:
        nxt = dict(counts)
        for total, c in counts.items():
            nxt[total + r] = nxt.get(total + r, 0) + c
        counts = nxt
    return tuple(sorted(counts.items()))


def wilcoxon_greater(diffs):
    """Exact P(W+ >= observed) under the symmetric null. Zeros are dropped."""
    d = [x for x in diffs if x != 0]
    if not d:
        return 1.0
    order = sorted(range(len(d)), key=lambda i: abs(d[i]))
    ranks = [0] * len(d)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = i + j + 2   # twice the average 1-based rank keeps ties integral
        i = j + 1
    observed = sum(r for r, x in zip(ranks, d) if x > 0)
    counts = _null_counts(tuple(sorted(ranks)))   # without ties this depends only on n, so it is cached
    return sum(c for total, c in counts if total >= observed) / 2 ** len(d)


def hodges_lehmann(diffs):
    return median([(a + b) / 2 for i, a in enumerate(diffs) for b in diffs[i:]])


def block_arms(block):
    """Per-cell geometric mean of the two calls of each arm in one block."""
    out = {'A': {}, 'B': {}}
    for arm in 'AB':
        calls = [c for a, c in zip(block['order'], block['calls']) if a == arm]
        for cell in calls[0]:
            out[arm][cell] = math.sqrt(calls[0][cell] * calls[1][cell])
    return out


def timing_verdict(blocks, weights, calibration=False):
    """blocks: valid (uncontaminated) blocks. weights: {cell: production call share}; 0 = guard only."""
    agg, per_cell, ms = [], {cell: [] for cell in weights}, {cell: ([], []) for cell in weights}
    for block in blocks:
        arms = block_arms(block)
        a = sum(w * arms['A'][c] for c, w in weights.items() if w)
        b = sum(w * arms['B'][c] for c, w in weights.items() if w)
        agg.append(math.log(a / b))
        for c in weights:
            per_cell[c].append(math.log(arms['A'][c] / arms['B'][c]))
            ms[c][0].append(arms['A'][c])
            ms[c][1].append(arms['B'][c])
    p = wilcoxon_greater(agg)
    p_reverse = wilcoxon_greater([-x for x in agg])
    cells = {c: {'baseline_ms': median(ms[c][0]), 'candidate_ms': median(ms[c][1]),
                 'baseline_cv': cv(ms[c][0]), 'candidate_cv': cv(ms[c][1]),
                 'median_gain': math.expm1(median(v)), 'p_faster': wilcoxon_greater(v),
                 'p_slower': wilcoxon_greater([-x for x in v])} for c, v in per_cell.items()}
    result = {'blocks': len(blocks), 'workload_gain': math.expm1(hodges_lehmann(agg)),
              'p_faster': p, 'p_slower': p_reverse, 'cells': cells}
    cell_alpha = ALPHA / len(cells)   # Bonferroni over cells
    if calibration:
        # Family of directional tests (workload and every cell, both ways); Bonferroni keeps
        # the chance of calling a healthy apparatus unusable at or below ALPHA.
        tests = [p, p_reverse] + [x[k] for x in cells.values() for k in ('p_faster', 'p_slower')]
        result['usable'] = min(tests) > ALPHA / len(tests)
    else:
        result['no_cell_regression'] = not any(x['p_slower'] <= cell_alpha and x['median_gain'] < -MAX_CELL_SLOWDOWN
                                               for x in cells.values())
        result['admitted'] = p <= ALPHA and result['workload_gain'] > 0 and result['no_cell_regression']
    return result


# Owner amendment 2026-10-30: a 16 GiB host running a ~11 GB model pages idle desktop
# memory every block, so "any swap-out or any swap growth" voided every block of a
# clean bench (M4 DLite: +11k..+59k swap-outs, +29..+130 MB growth, within-arm
# spread under 3.1 %). A block is void only past these bounds; the measured
# thrash block (+458 MB) still is.
SWAP_PAGE_BYTES = 16384          # Apple silicon VM page; vm_stat "Swapouts" counts pages
MAX_BLOCK_SWAPOUT_MB = 1024      # swap-out traffic tolerated during one block
MAX_BLOCK_SWAP_GROWTH_MB = 256   # growth of vm.swapusage "used" tolerated during one block


def contaminated(before, after):
    """Arm-blind invalidation: heavy paging or thermal pressure during the block.

    A block is void when its swap-out traffic exceeds MAX_BLOCK_SWAPOUT_MB, swap
    used grows by more than MAX_BLOCK_SWAP_GROWTH_MB, or the OS thermal pressure
    level (optional 'thermal' key, 0 = nominal) is above 0 at either end.
    Swap-ins are not counted: idle desktop processes (including the agent
    driving the experiment) page their own memory back in continuously.
    """
    swapped_out = (after['swapouts'] - before['swapouts']) * SWAP_PAGE_BYTES / (1 << 20)
    grew = after['swap_used'] - before['swap_used']
    return (swapped_out > MAX_BLOCK_SWAPOUT_MB or grew > MAX_BLOCK_SWAP_GROWTH_MB
            or before.get('thermal', 0) > 0 or after.get('thermal', 0) > 0)


def error_metrics(diff_rows):
    """diff_rows: per-token L2 norms of (output - oracle). Returns total and worst-token L2."""
    return {'l2': math.sqrt(sum(x * x for x in diff_rows)), 'worst_token_l2': max(diff_rows)}


def quality_budget(base, stock):
    """Budget per case from the two accepted implementations (current best and stock)."""
    return {k: (1 + QUALITY_SLACK) * max(base[k], stock[k]) for k in ('l2', 'worst_token_l2')}


def within_budget(metrics, budget):
    return all(metrics[k] <= budget[k] for k in budget)
