"""Estimate how often an admission rule admits a true gain, from A/A blocks. Stdlib only.

Resamples whole A/A blocks (keeping cross-cell correlation), swaps the A/B labels of
each drawn block at random so the null is exactly centred (a realized A/A offset is
not carried into the simulation), scales the B arm by 1/(1+gain) and applies the
rule. Gain 0 gives the false-admission rate.

    python3 admission_power.py RECEIPT.json [--effects 0,0.01,0.02,0.05] [--blocks N]

RECEIPT is any JSON object that contains 'blocks' (and 'weights') at the top level
or under 'timing'/'result'. Blocks marked "contaminated" are dropped. --rule
all-pairs evaluates "every block faster in every scored cell" for comparison.
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank_stats


def load(path):
    data = json.loads(Path(path).read_text())
    while 'blocks' not in data:
        inner = next((data[k] for k in ('timing', 'result') if isinstance(data.get(k), dict)), None)
        if inner is None:
            raise ValueError('receipt has no blocks')
        data = inner
    weights = data.get('weights') or data.get('timing', {}).get('weights')
    return [b for b in data['blocks'] if not b.get('contaminated')], weights


SWAP = {'ABBA': 'BAAB', 'BAAB': 'ABBA'}


def draw(rng, blocks):
    block = rng.choice(blocks)
    return {'order': SWAP[block['order']], 'calls': block['calls']} if rng.random() < 0.5 else block


def scaled(block, gain):
    calls = [{c: (t / (1 + gain) if arm == 'B' else t) for c, t in call.items()}
             for arm, call in zip(block['order'], block['calls'])]
    return {'order': block['order'], 'calls': calls}


def all_pairs(blocks, weights):
    scored = [c for c, w in weights.items() if w]
    return all(rank_stats.block_arms(b)['A'][c] > rank_stats.block_arms(b)['B'][c] for b in blocks for c in scored)


def power(blocks, weights, gain, n, draws, rule, seed):
    rng = random.Random(seed)
    hits = 0
    for _ in range(draws):
        sample = [scaled(draw(rng, blocks), gain) for _ in range(n)]
        hits += all_pairs(sample, weights) if rule == 'all-pairs' else rank_stats.timing_verdict(sample, weights)['admitted']
    return hits / draws


def calibration_usable(blocks, weights, n, draws, seed):
    """How often a healthy apparatus (resampled A/A) is called usable by the calibration rule."""
    rng = random.Random(seed)
    return sum(rank_stats.timing_verdict([draw(rng, blocks) for _ in range(n)], weights, calibration=True)['usable']
               for _ in range(draws)) / draws


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('receipt')
    p.add_argument('--effects', default='0,0.005,0.01,0.02,0.05')
    p.add_argument('--blocks', type=int, help='blocks per simulated run (default: as in the receipt)')
    p.add_argument('--draws', type=int, default=2000)
    p.add_argument('--rule', choices=['wilcoxon', 'all-pairs'], default='wilcoxon')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args(argv)
    blocks, weights = load(a.receipt)
    n = a.blocks or len(blocks)
    rows = []
    for gain in (float(x) for x in a.effects.split(',')):
        single = power(blocks, weights, gain, n, a.draws, a.rule, a.seed)
        rows.append({'true_gain': gain, 'admit_one_run': single, 'admit_with_confirmation': single * single})
    report = {'rule': a.rule, 'aa_blocks': len(blocks), 'blocks_per_run': n, 'draws': a.draws, 'weights': weights,
              'calibration_usable_rate': calibration_usable(blocks, weights, n, a.draws, a.seed),
              'rows': rows, 'note': 'gain 0 row is the false-admission rate; aim for >= 0.8 at the target effect '
                                    'and a calibration_usable_rate near 0.95'}
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    main()
