"""Paired timing of a d3-lite candidate against a baseline in one model process (both Metal locks held by the caller).

    python -m enginetailor.models.d3lite.bench --model DIR --out DIR [--baseline JSON] [--candidate JSON|promoted] \
        [--twin] [--blocks 12] [--max-blocks 16] [--calls 5]

Arms share one `engine.load`. Each arm gets a warmup pass over the timing cases. A block visits the arms in a
shuffled order and then its reverse, so every pair is ABBA or BAAB; a visit runs `--calls` synchronized calls per
case and keeps their median. A block with swap writes, swap growth or thermal pressure is void, and blocks continue
until `--blocks` are valid or `--max-blocks` have run. `--twin` adds a second copy of the baseline as an A/A
control. The verdict is `rank_stats.timing_verdict` (one-sided exact Wilcoxon on per-block log ratios, per-case
regression guard) with every timing case weighted 1. Every call's probabilities must stay byte-identical to the
arm's warmup. This tool reports timing only; quality is `gate.py`.
"""
import argparse
import importlib.util
import json
import os
import random
import re
import statistics
import subprocess
import time
from pathlib import Path

from .collect import WORKLOAD

ROOT = Path(__file__).resolve().parents[3]
RANK_STATS = ROOT / 'skills/enginetailor-measurement-design/scripts/rank_stats.py'


def rank_stats():
    spec = importlib.util.spec_from_file_location('rank_stats', RANK_STATS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _out(argv):
    return subprocess.run(argv, capture_output=True, text=True).stdout


def host_snapshot():
    """Swap-out pages, swap used (MB), OS thermal pressure level and load averages."""
    vm = _out(['/usr/bin/vm_stat'])
    swapouts = int(re.search(r'Swapouts:\s+(\d+)', vm).group(1))
    swap_used = float(re.search(r'used = ([\d.]+)M', _out(['/usr/sbin/sysctl', '-n', 'vm.swapusage'])).group(1))
    thermal = re.search(r'(\d+)\s*$', _out(['/usr/bin/notifyutil', '-g', 'com.apple.system.thermalpressurelevel']))
    return {'epoch': time.time(), 'swapouts': swapouts, 'swap_used': swap_used,
            'thermal': int(thermal.group(1)) if thermal else 0, 'load': list(os.getloadavg())}


def pair(block, a, b):
    """The two arms' visits of one palindromic block, as a rank_stats ABBA/BAAB block (A = a)."""
    seq = [(arm, calls) for arm, calls in zip(block['order'], block['calls']) if arm in (a, b)]
    return {'order': ''.join('A' if arm == a else 'B' for arm, _ in seq), 'calls': [calls for _, calls in seq]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--baseline', default='{}')
    parser.add_argument('--candidate', default='promoted')
    parser.add_argument('--twin', action='store_true')
    parser.add_argument('--blocks', type=int, default=12)
    parser.add_argument('--max-blocks', type=int, default=16)
    parser.add_argument('--calls', type=int, default=5)
    args = parser.parse_args()

    import mlx.core as mx
    import numpy as np
    from . import engine

    engine.set_memory_limits(mx)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    cases = [c for c in json.loads(WORKLOAD.read_text())['cases'] if c['timing']]
    candidate = engine.PROMOTED if args.candidate == 'promoted' else json.loads(args.candidate)
    specs = [('baseline', json.loads(args.baseline)), ('candidate', candidate)]
    if args.twin:
        specs.append(('twin', json.loads(args.baseline)))
    model = engine.load(args.model)
    arms, warm = {}, {}

    def visit(arm, calls):
        times, last = {}, {}
        for case in cases:
            samples = []
            for _ in range(calls):
                start = time.perf_counter()
                p = arm.probabilities_array(case['token_ids'], case['option_count'])
                mx.eval(p)
                samples.append(1e3 * (time.perf_counter() - start))
            times[case['id']] = statistics.median(samples)
            last[case['id']] = np.array(p[0, :case['option_count']].astype(mx.float32))
        return times, last

    for name, options in specs:
        arms[name] = engine.Arm(model, options)
        _, warm[name] = visit(arms[name], 1)
        engine.memory_guard(f'the warmup of {name}')

    stats = rank_stats()
    rng = random.SystemRandom()
    blocks = []
    while sum(not b['contaminated'] for b in blocks) < args.blocks and len(blocks) < args.max_blocks:
        first = list(arms)
        rng.shuffle(first)
        order = first + first[::-1]
        before = host_snapshot()
        calls, stable = [], True
        for name in order:
            times, last = visit(arms[name], args.calls)
            engine.memory_guard(f'{name} in block {len(blocks) + 1}')
            calls.append(times)
            stable &= all(np.array_equal(last[c['id']], warm[name][c['id']]) for c in cases)
        after = host_snapshot()
        blocks.append({'order': order, 'calls': calls, 'stable': stable, 'host_before': before, 'host_after': after,
                       'contaminated': stats.contaminated(before, after)})
        print(json.dumps({'block': len(blocks), 'contaminated': blocks[-1]['contaminated'],
                          'suite_ms': {n: round(sum(c.values()), 2) for n, c in zip(order, calls)}}), flush=True)

    valid = [b for b in blocks if not b['contaminated']]
    weights = {c['id']: 1 for c in cases}
    verdicts = {name: stats.timing_verdict([pair(b, 'baseline', name) for b in valid], weights,
                                           calibration=name == 'twin')
                for name in arms if name != 'baseline'} if len(valid) >= 2 else {}
    loads = [s['load'][0] for b in blocks for s in (b['host_before'], b['host_after'])]
    report = {'model': model.sha256, 'workload_sha256': engine.sha256_file(WORKLOAD),
              'arms': {n: arms[n].options for n in arms}, 'calls_per_visit': args.calls,
              'valid_blocks': len(valid), 'blocks': blocks, 'all_stable': all(b['stable'] for b in blocks),
              'contended': max(loads) > 4.0, 'max_load_1m': max(loads), 'verdicts': verdicts,
              'memory': engine.memory_guard('the end of the session')}
    (out / 'bench.json').write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({'valid_blocks': len(valid), 'all_stable': report['all_stable'], 'contended': report['contended'],
                      'verdicts': {n: {k: v[k] for k in ('workload_gain', 'p_faster', 'admitted', 'usable') if k in v}
                                   for n, v in verdicts.items()}}))


if __name__ == '__main__':
    main()
