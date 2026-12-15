"""Run one d3-lite execution over the gate or timing set in one model process, and write `probs.json`.

    python -m enginetailor.models.d3lite.collect --options JSON|promoted [--oracle] --set gate|timing \\
        --model DIR --out DIR [--repeat 2]

One forward per case from `workload.json`'s token ids to the FP32 option probabilities, synchronized once at the end
of the set. `--repeat 2` runs the set twice and records whether the two runs are byte-identical (R3). The receipt is
small (no tensor files): per case the probabilities as floats and as the hex of their FP32 bytes, the decision index
and the top-2 margin, plus the arm id, its options, memory (peak RSS, MLX peak, active and cache) and the F16
conversion counts. `engine.memory_guard` runs after every case: a process over 8 GiB stops at that case, non-zero.

    {"arm", "options", "oracle", "set", "model_dir", "model": {sha256s}, "workload": {...},
     "memory": {"peak_rss_bytes", "peak_mlx_bytes", "active_bytes", "cache_bytes"}, "limits": {...},
     "weights": {...}, "gdn_path": {...},
     "repeat", "byte_identical", "cases": [{"id", "bucket", "count", "probabilities", "hex", "decision", "margin"}]}
"""
import argparse
import json
from pathlib import Path

WORKLOAD = Path(__file__).with_name('testdata') / 'workload.json'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--options', required=True)
    parser.add_argument('--oracle', action='store_true')
    parser.add_argument('--set', required=True, choices=('gate', 'timing'))
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--repeat', type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        raise SystemExit('--repeat must be at least 1')

    import mlx.core as mx
    import numpy as np
    from . import engine

    # One process holds one model and its arms under an 8 GiB MLX limit and a 1 GiB cache.
    engine.set_memory_limits(mx)
    options = engine.PROMOTED if args.options == 'promoted' else json.loads(args.options)
    workload = json.loads(WORKLOAD.read_text())
    cases = [c for c in workload['cases'] if args.set == 'gate' or c['timing']]
    model = engine.load(args.model, oracle=args.oracle)
    arm = engine.Arm(model, options, oracle=args.oracle)

    def run_set():
        rows = []
        for case in cases:
            p = arm.probabilities_array(case['token_ids'], case['option_count'])
            mx.eval(p)
            values = np.array(p[0, :case['option_count']].astype(mx.float32))
            engine.memory_guard(f'{case["id"]} ({case["tokens"]} tokens)')
            rows.append((case, values))
        return rows

    first = run_set()
    second = run_set() if args.repeat > 1 else None
    byte_identical = True if second is None else all(
        np.array_equal(a[1].view(np.uint32), b[1].view(np.uint32)) for a, b in zip(first, second))
    mx.synchronize()
    memory = engine.memory_guard('the end of the set')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases_out = []
    for case, values in first:
        order = values.argsort(kind='stable')
        top, second_best = int(order[-1]), (float(values[order[-2]]) if len(values) > 1 else 0.0)
        cases_out.append({'id': case['id'], 'bucket': case['bucket'], 'count': int(case['option_count']),
                          'probabilities': [float(v) for v in values], 'hex': values.tobytes().hex(),
                          'decision': int(values.argmax()), 'margin': float(values[top] - second_best)})
    receipt = {
        'arm': arm.id, 'options': arm.options, 'oracle': bool(args.oracle), 'set': args.set,
        'model_dir': str(args.model), 'model': model.sha256,
        'workload': {'path': str(WORKLOAD), 'cases': len(cases), 'sha256': engine.sha256_file(WORKLOAD)},
        'memory': memory, 'limits': {'mlx_bytes': engine.MEMORY_LIMIT, 'mlx_cache_bytes': engine.CACHE_LIMIT},
        'weights': arm.conversion or {}, 'gdn_path': arm.gdn_path(),
        'repeat': args.repeat, 'byte_identical': bool(byte_identical),
        'cases': cases_out,
    }
    (out / 'probs.json').write_text(json.dumps(receipt) + '\n')
    print(json.dumps({'arm': arm.id, 'set': args.set, 'cases': len(cases_out), 'repeat': args.repeat,
                      'byte_identical': bool(byte_identical), 'peak_mlx_bytes': receipt['memory']['peak_mlx_bytes'],
                      'gdn_path': receipt['gdn_path']}))


if __name__ == '__main__':
    main()
