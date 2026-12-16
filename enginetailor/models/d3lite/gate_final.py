"""Registered d3-lite acceptance gate on the Apple GPU: the candidate's option probabilities against the FP32 oracle.

    python -m enginetailor.models.d3lite.gate_final [--candidate JSON|promoted] [--control] [--model DIR] [--out DIR]

One process per execution (oracle, stock, candidate), each run under both Metal locks with `collect.py` over the 48
gate cases; the candidate runs the set twice. `gate.gate` then applies R1 decisions, R2 drift (2x stock, floors) and
R3 sanity (finite, normalized, two byte-identical runs). The model directory is `--model` or `ENGINETAILOR_MODEL_DIR`.
`--control` judges a corrupted copy of the candidate (each case's probabilities reversed) with the unchanged rule and
passes only if the rule rejects it. Prints `MEASUREMENT_JSON {...}` and then `GATE PASS`/`GATE FAIL` or
`CONTROL PASS`/`CONTROL FAIL`.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from . import gate

ROOT = Path(__file__).resolve().parents[3]
LOCKS = ('/tmp/enginetailor-metal.lock', str(Path.home() / '.cache/enginetailor/metal-measure.lock'))
COLLECT_TIMEOUT_S = 1800


def collect(model, out, options, *, oracle=False, repeat=1):
    argv = [sys.executable, '-m', 'orchestrate.lock_run']
    for lock in LOCKS:
        argv += ['--lock', lock]
    argv += ['--', sys.executable, '-m', 'enginetailor.models.d3lite.collect', '--set', 'gate', '--model', str(model),
             '--out', str(out), '--options', options, '--repeat', str(repeat)]
    if oracle:
        argv.append('--oracle')
    subprocess.run(argv, cwd=ROOT, check=True, timeout=COLLECT_TIMEOUT_S)
    return gate.read_receipt(out)


def corrupted(receipt):
    """The control input: every case's option probabilities in reverse order (finite, normalized, repeatable)."""
    copy = json.loads(json.dumps(receipt))
    for case in copy['cases']:
        case['probabilities'] = case['probabilities'][::-1]
        case.pop('hex', None)
    return copy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', default='promoted')
    parser.add_argument('--control', action='store_true')
    parser.add_argument('--model', default=os.environ.get('ENGINETAILOR_MODEL_DIR'))
    parser.add_argument('--out')
    args = parser.parse_args()
    if not args.model:
        raise SystemExit('the d3-lite model directory is --model or ENGINETAILOR_MODEL_DIR')
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix='d3lite-gate-'))
    out.mkdir(parents=True, exist_ok=True)
    oracle = collect(args.model, out / 'oracle', '{}', oracle=True)
    stock = collect(args.model, out / 'stock', '{}', repeat=2)
    candidate = collect(args.model, out / 'candidate', args.candidate, repeat=2)
    judged = gate.gate(oracle, stock, corrupted(candidate) if args.control else candidate)
    passed = judged['verdict'].startswith('passed')
    judged.update(schema_version=1, control=args.control, candidate_options=candidate['options'],
                  model=candidate['model'], workload=candidate['workload'],
                  source_commit=subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                                               text=True).stdout.strip())
    (out / 'gate.json').write_text(json.dumps(judged, indent=1) + '\n')
    print('MEASUREMENT_JSON ' + json.dumps(judged, sort_keys=True), flush=True)
    ok = not passed if args.control else passed
    print(('CONTROL' if args.control else 'GATE') + (' PASS' if ok else ' FAIL'), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
