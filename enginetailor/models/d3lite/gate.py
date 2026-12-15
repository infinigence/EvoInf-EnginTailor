"""d3-lite gate: a candidate's option probabilities against the FP32 oracle, with stock as the anchor.

CPU, standard library only (both host Pythons). Each `--X` is a directory holding a `collect.py` receipt
(`probs.json`), or the receipt itself:

    python -m enginetailor.models.d3lite.gate --oracle DIR --stock DIR --candidate DIR --out verdict.json

Rules (Graft COMPOSITION 8.6, unchanged):
- R1 decisions: where stock's decision equals the oracle's, the candidate's must equal it too. Where stock differs
  from the oracle (a near tie), either decision is allowed.
- R2 drift: the candidate's worst max_i |p_i - p_i^FP32| over the set is at most 2x stock's, floor 1e-4; its mean
  KL(p^FP32 || p) is at most 2x stock's, floor 1e-7.
- R3 sanity: finite probabilities, every row sums to 1 within 1e-6, and two runs of the arm are byte-identical (the
  receipt must carry the repeat and its equality).
- Exact: when every case is byte-identical to stock, `passed (exact)`.

Verdicts: `passed (exact)`, `passed (numerics differ; within budget)`, `candidate fails R1: ...`,
`candidate fails R2: ...`, `candidate fails R3: ...`.
"""
import argparse
import json
import math
from pathlib import Path

RATIO = 2.0
MAX_FLOOR = 1e-4
KL_FLOOR = 1e-7
SUM_TOLERANCE = 1e-6


def read_receipt(folder):
    path = Path(folder)
    if path.is_dir():
        path = path / 'probs.json'
    return json.loads(path.read_text())


def rows(receipt):
    return {case['id']: case for case in receipt['cases']}


def decision(probabilities):
    best = 0
    for i in range(1, len(probabilities)):
        if probabilities[i] > probabilities[best]:
            best = i
    return best


def max_delta(p, q):
    return max(abs(a - b) for a, b in zip(p, q))


def kl_divergence(p, q):
    """KL(p || q) with 0 log 0 = 0; q = 0 where p > 0 is infinite."""
    total = 0.0
    for a, b in zip(p, q):
        if a <= 0.0:
            continue
        if b <= 0.0:
            return math.inf
        total += a * math.log(a / b)
    return total


def finite(values):
    return all(math.isfinite(v) for v in values)


def check_r3(candidate):
    problems = []
    for case in candidate['cases']:
        p = case['probabilities']
        if not p:
            problems.append(f'{case["id"]}: no probabilities')
        elif not finite(p):
            problems.append(f'{case["id"]}: non-finite probability')
        elif abs(sum(p) - 1.0) > SUM_TOLERANCE:
            problems.append(f'{case["id"]}: probabilities sum to {sum(p)!r}, not 1 within {SUM_TOLERANCE}')
    if int(candidate.get('repeat', 1)) < 2:
        problems.append('the receipt is not a repeat of two runs')
    elif candidate.get('byte_identical') is not True:
        problems.append('two runs of the arm are not byte-identical')
    return {'passed': not problems, 'problems': problems, 'repeat': candidate.get('repeat'),
            'byte_identical': candidate.get('byte_identical')}


def byte_exact(candidate, stock):
    left, right = rows(candidate), rows(stock)
    for case_id, case in left.items():
        other = right[case_id]
        if 'hex' in case and 'hex' in other:
            if case['hex'] != other['hex']:
                return False
        elif case['probabilities'] != other['probabilities']:
            return False
    return True


def gate(oracle, stock, candidate):
    o, s, c = rows(oracle), rows(stock), rows(candidate)
    if set(o) != set(s) or set(o) != set(c):
        missing = {'oracle-stock': sorted(set(o) ^ set(s)), 'oracle-candidate': sorted(set(o) ^ set(c))}
        raise SystemExit(f'the three receipts cover different case sets: {missing}')
    r3 = check_r3(candidate)
    if not r3['passed']:
        return {'verdict': f'candidate fails R3: {r3["problems"][0]}', 'exact': False, 'r3': r3,
                'cases': len(c)}

    exact = byte_exact(candidate, stock)
    flips, near_ties, failures = [], 0, []
    deltas, kls = [], []
    for case_id, case in o.items():
        p_oracle, p_stock, p_candidate = case['probabilities'], s[case_id]['probabilities'], c[case_id]['probabilities']
        d_oracle, d_stock, d_candidate = decision(p_oracle), decision(p_stock), decision(p_candidate)
        deltas.append(max_delta(p_candidate, p_oracle))
        kls.append(kl_divergence(p_oracle, p_candidate))
        if d_stock != d_oracle:
            near_ties += 1
            flips.append({'case': case_id, 'oracle': d_oracle, 'stock': d_stock, 'candidate': d_candidate})
        elif d_candidate != d_oracle:
            failures.append({'case': case_id, 'oracle': d_oracle, 'stock': d_stock, 'candidate': d_candidate})
    r1 = {'passed': not failures, 'checked': len(o) - near_ties, 'stock_near_ties': near_ties,
          'failures': failures, 'flips': flips}

    stock_deltas = [max_delta(s[k]['probabilities'], o[k]['probabilities']) for k in o]
    stock_kls = [kl_divergence(o[k]['probabilities'], s[k]['probabilities']) for k in o]
    worst_candidate, worst_stock = max(deltas), max(stock_deltas)
    max_budget = max(RATIO * worst_stock, MAX_FLOOR)
    mean_kl_candidate, mean_kl_stock = sum(kls) / len(kls), sum(stock_kls) / len(stock_kls)
    kl_budget = max(RATIO * mean_kl_stock, KL_FLOOR)
    r2_problems = []
    if worst_candidate > max_budget:
        r2_problems.append(f'worst max|dp| {worst_candidate:.3e} exceeds {max_budget:.3e} '
                           f'(2 x stock {worst_stock:.3e}, floor {MAX_FLOOR:.0e})')
    if mean_kl_candidate > kl_budget:
        r2_problems.append(f'mean KL {mean_kl_candidate:.3e} exceeds {kl_budget:.3e} '
                           f'(2 x stock {mean_kl_stock:.3e}, floor {KL_FLOOR:.0e})')
    r2 = {'passed': not r2_problems, 'problems': r2_problems, 'candidate_max_delta': worst_candidate,
          'stock_max_delta': worst_stock, 'max_budget': max_budget, 'candidate_mean_kl': mean_kl_candidate,
          'stock_mean_kl': mean_kl_stock, 'kl_budget': kl_budget}

    if exact:
        verdict = 'passed (exact)'
    elif not r1['passed']:
        failure = failures[0]
        verdict = (f'candidate fails R1: case {failure["case"]} decides {failure["candidate"]} '
                   f'where the oracle decides {failure["oracle"]} (stock agrees with the oracle)')
    elif not r2['passed']:
        verdict = f'candidate fails R2: {r2_problems[0]}'
    else:
        verdict = 'passed (numerics differ; within budget)'
    return {'verdict': verdict, 'exact': exact, 'cases': len(o), 'r1': r1, 'r2': r2, 'r3': r3}


def main():
    parser = argparse.ArgumentParser()
    for flag in ('--oracle', '--stock', '--candidate'):
        parser.add_argument(flag, required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    result = gate(read_receipt(args.oracle), read_receipt(args.stock), read_receipt(args.candidate))
    Path(args.out).write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps({'verdict': result['verdict'], 'exact': result['exact'], 'cases': result['cases'],
                      'r1_failures': len(result.get('r1', {}).get('failures', [])),
                      'worst_max_delta': result.get('r2', {}).get('candidate_max_delta')}))


if __name__ == '__main__':
    main()
