"""Reconstruct the optimization incumbent from immutable trusted judge receipts.

Only the external evaluator writes these receipts. This module does not accept
Agent summaries, change a gate, or grant deployment qualification.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current_best(root: Path, seed: str, config_sha: str) -> dict:
    candidates = []
    for path in sorted(root.glob('*/receipt.json')):
        receipt = json.loads(path.read_text())
        if receipt.get('status') != 'PASS' or receipt.get('final_quality_qualified'):
            continue
        if receipt.get('config_sha256') != config_sha:
            raise ValueError('accepted history belongs to another configuration; explicit migration required')
        # Historical receipts lack a baseline identity: never guess their order.
        if receipt.get('acceptance_scope') != 'independent_incremental':
            raise ValueError('legacy PASS requires reviewed incumbent migration: ' + str(path))
        proofs = receipt.get('verification_files', {})
        if not proofs or receipt.get('verified_roles') != ['worker', 'verifier']:
            raise ValueError('PASS lacks independent verification evidence')
        for relative, expected in proofs.items():
            evidence = (path.parent / relative).resolve()
            if not evidence.is_relative_to(path.parent.resolve()) or digest(evidence) != expected:
                raise ValueError('accepted evidence changed: ' + str(evidence))
        candidates.append((path, receipt))
    best, chain = seed, []
    seen = {seed}
    while candidates:
        next_candidates = [(p, r) for p, r in candidates if r.get('baseline_commit') == best]
        if not next_candidates:
            raise ValueError('accepted history does not form a chain from the seed')
        if len(next_candidates) != 1:
            raise ValueError('ambiguous accepted successors; owner review required')
        path, receipt = next_candidates[0]
        best = receipt['candidate_commit']
        if best in seen:
            raise ValueError('accepted history contains a cycle')
        seen.add(best)
        chain.append({'commit': best, 'receipt': str(path), 'sha256': digest(path)})
        candidates.remove((path, receipt))
    return {'seed_commit': seed, 'best_commit': best, 'accepted': chain,
            'deployment_qualified': False}
