"""Prospective named measurement jobs and numeric request allowances."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


JOB_KINDS = {'correctness', 'timing', 'end_to_end', 'profiling'}



def compile_plan(path: Path, *, root: Path) -> dict:
    """Freeze prospective named jobs and request allowances in the TASK contract."""
    path, root = Path(path), root.resolve()
    if path.is_absolute() or '..' in path.parts or (root / path).is_symlink():
        raise ValueError('measurement_plan must be a regular repository-relative file')
    source = root / path
    if not source.is_file() or not source.resolve().is_relative_to(root):
        raise ValueError('measurement_plan is unavailable inside the repository')
    raw = source.read_bytes()
    plan = json.loads(raw)

    def fields(value, required, label):
        if not isinstance(value, dict) or set(value) != set(required.split()):
            raise ValueError(f'{label} requires exactly: {required}')

    def count(value, label, minimum=0):
        if type(value) is not int or value < minimum:
            raise ValueError(f'{label} must be an integer >= {minimum}')

    fields(plan, 'schema_version worker verification jobs', 'measurement plan')
    if type(plan['schema_version']) is not int or plan['schema_version'] != 1:
        raise ValueError('unsupported measurement plan schema')
    fields(plan['worker'], 'request_limit model_request_limit', 'worker budget')
    fields(plan['verification'], 'request_limit model_request_limit model_requests timeout_seconds', 'verification budget')
    for role in ('worker', 'verification'):
        count(plan[role]['request_limit'], role + ' request limit', 1)
        count(plan[role]['model_request_limit'], role + ' model request limit')
    count(plan['verification']['model_requests'], 'verification model requests')
    count(plan['verification']['timeout_seconds'], 'verification timeout', 1)
    if plan['verification']['model_requests'] > plan['verification']['model_request_limit']:
        raise ValueError('verification does not fit its model-request allowance')
    if not isinstance(plan['jobs'], dict) or not plan['jobs']:
        raise ValueError('measurement plan requires named jobs')
    for name, job in plan['jobs'].items():
        if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_-]{0,63}', name):
            raise ValueError('invalid measurement job name')
        fields({key: value for key, value in job.items() if key != 'source_policy'} if isinstance(job, dict) else job,
               'kind argv request_limit model_requests timeout_seconds', 'measurement job')
        source_policy = job.get('source_policy', 'frozen')
        if not isinstance(source_policy, str) or source_policy not in {'frozen', 'task'}:
            raise ValueError('measurement source_policy must be frozen or task')
        if not isinstance(job['kind'], str) or job['kind'] not in JOB_KINDS:
            raise ValueError('unsupported measurement job kind')
        count(job['request_limit'], 'job request limit', 1)
        count(job['model_requests'], 'job model requests')
        count(job['timeout_seconds'], 'job timeout', 1)
        if job['model_requests'] > plan['worker']['model_request_limit']:
            raise ValueError('job does not fit its model-request allowance')
        argv = job['argv']
        if (not isinstance(argv, list) or not argv or any(not isinstance(word, str) or not word
                or any(ord(char) < 32 for char in word) for word in argv)):
            raise ValueError('measurement job requires a fixed nonempty argv')
        if argv[0] not in {'python', 'nsys', 'ncu', 'xcrun'} or '-c' in argv:
            raise ValueError('measurement job must use a declared Python or profiling tool, never a shell')
        for word in argv:
            if ('{' in word or '}' in word) and word not in {'{candidate}', '{round}', '{workspace}', '{output}'}:
                raise ValueError('unsupported measurement job substitution')
    return {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(), **plan}
