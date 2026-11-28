#!/usr/bin/env python3
"""Bounded Metal tool calls and explicit-schema evidence reports. Stdlib only."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import time
import xml.etree.ElementTree as ET

UNITS = {'ns': 1, 'us': 1000, 'µs': 1000, 'ms': 1000000, 's': 1000000000}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def new_run(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def execute(argv, out, timeout, env=None):
    """Kill this command's process group on timeout; preserve every failure."""
    start = time.monotonic()
    info = {'argv': argv, 'started_utc': stamp(), 'timeout_seconds': timeout}
    proc = None
    with (out / 'stdout.txt').open('xb') as stdout, (out / 'stderr.txt').open('xb') as stderr:
        try:
            proc = subprocess.Popen(argv, stdout=stdout, stderr=stderr,
                                    stdin=subprocess.DEVNULL, env=env, start_new_session=True)
            try:
                info['returncode'] = proc.wait(timeout=timeout)
                info['status'] = 'command_succeeded' if proc.returncode == 0 else 'command_failed'
            except subprocess.TimeoutExpired:
                info['status'] = 'timed_out'
        except OSError as exc:
            info.update(status='launch_failed', error=str(exc))
        finally:
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=3)
                info['returncode'] = proc.returncode
    info.update(elapsed_seconds=time.monotonic() - start, ended_utc=stamp())
    save(out / 'command.json', info)
    return info


def developer_env(directory):
    env = dict(os.environ)
    if directory:
        env['DEVELOPER_DIR'] = str(Path(directory).resolve())
    return env


def doctor(args):
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError('Timeout must be finite and positive')
    out = new_run(args.out)
    env = developer_env(args.developer_dir)
    probes = {
        'selected_developer_dir': ['/usr/bin/xcode-select', '-p'],
        'xcode_version': ['/usr/bin/xcodebuild', '-version'],
        'xctrace_templates': ['/usr/bin/xcrun', 'xctrace', 'list', 'templates'],
        'gpudebug_help': ['/usr/bin/gpudebug', '--help'],
        'gpucapture_help': ['/usr/bin/gpucapture', 'start', '--help'],
        'metalperftrace_help': ['/usr/bin/metalperftrace', 'overview', '--help'],
    }
    rows = {}
    for name, argv in probes.items():
        sub = new_run(out / name)
        rows[name] = execute(argv, sub, args.timeout, env)
    report = {'schema': 'metal-profile.doctor.v1', 'utc': stamp(),
              'platform': platform.platform(), 'machine': platform.machine(),
              'developer_dir_override': args.developer_dir,
              'probes': rows, 'gpu_workload_executed': False,
              'capture_verified': False, 'replay_verified': False,
              'note': 'Help success only proves the CLI starts. It does not prove capture, counters, replay or model attribution.'}
    save(out / 'doctor.json', report)
    print(json.dumps({'output': str(out), 'statuses': {k:v['status'] for k,v in rows.items()}}))


@contextmanager
def metal_lock(path, borrowed_fd=None):
    """Borrow only an inherited descriptor to the same lock; never release its lease."""
    owned = borrowed_fd is None
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600) if owned else borrowed_fd
    try:
        a, b = os.fstat(fd), os.stat(path)
        if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
            raise ValueError('Inherited lock descriptor does not match the shared lock')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        if owned:
            os.close(fd)


def command_for(args, out):
    trace = str(Path(args.trace).resolve()) if args.trace else None
    if args.backend == 'xctrace':
        if not args.pid or args.pid <= 0:
            raise ValueError('xctrace capture requires the authorized target PID')
        return ['/usr/bin/xcrun', 'xctrace', 'record', '--template', args.template,
                '--time-limit', f'{args.window}s', '--output', str(out/'capture.trace'),
                '--attach', str(args.pid)]
    if args.backend == 'gpudebug':
        if not trace or not Path(trace).exists():
            raise ValueError('An existing .gputrace is required')
        # Opening a trace can start a GPU replayer even for navigation.
        return ['/usr/bin/gpudebug', '--oneshot', '--timeout', str(math.ceil(args.timeout)),
                '--json', '-q', '-t', trace, '-o', str(out/'resources'),
                '-c', 'profile load', '-c', 'go /performance/commands', '-c', 'list --all',
                '-c', 'go /performance/shaders', '-c', 'list --all',
                '-c', 'go /performance/timeline/shaders', '-c', 'list --all']
    if args.backend == 'xctrace-export':
        if not trace or not Path(trace).exists():
            raise ValueError('An existing .trace is required')
        selection = ['--xpath', args.xpath] if args.xpath else ['--toc']
        return ['/usr/bin/xcrun', 'xctrace', 'export', '--input', trace,
                '--output', str(out/'export.xml'), *selection]
    if not trace or not Path(trace).exists():
        raise ValueError('An existing metalperftrace trace is required')
    return ['/usr/bin/metalperftrace', 'overview', '--json', '--json-include-timeline', trace]


def collect(args):
    out = new_run(args.out)
    receipt = {'schema': 'metal-profile.collection.v1', 'utc': stamp(),
               'backend': args.backend, 'authority': args.authority,
               'source_commit': args.source_commit, 'case': args.case,
               'source_file': str(Path(args.source).resolve()), 'source_sha256': None,
               'source_binding': 'caller_labels_require_trusted_receipt_verification',
               'input_trace': args.trace, 'pid': args.pid, 'window_seconds': args.window,
               'original_deadline': args.deadline, 'developer_dir_override': args.developer_dir,
               'status': 'planned', 'parsed': False, 'ordinary_latency_sample': False,
               'note': 'No candidate acceptance, stable gain or operator attribution follows from command success.'}
    try:
        receipt['source_sha256'] = sha(args.source)
        if not all(math.isfinite(v) and v > 0 for v in (args.timeout, args.window)):
            raise ValueError('Window and timeout must be finite and positive')
        argv = command_for(args, out)
        receipt['argv'] = argv
        if args.execute:
            if not args.authority.strip() or not args.lock or not args.deadline:
                raise ValueError('Execution requires authority, shared lock and absolute deadline')
            deadline = datetime.fromisoformat(args.deadline.replace('Z', '+00:00'))
            if deadline.utcoffset() is None:
                raise ValueError('Deadline must include a timezone')
            remaining = deadline.timestamp() - time.time()
            if args.timeout + 5 > remaining:
                raise ValueError('Insufficient original time budget; no command started')
            with metal_lock(args.lock, args.lock_fd):
                result = execute(argv, out, args.timeout, developer_env(args.developer_dir))
            receipt.update(status=result['status'], command=result)
            receipt['source_unchanged'] = sha(args.source) == receipt['source_sha256']
            if not receipt['source_unchanged']:
                receipt['status'] = 'source_changed'
    except (OSError, ValueError) as exc:
        receipt.update(status='blocked', error=str(exc))
    finally:
        save(out/'receipt.json', receipt)
    print(json.dumps({'output': str(out), 'status': receipt['status']}))
    return 0 if receipt['status'] in ('planned', 'command_succeeded') else 2


def pointer(obj, path):
    if path == '':
        return obj
    if not path.startswith('/'):
        raise ValueError('JSON pointers must start with /')
    for part in path[1:].split('/'):
        part = part.replace('~1', '/').replace('~0', '~')
        if isinstance(obj, list):
            if not part.isascii() or not part.isdecimal() or (len(part) > 1 and part[0] == '0'):
                raise ValueError('Invalid JSON Pointer array index')
            obj = obj[int(part)]
        else:
            obj = obj[part]
    return obj


def json_documents(text):
    decoder = json.JSONDecoder()
    docs = []
    while text.strip():
        text = text.lstrip()
        obj, end = decoder.raw_decode(text)
        docs.append(obj)
        text = text[end:]
    return docs


def raw_rows(path, mapping):
    text = Path(path).read_text()
    if mapping['format'] == 'json':
        rows = []
        for doc in json_documents(text):
            selected = pointer(doc, mapping['rows'])
            if not isinstance(selected, list):
                raise ValueError('Mapped rows are not an array')
            rows.extend(selected)
        return rows
    if mapping['format'] != 'xctrace-xml':
        raise ValueError('Unsupported format; provide an explicit tested adapter')
    if '<!DOCTYPE' in text or '<!ENTITY' in text:
        raise ValueError('XML entities are not accepted')
    root = ET.fromstring(text)
    ids = {e.attrib['id']: e for e in root.iter() if 'id' in e.attrib}
    def value(e, seen=None):
        seen = set() if seen is None else seen
        if 'ref' in e.attrib:
            key = e.attrib['ref']
            if key in seen or key not in ids:
                raise ValueError('Unresolved/cyclic xctrace reference: '+key)
            return value(ids[key], seen | {key})
        # Numeric body is the raw value; fmt is display text, not a timestamp unit.
        return (e.text or '').strip() or e.attrib.get('fmt', '')
    return [{str(i): value(e) for i, e in enumerate(row)} for row in root.findall(mapping['rows'])]


def number(value):
    if isinstance(value, bool):
        raise ValueError('Boolean is not a duration')
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Non-finite number')
    return result


def normalize(args):
    mapping = json.loads(Path(args.mapping).read_text())
    if mapping.get('unit') not in UNITS or mapping.get('kind') not in ('gpu_dispatch', 'host_span', 'gpu_profile_cost'):
        raise ValueError('Explicit supported unit and event kind required')
    if not mapping.get('unit_evidence') or not mapping.get('scope_evidence'):
        raise ValueError('Document the tool schema unit and row scope, not a guessed unit/kind')
    rows = raw_rows(args.raw, mapping)
    if not rows:
        raise ValueError('No matching rows; do not interpret an empty export as zero work')
    fields = mapping['fields']
    events = []
    errors = []
    for i, row in enumerate(rows):
        try:
            get = lambda key: pointer(row, fields[key])
            name = get('name')
            if not isinstance(name, str) or not name.strip():
                raise ValueError('Missing event name')
            factor = UNITS[mapping['unit']]
            start = number(get('start')) * factor if 'start' in fields else None
            end = number(get('end')) * factor if 'end' in fields else None
            duration = number(get('duration')) * factor if 'duration' in fields else None
            if duration is None:
                if start is None or end is None:
                    raise ValueError('Need duration or both start and end')
                duration = end - start
            if not all(math.isfinite(v) for v in (start, end, duration) if v is not None):
                raise ValueError('Timestamp conversion overflow')
            if duration <= 0 or (start is not None and start < 0):
                raise ValueError('Invalid nonpositive duration or negative timestamp')
            if start is not None and end is None:
                end = start + duration
            if start is not None and end is not None and not math.isclose(end-start, duration, rel_tol=1e-5, abs_tol=.001):
                raise ValueError('Duration disagrees with timestamp interval')
            if mapping['kind'] != 'gpu_dispatch':
                start = end = None
            counters = {}
            for label, spec in mapping.get('counters', {}).items():
                try:
                    observed = pointer(row, spec['path'])
                    counters[label] = {'value': None if observed is None else number(observed), 'unit': spec['unit']}
                except (KeyError, IndexError):
                    counters[label] = {'value': None, 'unit': spec['unit']}
            role = mapping.get('roles', {}).get(name)
            if role is not None and not role.get('source_evidence'):
                raise ValueError('Role mapping needs source evidence')
            events.append({'row_index': i, 'name': name, 'kind': mapping['kind'],
                           'duration_ns': duration, 'start_ns': start, 'end_ns': end,
                           'role': role, 'counters': counters})
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            errors.append({'row_index': i, 'error': str(exc)})
    result = {'schema': 'metal-profile.events.v1', 'raw_file': str(Path(args.raw).resolve()),
              'raw_sha256': sha(args.raw), 'mapping_sha256': sha(args.mapping),
              'mapping': mapping, 'row_count': len(rows), 'events': events, 'invalid_rows': errors,
              'status': 'parsed' if events and not errors else 'incomplete',
              'source_commit': args.source_commit, 'case': args.case}
    save(args.out, result)
    return 0 if result['status'] == 'parsed' else 2


def union_ns(intervals):
    total = 0
    right = None
    for start, end in sorted(intervals):
        total += end-start if right is None or start >= right else max(0, end-right)
        right = end if right is None else max(right, end)
    return total


def summarize(data):
    groups = defaultdict(lambda: {'count': 0, 'total_ns': 0})
    for e in data['events']:
        g = groups[(e['kind'], e['name'])]
        g['count'] += 1
        g['total_ns'] += e['duration_ns']
    totals = defaultdict(float)
    for (kind, _), g in groups.items():
        totals[kind] += g['total_ns']
    ranked = [{'kind': k, 'name': n, **g, 'share_of_summed_kind_work': g['total_ns']/totals[k]}
              for (k, n), g in groups.items()]
    ranked.sort(key=lambda g: g['total_ns'], reverse=True)
    gpu = [e for e in data['events'] if e['kind'] == 'gpu_dispatch']
    comparable = data['mapping'].get('timestamps_share_clock') is True
    complete_intervals = gpu and all(e['start_ns'] is not None and e['end_ns'] is not None for e in gpu)
    busy = union_ns([(e['start_ns'], e['end_ns']) for e in gpu]) if comparable and complete_intervals and not data['invalid_rows'] else None
    span = max(e['end_ns'] for e in gpu)-min(e['start_ns'] for e in gpu) if busy is not None else None
    return {'status': data['status'], 'source_commit': data['source_commit'], 'case': data['case'],
            'ranked_events': ranked, 'summed_work_ns_by_kind': dict(totals),
            'gpu_interval_union_ns': busy, 'observed_gpu_span_ns': span,
            'uncovered_within_observed_span_ns': span-busy if busy is not None else None,
            'unattributed_event_count': sum(e['role'] is None for e in data['events']),
            'invalid_rows': data['invalid_rows'], 'end_to_end_gain': None,
            'critical_path_savings': None, 'limiter': 'unknown',
            'limits': ['Summed overlapping work is not elapsed wall time.',
                       'Uncovered intervals do not alone prove CPU stalls or device idleness.',
                       'Profiler/capture/replay durations are not ordinary generation samples.',
                       'Counter values and name/source mapping require interpretation on this GPU/tool version.']}


def report(args):
    data = json.loads(Path(args.events).read_text())
    if data.get('schema') != 'metal-profile.events.v1':
        raise ValueError('Expected normalized events, not an arbitrary tool JSON')
    if sha(data['raw_file']) != data['raw_sha256']:
        raise ValueError('Raw evidence changed since normalization')
    if args.top < 1:
        raise ValueError('Top must be positive')
    out = new_run(args.out)
    result = summarize(data)
    result['events_sha256'] = sha(args.events)
    save(out/'summary.json', result)
    lines = ['# Metal profiling report', '', f"Status: {result['status']}",
             f"Source: {result['source_commit']}; case: {result['case']}",
             f"Raw evidence: {data['raw_file']} (SHA256 {data['raw_sha256']})", '',
             '| Kind | Event | Count | Summed milliseconds | Share of same-kind work |',
             '|---|---|---:|---:|---:|']
    for g in result['ranked_events'][:args.top]:
        name = g['name'].replace('|', '\\|').replace('\n', ' ')
        lines.append(f"| {g['kind']} | {name} | {g['count']} | {g['total_ns']/1e6:.6f} | {100*g['share_of_summed_kind_work']:.2f}% |")
    lines += ['', 'GPU interval union, ns: '+str(result['gpu_interval_union_ns']),
              'Unattributed events: '+str(result['unattributed_event_count']),
              'Invalid rows retained: '+str(len(result['invalid_rows'])), '',
              'Limiter, critical-path recoverable cost and end-to-end gain: unknown.', '',
              '## Interpretation required', '',
              'For each proposed change cite the measured interval/counters, source operation,',
              'competing explanation, expected removed cost and falsifier. Add missing counter',
              'coverage, capture perturbation and representative-shape limitations.', '',
              *['- '+x for x in result['limits']]]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'output': str(out), 'status': result['status']}))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    d = sub.add_parser('doctor', help='Bounded CLI preflight; no model or capture')
    d.add_argument('--out', required=True); d.add_argument('--developer-dir')
    d.add_argument('--timeout', type=float, default=15); d.set_defaults(func=doctor)
    c = sub.add_parser('collect', help='Plan by default; execute only via authorized owner')
    c.add_argument('--backend', required=True, choices=['xctrace','gpudebug','xctrace-export','metalperftrace-overview'])
    c.add_argument('--out', required=True); c.add_argument('--trace'); c.add_argument('--pid', type=int)
    c.add_argument('--template', default='Metal System Trace'); c.add_argument('--xpath')
    c.add_argument('--source', required=True); c.add_argument('--source-commit', required=True)
    c.add_argument('--case', required=True); c.add_argument('--authority', default='')
    c.add_argument('--window', type=float, default=5); c.add_argument('--timeout', type=float, default=60)
    c.add_argument('--lock'); c.add_argument('--lock-fd', type=int); c.add_argument('--deadline')
    c.add_argument('--developer-dir'); c.add_argument('--execute', action='store_true'); c.set_defaults(func=collect)
    n = sub.add_parser('normalize')
    n.add_argument('--raw', required=True); n.add_argument('--mapping', required=True)
    n.add_argument('--out', required=True); n.add_argument('--source-commit', required=True)
    n.add_argument('--case', required=True); n.set_defaults(func=normalize)
    r = sub.add_parser('report')
    r.add_argument('--events', required=True); r.add_argument('--out', required=True)
    r.add_argument('--top', type=int, default=20); r.set_defaults(func=report)
    return p


if __name__ == '__main__':
    try:
        args = parser().parse_args()
        raise SystemExit(args.func(args) or 0)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f'ERROR: {exc}')
