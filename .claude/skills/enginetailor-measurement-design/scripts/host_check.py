"""CPU-only facts about an Apple silicon measurement host. Stdlib only; never loads a model.

    python3 host_check.py [--python /path/to/model/env/python] [--output host.json]

Records what changes measurement design on this host: chip and GPU, memory and
swap pressure, thermal pressure (fanless machines throttle), current GPU registry
ID (for Shader Timeline binding), Xcode/xctrace availability, MLX version in the
model environment, and who holds the shared Metal locks. Keep the JSON with the
task; rerun after every reboot.
"""
import argparse, json, os, platform, re, subprocess, time
from pathlib import Path

LOCKS = [Path.home() / '.cache/enginetailor/metal-measure.lock', Path('/tmp/enginetailor-metal.lock')]


def run(argv, timeout=20):
    try:
        x = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return x.stdout.strip() if x.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def sysctl(name):
    return run(['/usr/sbin/sysctl', '-n', name])


def gpu():
    out = run(['/usr/sbin/ioreg', '-r', '-d', '1', '-c', 'IOAccelerator', '-w0']) or ''
    ids = re.findall(r'<class (AGXAccelerator\w*), id (0x[0-9a-f]+)', out)
    cores = re.search(r'"gpu-core-count" = (\d+)', out)
    return {'agx_classes': sorted({c for c, _ in ids}), 'registry_ids': sorted({int(i, 16) for _, i in ids}),
            'gpu_cores': int(cores[1]) if cores else None}


def memory():
    vm = run(['/usr/bin/vm_stat']) or ''
    swap = sysctl('vm.swapusage') or ''
    used = re.search(r'used = ([\d.]+)([MG])', swap)
    count = lambda k: int(m[1]) if (m := re.search(k + r':\s+(\d+)', vm)) else None
    return {'physical_bytes': int(sysctl('hw.memsize') or 0), 'swap_used_mib': float(used[1]) * (1024 if used[2] == 'G' else 1) if used else None,
            'swapins': count('Swapins'), 'swapouts': count('Swapouts'), 'pressure': run(['/usr/bin/memory_pressure', '-Q'])}


def machine_name():
    """Marketing name ('MacBook Air'); hw.model is 'Mac14,2' on newer machines and says nothing."""
    out = run(['/usr/sbin/system_profiler', 'SPHardwareDataType', '-json'], timeout=30)
    try:
        return json.loads(out)['SPHardwareDataType'][0].get('machine_name') if out else None
    except (ValueError, KeyError, IndexError):
        return None


def thermal():
    out = run(['/usr/bin/notifyutil', '-g', 'com.apple.system.thermalpressurelevel']) or ''
    level = re.search(r'(\d+)\s*$', out)
    return {'thermal_pressure_level': int(level[1]) if level else None,
            'meaning': '0 nominal; >0 moderate/heavy/trapping: invalidate timing blocks'}


def locks():
    rows = []
    for path in LOCKS:
        holders = run(['/usr/sbin/lsof', '-t', str(path)]) if path.exists() else None
        rows.append({'path': str(path), 'exists': path.exists(),
                     'holder_pids': [int(p) for p in holders.split()] if holders else []})
    return rows


def heavy_processes(n=6):
    out = run(['/bin/ps', '-axo', 'rss=,comm='], timeout=10) or ''
    rows = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            rows.append((int(parts[0]), parts[1]))
    return [{'rss_mib': r // 1024, 'command': c[-80:]} for r, c in sorted(rows, reverse=True)[:n]]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--python', help='model environment interpreter; reports its MLX version')
    p.add_argument('--output')
    a = p.parse_args(argv)
    model, name = sysctl('hw.model') or '', machine_name() or ''
    report = {
        'epoch': time.time(), 'hostname': platform.node(), 'hw_model': model, 'machine_name': name,
        'chip': sysctl('machdep.cpu.brand_string'), 'fanless': 'MacBook Air' in name or model.startswith('MacBookAir'),
        'macos': platform.mac_ver()[0], 'boot': sysctl('kern.boottime'), 'load_average': os.getloadavg(),
        'gpu': gpu(), 'memory': memory(), 'thermal': thermal(), 'locks': locks(), 'heavy_processes': heavy_processes(),
        'xcode': run(['/usr/bin/xcrun', 'xctrace', 'version'], timeout=30),
        'mlx': run([a.python, '-I', '-c', 'import mlx.core as m; print(m.__version__)'], timeout=60) if a.python else None,
    }
    notes = []
    if report['fanless']:
        notes.append('fanless: expect thermal throttling under sustained GPU load; keep blocks short and read thermal pressure per block')
    if (report['thermal']['thermal_pressure_level'] or 0) > 0:
        notes.append('thermal pressure is already above nominal before any GPU work: wait or remove background load before calibrating')
    if (report['memory']['swap_used_mib'] or 0) > 0.5 * report['memory']['physical_bytes'] / 2**20:
        notes.append('swap above half of RAM: close large apps or expect many invalidated blocks')
    if len(report['gpu']['registry_ids']) != 1:
        notes.append('expected exactly one Apple GPU registry ID; Shader Timeline binding will refuse')
    if not report['xcode']:
        notes.append('xctrace unavailable: use the stage breakdown for attribution')
    report['notes'] = notes
    text = json.dumps(report, indent=2)
    if a.output:
        Path(a.output).write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
