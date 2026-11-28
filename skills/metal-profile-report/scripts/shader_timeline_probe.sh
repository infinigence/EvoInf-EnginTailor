#!/usr/bin/env bash
# Does this host record named Shader Timeline rows? Bounded, MLX-free check (~30 s of GPU).
#
#   bash shader_timeline_probe.sh OUTDIR [--lock PATH]
#
# Builds a tiny Metal compute program, binds a task-local Metal System Trace template
# (shaderprofiler on, current AGXAccelerator registry ID), records 4 s of dispatches
# from a fresh launch under the shared Metal lock, exports the shader tables and
# prints JSON. available=true needs rows that name the probe kernel.
set -euo pipefail
OUT=${1:?usage: shader_timeline_probe.sh OUTDIR [--lock PATH]}
LOCK=$HOME/.cache/enginetailor/metal-measure.lock
[ "${2:-}" = --lock ] && LOCK=${3:?--lock needs a path}
HERE=$(cd "$(dirname "$0")" && pwd)
export DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}   # CLT swiftc can lag its SDK
mkdir -p "$OUT" && cd "$OUT"
[ -e probe.trace ] && { echo "refusing to overwrite $OUT/probe.trace" >&2; exit 2; }
xcrun swiftc -O "$HERE/st_probe.swift" -o probe
mkdir -p "$(dirname "$LOCK")"
exec 9>>"$LOCK"
/usr/bin/python3 - <<'PY' 9>&9
import fcntl, sys, time
start = time.time()
while True:
    try:
        fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
        break
    except BlockingIOError:
        if time.time() - start > 900:
            sys.exit('Metal lock busy for 15 min')
        time.sleep(1)
PY
/usr/bin/python3 "$HERE/bind_shader_timeline_template.py" "$OUT/bound.tracetemplate" > template-receipt.json
xcrun xctrace record --template "$OUT/bound.tracetemplate" --time-limit 10s --output probe.trace --launch -- ./probe 4 > record.log 2>&1 || true
xcrun xctrace export --input probe.trace --toc --output toc.xml > /dev/null 2>&1 || true
for t in metal-shader-profiler-intervals gpu-shader-profiler-sample gpu-counter-info metal-gpu-intervals; do
    xcrun xctrace export --input probe.trace --xpath "/trace-toc/run[@number=\"1\"]/data/table[@schema=\"$t\"]" --output "$t.xml" > /dev/null 2>&1 || true
done
/usr/bin/python3 - <<'PY'
import json, re
from pathlib import Path
def rows(name):
    p = Path(f'{name}.xml')
    return p.read_text(errors='replace').count('<row') if p.exists() else None
toc = Path('toc.xml').read_text(errors='replace') if Path('toc.xml').exists() else ''
log = Path('record.log').read_text(errors='replace')
shader = Path('metal-shader-profiler-intervals.xml')
named = shader.exists() and 'st_probe_busy' in shader.read_text(errors='replace')
report = {'model': (re.search(r'model="([^"]+)"', toc) or [None, None])[1],
          'settings': sorted(set(re.findall(r'(Shader Timeline: \w+|Counter Set: [^<"]+)', toc))),
          'rows': {t: rows(t) for t in ('metal-shader-profiler-intervals', 'gpu-shader-profiler-sample', 'gpu-counter-info', 'metal-gpu-intervals')},
          'warnings': [l.strip('* ') for l in log.splitlines() if 'Warning' in l or 'error' in l.lower()],
          'template': json.loads(Path('template-receipt.json').read_text())}
report['available'] = bool(named and report['rows']['metal-shader-profiler-intervals'])
Path('SHADER-TIMELINE-PROBE.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
PY
