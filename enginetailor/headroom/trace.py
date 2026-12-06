"""xctrace table exports: streaming XML, interval arithmetic, inputs and provenance, capture and export."""
from __future__ import annotations

import bisect
import fcntl
import hashlib
import importlib.util
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET


TOOL = "enginetailor headroom"
VERSION = "2.0.0"
JSON_SCHEMA = "enginetailor.mst_report.v2"
DEVELOPER_DIR = "/Applications/Xcode.app/Contents/Developer"
INSTALLED_TEMPLATE = Path("/Applications/Xcode.app/Contents/Applications/Instruments.app/Contents/Packages/"
                          "GPU.instrdst/Contents/Templates/Metal System Trace.tracetemplate")
T_GPU = "metal-gpu-intervals"
T_SUB = "metal-application-command-buffer-submissions"
T_SHADER = "metal-shader-profiler-intervals"
T_TIME = "time-info"
T_CINFO = "gpu-counter-info"
TABLES = (T_GPU, T_SUB, T_SHADER, T_TIME, T_CINFO)
APPLE_PROCS = {"WindowServer", "kernel_task", "loginwindow", "Dock", "SkyLight", "backboardd", "ControlCenter",
               "NotificationCenter", "com.apple.WebKit.GPU", "WindowServerHelper", "stable"}
SHADER_SUFFIX = re.compile(r"\s+\(\d+\)$")
GAP_BUCKETS = [(0, 2_000, "<2 µs"), (2_000, 10_000, "2–10 µs"), (10_000, 100_000, "10–100 µs"),
               (100_000, 1_000_000, "0.1–1 ms"), (1_000_000, 10_000_000, "1–10 ms"), (10_000_000, 10 ** 15, ">10 ms")]
DEPTH_BUCKETS = [(0, 0, "0 (nothing committed)"), (1, 1, "1"), (2, 3, "2–3"), (4, 7, "4–7"), (8, 10 ** 9, "≥8")]
IDLE_CLASSES = ("host_late", "submit_latency", "queued_stall", "unjoined")
IDLE_LABEL = {
    "host_late": "next command buffer not committed yet (host late)",
    "submit_latency": "committed after the GPU drained, not started yet (submit→start)",
    "queued_stall": "work already committed, GPU idle (dependency/scheduling stall)",
    "unjoined": "no submission record for the next command buffer",
}
PHASE_KEYS = ("build_ms", "encode_ms", "wait_ms", "host_ms")
MATERIAL_PHASE = 0.05  # a host phase under 5 % of the cycle is not named as a target


class InputError(Exception):
    """Bad or missing input: exit code 2."""


class ToolError(Exception):
    """xctrace failed: exit code 3."""


# ============================================================ xctrace XML (streaming, interned id/ref cells)
class Cell:
    __slots__ = ("text", "fmt", "pid")

    def __init__(self, text="", fmt=None, pid=None):
        self.text, self.fmt, self.pid = text, fmt, pid

    def __repr__(self):
        return "Cell(%r, %r, %r)" % (self.text, self.fmt, self.pid)


def _deep_text(el, ids, depth=0):
    t = (el.text or "").strip()
    if t or depth > 8:
        return t
    for ch in el:
        r = ch.get("ref")
        if r is not None:
            c = ids.get(r)
            if c is not None and c.text:
                return c.text
            continue
        t = _deep_text(ch, ids, depth + 1)
        if t:
            return t
    return ""


def _make_cell(el, ids):
    if el.tag == "process":
        pid = None
        for ch in el:
            if ch.tag == "pid":
                c = _resolve(ch, ids)
                pid = c.text if c is not None else None
                break
        return Cell((el.text or "").strip(), el.get("fmt"), pid)
    return Cell(_deep_text(el, ids), el.get("fmt"), None)


def _resolve(el, ids):
    r = el.get("ref")
    if r is not None:
        c = ids.get(r)
        if c is None:
            raise InputError("unresolved xctrace ref %r" % r)
        return c
    i = el.get("id")
    if i is not None and i in ids:
        return ids[i]
    if el.tag == "sentinel":
        return None
    return _make_cell(el, ids)


def _guard_xml(path):
    with open(path, "rb") as f:
        head = f.read(8192)
    if b"<!DOCTYPE" in head or b"<!ENTITY" in head:
        raise InputError("%s: XML with a DTD or entities is refused" % path)


def table_schema(path):
    """Schema name of a one-table xctrace export, read from its <schema name=...> element."""
    _guard_xml(path)
    with open(path, "rb") as f:
        m = re.search(rb'<schema name="([^"]+)"', f.read(65536))
    if m:
        return m.group(1).decode()
    for _, el in ET.iterparse(str(path), events=("end",)):
        if el.tag == "schema":
            return el.get("name")
    return None


def iter_table(path, schema):
    """Stream the rows of one xctrace table as {mnemonic: Cell | None}.

    Cells are mapped to columns by position: <sentinel/> holds an empty slot, and two columns can share an
    engineering type (cmdbuffer-id and encoder-id). Interned cells are resolved through id/ref. Each row is
    released after use, so a large table streams in near-constant memory, apart from the id map.
    """
    _guard_xml(path)
    ids, cols, node, wanted = {}, None, None, False
    for ev, el in ET.iterparse(str(path), events=("start", "end")):
        if ev == "start":
            if el.tag == "node":
                node = el
            continue
        tag = el.tag
        if tag == "schema":
            wanted = el.get("name") == schema
            if wanted:
                cols = [c.findtext("mnemonic") for c in el.findall("col")]
            continue
        if tag == "row":
            if wanted and cols:
                yield dict(zip(cols, [_resolve(ch, ids) for ch in el]))
            if node is not None:
                node.clear()
            continue
        i = el.get("id")
        if i is not None and i not in ids:
            ids[i] = _make_cell(el, ids)


def _int(c):
    if c is None or not c.text:
        return None
    try:
        return int(c.text)
    except ValueError:
        try:
            return int(float(c.text))
        except ValueError:
            return None


def _txt(c):
    return c.text if c is not None else ""


def _proc(c):
    if c is None:
        return None, ""
    name = c.fmt.rsplit(" (", 1)[0] if c.fmt and " (" in c.fmt else (c.fmt or "")
    return c.pid, name


def load_gpu(path):
    out = []
    for r in iter_table(path, T_GPU):
        s, d = _int(r.get("start")), _int(r.get("duration"))
        if s is None or d is None or d <= 0:
            continue
        pid, pname = _proc(r.get("process"))
        out.append({"s": s, "e": s + d, "pid": pid, "pname": pname, "cb": _txt(r.get("cmdbuffer-id")),
                    "lat": _int(r.get("start-latency")), "depth": _int(r.get("event-depth")) or 0,
                    "ch": _txt(r.get("channel-name"))})
    return out


def load_submissions(path, pid):
    out = {}
    for r in iter_table(path, T_SUB):
        p, _ = _proc(r.get("process"))
        if pid is not None and p != pid:
            continue
        s, d, cb = _int(r.get("start")), _int(r.get("duration")), _txt(r.get("cmdbuffer-id"))
        if s is None or d is None or not cb:
            continue
        out[cb] = (s, s + d, _int(r.get("num-encoders")), _int(r.get("encoder-time")))
    return out


def load_shaders(path, pid):
    out = []
    for r in iter_table(path, T_SHADER):
        p, _ = _proc(r.get("process"))
        if pid is not None and p != pid:
            continue
        s, d = _int(r.get("start")), _int(r.get("duration"))
        if s is None or d is None or d <= 0:
            continue
        name = _txt(r.get("name")) or _txt(r.get("pso-label")) or _txt(r.get("label"))
        out.append((s, s + d, SHADER_SUFFIX.sub("", name).strip() or "<unnamed>"))
    return out


def load_timeinfo(path):
    for r in iter_table(path, T_TIME):
        c = r.get("trace-start-time")
        try:
            return float(c.text)
        except (AttributeError, TypeError, ValueError):
            return None
    return None


def load_counter_names(path):
    return sorted({_txt(r.get("name")) for r in iter_table(path, T_CINFO) if _txt(r.get("name"))})


# ============================================================ interval arithmetic (ns)
def merge(pairs):
    m = []
    for s, e in sorted(pairs):
        if m and s <= m[-1][1]:
            if e > m[-1][1]:
                m[-1][1] = e
        else:
            m.append([s, e])
    return m


class Merged:
    """A merged, sorted interval list with clipped queries."""

    def __init__(self, pairs):
        self.m = merge(pairs)
        self.starts = [s for s, _ in self.m]
        self.total = sum(e - s for s, e in self.m)

    def segments(self, a, b):
        if b <= a or not self.m:
            return []
        i = max(0, bisect.bisect_right(self.starts, a) - 1)
        out = []
        for s, e in self.m[i:]:
            if s >= b:
                break
            if e <= a:
                continue
            out.append((max(s, a), min(e, b)))
        return out

    def within(self, a, b):
        return sum(e - s for s, e in self.segments(a, b))


def intersect_total(A, B, a, b):
    """Length of (A ∩ B) inside [a, b] for two Merged lists."""
    x, y, i, j, tot = A.segments(a, b), B.segments(a, b), 0, 0, 0
    while i < len(x) and j < len(y):
        lo, hi = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if hi > lo:
            tot += hi - lo
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return tot


def gaps_of(merged_list):
    return [(merged_list[k][1], merged_list[k + 1][0]) for k in range(len(merged_list) - 1)]


def gap_buckets(gaps):
    tot = sum(gaps)
    out = []
    for lo, hi, name in GAP_BUCKETS:
        b = [g for g in gaps if lo <= g < hi]
        out.append({"bucket": name, "n": len(b), "sum_ns": sum(b), "share_of_idle": (sum(b) / tot) if tot else 0.0})
    return out, tot


def clip_sum(segs, windows):
    """Sum labelled segments [(a, b, label)] clipped to sorted, disjoint windows [(a, b)]."""
    out = Counter()
    if windows is None:
        for a, b, lab in segs:
            out[lab] += b - a
        return out
    starts = [w[0] for w in windows]
    for a, b, lab in segs:
        i = max(0, bisect.bisect_right(starts, a) - 1)
        for wa, wb in windows[i:]:
            if wa >= b:
                break
            lo, hi = max(a, wa), min(b, wb)
            if hi > lo:
                out[lab] += hi - lo
    return out


def pctl(values, q):
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))]


# ============================================================ inputs, export, provenance
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_record(path):
    p = Path(path)
    if p.is_dir():
        return {"path": str(p), "bytes": sum(q.stat().st_size for q in p.rglob("*") if q.is_file()), "sha256": None}
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)}


def developer_env():
    env = dict(os.environ)
    env.setdefault("DEVELOPER_DIR", DEVELOPER_DIR)
    return env


_XCTRACE_VERSION = None


def xctrace_version():
    global _XCTRACE_VERSION
    if _XCTRACE_VERSION is None:
        try:
            _XCTRACE_VERSION = subprocess.run(["xcrun", "xctrace", "version"], capture_output=True, text=True,
                                              env=developer_env(), timeout=60).stdout.strip() or "unknown"
        except (OSError, subprocess.SubprocessError):
            _XCTRACE_VERSION = "unavailable"
    return _XCTRACE_VERSION


def export_table(trace, schema, out):
    cmd = ["xcrun", "xctrace", "export", "--input", str(trace), "--xpath", "//table[@schema='%s']" % schema,
           "--output", str(out)]
    p = subprocess.run(cmd, env=developer_env(), capture_output=True, text=True)
    if p.returncode != 0:
        raise ToolError("xctrace export failed for %s: %s" % (schema, (p.stderr or p.stdout)[:400]))
    return out


def resolve_tables(src, tmpdir, name):
    files = {}
    paths = list(src.get("xml") or [])
    if src.get("xml_dir"):
        paths += sorted(str(p) for p in Path(src["xml_dir"]).glob("*.xml"))
    for key in ("gpu_xml", "submissions_xml", "shader_xml", "timeinfo_xml", "counter_info_xml"):
        if src.get(key):
            paths.append(src[key])
    for p in paths:
        sch = table_schema(p)
        if sch in TABLES and sch not in files:
            files[sch] = str(p)
    export = None
    if src.get("trace"):
        if src.get("export_dir"):
            d = Path(src["export_dir"])
        elif tmpdir:
            d = Path(tmpdir) / ("%s-export" % re.sub(r"[^\w.-]", "_", name))
        else:   # a cache keyed by the trace, so reports do not leave export folders next to themselves
            tr = Path(src["trace"]).resolve()
            key = hashlib.sha1(("%s|%s" % (tr, tr.stat().st_mtime)).encode()).hexdigest()[:16]
            d = Path.home() / ".cache" / "mst_report" / key
        d.mkdir(parents=True, exist_ok=True)
        export = {"dir": str(d), "trace": file_record(src["trace"]), "xctrace": xctrace_version(), "exported": []}
        for sch in TABLES:
            if sch in files:
                continue
            out = d / ("%s.xml" % sch)
            if not out.exists():
                try:
                    export_table(src["trace"], sch, out)
                except ToolError:
                    if sch in (T_GPU,):
                        raise
                    continue
                export["exported"].append(sch)
            if out.exists() and out.stat().st_size and table_has_rows(out):
                files[sch] = str(out)
    return files, export


def count_rows(path):
    n, tail = 0, b""
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 22)
            if not chunk:
                return n
            buf = tail + chunk
            n += buf.count(b"<row>") - tail.count(b"<row>")
            tail = buf[-5:]


def table_has_rows(path):
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                return False
            if b"<row" in chunk:
                return True


# ============================================================ capture / export
def acquire_lock(path, wait_s):
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    start = time.time()
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.time() - start > wait_s:
                os.close(fd)
                raise ToolError("lock %s busy for %.0f s" % (path, wait_s))
            time.sleep(1)


def load_binder():
    p = Path(__file__).resolve().parents[2] / "skills/metal-profile-report/scripts/bind_shader_timeline_template.py"
    spec = importlib.util.spec_from_file_location("bind_shader_timeline_template", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def capture_plan(a, out):
    tpl = out / "bound.tracetemplate" if a.shader_timeline else INSTALLED_TEMPLATE
    cmd = ["xcrun", "xctrace", "record", "--template", str(tpl), "--time-limit", "%gs" % a.time_limit,
           "--output", str(out / "capture.trace")]
    if a.attach:
        cmd += ["--attach", str(a.attach)]
    else:
        cmd += ["--launch", "--"] + list(a.command)
    return tpl, cmd


def wait_recording(p, timeout_s):
    """xctrace's exit code, or None once it is killed at the deadline.

    Ctrl-C, or SIGINT to the process group, reaches xctrace as well, and xctrace then stops and saves the trace.
    The first interrupt therefore waits for that save instead of killing the recorder. A second one kills it.
    """
    deadline = time.time() + timeout_s
    interrupted = False
    while True:
        try:
            return p.wait(timeout=max(0.0, deadline - time.time()))
        except KeyboardInterrupt:
            if interrupted:
                p.kill()
                raise
            interrupted = True
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            return None


def export_all(trace, d):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    tables = {}
    for sch in TABLES:
        p = d / ("%s.xml" % sch)
        try:
            export_table(trace, sch, p)
            rows = count_rows(p)
            tables[sch] = {"path": str(p), "bytes": p.stat().st_size, "rows": rows, "sha256": sha256_file(p)}
        except ToolError as e:
            tables[sch] = {"error": str(e)[:300]}
    return tables
