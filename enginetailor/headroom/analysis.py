"""One run's analysis: occupancy, idle causes, cycles, the floor waterfall, suite projection, findings and
headroom levers."""
from __future__ import annotations

import bisect
import html
import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from .trace import (
    APPLE_PROCS, clip_sum, DEPTH_BUCKETS, file_record, gap_buckets, gaps_of, IDLE_CLASSES, IDLE_LABEL, InputError,
    intersect_total, load_counter_names, load_gpu, load_shaders, load_submissions, load_timeinfo, MATERIAL_PHASE,
    Merged, pctl, PHASE_KEYS, resolve_tables, T_CINFO, T_GPU, T_SHADER, T_SUB, T_TIME)


# ============================================================ analysis
def pick_pid(gpu):
    count, names = Counter(), {}
    for r in gpu:
        if r["pid"]:
            count[r["pid"]] += 1
            names.setdefault(r["pid"], r["pname"])
    for p, _ in count.most_common():
        if names.get(p, "") not in APPLE_PROCS:
            return p
    return count.most_common(1)[0][0] if count else None


def classify_idle(iv, sub):
    """Label every gap between consecutive GPU-busy stretches of one process.

    For the command buffer that ends the gap: committed after the gap opened -> host late up to the
    commit, then submit->start latency; committed before the gap opened -> queued stall; no submission
    row -> unjoined. Commit = end of the CommandBufferSubmission event.
    """
    segs, drains, end, violations = [], [], None, 0
    for r in iv:
        c = sub.get(r["cb"])
        if c is not None and r["s"] < c[1] - 10_000:
            violations += 1
        if end is None:
            end = r["e"]
            continue
        if r["s"] > end:
            g0, g1 = end, r["s"]
            if c is None:
                segs.append((g0, g1, "unjoined"))
            elif c[1] <= g0:
                segs.append((g0, g1, "queued_stall"))
            else:
                mid = min(c[1], g1)
                segs.append((g0, mid, "host_late"))
                if g1 > mid:
                    segs.append((mid, g1, "submit_latency"))
                drains.append({"g0": g0, "g1": g1, "cold_ns": max(0, g1 - c[1])})
        if r["e"] > end:
            end = r["e"]
    return segs, drains, violations


def queue_depth(iv, sub, w0, w1):
    """Time in [w0, w1] spent at each count of committed-but-not-completed command buffers."""
    end_by_cb = {}
    for r in iv:
        if r["cb"]:
            end_by_cb[r["cb"]] = max(end_by_cb.get(r["cb"], 0), r["e"])
    ev = []
    for cb, e in end_by_cb.items():
        c = sub.get(cb)
        if c is not None:
            ev.append((c[1], 1))
            ev.append((e, -1))
    ev.sort()
    depth, t, acc = 0, None, Counter()
    for when, d in ev:
        if t is not None:
            a, b = max(t, w0), min(when, w1)
            if b > a:
                acc[depth] += b - a
        depth += d
        t = when
    if t is not None and t < w1:
        acc[depth] += w1 - max(t, w0)
    return acc


def clip_to_windows(sh, windows):
    starts, out = [w[0] for w in windows], []
    for s, e, n in sh:
        i = max(0, bisect.bisect_right(starts, s) - 1)
        for wa, wb in windows[i:]:
            if wa >= e:
                break
            lo, hi = max(s, wa), min(e, wb)
            if hi > lo:
                out.append((lo, hi, n))
    return out


def analyze_shaders(sh, iv, busy, windows, classes):
    """Shader timeline inside `windows` (sorted, disjoint).

    The shader timeline samples dispatches: on M5 Ultra / Xcode 27.2 about 63 % of command buffers carry shader
    rows. So everything is computed over *covered* command buffers (those overlapping at least one shader
    row) and extrapolated to all busy time under a stated assumption: covered buffers are representative.
    """
    sh = clip_to_windows(sh, windows)
    if not sh:
        return None
    shm = Merged([(s, e) for s, e, _ in sh])
    active = shm.total
    busy_w = sum(busy.within(a, b) for a, b in windows)
    inside = sum(intersect_total(shm, busy, a, b) for a, b in windows)
    cov_t = cov_sh = n_iv = n_cov = 0
    for s0, e0, _ in clip_to_windows([(r["s"], r["e"], None) for r in iv], windows):
        n_iv += 1
        x = shm.within(s0, e0)
        if x > 0:
            n_cov += 1
            cov_t += e0 - s0
            cov_sh += x
    bubble_frac = (1 - cov_sh / cov_t) if cov_t else None
    ev = []
    for i, (s, e, _) in enumerate(sh):
        ev.append((s, 1, i))
        ev.append((e, -1, i))
    ev.sort(key=lambda x: (x[0], x[1]))
    act, last, excl = {}, None, defaultdict(float)
    for t, k, i in ev:
        if last is not None and act and t > last:
            share = (t - last) / len(act)
            for n in act.values():
                excl[n] += share
        if k == 1:
            act[i] = sh[i][2]
        else:
            act.pop(i, None)
        last = t
    per = defaultdict(lambda: {"n": 0, "sum_ns": 0, "durs": []})
    for s, e, n in sh:
        p = per[n]
        p["n"] += 1
        p["sum_ns"] += e - s
        p["durs"].append(e - s)
    names = []
    for n, p in per.items():
        names.append({"name": n, "n": p["n"], "sum_ns": p["sum_ns"], "exclusive_ns": excl.get(n, 0.0),
                      "median_ns": st.median(p["durs"]), "class": classify_name(n, classes)})
    names.sort(key=lambda x: -x["exclusive_ns"])
    by_class = defaultdict(lambda: {"n": 0, "exclusive_ns": 0.0, "sum_ns": 0, "names": 0})
    for x in names:
        c = by_class[x["class"]]
        c["n"] += x["n"]
        c["exclusive_ns"] += x["exclusive_ns"]
        c["sum_ns"] += x["sum_ns"]
        c["names"] += 1
    # gaps between shader activity while a command buffer is active = in-buffer bubbles, bucketed
    in_gaps = []
    for g0, g1 in gaps_of(shm.m):
        b = sum(busy.within(max(g0, a), min(g1, bb)) for a, bb in windows if a < g1 and bb > g0)
        if b > 0:
            in_gaps.append(b)
    tot_ex = sum(c["exclusive_ns"] for c in by_class.values()) or 1.0
    shader_busy_est = busy_w * (1 - bubble_frac) if bubble_frac is not None else None
    for c in by_class.values():
        c["share"] = c["exclusive_ns"] / tot_ex
        c["est_ns"] = c["share"] * shader_busy_est if shader_busy_est is not None else None
    return {"rows": len(sh), "names": names, "classes": dict(by_class), "active_ns": active,
            "inside_busy_ns": inside, "outside_busy_ns": active - inside, "busy_ns": busy_w,
            "covered_cbs": n_cov, "cbs": n_iv, "covered_ns": cov_t, "coverage": (cov_t / busy_w) if busy_w else 0.0,
            "covered_shader_frac": (cov_sh / cov_t) if cov_t else None,
            "bubbles_covered_ns": cov_t - cov_sh,
            "bubbles_ns": bubble_frac * busy_w if bubble_frac is not None else None,
            "unnamed_rows": sum(p["n"] for p in names if p["name"] == "<unnamed>"),
            "in_buffer_gap_buckets": gap_buckets(in_gaps)[0]}


def classify_name(name, classes):
    for c in classes or []:
        if c.get("match") and re.search(c["match"], name):
            return c["name"]
    return "unclassified"


def correlate_cycles(phase, trace_start, skip, extent):
    starts, cl = phase.get("starts"), phase.get("cycle_log")
    if not starts or not cl or len(starts) != len(cl) or trace_start is None:
        return None
    out = []
    for i in range(skip, len(cl)):
        a = int(round((float(starts[i]) - trace_start) * 1e9))
        t, parts = a, []
        for k in PHASE_KEYS:
            d = int(round(float(cl[i].get(k, 0.0) or 0.0) * 1e6))
            parts.append((k[:-3], t, t + d))
            t += d
        if a < extent[0] or t > extent[1]:
            continue
        out.append({"i": i, "a": a, "b": t, "parts": parts, "k": cl[i].get("k"), "accepted": cl[i].get("a")})
    return out


def phase_cycle_mean_ms(phase, skip):
    cl = phase.get("cycle_log")
    if cl and len(cl) > skip:
        tots = [sum(float(c.get(k, 0.0) or 0.0) for k in PHASE_KEYS) for c in cl[skip:]]
        return st.mean(tots)
    return phase.get("cycle_ms_mean") or phase.get("cycle_ms_median")


def find_untraced(phases, traced):
    base = re.sub(r"(?i)_?(un)?traced", "", traced)
    for k in phases:
        if k != traced and re.search(r"(?i)untraced", k) and re.sub(r"(?i)_?(un)?traced", "", k) == base:
            return k
    return None


def load_work_model(path):
    wm = json.loads(Path(path).read_text())
    ach = wm.get("achievable") or {}
    rows = []
    for c in wm.get("classes", []):
        bw = c.get("bandwidth_GBps", ach.get("bandwidth_GBps"))
        tf = c.get("compute_TFLOPs", ach.get("compute_TFLOPs"))
        tb = (c["bytes"] / (bw * 1e9) * 1e3) if c.get("bytes") and bw else 0.0
        tfl = (c["flops"] / (tf * 1e12) * 1e3) if c.get("flops") and tf else 0.0
        rows.append({"name": c["name"], "bytes": c.get("bytes"), "flops": c.get("flops"), "floor_ms": max(tb, tfl),
                     "bound": "bytes" if tb >= tfl else "flops", "match": c.get("match"),
                     "measured_ms": c.get("measured_ms")})
    floor = wm.get("floor_ms")
    if floor is None:
        if not rows:
            raise InputError("work model %s has neither floor_ms nor classes" % path)
        floor = sum(r["floor_ms"] for r in rows)
    return {"unit": wm.get("unit", "cycle"), "label": wm.get("label", ""), "achievable": ach, "classes": rows,
            "floor_ms": floor, "source": wm.get("source", ""), "measured_source": wm.get("measured_source"),
            "reconcile": wm.get("reconcile", True), "extra_points": wm.get("extra_points") or [],
            "file": file_record(path)}


def analyze_run(src, tmpdir, quiet=False):
    """Load and analyse one replicate. `src` keys: name, trace | xml | xml_dir | gpu_xml/submissions_xml/
    shader_xml/timeinfo_xml, driver, phase, untraced_phase, pid, work_model, kernel_classes, skip_cycles."""
    name = src.get("name", "run")
    files, export = resolve_tables(src, tmpdir, name)
    if T_GPU not in files:
        raise InputError("%s: no %s table (pass a trace or its export)" % (name, T_GPU))
    gpu_all = load_gpu(files[T_GPU])
    if not gpu_all:
        raise InputError("%s: %s has no rows" % (name, T_GPU))
    pid = str(src["pid"]) if src.get("pid") else pick_pid(gpu_all)
    rows = [r for r in gpu_all if r["pid"] == pid]
    if not rows:
        raise InputError("%s: no GPU intervals for pid %s" % (name, pid))
    min_depth = min(r["depth"] for r in rows)
    iv = sorted((r for r in rows if r["depth"] == min_depth), key=lambda r: r["s"])
    pname = iv[0]["pname"]
    busy = Merged([(r["s"], r["e"]) for r in iv])
    t0, t1 = iv[0]["s"], max(r["e"] for r in iv)
    span = t1 - t0
    allm = Merged([(r["s"], r["e"]) for r in gpu_all])
    extent = (0, max(r["e"] for r in gpu_all))
    cb_span = {}
    for r in iv:
        if r["cb"]:
            s, e = cb_span.get(r["cb"], (r["s"], r["e"]))
            cb_span[r["cb"]] = (min(s, r["s"]), max(e, r["e"]))
    spans = sorted(e - s for s, e in cb_span.values()) if cb_span else sorted(r["e"] - r["s"] for r in iv)
    window = {
        "t0_ns": t0, "t1_ns": t1, "span_ns": span, "busy_ns": busy.total, "idle_ns": span - busy.total,
        "util": busy.total / span if span else 0.0, "intervals": len(iv), "command_buffers": len(cb_span),
        "depths": dict(Counter(r["depth"] for r in rows)),
        "all_process_util": allm.within(t0, t1) / span if span else None,
    }
    gb, _ = gap_buckets([b - a for a, b in gaps_of(busy.m)])
    window["gap_buckets"] = gb
    window["cb_span"] = {"median_ns": st.median(spans), "p10_ns": pctl(spans, .1), "p90_ns": pctl(spans, .9),
                         "max_ns": spans[-1], "top1_share": sum(spans[-max(1, len(spans) // 100):]) / sum(spans)}
    lats = [r["lat"] for r in iv if r["lat"] is not None]
    window["start_latency"] = {"median_ns": st.median(lats), "p90_ns": pctl(lats, .9)} if lats else None

    R = {"_detail": {"others": Merged([(r["s"], r["e"]) for r in gpu_all if r["pid"] != pid])},
         "name": name, "pid": pid, "pname": pname, "files": {k: file_record(v) for k, v in files.items()},
         "export": export, "window": window, "spans": spans, "busy": busy, "idle": None, "queue": None,
         "shaders": None, "counters": None, "cycles": None, "overhead": None, "work": None, "waterfall": None,
         "driver": None, "warnings": []}

    # ---- idle causes (needs submissions)
    sub = load_submissions(files[T_SUB], pid) if T_SUB in files else {}
    segs, drains = None, None
    if sub:
        segs, drains, viol = classify_idle(iv, sub)
        R["_detail"]["segs"] = segs
        R["_detail"]["commits"] = sorted(v[1] for v in sub.values())
        joined = sum(1 for r in iv if r["cb"] in sub)
        cls = clip_sum(segs, [(t0, t1)])
        colds = [d["cold_ns"] for d in drains]
        enc = [v[2] for v in sub.values() if v[2] is not None]
        R["idle"] = {"window": {c: cls.get(c, 0) for c in IDLE_CLASSES}, "drains": len(drains),
                     "cold_start": {"median_ns": st.median(colds), "p10_ns": pctl(colds, .1),
                                    "p90_ns": pctl(colds, .9)} if colds else None,
                     "joined": joined / len(iv), "precedes_commit": viol,
                     "encoders_per_cb": {"median": st.median(enc), "max": max(enc)} if enc else None}
        qd = queue_depth(iv, sub, t0, t1)
        R["queue"] = [{"bucket": lab, "ns": sum(v for d, v in qd.items() if lo <= d <= hi),
                       "share": sum(v for d, v in qd.items() if lo <= d <= hi) / span if span else 0.0}
                      for lo, hi, lab in DEPTH_BUCKETS]
        if joined / len(iv) < 0.95:
            R["warnings"].append("only %.0f %% of GPU intervals have a submission row; idle causes are partial"
                                 % (100 * joined / len(iv)))
        if viol > 0.01 * len(iv):
            R["warnings"].append("%d GPU intervals start >10 µs before their recorded commit: the CPU/GPU clock "
                                 "join is suspect" % viol)
    else:
        R["warnings"].append("no %s table: idle causes and queue depth are not available" % T_SUB)

    # ---- work model / kernel classes
    classes = []
    if src.get("work_model"):
        R["work"] = load_work_model(src["work_model"])
        classes = [c for c in R["work"]["classes"] if c.get("match")]
    if src.get("kernel_classes"):
        kc = json.loads(Path(src["kernel_classes"]).read_text())
        classes = (kc.get("classes") if isinstance(kc, dict) else kc) or classes

    # ---- driver correlation
    phases, drv = {}, None
    if src.get("driver"):
        drv = json.loads(Path(src["driver"]).read_text())
        phases = drv.get("phases", {}) if isinstance(drv, dict) else {}
        R["driver"] = {"file": file_record(src["driver"]), "commit": drv.get("commit"), "mode": drv.get("mode"),
                       "env": drv.get("env_buffer") or drv.get("env"), "primitives": driver_primitives(drv)}
    skip = int(src.get("skip_cycles", 1))
    windows = None
    if phases:
        ph = src.get("phase") or next((k for k, v in phases.items() if isinstance(v, dict) and v.get("trace")
                                       and v.get("starts")), None) \
            or next((k for k, v in phases.items() if isinstance(v, dict) and v.get("trace")), None)
        if ph not in phases:
            raise InputError("%s: driver phase %r not found (have %s)" % (name, ph, sorted(phases)))
        P = phases[ph]
        R["driver"]["phase"] = ph
        R["driver"]["tokens_per_cycle"] = P.get("tokens_per_cycle")
        trace_start = load_timeinfo(files[T_TIME]) if T_TIME in files else None
        cyc = correlate_cycles(P, trace_start, skip, extent)
        if cyc:
            windows = [(c["a"], c["b"]) for c in cyc]
            R["cycles"] = cycle_metrics(cyc, busy, segs, drains)
            R["_detail"]["cyc"] = cyc
            cu, wu = R["cycles"]["cross_util"], window["util"]
            if abs(cu - wu) > 0.05:
                R["warnings"].append("in-cycle occupancy %.1f %% differs from window occupancy %.1f %% by more "
                                     "than 5 pp: check the clock anchor and cycle stamps" % (100 * cu, 100 * wu))
        else:
            n = P.get("cycles")
            if n:
                R["cycles"] = {"n": int(n), "approximate": True, "wall_ns": span, "busy_ns": busy.total,
                               "idle": dict(R["idle"]["window"]) if R["idle"] else None,
                               "idle_unclassified_ns": 0 if R["idle"] else None,
                               "drains": R["idle"]["drains"] if R["idle"] else None,
                               "cold_start_median_ns": (R["idle"]["cold_start"] or {}).get("median_ns")
                               if R["idle"] else None}
                R["warnings"].append("driver phase %r has no per-cycle stamps (starts + cycle_log) or no time-info: "
                                     "per-cycle figures are window totals / %d cycles" % (ph, n))
        up = src.get("untraced_phase") or find_untraced(phases, ph)
        traced_mean = (R["cycles"]["wall_ns"] / R["cycles"]["n"] / 1e6) if R["cycles"] and \
            not R["cycles"].get("approximate") else phase_cycle_mean_ms(P, skip)
        if up and up in phases:
            um = phase_cycle_mean_ms(phases[up], skip)
            R["overhead"] = {"untraced_phase": up, "traced_cycle_ms": traced_mean, "untraced_cycle_ms": um,
                             "overhead_ms": traced_mean - um if (traced_mean and um) else None,
                             "overhead_frac": (traced_mean / um - 1) if (traced_mean and um) else None}
        else:
            R["warnings"].append("no untraced phase for %r: trace overhead is not removed" % ph)
    R["windows"] = windows

    # ---- shaders
    R["shaders_cycles"] = None
    if T_SHADER in files:
        sh = load_shaders(files[T_SHADER], pid)
        R["shaders"] = (analyze_shaders(sh, iv, busy, [(t0, t1)], classes) if sh else None) or {"rows": 0}
        R["_detail"]["sh"] = [(s0, e0, n0, classify_name(n0, classes)) for s0, e0, n0 in sh]
        if sh and windows:
            R["shaders_cycles"] = analyze_shaders(sh, iv, busy, windows, classes)
        if sh and R["shaders"].get("rows") and R["shaders"]["coverage"] < 0.9:
            R["warnings"].append("the shader timeline covers %.0f %% of command-buffer time (%d of %d buffers): "
                                 "class times and bubbles are extrapolated from covered buffers"
                                 % (100 * R["shaders"]["coverage"], R["shaders"]["covered_cbs"], R["shaders"]["cbs"]))
    if T_CINFO in files:
        names = load_counter_names(files[T_CINFO])
        R["counters"] = {"names": names, "useful": [n for n in names if n != "RT Unit Active"]}
    R["waterfall"] = waterfall(R)
    R["class_split"] = class_split(R)
    R["levers"] = levers(R)
    if not quiet:
        print("  %-14s pid=%-7s occupancy=%5.1f%%  intervals=%-7d cbs=%-7d%s%s"
              % (name, pid, 100 * window["util"], window["intervals"], window["command_buffers"],
                 "  cycles=%d" % R["cycles"]["n"] if R["cycles"] else "",
                 "  shader-rows=%d" % R["shaders"]["rows"] if R["shaders"] else ""))
    return R


def cycle_metrics(cyc, busy, segs, drains):
    wall = busy_t = 0
    idle = Counter()
    per = {k[:-3]: [0, 0] for k in PHASE_KEYS}
    lead, trail, clusters, walls, busys = [], [], [], [], []
    for c in cyc:
        a, b = c["a"], c["b"]
        w, bz = b - a, busy.within(a, b)
        wall += w
        busy_t += bz
        walls.append(w)
        busys.append(bz)
        seg = busy.segments(a, b)
        if seg:
            lead.append(seg[0][0] - a)
            trail.append(b - seg[-1][1])
            clusters.append(1 + sum(1 for j in range(1, len(seg)) if seg[j][0] - seg[j - 1][1] > 100_000))
        for k, pa, pb in c["parts"]:
            per[k][0] += pb - pa
            per[k][1] += busy.within(pa, pb)
    wins = [(c["a"], c["b"]) for c in cyc]
    starts = [w[0] for w in wins]
    in_cyc = []
    if segs is not None:
        idle = clip_sum(segs, wins)
        for d in drains or []:
            i = bisect.bisect_right(starts, d["g0"]) - 1
            if i >= 0 and d["g0"] < wins[i][1]:
                in_cyc.append(d["cold_ns"])
    n = len(cyc)
    classified = sum(idle.get(k, 0) for k in IDLE_CLASSES)
    return {"n": n, "first_index": cyc[0]["i"], "wall_ns": wall, "busy_ns": busy_t,
            "idle": {k: idle.get(k, 0) for k in IDLE_CLASSES} if segs is not None else None,
            "idle_unclassified_ns": (wall - busy_t - classified) if segs is not None else None,
            "drains": len(in_cyc) if segs is not None else None,
            "cold_start_median_ns": st.median(in_cyc) if in_cyc else None,
            "cross_util": busy_t / wall if wall else 0.0,
            "cycle_median_ns": st.median(walls), "busy_median_ns": st.median(busys),
            "phases": [{"key": k, "wall_ns": v[0], "busy_ns": v[1], "util": v[1] / v[0] if v[0] else 0.0}
                       for k, v in per.items()],
            "lead_median_ns": st.median(lead) if lead else None, "trail_median_ns": st.median(trail) if trail else None,
            "clusters": {"median": st.median(clusters), "mean": st.mean(clusters), "max": max(clusters)}
            if clusters else None}


def waterfall(R):
    """Per-cycle decomposition (ms): floor | GPU above floor | idle causes | residual vs the untraced cycle."""
    C = R["cycles"]
    if not C or not C.get("n"):
        return None
    n = C["n"]
    busy = C["busy_ns"] / n / 1e6
    traced = C["wall_ns"] / n / 1e6
    idle = {k: (v / n / 1e6) for k, v in (C.get("idle") or {}).items()}
    oh = R["overhead"] or {}
    untraced = oh.get("untraced_cycle_ms")
    overhead = max(0.0, traced - untraced) if untraced else 0.0
    rows, notes = [], []
    work = R["work"]
    if work and work["unit"] == "cycle":
        floor = work["floor_ms"]
        rows.append(("floor", floor, "measured floor model"))
        rows.append(("gpu_above_floor", busy - floor, "GPU busy − floor"))
        if busy < floor:
            notes.append("measured GPU busy (%.2f ms) is below the floor (%.2f ms): the work model or the "
                         "achievable rates are inconsistent with this run" % (busy, floor))
    else:
        rows.append(("gpu_busy", busy, "command-buffer occupancy per cycle"))
        if work:
            notes.append("work model unit %r is not 'cycle'; no floor in the waterfall" % work["unit"])
    if idle:
        hl = idle.get("host_late", 0.0)
        adj = max(0.0, hl - overhead)
        if overhead > hl:
            notes.append("trace overhead (%.2f ms) exceeds host-late idle (%.2f ms); the excess stays in the "
                         "residual" % (overhead, hl))
        rows.append(("host_late", adj, "host late, trace overhead removed" if overhead else "host late"))
        for k in ("submit_latency", "queued_stall", "unjoined"):
            rows.append((k, idle.get(k, 0.0), IDLE_LABEL[k]))
        un = (C.get("idle_unclassified_ns") or 0) / n / 1e6
        if un > 0:
            rows.append(("idle_unclassified", un, "idle before the first GPU interval of a cycle (no gap to classify)"))
    else:
        rows.append(("idle_unclassified", traced - busy - overhead, "idle (no submissions table)"))
    reference = untraced if untraced else traced
    if not untraced:
        notes.append("no untraced cycle: the waterfall is relative to the traced cycle (includes observer overhead)")
    model = sum(v for _, v, _ in rows)
    rows.append(("residual", reference - model, "reference cycle − sum of the buckets above"))
    return {"reference_cycle_ms": reference, "reference": "untraced" if untraced else "traced",
            "traced_cycle_ms": traced, "overhead_ms": overhead, "approximate": bool(C.get("approximate")),
            "rows": [{"bucket": k, "ms": v, "meaning": m} for k, v, m in rows], "notes": notes}


def driver_primitives(drv):
    out = []
    ro = drv.get("roofline") if isinstance(drv, dict) else None
    if isinstance(ro, dict):
        for name, v in ro.items():
            if isinstance(v, dict) and v.get("best_s"):
                out.append({"name": name, "best_ms": 1000 * v["best_s"],
                            "median_ms": 1000 * v["median_s"] if v.get("median_s") else None,
                            "GBps": v.get("GBps_best"), "TFLOPs": v.get("TFLOPs_best")})
    return out


# ============================================================ suite projection
def project_suite(e2e_path, mapping):
    """mapping: {cell: (run_result, assumed: bool)}. Decode seconds × waterfall fractions, per cell."""
    summ = json.loads(Path(e2e_path).read_text()).get("summary") or {}
    if not summ:
        raise InputError("%s has no 'summary' cells" % e2e_path)
    suite = sum(float(v["request_latency_s"]) for v in summ.values())
    buckets, cells = defaultdict(float), []
    for cell, v in sorted(summ.items()):
        dec = float(v["request_latency_s"]) - float(v["ttft_s"])
        m = mapping.get(cell)
        row = {"cell": cell, "decode_s": dec, "ttft_s": float(v["ttft_s"]), "run": None, "assumed": None}
        if m and m[0].get("waterfall"):
            R, assumed = m
            wf = R["waterfall"]
            row.update(run=R["name"], assumed=assumed)
            for b in wf["rows"]:
                buckets[b["bucket"]] += dec * b["ms"] / wf["reference_cycle_ms"]
        cells.append(row)
    projected = sum(c["decode_s"] for c in cells if c["run"])
    return {"e2e": file_record(e2e_path), "suite_s": suite, "projected_decode_s": projected,
            "buckets": [{"bucket": k, "s": v, "suite_share": v / suite if suite else 0.0} for k, v in buckets.items()],
            "cells": cells,
            "ttft_s": sum(c["ttft_s"] for c in cells),
            "note": "decode only (request latency − TTFT); prefill is not projected. Assumed cells reuse another "
                    "cell's per-cycle fractions."}


# ============================================================ findings (scoped statements, no verdicts)
def ms(ns):
    return ns / 1e6


def fmt_ms(v):
    if v is None:
        return "—"
    if abs(v) < 5e-7:
        v = 0.0
    a = abs(v)
    if a >= 1000:
        return "%.2f s" % (v / 1000.0)
    if a >= 1:
        return "%.2f ms" % v
    if a >= 0.001:
        return "%.1f µs" % (v * 1000.0)
    return "%.0f ns" % (v * 1e6)


def pct(x):
    if x is None:
        return "—"
    return "%.1f %%" % (0.0 if abs(x) < 5e-4 else 100 * x)


def findings(R):
    W, o = R["window"], []
    o.append("This process keeps the GPU occupied <b>%s</b> of the window (%s of %s). Occupancy means a command "
             "buffer of this process is executing. It is not ALU or bandwidth utilization."
             % (pct(W["util"]), fmt_ms(ms(W["busy_ns"])), fmt_ms(ms(W["span_ns"]))))
    if W.get("all_process_util") is not None:
        d = W["all_process_util"] - W["util"]
        o.append("Other processes add %+.1f pp of GPU activity inside this window%s."
                 % (100 * d, " — read the idle with care" if d > 0.10 else ""))
    small = sum(b["sum_ns"] for b in W["gap_buckets"] if b["bucket"] in ("<2 µs", "2–10 µs"))
    tot = W["idle_ns"]
    o.append("Gaps <b>between command buffers</b> under 10 µs total %s (%s of idle). Gaps between dispatches "
             "<i>inside</i> a command buffer are not visible in %s%s."
             % (fmt_ms(ms(small)), pct(small / tot if tot else 0), T_GPU,
                ": see the shader-timeline section" if (R["shaders"] or {}).get("rows") else
                "; a shader-timeline capture measures them"))
    enc = (R["idle"] or {}).get("encoders_per_cb")
    o.append("%d command buffers%s; median GPU span %s. Span length reflects how work is packed into buffers "
             "(MLX ops/MB per buffer), not the cost of any one kernel."
             % (W["command_buffers"], (" with %s encoder(s) each (median)" % enc["median"]) if enc else "",
                fmt_ms(ms(W["cb_span"]["median_ns"]))))
    I = R["idle"]
    if I:
        iw = I["window"]
        t = sum(iw.values()) or 1
        cs = I["cold_start"]
        o.append("Idle causes (window): host late <b>%s</b>, submit→start after a drain <b>%s</b>, stall with work "
                 "committed <b>%s</b>, unjoined %s. %d drains; after a drain the GPU starts a median %s after the "
                 "commit (p90 %s)."
                 % (pct(iw["host_late"] / t), pct(iw["submit_latency"] / t), pct(iw["queued_stall"] / t),
                    pct(iw["unjoined"] / t), I["drains"], fmt_ms(ms(cs["median_ns"])) if cs else "—",
                    fmt_ms(ms(cs["p90_ns"])) if cs else "—"))
    if R["queue"]:
        z = R["queue"][0]
        o.append("Nothing was committed and outstanding for <b>%s</b> of the window (queue depth 0)." % pct(z["share"]))
    S = R["shaders"]
    if S and S.get("rows"):
        top = sorted(S["classes"].items(), key=lambda kv: -kv[1]["exclusive_ns"])[:3]
        o.append("Shader timeline: %d rows. Shader rows cover %d of %d command buffers (%s of command-buffer time); "
                 "in covered buffers a shader is running %s of the time, so in-buffer bubbles (buffer active, no "
                 "shader) are about %s of busy time. Largest classes by share of shader time: %s."
                 % (S["rows"], S["covered_cbs"], S["cbs"], pct(S["coverage"]), pct(S["covered_shader_frac"]),
                    pct(1 - S["covered_shader_frac"]) if S["covered_shader_frac"] is not None else "—",
                    ", ".join("<code>%s</code> %s" % (html.escape(k), pct(v["share"])) for k, v in top)))
    elif S is not None:
        o.append("The shader table is present but has no rows for this process: the capture had no shader timeline "
                 "(use a bound template and attach before the first kernel runs).")
    C = R["cycles"]
    if C and not C.get("approximate"):
        n = C["n"]
        mat = [p for p in C["phases"] if p["wall_ns"] >= MATERIAL_PHASE * C["wall_ns"]]
        if mat:
            low = min(mat, key=lambda p: p["util"])
            o.append("Over %d correlated cycles: occupancy %s. The material host phase with the lowest GPU "
                     "occupancy is <code>%s</code> (%s, %s per cycle). The GPU runs asynchronously, so this phase "
                     "is where the GPU runs dry, not necessarily what it is executing."
                     % (n, pct(C["cross_util"]), low["key"], pct(low["util"]),
                        fmt_ms(ms(low["wall_ns"] - low["busy_ns"]) / n)))
    oh = R["overhead"]
    if oh and oh.get("overhead_ms") is not None:
        o.append("Trace overhead: traced cycle %s vs untraced %s (%+.1f %%). Keep/reject decisions belong to "
                 "untraced runs." % (fmt_ms(oh["traced_cycle_ms"]), fmt_ms(oh["untraced_cycle_ms"]),
                                     100 * oh["overhead_frac"]))
    wf = R["waterfall"]
    if wf and R["work"]:
        g = next((r["ms"] for r in wf["rows"] if r["bucket"] == "gpu_above_floor"), None)
        if g is not None:
            o.append("Against the work model floor of %s per cycle, GPU busy is %.2f× the floor."
                     % (fmt_ms(R["work"]["floor_ms"]), (R["work"]["floor_ms"] + g) / R["work"]["floor_ms"]))
    if R["counters"] is not None and not R["counters"]["useful"]:
        o.append("GPU counters recorded: %s only, so there is no counter evidence on bandwidth or limiters."
                 % ", ".join(R["counters"]["names"]) if R["counters"]["names"] else "No GPU counters recorded.")
    return o


LIMITS = [
    "Occupancy is the union of this process's <code>metal-gpu-intervals</code>, which are command-buffer intervals. "
    "A buffer running a chain of small dependent kernels counts as fully busy even at low bandwidth.",
    "Idle causes join GPU intervals to CPU submissions by command-buffer id, with commit taken as the end of the "
    "CommandBufferSubmission event. If GPU work appears to start before its commit, the warning above says so.",
    "Host-phase occupancy attributes asynchronous GPU work to the host phase in which it ran.",
    "A traced run carries observer overhead; the waterfall removes it from host-late idle, which is an assumption. "
    "Keep/reject decisions belong to untraced runs and the end-to-end judge.",
    "Shader exclusive time splits concurrent shaders equally. Summed shader durations overlap and are not wall time. "
    "The shader timeline samples dispatches; class estimates and bubbles assume covered command buffers are "
    "representative, and that every dispatch in a covered buffer has a row.",
    "The floor and suite projection are only as good as the supplied work model and the cell mapping; assumed "
    "cells are marked.",
    "A missing section means its input was absent, never a zero measurement.",
]


# ============================================================ headroom: class split, levers, conclusions
REALISTIC_ROOF = 0.6   # "realistic" target: a kernel class reaching 60 % of its roof


def class_split(R):
    """Per-class GPU time per cycle against the class floor.

    Source, in order of preference:
      1. named shader time inside correlated cycles (the work model's `match` regexes);
      2. the work model's `measured_ms`, e.g. an in-process ablation.
    When the measured classes do not sum to the trace's GPU busy per cycle, they are scaled to it
    (`reconcile`, default on) and the factor is reported.
    """
    W, C = R["work"], R["cycles"]
    if not W or not W["classes"]:
        return None
    n = C["n"] if C and C.get("n") else None
    busy_pc = (ms(C["busy_ns"]) / n) if n else None
    meas, src = {}, None
    SC = R.get("shaders_cycles")
    if SC and SC.get("rows") and n and any(c.get("match") for c in W["classes"]):
        for c in W["classes"]:
            g = SC["classes"].get(c["name"])
            if g and g.get("est_ns") is not None:
                meas[c["name"]] = ms(g["est_ns"]) / n
        if meas:
            src = "named shader time (sampled, extrapolated)"
            other = SC["classes"].get("unclassified")
            if other and other.get("est_ns"):
                meas["unclassified"] = ms(other["est_ns"]) / n
    if not meas:
        meas = {c["name"]: c["measured_ms"] for c in W["classes"] if c.get("measured_ms") is not None}
        src = W.get("measured_source") or "work model measured_ms"
    if not meas:
        return None
    raw = sum(meas.values())
    scale = (busy_pc / raw) if (W.get("reconcile", True) and busy_pc and raw) else 1.0
    by = {c["name"]: c for c in W["classes"]}
    rows = []
    for name, m_raw in meas.items():
        c = by.get(name, {"name": name, "bytes": None, "flops": None, "floor_ms": 0.0, "bound": "—"})
        m = m_raw * scale
        fl = c.get("floor_ms") or 0.0
        rows.append({"name": name, "measured_raw_ms": m_raw, "measured_ms": m, "floor_ms": fl, "above_ms": m - fl,
                     "realistic_ms": max(0.0, m - fl / REALISTIC_ROOF) if fl else None,
                     "bytes": c.get("bytes"), "flops": c.get("flops"),
                     "GBps": (c["bytes"] / (m / 1e3) / 1e9) if c.get("bytes") and m > 0 else None,
                     "TFLOPs": (c["flops"] / (m / 1e3) / 1e12) if c.get("flops") and m > 0 else None,
                     "AI": (c["flops"] / c["bytes"]) if c.get("flops") and c.get("bytes") else None,
                     "roof_frac": (fl / m) if fl and m > 0 else None, "bound": c.get("bound")})
    rows.sort(key=lambda r: -r["above_ms"])
    return {"source": src, "scale": scale, "raw_sum_ms": raw, "busy_pc_ms": busy_pc, "rows": rows}


def levers(R, P=None):
    """Ranked headroom items per cycle: upper bound (to floor / to zero) and, for kernels, a 60 %-of-roof target."""
    wf = R["waterfall"]
    if not wf:
        return None
    ref = wf["reference_cycle_ms"]
    eps = 0.002 * ref
    rowsd = {r["bucket"]: r["ms"] for r in wf["rows"]}
    out, cs = [], R.get("class_split")
    if cs:
        for r in cs["rows"]:
            if r["above_ms"] > eps:
                out.append({"key": "kernel:" + r["name"], "kind": "kernel", "cls": r["name"], "ms": r["above_ms"],
                            "realistic_ms": r["realistic_ms"] if (r["realistic_ms"] or 0) > eps else None,
                            "roof_frac": r["roof_frac"],
                            "basis": ("shader" if cs["source"].startswith("named") else "ablation") +
                                     (" ×%.2f" % cs["scale"] if abs(cs["scale"] - 1) > 0.005 else "")})
    elif "gpu_above_floor" in rowsd:
        out.append({"key": "kernel:all", "kind": "kernel", "cls": "all", "ms": rowsd["gpu_above_floor"],
                    "realistic_ms": None, "roof_frac": None, "basis": "trace − floor"})
    for k in ("host_late", "submit_latency", "queued_stall", "unjoined", "idle_unclassified"):
        if rowsd.get(k, 0) > eps:
            out.append({"key": k, "kind": "idle", "cls": None, "ms": rowsd[k], "realistic_ms": None, "roof_frac": None,
                        "basis": "trace"})
    out.sort(key=lambda x: -x["ms"])
    dec = P["projected_decode_s"] if P else None
    for x in out:
        x["frac"] = x["ms"] / ref
        x["suite_s"] = dec * x["frac"] if dec else None
        x["suite_frac"] = (x["suite_s"] / P["suite_s"]) if (dec and P["suite_s"]) else None
        x["suite_realistic_s"] = dec * x["realistic_ms"] / ref if (dec and x["realistic_ms"] is not None) else None
    return out
