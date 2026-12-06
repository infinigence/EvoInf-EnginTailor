"""SVG figures and the self-contained single-run HTML page."""
from __future__ import annotations

import json
import platform
import statistics as st

from .trace import IDLE_CLASSES, IDLE_LABEL, Merged, T_SHADER, T_SUB, TOOL, VERSION
from .analysis import findings, fmt_ms, LIMITS, ms, pct
from .text import BUCKET_TXT, conclusions, esc, lever_name, TXT


# ============================================================ svg / html
CSS = """
:root{--fg:#1d262c;--mut:#66727a;--line:#dfe6e9;--bg:#fff;--acc:#2f6f8f;--warn:#c46a3a;--good:#2f7f5f}
*{box-sizing:border-box}
body{margin:0;background:#f5f7f8;color:var(--fg);font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",
 Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:34px 26px 90px}
h1{font-size:27px;margin:0 0 6px;letter-spacing:-.01em}
h2{font-size:18px;margin:38px 0 12px;padding-bottom:7px;border-bottom:1px solid var(--line)}
h3{font-size:13px;margin:22px 0 8px;color:var(--mut);text-transform:uppercase;letter-spacing:.06em}
.sub{color:var(--mut);margin:0 0 18px}
.card{background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:18px 20px;margin:14px 0}
.concl{background:#f1f7fa;border:1px solid #cfe3ec;border-radius:10px;padding:16px 22px;margin:16px 0}
.concl ol{margin:4px 0;padding-left:22px}.concl li{margin:8px 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:18px 0}
.kpi{background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:23px;font-weight:600;letter-spacing:-.02em}
.kpi .l{font-size:11.5px;color:var(--mut);letter-spacing:.03em;margin-top:3px}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--mut);font-weight:600;font-size:12px;letter-spacing:.03em}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.pos{color:var(--good);font-weight:600}.neg{color:var(--warn);font-weight:600}.noise{color:var(--mut)}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;background:#eef2f4;padding:1.5px 5px;
 border-radius:4px}
.chips{display:flex;flex-wrap:wrap;gap:7px;margin:2px 0 6px}
.chip{font-size:12px;color:var(--mut);background:#eef2f4;border-radius:20px;padding:3px 11px}
ul.obs{margin:8px 0 0;padding-left:20px}ul.obs li{margin:7px 0}
.lim{background:#fdf6f1;border:1px solid #f0d9c8;border-radius:10px;padding:14px 18px;margin:14px 0}
.lim h3{margin-top:0;color:var(--warn)}
details{background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:10px 18px;margin:14px 0}
details>summary{cursor:pointer;font-weight:600;font-size:15px;padding:4px 0}
details h2{font-size:15px;margin-top:26px}
.bar{display:inline-block;height:10px;background:#2f6f8f;border-radius:2px;vertical-align:middle}
footer{margin-top:44px;color:var(--mut);font-size:12.5px;border-top:1px solid var(--line);padding-top:14px}
"""
PALETTE = {"floor": "#54a24b", "gpu_above_floor": "#4c78a8", "gpu_busy": "#4c78a8", "host_late": "#e45756",
           "submit_latency": "#f2b447", "queued_stall": "#b279a2", "unjoined": "#bab0ac",
           "idle_unclassified": "#d8b5a5", "residual": "#d5dcdf",
           "build": "#f58518", "encode": "#72b7b2", "wait": "#9ecae9", "host": "#bab0ac"}
CLASS_COLORS = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#ff9da6", "#9d755d", "#eeca3b", "#72b7b2", "#bab0ac"]


def table(headers, rows, num=()):
    h = "".join("<th%s>%s</th>" % (" class='n'" if i in num else "", esc(c)) for i, c in enumerate(headers))
    b = "".join("<tr>%s</tr>" % "".join("<td%s>%s</td>" % (" class='n'" if i in num else "", c)
                                       for i, c in enumerate(r)) for r in rows)
    return "<table><thead><tr>%s</tr></thead><tbody>%s</tbody></table>" % (h, b)


def card(title, body, sid=""):
    return "<section id='%s'><h2>%s</h2><div class='card'>%s</div></section>" % (sid, esc(title), body)


def unavailable(title, why, sid=""):
    return "<section id='%s'><h2>%s</h2><div class='lim'><h3>—</h3>%s</div></section>" % (sid, esc(title), why)


def svg_strip(bins, span_ms, w=1120, h=54):
    n = max(1, len(bins))
    bw = w / n
    rects = "".join('<rect x="%.2f" y="0" width="%.2f" height="%d" fill="rgb(%d,%d,%d)"/>'
                    % (i * bw, bw + 0.6, h, int(230 - 150 * v), int(236 - 90 * v), int(238 - 40 * v))
                    for i, v in enumerate(max(0.0, min(1.0, x)) for x in bins))
    ticks = "".join('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#c9d2d6"/><text x="%.1f" y="%d" font-size="10" '
                    'fill="#66727a" text-anchor="middle">%s</text>' % (w * k / 6, h, w * k / 6, h + 4, w * k / 6, h + 16,
                                                                       fmt_ms(span_ms * k / 6)) for k in range(7))
    return '<svg viewBox="0 0 %d %d" width="100%%" role="img">%s%s</svg>' % (w, h + 20, rects, ticks)


def occupancy_bins(merged, t0, t1, n=1400):
    span = max(1, t1 - t0)
    width = span / n
    busy = [0.0] * n
    for s, e in merged:
        for k in range(max(0, int((s - t0) / width)), min(n - 1, int((e - t0) / width)) + 1):
            lo, hi = max(s, t0 + k * width), min(e, t0 + (k + 1) * width)
            if hi > lo:
                busy[k] += (hi - lo) / width
    return busy


def svg_stack(rows, w=1120, h=50, total=None, labels=None):
    """One horizontal stacked bar of (key, ms); values ≤ 0 are skipped."""
    pos = [(k, v) for k, v in rows if v > 0]
    tot = total or sum(v for _, v in pos) or 1.0
    x, out = 0.0, []
    for k, v in pos:
        bw = (w - 2) * v / tot
        out.append('<rect x="%.2f" y="4" width="%.2f" height="%d" fill="%s" stroke="#fff"><title>%s %s</title></rect>'
                   % (x, bw, h - 8, PALETTE.get(k, "#9aa5ab"), esc((labels or {}).get(k, k)), fmt_ms(v)))
        if bw > 54:
            out.append('<text x="%.2f" y="%d" font-size="12" font-weight="600" fill="#fff" text-anchor="middle">%s</text>'
                       % (x + bw / 2, h / 2 + 5, esc(fmt_ms(v))))
        x += bw
    return '<svg viewBox="0 0 %d %d" width="100%%">%s</svg>' % (w, h, "".join(out))


def svg_legend(items):
    """items: [(color, label)]"""
    return "<div class='chips'>%s</div>" % "".join(
        "<span class='chip'><span style='display:inline-block;width:10px;height:10px;background:%s;margin-right:6px;"
        "border-radius:2px'></span>%s</span>" % (c, esc(l)) for c, l in items)


def svg_hist(values_ns, lo=None, hi=None, w=1120, h=160, bins=44, color="#4c78a8", label=""):
    if not values_ns:
        return ""
    lo = min(values_ns) if lo is None else lo
    hi = max(values_ns) if hi is None else hi
    hi = hi if hi > lo else lo + 1
    counts = [0] * bins
    for v in values_ns:
        counts[min(bins - 1, max(0, int((v - lo) / (hi - lo) * bins)))] += 1
    mx, bw = max(counts) or 1, (w - 60) / bins
    out = ['<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s"/>'
           % (40 + i * bw, h - 20 - (h - 30) * c / mx, max(0.6, bw - 1), (h - 30) * c / mx, color)
           for i, c in enumerate(counts)]
    out += ['<text x="%.1f" y="%d" font-size="10" fill="#66727a" text-anchor="middle">%s</text>'
            % (40 + (w - 60) * k / 4, h - 6, fmt_ms(ms(lo + (hi - lo) * k / 4))) for k in range(5)]
    out.append('<text x="40" y="12" font-size="11" fill="#66727a">%s</text>' % esc(label))
    return '<svg viewBox="0 0 %d %d" width="100%%">%s</svg>' % (w, h, "".join(out))


def _nice_step(span_ms, target=10):
    raw = span_ms / target
    p = 10 ** int(f"{raw:e}".split("e")[1])
    for m in (1, 2, 5, 10):
        if raw <= m * p:
            return m * p
    return 10 * p


def svg_roofline(points, bw_GBps, peak_TF, w=1120, h=430):
    """Log-log roofline: x = FLOP/byte, y = TFLOP/s. points: [(label, AI, TFLOPs, shape, color)]"""
    import math
    pts = [p for p in points if p[1] and p[2]]
    if not pts or not bw_GBps:
        return ""
    ridge = peak_TF * 1e3 / bw_GBps if peak_TF else None
    xs = [p[1] for p in pts] + ([ridge] if ridge else [])
    ys = [p[2] for p in pts] + ([peak_TF] if peak_TF else [])
    x0, x1 = 10 ** math.floor(math.log10(min(xs) / 2)), 10 ** math.ceil(math.log10(max(xs) * 3))
    y0, y1 = 10 ** math.floor(math.log10(min(ys) / 2)), 10 ** math.ceil(math.log10(max(ys) * 2))
    L, R_, T, B = 70, 30, 20, 50
    X = lambda v: L + (w - L - R_) * (math.log10(v) - math.log10(x0)) / (math.log10(x1) - math.log10(x0))
    Y = lambda v: h - B - (h - T - B) * (math.log10(v) - math.log10(y0)) / (math.log10(y1) - math.log10(y0))
    out = []
    for e in range(int(math.log10(x0)), int(math.log10(x1)) + 1):
        out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#eef2f4"/><text x="%.1f" y="%d" font-size="11" '
                   'fill="#66727a" text-anchor="middle">%s</text>' % (X(10 ** e), T, X(10 ** e), h - B, X(10 ** e),
                                                                      h - B + 16, "%g" % 10 ** e))
    for e in range(int(math.log10(y0)), int(math.log10(y1)) + 1):
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#eef2f4"/><text x="%d" y="%.1f" font-size="11" '
                   'fill="#66727a" text-anchor="end">%s</text>' % (L, Y(10 ** e), w - R_, Y(10 ** e), L - 6, Y(10 ** e) + 4,
                                                                   "%g" % 10 ** e))
    # roof: bandwidth slope then compute ceiling
    xa, xb = x0, (min(ridge, x1) if ridge else x1)
    out.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#333" stroke-width="2"/>'
               % (X(xa), Y(max(y0, bw_GBps * xa / 1e3)), X(xb), Y(bw_GBps * xb / 1e3)))
    out.append('<text x="%.1f" y="%.1f" font-size="11" fill="#333" transform="rotate(-%.1f %.1f %.1f)">%.0f GB/s</text>'
               % (X(xa * 3), Y(bw_GBps * xa * 3 / 1e3) - 8,
                  math.degrees(math.atan2(Y(bw_GBps * xa / 1e3) - Y(bw_GBps * xa * 10 / 1e3), X(xa * 10) - X(xa))),
                  X(xa * 3), Y(bw_GBps * xa * 3 / 1e3) - 8, bw_GBps))
    if ridge and ridge < x1:
        out.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#333" stroke-width="2"/>'
                   % (X(ridge), Y(peak_TF), X(x1), Y(peak_TF)))
        out.append('<text x="%.1f" y="%.1f" font-size="11" fill="#333" text-anchor="end">%.1f TFLOP/s</text>'
                   % (X(x1) - 4, Y(peak_TF) - 6, peak_TF))
        out.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%d" stroke="#999" stroke-dasharray="3,3"/>'
                   '<text x="%.1f" y="%d" font-size="10" fill="#666" text-anchor="middle">ridge %.0f FLOP/B</text>'
                   % (X(ridge), Y(peak_TF), X(ridge), h - B, X(ridge), h - B - 4, ridge))
    placed, boxes = [], [(X(p[1]) - 8, Y(p[2]) - 8, X(p[1]) + 8, Y(p[2]) + 8) for p in pts]
    for label, ai, tf, shape, color in pts:
        x, y = X(ai), Y(tf)
        if shape == "diamond":
            out.append('<path d="M%.1f %.1f l7 7 l-7 7 l-7 -7 z" fill="%s" stroke="#fff"/>' % (x, y - 7, color))
        elif shape == "square":
            out.append('<rect x="%.1f" y="%.1f" width="12" height="12" fill="%s" stroke="#fff"/>' % (x - 6, y - 6, color))
        else:
            out.append('<circle cx="%.1f" cy="%.1f" r="6" fill="%s" stroke="#fff"/>' % (x, y, color))
        tw = 6.6 * len(label) + 4
        best = None
        for dx, dy, anchor in ((10, 4, "start"), (10, -10, "start"), (10, 18, "start"), (-10, 4, "end"),
                               (-10, -10, "end"), (-10, 18, "end"), (10, -24, "start"), (10, 32, "start")):
            bx0 = x + dx if anchor == "start" else x + dx - tw
            box = (bx0, y + dy - 11, bx0 + tw, y + dy + 3)
            hit = any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in placed + boxes
                      if b != (x - 8, y - 8, x + 8, y + 8))
            if not hit and box[2] < w - 4:
                best = (dx, dy, anchor, box)
                break
        if best is None:
            best = (10, 4, "start", (x + 10, y - 7, x + 10 + tw, y + 7))
        dx, dy, anchor, box = best
        placed.append(box)
        if abs(dy) > 10:
            out.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#999" stroke-width="0.8"/>'
                       % (x, y, x + (dx - 2 if anchor == "start" else dx + 2), y + dy - 4))
        out.append('<text x="%.1f" y="%.1f" font-size="11.5" fill="#1d262c" text-anchor="%s">%s</text>'
                   % (x + dx, y + dy, anchor, esc(label)))
    out.append('<text x="%.1f" y="%d" font-size="11" fill="#66727a" text-anchor="middle">FLOP / byte</text>'
               % ((L + w - R_) / 2, h - 10))
    out.append('<text x="14" y="%.1f" font-size="11" fill="#66727a" transform="rotate(-90 14 %.1f)" '
               'text-anchor="middle">TFLOP/s</text>' % ((T + h - B) / 2, (T + h - B) / 2))
    return '<svg viewBox="0 0 %d %d" width="100%%">%s</svg>' % (w, h, "".join(out))


def pick_cycles(cyc, k=3):
    """k consecutive cycles whose lengths sit closest to the median (a representative stretch)."""
    if not cyc:
        return []
    if len(cyc) <= k:
        return cyc
    med = st.median(c["b"] - c["a"] for c in cyc)
    best = min(range(len(cyc) - k + 1),
               key=lambda i: sum(abs((cyc[i + j]["b"] - cyc[i + j]["a"]) - med) for j in range(k)) +
               sum(1e12 for j in range(k - 1) if cyc[i + j + 1]["i"] != cyc[i + j]["i"] + 1))
    return cyc[best:best + k]


def svg_timeline(R, lang, k=3, w=1120):
    D = R.get("_detail") or {}
    cyc = pick_cycles(D.get("cyc") or [], k)
    t = TXT[lang]
    if cyc:
        a, b = cyc[0]["a"], cyc[-1]["b"]
    else:   # no driver stamps: a window in the middle of the trace, about 40 command buffers long
        W = R["window"]
        span = min(W["span_ns"], max(2_000_000, 40 * W["cb_span"]["median_ns"]))
        mid = W["t0_ns"] + (W["span_ns"] - span) // 2
        a, b = mid, mid + span
    span = b - a
    L, Rm = 120, 16
    X = lambda v: L + (w - L - Rm) * (v - a) / span
    lanes = ([("host", t["lane_host"], 26)] if cyc else []) + [("commit", t["lane_commit"], 14),
                                                              ("gpu", t["lane_gpu"], 26)]
    sh = [x for x in (D.get("sh") or []) if x[1] > a and x[0] < b]
    if sh:
        lanes.append(("shader", t["lane_shader"], 22))
    oth = D.get("others").segments(a, b) if D.get("others") else []
    if oth:
        lanes.append(("other", t["lane_other"], 12))
    y, ys = 34, {}
    for key, _, hgt in lanes:
        ys[key] = (y, hgt)
        y += hgt + 22
    H = y + 26
    out = []
    step = _nice_step(span / 1e6)
    tick = 0.0
    while tick <= span / 1e6 + 1e-9:
        x = X(a + tick * 1e6)
        out.append('<line x1="%.1f" y1="26" x2="%.1f" y2="%d" stroke="#eef2f4"/><text x="%.1f" y="%d" font-size="10" '
                   'fill="#66727a" text-anchor="middle">%g ms</text>' % (x, x, H - 22, x, H - 8, round(tick, 3)))
        tick += step
    for key, label, hgt in lanes:
        y0, _ = ys[key]
        out.append('<text x="%d" y="%.1f" font-size="12" fill="#33404a" text-anchor="end">%s</text>'
                   % (L - 10, y0 + hgt / 2 + 4, esc(label)))
    for c in cyc:
        out.append('<line x1="%.1f" y1="16" x2="%.1f" y2="%d" stroke="#888" stroke-dasharray="4,3"/>'
                   % (X(c["a"]), X(c["a"]), H - 22))
        lab = "%s #%d" % (t["cycle"], c["i"])
        if c.get("k") is not None:
            lab += " (k=%s, accepted %s)" % (c["k"], c.get("accepted"))
        out.append('<text x="%.1f" y="14" font-size="11" fill="#33404a">%s · %s</text>'
                   % (X(c["a"]) + 4, esc(lab), fmt_ms(ms(c["b"] - c["a"]))))
        y0, hgt = ys["host"]
        for name, pa, pb in c["parts"]:
            if pb <= pa:
                continue
            out.append('<rect x="%.2f" y="%d" width="%.2f" height="%d" fill="%s"><title>%s %s</title></rect>'
                       % (X(pa), y0, max(0.5, X(pb) - X(pa)), hgt, PALETTE.get(name, "#ccc"), name, fmt_ms(ms(pb - pa))))
            wpx, full, short = X(pb) - X(pa), "%s %s" % (name, fmt_ms(ms(pb - pa))), fmt_ms(ms(pb - pa))
            txt = full if wpx > 6.4 * len(full) + 8 else short if wpx > 6.4 * len(short) + 6 else ""
            if txt:
                out.append('<text x="%.1f" y="%.1f" font-size="11" fill="#fff" text-anchor="middle">%s</text>'
                           % ((X(pa) + X(pb)) / 2, y0 + hgt / 2 + 4, txt))
    y0, hgt = ys["commit"]
    for cm in D.get("commits") or []:
        if a <= cm <= b:
            out.append('<line x1="%.2f" y1="%d" x2="%.2f" y2="%d" stroke="#555" stroke-width="0.8"/>'
                       % (X(cm), y0, X(cm), y0 + hgt))
    y0, hgt = ys["gpu"]
    for s, e in R["busy"].segments(a, b):
        out.append('<rect x="%.2f" y="%d" width="%.2f" height="%d" fill="#4c78a8"/>' % (X(s), y0, max(0.4, X(e) - X(s)), hgt))
    for s, e, cls in D.get("segs") or []:
        if e <= a or s >= b:
            continue
        s, e = max(s, a), min(e, b)
        out.append('<rect x="%.2f" y="%d" width="%.2f" height="%d" fill="%s" opacity="0.9"><title>%s %s</title></rect>'
                   % (X(s), y0, max(0.4, X(e) - X(s)), hgt, PALETTE.get(cls, "#ccc"),
                      esc(BUCKET_TXT[lang].get(cls, cls)), fmt_ms(ms(e - s))))
        if e - s >= 500_000:
            out.append('<text x="%.1f" y="%d" font-size="10.5" fill="#b03a2e" text-anchor="middle">%s</text>'
                       % ((X(s) + X(e)) / 2, y0 + hgt + 12, fmt_ms(ms(e - s))))
    legend = ([(PALETTE[p], p) for p in ("build", "encode", "wait", "host")] if cyc else []) + [("#4c78a8", t["lane_gpu"])] + \
        [(PALETTE[c], BUCKET_TXT[lang][c]) for c in ("host_late", "submit_latency", "queued_stall")]
    if sh:
        y0, hgt = ys["shader"]
        cmap = {}
        for s, e, n, cls in sh:
            key = n if cls == "unclassified" else cls
            col = cmap.setdefault(key, CLASS_COLORS[(len(cmap) + 1) % len(CLASS_COLORS)])
            s, e = max(s, a), min(e, b)
            out.append('<rect x="%.2f" y="%d" width="%.2f" height="%d" fill="%s"><title>%s</title></rect>'
                       % (X(s), y0, max(0.4, X(e) - X(s)), hgt, col, esc(n)))
        legend += [(c, "shader: " + k) for k, c in cmap.items()]
    if oth:
        y0, hgt = ys["other"]
        for s, e in oth:
            out.append('<rect x="%.2f" y="%d" width="%.2f" height="%d" fill="#bbb"/>' % (X(s), y0, max(0.4, X(e) - X(s)), hgt))
    return '<svg viewBox="0 0 %d %d" width="100%%">%s</svg>' % (w, H, "".join(out)), legend


def head(meta):
    return ('<!doctype html><html lang="%s"><head><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>%s</title><style>%s</style></head><body>'
            '<div class="wrap"><h1>%s</h1><p class="sub">%s</p><div class="chips">%s</div>'
            % (meta.get("lang", "en"), esc(meta["title"]), CSS, esc(meta["title"]), esc(meta.get("subtitle", "")),
               "".join("<span class='chip'>%s</span>" % esc(c) for c in meta.get("chips", []))))


def foot(prov, limits, data, lang):
    rows = [(esc(k), "<code>%s</code>" % esc(v)) for k, v in prov]
    blob = json.dumps(data, default=_json_default, ensure_ascii=False).replace("</", "<\\/")
    return ("<details id='method'><summary>%s</summary>%s<div class='lim'><h3>Limits</h3><ul class='obs'>%s</ul></div>"
            "</details><footer>%s %s · %s</footer>"
            "<script type='application/json' id='mst-data'>%s</script></div></body></html>"
            % (esc(TXT[lang]["method"]), table(["item", "value"], rows), "".join("<li>%s</li>" % l for l in limits),
               TOOL, VERSION, "所有数字都在本文件末尾的 JSON 块（id=mst-data）里" if lang == "zh"
               else "every number is in the JSON block at the end of this file (id=mst-data)", blob))


def section_conclusions(R, P, lang):
    c = conclusions(R, P, lang)
    if not c:
        return ""
    warn = ""
    if R["warnings"]:
        warn = "<div class='lim'><h3>%s</h3><ul class='obs'>%s</ul></div>" % (
            esc(TXT[lang]["warnings"]), "".join("<li>%s</li>" % esc(w) for w in R["warnings"]))
    return "<section id='conclusions'><h2>%s</h2><div class='concl'><ol>%s</ol></div>%s</section>" % (
        esc(TXT[lang]["conclusions"]), "".join("<li>%s</li>" % x for x in c), warn)


def section_levers(R, lang):
    L, t, u = R.get("levers"), TXT[lang], TXT[lang]["cycle"]
    if not L:
        return ""
    has_suite = any(x["suite_s"] is not None for x in L)
    mx = max(x["ms"] for x in L) or 1
    hdr = [t["lever"], t["per_u"].format(u=u), t["share"].format(u=u)]
    if has_suite:
        hdr.append(t["suite"])
    hdr += [t["real"], t["roof_pct"], t["basis"]]
    rows = []
    for x in L:
        r = [esc(lever_name(x, lang)),
             "<span class='bar' style='width:%dpx'></span> %s" % (int(120 * x["ms"] / mx), fmt_ms(x["ms"])),
             pct(x["frac"])]
        if has_suite:
            r.append(("%.1f s · %s" % (x["suite_s"], pct(x["suite_frac"]))) if x["suite_s"] is not None else "—")
        if x["realistic_ms"] is not None:
            real = fmt_ms(x["realistic_ms"])
            if x.get("suite_realistic_s") is not None:
                real += " · %.1f s" % x["suite_realistic_s"]
        else:
            real = "—"
        r += [real, pct(x["roof_frac"]) if x["roof_frac"] else "—", esc(x["basis"])]
        rows.append(r)
    cs = R.get("class_split")
    src = cs["source"] if cs else ""
    note = ("上限 = 这一项降到 floor（kernel）或降到 0（空闲）能省的时间；各项合计不超过（{u}时长 − floor）。"
            "现实目标 = kernel 达到 60% 上限时能省的时间。依据：trace = 本次 Metal trace 实测；ablation/shader = 类别时间来源（{s}），"
            "×系数 = 按 trace 测到的 GPU 忙时间缩放。").format(u=u, s=src) if lang == "zh" else \
        ("Upper bound = the item driven to its floor (kernels) or to zero (idle); items add to at most (cycle − floor). "
         "Realistic = a kernel class reaching 60 %% of its roof. Basis: trace = measured in this Metal trace; "
         "ablation/shader = class times from %s; ×factor = scaled to the traced GPU busy time." % src)
    return card(t["levers"], table(hdr, rows, num=tuple(range(1, len(hdr) - 1))) +
                "<p class='sub' style='margin-top:10px'>%s</p>" % esc(note), "levers")


def section_missing(R, lang):
    zh, t, u = lang == "zh", TXT[lang], TXT[lang]["cycle"]
    need = []
    if not (R.get("_detail") or {}).get("cyc"):
        need.append((t["anatomy"].format(u=u) + " / " + (t["timeline"].format(n=3, u=u)),
                     t["no_tl"].format(u=u)))
    if not R.get("class_split"):
        need.append((t["roofline"], t["no_roof"]))
    if not R.get("waterfall"):
        need.append((t["levers"], ("需要上面两项。" if zh else "Needs both of the above.")))
    if not need:
        return ""
    return "<section id='missing'><h2>%s</h2><div class='lim'><ul class='obs'>%s</ul></div></section>" % (
        "需要更多输入" if zh else "More inputs unlock", "".join("<li><b>%s</b>：%s</li>" % (esc(a), esc(b)) if zh else
                                                         "<li><b>%s</b>: %s</li>" % (esc(a), esc(b)) for a, b in need))


def section_anatomy(R, lang):
    wf, t, u = R["waterfall"], TXT[lang], TXT[lang]["cycle"]
    if not wf:
        return ""
    rows = [(r["bucket"], r["ms"]) for r in wf["rows"]]
    lab = BUCKET_TXT[lang]
    body = svg_stack(rows, total=max(wf["reference_cycle_ms"], sum(v for _, v in rows if v > 0)), labels=lab)
    body += svg_legend([(PALETTE.get(k, "#9aa5ab"), lab.get(k, k)) for k, v in rows if v > 0])
    body += table([t["bucket"], t["ms_u"].format(u=u), t["share"].format(u=u)],
                  [(esc(lab.get(r["bucket"], r["bucket"])), fmt_ms(r["ms"]), pct(r["ms"] / wf["reference_cycle_ms"]))
                   for r in wf["rows"]], num=(1, 2))
    ref = ("参照：不开 trace 的%s %s（开 trace 时 %s，trace 开销 %s）" % (u, fmt_ms(wf["reference_cycle_ms"]),
                                                             fmt_ms(wf["traced_cycle_ms"]), fmt_ms(wf["overhead_ms"]))) \
        if lang == "zh" and wf["reference"] == "untraced" else \
        ("reference: %s %s %s (traced %s, overhead %s)" % (wf["reference"], u, fmt_ms(wf["reference_cycle_ms"]),
                                                          fmt_ms(wf["traced_cycle_ms"]), fmt_ms(wf["overhead_ms"])))
    body += "<p class='sub' style='margin-top:10px'>%s%s</p>" % (esc(ref), "; approximate" if wf["approximate"] else "")
    if wf["notes"]:
        body += "<ul class='obs'>%s</ul>" % "".join("<li>%s</li>" % esc(n) for n in wf["notes"])
    return card(t["anatomy"].format(u=u), body, "anatomy")


def section_roofline(R, lang):
    t, cs, W = TXT[lang], R.get("class_split"), R["work"]
    if not W:
        return ""
    ach = W["achievable"]
    bw, tf = ach.get("bandwidth_GBps"), ach.get("compute_TFLOPs")
    pts, rows = [], []
    if cs:
        for i, r in enumerate(cs["rows"]):
            if r["AI"] and r["TFLOPs"]:
                pts.append((r["name"], r["AI"], r["TFLOPs"], "circle", CLASS_COLORS[i % len(CLASS_COLORS)]))
            rows.append((esc(r["name"]), fmt_ms(r["measured_ms"]), fmt_ms(r["floor_ms"]) if r["floor_ms"] else "—",
                         ("%.2f×" % (r["measured_ms"] / r["floor_ms"])) if r["floor_ms"] else "—",
                         ("%.0f GB/s" % r["GBps"]) if r["GBps"] else "—",
                         ("%.2f" % r["TFLOPs"]) if r["TFLOPs"] else "—",
                         ("%.1f" % r["AI"]) if r["AI"] else "—", pct(r["roof_frac"]) if r["roof_frac"] else "—"))
    C = R["cycles"]
    tb = sum(c.get("bytes") or 0 for c in W["classes"])
    tfl = sum(c.get("flops") or 0 for c in W["classes"])
    if C and C.get("n") and tb and tfl:
        busy = ms(C["busy_ns"]) / C["n"]
        pts.append((("整个%s（GPU 忙）" if lang == "zh" else "whole %s (GPU busy)") % TXT[lang]["cycle"], tfl / tb,
                    tfl / (busy / 1e3) / 1e12, "diamond", "#1d262c"))
    for i, p in enumerate(W.get("extra_points") or []):
        if p.get("bytes") and p.get("flops") and p.get("measured_ms"):
            ai = p["flops"] / p["bytes"]
            tfa = p["flops"] / (p["measured_ms"] / 1e3) / 1e12
            pts.append((p["name"], ai, tfa, "square", "#e45756"))
            roof = min(bw * ai / 1e3, tf) if (bw and tf) else None
            fl = max(p["bytes"] / (bw * 1e9), p["flops"] / (tf * 1e12)) * 1e3 if (bw and tf) else None
            rows.append((esc(p["name"]) + " ■", fmt_ms(p["measured_ms"]), fmt_ms(fl) if fl else "—",
                         ("%.2f×" % (p["measured_ms"] / fl)) if fl else "—",
                         "%.0f GB/s" % (p["bytes"] / (p["measured_ms"] / 1e3) / 1e9), "%.2f" % tfa, "%.1f" % ai,
                         pct(tfa / roof) if roof else "—"))
    t_ = TXT[lang]
    body = svg_roofline(pts, bw, tf) if pts else ""
    if rows:
        body += table([t_["cls"], t_["measured"] + " ms", t_["floor"] + " ms", t_["x_floor"], t_["achieved"],
                       t_["tflops"] + " TFLOP/s", t_["ai"] + " FLOP/B", t_["roof_pct"]], rows, num=(1, 2, 3, 4, 5, 6, 7))
    note = []
    if cs:
        note.append(("类别时间来源：%s%s。" % (cs["source"], "，按 trace 测到的 GPU 忙时间 %.2f ms 缩放 ×%.2f（原始合计 %.2f ms）"
                                          % (cs["busy_pc_ms"], cs["scale"], cs["raw_sum_ms"]) if abs(cs["scale"] - 1) > 0.005
                                          else "")) if lang == "zh" else
                    ("class times: %s%s." % (cs["source"], ", scaled ×%.2f to the traced GPU busy %.2f ms (raw sum %.2f ms)"
                                             % (cs["scale"], cs["busy_pc_ms"], cs["raw_sum_ms"])
                                             if abs(cs["scale"] - 1) > 0.005 else "")))
    note.append(("上限：带宽 %s GB/s，算力 %s TFLOP/s（%s）。圆点 = kernel 类别，菱形 = 整个%s，方块 = 外部参考点。"
                 % (bw, tf, W.get("source") or "work model", TXT[lang]["cycle"])) if lang == "zh" else
                ("roofs: %s GB/s, %s TFLOP/s (%s). Circles = classes, diamond = the whole cycle, squares = reference "
                 "points." % (bw, tf, W.get("source") or "work model")))
    body += "<p class='sub' style='margin-top:10px'>%s</p>" % esc(" ".join(note))
    if not cs:
        body += "<div class='lim'>%s</div>" % esc(t["no_roof"])
    return card(t["roofline"], body, "roofline")


def section_timeline(R, lang, k=3):
    t, u = TXT[lang], TXT[lang]["cycle"]
    svg, legend = svg_timeline(R, lang, k)
    if not svg:
        return ""
    if not (R.get("_detail") or {}).get("cyc"):
        title = "时间线：trace 中段的一段窗口" if lang == "zh" else "Timeline: a window from the middle of the trace"
        note = ("没有驱动 JSON，所以没有 host 阶段和周期边界。竖线 = command buffer 提交；GPU 行深蓝 = 在执行，彩色 = 空闲及原因。"
                if lang == "zh" else "No driver JSON, so no host phases or cycle boundaries. Ticks = commits; GPU lane dark "
                                     "= executing, colored = idle and why.")
        return card(title, svg + svg_legend(legend) + "<p class='sub' style='margin-top:8px'>%s</p>" % esc(note),
                    "timeline")
    note = ("从上到下：host 线程在做什么（build 构图 / encode 提交 / wait 等结果 / host 收尾）；每条竖线是一次 command buffer "
            "提交；GPU 行深蓝 = 在执行，彩色 = 空闲及原因（≥0.5 ms 的标了时长）。") if lang == "zh" else \
        ("Top to bottom: what the host thread does (build / encode / wait / host); each tick is a command-buffer commit; "
         "GPU lane dark = executing, colored = idle and why (gaps ≥ 0.5 ms are labelled).")
    return card(t["timeline"].format(n=k, u=u), svg + svg_legend(legend) +
                "<p class='sub' style='margin-top:8px'>%s</p>" % esc(note), "timeline")


def section_idle(R):
    I = R["idle"]
    if not I:
        return unavailable("Why the GPU is idle", "Needs the <code>%s</code> table." % T_SUB, "idle")
    C = R["cycles"]
    inc = C.get("idle") if C and not C.get("approximate") else None
    rows = [("<code>%s</code>" % k, esc(IDLE_LABEL[k]), fmt_ms(ms(I["window"][k])),
             fmt_ms(ms(inc[k]) / C["n"]) if inc else "—") for k in IDLE_CLASSES]
    body = table(["class", "meaning", "window total", "per correlated cycle"], rows, num=(2, 3))
    cs = I["cold_start"]
    body += table(["measure", "value"], [
        ("drains (GPU ran dry, next buffer committed during the gap)", str(I["drains"])),
        ("submit→start after a drain, median / p10 / p90", "%s / %s / %s" % (
            fmt_ms(ms(cs["median_ns"])), fmt_ms(ms(cs["p10_ns"])), fmt_ms(ms(cs["p90_ns"]))) if cs else "—"),
        ("GPU intervals joined to a submission", pct(I["joined"])),
        ("intervals starting >10 µs before their commit (clock-join check)", str(I["precedes_commit"])),
        ("encoders per command buffer, median / max", "%s / %s" % (I["encoders_per_cb"]["median"],
                                                                   I["encoders_per_cb"]["max"])
         if I["encoders_per_cb"] else "—")], num=(1,))
    if R["queue"]:
        body += "<h3>Committed, not yet completed command buffers</h3>" + table(
            ["queue depth", "time", "share of window"],
            [(esc(q["bucket"]), fmt_ms(ms(q["ns"])), pct(q["share"])) for q in R["queue"]], num=(1, 2))
    return card("Why the GPU is idle", body, "idle")


def section_shaders(R):
    S = R["shaders"]
    if S is None:
        return unavailable("Named shader time", "No <code>%s</code> table. Capture with <code>python -m enginetailor headroom capture</code> "
                                                "(bound shader-timeline template)." % T_SHADER, "shaders")
    if not S.get("rows"):
        return unavailable("Named shader time", "The shader table has no rows for this process. Attach before the first "
                                                "kernel runs (references/shader-timeline.md).", "shaders")
    body = table(["measure", "value"], [
        ("shader rows", f"{S['rows']:,}"),
        ("command buffers with shader rows (covered)", "%s of %s (%s of busy time)" % (
            f"{S['covered_cbs']:,}", f"{S['cbs']:,}", pct(S["coverage"]))),
        ("shader running inside covered buffers", pct(S["covered_shader_frac"])),
        ("in-buffer bubbles, measured in covered buffers", fmt_ms(ms(S["bubbles_covered_ns"]))),
        ("in-buffer bubbles, extrapolated to all busy time", fmt_ms(ms(S["bubbles_ns"])) if S["bubbles_ns"] is not None
         else "—"),
        ("unnamed rows", str(S["unnamed_rows"]))], num=(1,))
    body += "<h3>Classes</h3>" + table(
        ["class", "names", "dispatches", "exclusive (sampled)", "share", "estimate (all busy)"],
        [(esc(k), str(v["names"]), f"{v['n']:,}", fmt_ms(ms(v["exclusive_ns"])), pct(v["share"]),
          fmt_ms(ms(v["est_ns"])) if v.get("est_ns") is not None else "—")
         for k, v in sorted(S["classes"].items(), key=lambda kv: -kv[1]["exclusive_ns"])], num=(1, 2, 3, 4, 5))
    body += "<h3>Top shaders</h3>" + table(
        ["shader", "class", "dispatches", "exclusive", "median"],
        [("<code>%s</code>" % esc(x["name"][:90]), esc(x["class"]), f"{x['n']:,}", fmt_ms(ms(x["exclusive_ns"])),
          fmt_ms(ms(x["median_ns"]))) for x in S["names"][:25]], num=(2, 3, 4))
    body += "<h3>Gaps between shaders inside command buffers</h3>" + table(
        ["bucket", "count", "total"], [(esc(b["bucket"]), f"{b['n']:,}", fmt_ms(ms(b["sum_ns"])))
                                       for b in S["in_buffer_gap_buckets"]], num=(1, 2))
    return card("Named shader time", body, "shaders")


def section_cycles(R):
    C = R["cycles"]
    if not C or C.get("approximate"):
        return ""
    n = C["n"]
    body = table(["host phase", "wall / cycle", "GPU busy / cycle", "occupancy", "idle / cycle"],
                 [("<code>%s</code>" % esc(p["key"]), fmt_ms(ms(p["wall_ns"]) / n), fmt_ms(ms(p["busy_ns"]) / n),
                   pct(p["util"]), fmt_ms(ms(p["wall_ns"] - p["busy_ns"]) / n)) for p in C["phases"]],
                 num=(1, 2, 3, 4))
    cl = C["clusters"] or {}
    body += table(["measure", "value"], [
        ("cycles correlated (from index)", "%d (from %d)" % (n, C["first_index"])),
        ("median cycle / median GPU busy", "%s / %s" % (fmt_ms(ms(C["cycle_median_ns"])), fmt_ms(ms(C["busy_median_ns"])))),
        ("in-cycle occupancy (window occupancy)", "%s (%s)" % (pct(C["cross_util"]), pct(R["window"]["util"]))),
        ("leading / trailing idle, median", "%s / %s" % (fmt_ms(ms(C["lead_median_ns"] or 0)),
                                                         fmt_ms(ms(C["trail_median_ns"] or 0)))),
        ("idle clusters (>0.1 ms) per cycle, median / mean / max",
         "%s / %.2f / %s" % (cl.get("median"), cl.get("mean", 0), cl.get("max")) if cl else "—")], num=(1,))
    return card("Host phases vs GPU occupancy (all correlated cycles)", body, "cycles")


def section_projection(P, lang):
    if not P:
        return ""
    zh = lang == "zh"
    lab = BUCKET_TXT[lang]
    rows = [(esc(lab.get(b["bucket"], b["bucket"])), "%.1f s" % b["s"], pct(b["suite_share"]))
            for b in sorted(P["buckets"], key=lambda b: -b["s"]) if abs(b["s"]) > 0.05]
    body = table(["分项" if zh else "bucket", "秒" if zh else "seconds", "占套件" if zh else "share of suite"], rows, num=(1, 2))
    body += "<h3>%s</h3>" % ("cell" if not zh else "各 cell") + table(
        ["cell", "decode s", "TTFT s", "来源" if zh else "source"],
        [(esc(c["cell"]), "%.1f" % c["decode_s"], "%.2f" % c["ttft_s"],
          (("实测（%s）" if zh else "measured (%s)") % esc(c["run"]) if not c["assumed"] else
           ("<b>假设</b>：套用 %s 的比例" if zh else "<b>assumed</b>: %s fractions") % esc(c["run"]))
          if c["run"] else ("未计入" if zh else "not projected")) for c in P["cells"]], num=(1, 2))
    body += "<p class='sub' style='margin-top:10px'>%s</p>" % esc(
        ("套件总计 %.1f s；本报告覆盖的 decode %.1f s；TTFT（prefill）%.1f s 不在本报告范围内。" % (
            P["suite_s"], P["projected_decode_s"], P["ttft_s"])) if zh else
        ("suite %.1f s; decode covered %.1f s; TTFT %.1f s not covered. %s" % (P["suite_s"], P["projected_decode_s"],
                                                                                P["ttft_s"], P["note"])))
    return card(TXT[lang]["projection"], body, "projection")


def section_primitives(R):
    D = R["driver"] or {}
    prims = D.get("primitives") or []
    if not prims:
        return ""
    return card("Measured primitives (driver)", table(
        ["primitive", "best", "median", "throughput"],
        [("<code>%s</code>" % esc(p["name"]), fmt_ms(p["best_ms"]), fmt_ms(p["median_ms"]),
          ("%.1f GB/s" % p["GBps"]) if p.get("GBps") else (("%.1f TFLOP/s" % p["TFLOPs"]) if p.get("TFLOPs") else ""))
         for p in prims], num=(1, 2, 3)), "primitives")


def provenance_rows(R):
    rows = [("pid / process", "%s / %s" % (R["pid"], R["pname"]))]
    for k, f in R["files"].items():
        rows.append(("table %s" % k, "%s  sha256:%s" % (f["path"], (f["sha256"] or "")[:16])))
    if R["export"]:
        rows.append(("trace", "%s (%s bytes)" % (R["export"]["trace"]["path"], f"{R['export']['trace']['bytes']:,}")))
        rows.append(("xctrace", R["export"]["xctrace"]))
    D = R["driver"]
    if D:
        rows.append(("driver", "%s  sha256:%s" % (D["file"]["path"], D["file"]["sha256"][:16])))
        rows.append(("driver commit / mode", "%s / %s" % (D.get("commit"), D.get("mode"))))
        rows.append(("driver env", json.dumps(D.get("env"))))
        rows.append(("phase", D.get("phase")))
    if R["work"]:
        rows.append(("work model", "%s  sha256:%s" % (R["work"]["file"]["path"], R["work"]["file"]["sha256"][:16])))
    return rows


def render_single(R, P, meta, data):
    lang = meta.get("lang", "en")
    W = R["window"]
    out = [head(meta)]
    out.append(section_conclusions(R, P, lang))
    out.append(section_levers(R, lang))
    out.append(section_anatomy(R, lang))
    out.append(section_roofline(R, lang))
    out.append(section_timeline(R, lang))
    out.append(section_projection(P, lang))
    out.append(section_missing(R, lang))
    ev = ["<ul class='obs'>%s</ul>" % "".join("<li>%s</li>" % f for f in findings(R))]
    ev.append(section_idle(R))
    ev.append(card("GPU occupancy over the whole window", svg_strip(occupancy_bins(R["busy"].m, W["t0_ns"], W["t1_ns"]),
                                                                    ms(W["span_ns"]))
                   + "<p class='sub' style='margin:10px 0 0'>Each column is %s; pale = nothing of this process on the "
                     "GPU.</p>" % fmt_ms(ms(W["span_ns"]) / 1400), "strip"))
    ev.append(card("Gaps between command buffers", table(
        ["gap", "count", "total", "share of idle"],
        [(esc(b["bucket"]), f"{b['n']:,}", fmt_ms(ms(b["sum_ns"])), pct(b["share_of_idle"])) for b in W["gap_buckets"]],
        num=(1, 2, 3)), "gaps"))
    cs = W["cb_span"]
    ev.append(card("Command-buffer GPU spans", svg_hist(R["spans"], label="command-buffer GPU span")
                   + "<p class='sub' style='margin:10px 0 0'>n=%s · median %s · p10 %s · p90 %s · max %s. A span holds "
                     "every dispatch MLX packed into that buffer; it is not one kernel.</p>"
                   % (f"{W['command_buffers']:,}", fmt_ms(ms(cs["median_ns"])), fmt_ms(ms(cs["p10_ns"])),
                      fmt_ms(ms(cs["p90_ns"])), fmt_ms(ms(cs["max_ns"]))), "spans"))
    ev.append(section_shaders(R))
    ev.append(section_cycles(R))
    ev.append(section_primitives(R))
    out.append("<details id='evidence'><summary>%s</summary>%s</details>" % (esc(TXT[lang]["evidence"]), "".join(ev)))
    out.append(foot(provenance_rows(R) + [("tool", "%s %s, Python %s" % (TOOL, VERSION, platform.python_version()))],
                    LIMITS, data, lang))
    return "".join(out)


def _json_default(o):
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Merged):
        return None
    raise TypeError(type(o).__name__)
