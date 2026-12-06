"""N-arm comparison: per-arm aggregates, A/A spread and the comparison page."""
from __future__ import annotations

import platform
import statistics as st
from collections import defaultdict

from .trace import TOOL, VERSION
from .analysis import fmt_ms, LIMITS, ms
from .text import BUCKET_TXT, esc, TXT
from .render import (
    card, CLASS_COLORS, foot, head, PALETTE, provenance_rows, section_projection, svg_hist, svg_legend, svg_stack,
    table)


# ============================================================ compare (N arms, replicates, A/A spread)
METRICS = [  # key, label, unit, better (+1 higher is better, -1 lower is better)
    ("util", "GPU occupancy (window)", "%", +1),
    ("cycle_traced_ms", "cycle, traced (correlated)", "ms", -1),
    ("cycle_untraced_ms", "cycle, untraced (driver)", "ms", -1),
    ("overhead_pct", "trace overhead", "%", -1),
    ("busy_pc_ms", "GPU busy / cycle", "ms", -1),
    ("idle_pc_ms", "idle / cycle", "ms", -1),
    ("host_late_pc_ms", "host late / cycle", "ms", -1),
    ("submit_latency_pc_ms", "submit→start / cycle", "ms", -1),
    ("queued_stall_pc_ms", "queued stall / cycle", "ms", -1),
    ("drains_pc", "drains / cycle", "", -1),
    ("cold_start_us", "submit→start after drain, median", "µs", -1),
    ("cbs_pc", "command buffers / cycle", "", 0),
    ("cb_span_median_us", "command-buffer span, median", "µs", 0),
    ("bubbles_pc_ms", "in-buffer bubbles / cycle", "ms", -1),
    ("busy_over_floor", "GPU busy / floor", "×", -1),
    ("tokens_per_cycle", "tokens / cycle (driver)", "", 0),
]


def flat_metrics(R):
    W, C, I = R["window"], R["cycles"], R["idle"]
    m = {"util": 100 * W["util"]}
    n = C["n"] if C and C.get("n") else None
    if n:
        m["cycle_traced_ms"] = ms(C["wall_ns"]) / n
        m["busy_pc_ms"] = ms(C["busy_ns"]) / n
        m["idle_pc_ms"] = ms(C["wall_ns"] - C["busy_ns"]) / n
        if C.get("idle"):
            for k in ("host_late", "submit_latency", "queued_stall"):
                m["%s_pc_ms" % k] = ms(C["idle"][k]) / n
        if C.get("drains") is not None:
            m["drains_pc"] = C["drains"] / n
        if C.get("cold_start_median_ns") is not None:
            m["cold_start_us"] = C["cold_start_median_ns"] / 1e3
        m["cbs_pc"] = W["command_buffers"] / n
        SC = R.get("shaders_cycles") or (R["shaders"] if C.get("approximate") else None)
        if SC and SC.get("rows") and SC.get("bubbles_ns") is not None:
            m["bubbles_pc_ms"] = ms(SC["bubbles_ns"]) / n
    if R["overhead"] and R["overhead"].get("untraced_cycle_ms"):
        m["cycle_untraced_ms"] = R["overhead"]["untraced_cycle_ms"]
        if R["overhead"].get("overhead_frac") is not None:
            m["overhead_pct"] = 100 * R["overhead"]["overhead_frac"]
    if I and I["cold_start"] and "cold_start_us" not in m:
        m["cold_start_us"] = I["cold_start"]["median_ns"] / 1e3
    m["cb_span_median_us"] = W["cb_span"]["median_ns"] / 1e3
    if R["work"] and n:
        m["busy_over_floor"] = (ms(C["busy_ns"]) / n) / R["work"]["floor_ms"]
    if R["driver"] and R["driver"].get("tokens_per_cycle") is not None:
        m["tokens_per_cycle"] = R["driver"]["tokens_per_cycle"]
    return m


def aggregate_arm(name, reps):
    flats = [flat_metrics(r) for r in reps]
    keys = set().union(*flats)
    agg, spread = {}, {}
    for k in keys:
        vals = [f[k] for f in flats if f.get(k) is not None]
        if vals:
            agg[k] = st.median(vals)
            spread[k] = (min(vals), max(vals))
    return {"name": name, "reps": reps, "n": len(reps), "metrics": agg, "spread": spread}


METRIC_ZH = {"util": "GPU 占用率（整个窗口）", "cycle_traced_ms": "周期（开 trace）", "cycle_untraced_ms": "周期（不开 trace）",
             "overhead_pct": "trace 开销", "busy_pc_ms": "GPU 忙 / 周期", "idle_pc_ms": "GPU 空闲 / 周期（含 trace 开销）",
             "host_late_pc_ms": "host 还没提交 / 周期（含 trace 开销）", "submit_latency_pc_ms": "排空后启动延迟 / 周期",
             "queued_stall_pc_ms": "已提交仍空闲 / 周期", "drains_pc": "排空次数 / 周期",
             "cold_start_us": "排空后启动延迟（中位数）", "cbs_pc": "command buffer 数 / 周期",
             "cb_span_median_us": "command buffer 时长（中位数）", "bubbles_pc_ms": "buffer 内气泡 / 周期（估算）",
             "busy_over_floor": "GPU 忙 / floor", "tokens_per_cycle": "token / 周期"}


def _fmt_metric(v, unit):
    if v is None:
        return "—"
    if unit == "ms":
        return fmt_ms(v)
    if unit == "µs":
        return "%.0f µs" % v
    if unit == "%":
        return "%.1f %%" % v
    if unit == "×":
        return "%.2f×" % v
    return "%.2f" % v


def _wf_median(A):
    med = defaultdict(list)
    for r in A["reps"]:
        for b in (r["waterfall"] or {}).get("rows", []):
            med[b["bucket"]].append(b["ms"])
    return {k: st.median(v) for k, v in med.items()} if med else None


def compare_conclusions(arms, ref, lang):
    zh = lang == "zh"
    base = arms[ref]
    o = []
    for name, A in arms.items():
        if name == ref:
            continue
        b, c = base["metrics"], A["metrics"]
        cb = b.get("cycle_untraced_ms") or b.get("cycle_traced_ms")
        cc = c.get("cycle_untraced_ms") or c.get("cycle_traced_ms")
        bits = []
        if cb and cc:
            bits.append(("每周期 %s → <b>%s</b>（%+.1f%%）" if zh else "cycle %s → <b>%s</b> (%+.1f%%)")
                        % (fmt_ms(cb), fmt_ms(cc), 100 * (cc - cb) / cb))
        if b.get("busy_pc_ms") is not None and c.get("busy_pc_ms") is not None:
            bits.append(("GPU 忙 %s → %s" if zh else "GPU busy %s → %s") % (fmt_ms(b["busy_pc_ms"]), fmt_ms(c["busy_pc_ms"])))
        wb, wc = _wf_median(base), _wf_median(A)
        if wb and wc:
            ks = ("host_late", "submit_latency", "queued_stall", "unjoined", "idle_unclassified")
            ib, ic = sum(wb.get(k, 0) for k in ks), sum(wc.get(k, 0) for k in ks)
            k, d = max(((k, wc.get(k, 0) - wb.get(k, 0)) for k in ks), key=lambda kv: abs(kv[1]))
            bits.append(("GPU 空闲 %s → %s（已扣 trace 开销），变化最大的是「%s」%+.2f ms" if zh else
                         "GPU idle %s → %s (trace overhead removed), mostly %s (%+.2f ms)")
                        % (fmt_ms(ib), fmt_ms(ic), BUCKET_TXT[lang][k], d))
        o.append("<b>%s</b> vs %s：%s" % (esc(name), esc(ref), "；".join(bits)) if zh else
                 "<b>%s</b> vs %s: %s." % (esc(name), esc(ref), "; ".join(bits)))
        tb, tc = b.get("tokens_per_cycle"), c.get("tokens_per_cycle")
        if tb is not None and tc is not None and abs(tb - tc) > 1e-6:
            o.append(("<b>%s</b> 每周期产出 %.4f token，参照是 %.4f：两边做的工作不同，要按每 token 比较。" if zh else
                      "<b>%s</b> emits %.4f tokens/cycle vs %.4f: compare per token, not per cycle.") % (esc(name), tc, tb))
    if base["n"] < 2:
        o.append(("参照组只有 %d 次采集，测不出 run-to-run 波动；几个百分点的差别不能当结论，需要再采一次参照（A/A）。" if zh else
                  "The reference arm has %d trace: run-to-run spread is unmeasured, so a few-percent delta is not a "
                  "result. Add a second reference trace (A/A).") % base["n"])
    ohs = {n: A["metrics"].get("overhead_pct") for n, A in arms.items() if A["metrics"].get("overhead_pct") is not None}
    if ohs and max(ohs.values()) - min(ohs.values()) > 2:
        o.append(("各组 trace 开销不同（%s），开 trace 的每周期差值有偏，以不开 trace 的周期为准。" if zh else
                  "Trace overhead differs across arms (%s): read the untraced cycle row.")
                 % ", ".join("%s %+.1f %%" % (esc(k), v) for k, v in ohs.items()))
    return o


def render_compare(arms, ref, P, meta, data):
    lang = meta.get("lang", "en")
    names = list(arms)
    base = arms[ref]
    out = [head(meta)]
    out.append("<section id='conclusions'><h2>%s</h2><div class='concl'><ol>%s</ol></div></section>" % (
        esc(TXT[lang]["conclusions"]), "".join("<li>%s</li>" % f for f in compare_conclusions(arms, ref, lang))))
    warns = ["%s: %s" % (r["name"], w) for n in names for r in arms[n]["reps"] for w in r["warnings"]]
    if warns:
        out.append("<div class='lim'><h3>%s</h3><ul class='obs'>%s</ul></div>"
                   % (esc(TXT[lang]["warnings"]), "".join("<li>%s</li>" % esc(w) for w in warns)))
    wrows = []
    keys = []
    for n in names:
        med = defaultdict(list)
        for r in arms[n]["reps"]:
            for b in (r["waterfall"] or {}).get("rows", []):
                med[b["bucket"]].append(b["ms"])
        items = [(k, st.median(v)) for k, v in med.items()]
        keys += [k for k, v in items if v > 0 and k not in keys]
        if items:
            tot = sum(v for _, v in items if v > 0)
            wrows.append("<h3>%s · %s</h3>%s" % (esc(n), fmt_ms(tot), svg_stack(items, labels=BUCKET_TXT[lang])))
    if wrows:
        mx = max(sum(v for v in [b["ms"] for r in arms[n]["reps"][:1] for b in (r["waterfall"] or {}).get("rows", [])]
                     if v > 0) for n in names) or 1
        out.append(card(TXT[lang]["anatomy"].format(u=TXT[lang]["cycle"]), "".join(wrows) + svg_legend(
            [(PALETTE.get(k, "#9aa5ab"), BUCKET_TXT[lang].get(k, k)) for k in keys]), "anatomy"))
    hdr = ["指标" if lang == "zh" else "metric"] + ["%s%s (n=%d)" % (n, (" · 参照" if lang == "zh" else " · ref")
                                                                      if n == ref else "", arms[n]["n"]) for n in names]
    rows = []
    for key, label, unit, better in METRICS:
        if all(arms[n]["metrics"].get(key) is None for n in names):
            continue
        b = base["metrics"].get(key)
        noise = None
        if base["n"] >= 2 and key in base["spread"]:
            lo, hi = base["spread"][key]
            noise = hi - lo
        cells = [esc(METRIC_ZH.get(key, label) if lang == "zh" else label)]
        for n in names:
            v = arms[n]["metrics"].get(key)
            if v is None:
                cells.append("—")
                continue
            txt = _fmt_metric(v, unit)
            if n != ref and b is not None:
                d = v - b
                if noise is not None and abs(d) <= noise:
                    cls, tag = "noise", "≤ A/A"
                else:
                    cls = ("pos" if d * better > 0 else "neg" if d * better < 0 else "")
                    tag = ("%+.1f %%" % (100 * d / b)) if b else "%+.2f" % d
                txt += " <span class='%s'>(%s)</span>" % (cls, tag)
            if arms[n]["n"] > 1 and key in arms[n]["spread"]:
                lo, hi = arms[n]["spread"][key]
                txt += "<br><span class='noise'>%s–%s</span>" % (_fmt_metric(lo, unit), _fmt_metric(hi, unit))
            cells.append(txt)
        rows.append(cells)
    out.append(card("各组指标（多次采集取中位数，下方为范围）" if lang == "zh" else
                    "Arm by arm (median over replicates; range below)",
                    table(hdr, rows, num=tuple(range(1, len(hdr)))), "arms"))
    out.append(section_projection(P, lang))
    all_spans = [s for n in names for r in arms[n]["reps"] for s in r["spans"]]
    lo, hi = (min(all_spans), max(all_spans)) if all_spans else (0, 1)
    ev = card("Command-buffer GPU spans (shared axis)", "".join(
        svg_hist([s for r in arms[n]["reps"] for s in r["spans"]], lo=lo, hi=hi, label=n,
                 color=CLASS_COLORS[i % len(CLASS_COLORS)]) for i, n in enumerate(names)), "spans")
    out.append("<details id='evidence'><summary>%s</summary>%s</details>" % (esc(TXT[lang]["evidence"]), ev))
    prov = []
    for n in names:
        for i, r in enumerate(arms[n]["reps"]):
            for k, v in provenance_rows(r):
                prov.append(("%s#%d %s" % (n, i + 1, k), v))
    out.append(foot(prov + [("tool", "%s %s, Python %s" % (TOOL, VERSION, platform.python_version()))],
                    LIMITS + ["An A/B across separate traces also differs by capture overhead and machine state; "
                              "deltas inside the reference arm's A/A range are marked ≤ A/A."], data, lang))
    return "".join(out)
