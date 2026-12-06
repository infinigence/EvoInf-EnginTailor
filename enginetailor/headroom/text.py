"""Report strings (zh / en) and the conclusion paragraphs."""
from __future__ import annotations

import html

from .trace import IDLE_CLASSES, MATERIAL_PHASE
from .analysis import fmt_ms, ms, pct


# ============================================================ text (zh / en)
TXT = {
    "zh": {
        "title": "优化空间报告（Metal System Trace）", "conclusions": "结论", "levers": "优化空间排行",
        "anatomy": "一个{u}的时间都去哪了", "roofline": "Roofline：每类 kernel 离硬件上限多远",
        "timeline": "时间线：{n} 个有代表性的{u}", "projection": "折算到整个套件", "evidence": "证据与细节（展开）",
        "method": "方法、数据来源与局限（展开）", "cycle": "周期", "warnings": "注意",
        "lever": "优化项", "per_u": "每{u}可省（上限）", "share": "占{u}", "suite": "套件可省（上限）",
        "real": "现实目标（达到 60% 上限）", "basis": "依据", "roof_pct": "当前达到上限",
        "bucket": "分项", "ms_u": "ms / {u}", "meaning": "含义",
        "cls": "类别", "measured": "实测", "floor": "floor", "achieved": "实际带宽", "ai": "算术强度",
        "tflops": "实际算力", "x_floor": "是 floor 的", "lane_host": "Host 线程", "lane_commit": "CPU 提交",
        "lane_gpu": "GPU（本进程）", "lane_shader": "GPU shader", "lane_other": "其他进程",
        "no_tl": "需要驱动 JSON 里的逐{u}时间戳（starts + cycle_log）和 trace 的 time-info。",
        "no_roof": "需要工作量模型（--work-model），每类 kernel 写明 bytes/flops，并带上实测时间（measured_ms）或 shader 名称匹配。",
        "no_wf": "需要驱动 JSON 的逐{u}时间戳；没有它就算不出每{u}的分解。",
    },
    "en": {
        "title": "Headroom report (Metal System Trace)", "conclusions": "Conclusions", "levers": "Headroom, ranked",
        "anatomy": "Where one {u} goes", "roofline": "Roofline: how far each kernel class is from the hardware",
        "timeline": "Timeline: {n} representative {u}s", "projection": "Projected onto the suite",
        "evidence": "Evidence and details (expand)", "method": "Method, provenance and limits (expand)",
        "cycle": "cycle", "warnings": "Warnings", "lever": "lever", "per_u": "per {u} (upper bound)",
        "share": "of {u}", "suite": "suite (upper bound)", "real": "realistic (60 % of roof)", "basis": "basis",
        "roof_pct": "at roof", "bucket": "bucket", "ms_u": "ms / {u}", "meaning": "meaning", "cls": "class",
        "measured": "measured", "floor": "floor", "achieved": "achieved BW", "ai": "arith. intensity",
        "tflops": "achieved compute", "x_floor": "× floor", "lane_host": "Host thread", "lane_commit": "CPU commits",
        "lane_gpu": "GPU (this process)", "lane_shader": "GPU shaders", "lane_other": "other processes",
        "no_tl": "Needs per-{u} stamps (starts + cycle_log) in the driver JSON and the trace's time-info.",
        "no_roof": "Needs a work model (--work-model) with bytes/flops per kernel class and measured_ms or shader matches.",
        "no_wf": "Needs per-{u} stamps in the driver JSON; without them there is no per-{u} decomposition.",
    },
}
BUCKET_TXT = {
    "zh": {"floor": "floor（按可达带宽/算力的理论下限）", "gpu_above_floor": "GPU kernel 慢于上限的部分",
           "gpu_busy": "GPU 忙", "host_late": "GPU 空闲：host 还没提交下一个 buffer",
           "submit_latency": "GPU 空闲：排空后从提交到开始的延迟", "queued_stall": "GPU 空闲：已提交但未执行（依赖/调度）",
           "unjoined": "GPU 空闲：无提交记录", "idle_unclassified": "GPU 空闲：未分类", "residual": "残差（对不上的部分）"},
    "en": {"floor": "floor (achievable bandwidth/compute)", "gpu_above_floor": "GPU kernels above the floor",
           "gpu_busy": "GPU busy", "host_late": "GPU idle: host had not committed the next buffer",
           "submit_latency": "GPU idle: submit→start after a drain", "queued_stall": "GPU idle: committed, not executing",
           "unjoined": "GPU idle: no submission record", "idle_unclassified": "GPU idle: unclassified",
           "residual": "residual"},
}
LEVER_TXT = {
    "zh": {"kernel": "{c} kernel 效率（降到 floor）", "kernel:all": "所有 GPU kernel 效率（降到 floor）",
           "host_late": "流水线：让 host 更早提交（消除 host 晚了）", "submit_latency": "避免 GPU 排空（消除启动延迟）",
           "queued_stall": "已提交仍空闲（依赖/调度）", "unjoined": "无提交记录的空闲", "idle_unclassified": "未分类空闲"},
    "en": {"kernel": "{c} kernel efficiency (to floor)", "kernel:all": "all GPU kernels (to floor)",
           "host_late": "pipelining: commit earlier (host late)", "submit_latency": "avoid drains (submit→start)",
           "queued_stall": "committed but idle (dependency/scheduling)", "unjoined": "unjoined idle",
           "idle_unclassified": "unclassified idle"},
}


def lever_name(x, lang):
    t = LEVER_TXT[lang]
    if x["kind"] == "kernel":
        return t["kernel:all"] if x["cls"] == "all" else t["kernel"].format(c=x["cls"])
    return t[x["key"]]


def conclusions_trace_only(R, lang):
    """What a bare trace supports: occupancy, why the GPU is idle, what runs (named shaders)."""
    zh = lang == "zh"
    W, I, S = R["window"], R["idle"], R["shaders"]
    out = [("GPU 被本进程占用 <b>%s</b> 的时间（trace 窗口 %s，忙 %s，空闲 %s）。" if zh else
            "This process occupies the GPU <b>%s</b> of the window (%s; busy %s, idle %s).")
           % (pct(W["util"]), fmt_ms(ms(W["span_ns"])), fmt_ms(ms(W["busy_ns"])), fmt_ms(ms(W["idle_ns"])))]
    if I:
        iw = I["window"]
        t = sum(iw.values()) or 1
        order = sorted(IDLE_CLASSES, key=lambda k: -iw[k])
        lab = BUCKET_TXT[lang]
        out.append(("空闲的原因：" if zh else "Why it is idle: ") + ("；" if zh else "; ").join(
            "%s %s（%.0f%%）" % (lab[k].split("：")[-1] if zh else lab[k].split(": ")[-1], fmt_ms(ms(iw[k])), 100 * iw[k] / t)
            for k in order if iw[k] > 0) + ("。" if zh else "."))
        cs = I["cold_start"]
        if cs:
            out.append(("GPU 排空了 %d 次；每次排空后，从提交到 GPU 开始执行要 %s（中位数，p90 %s）。" if zh else
                        "The GPU drained %d times; after a drain it starts a median %s after the commit (p90 %s).")
                       % (I["drains"], fmt_ms(ms(cs["median_ns"])), fmt_ms(ms(cs["p90_ns"]))))
    if S and S.get("rows"):
        top = sorted(S["names"], key=lambda x: -x["exclusive_ns"])[:3]
        out.append(("GPU 在跑的 shader（具名，抽样覆盖 %s 的 buffer 时间）：%s；buffer 内气泡约占忙时间的 %s。" if zh else
                    "Named shaders (sampled, %s of buffer time covered): %s; in-buffer bubbles ≈ %s of busy time.")
                   % (pct(S["coverage"]), ("、" if zh else ", ").join(
                       "<code>%s</code> %s" % (esc(x["name"][:40]), pct(x["exclusive_ns"] / max(1, S["active_ns"])))
                       for x in top), pct(1 - S["covered_shader_frac"]) if S["covered_shader_frac"] is not None else "—"))
    out.append(("要得到 floor、roofline 和每周期分解，还需要驱动 JSON（逐周期时间戳）和工作量模型，见下方「需要更多输入」。"
                if zh else "Floor, roofline and the per-cycle anatomy need the driver JSON and a work model (see below)."))
    return out


def conclusions(R, P, lang):
    """Five short, numeric statements. Everything quoted is in the tables below."""
    wf, cs, L = R["waterfall"], R.get("class_split"), R.get("levers")
    if not wf:
        return conclusions_trace_only(R, lang)
    zh = lang == "zh"
    u = TXT[lang]["cycle"]
    ref = wf["reference_cycle_ms"]
    rows = {r["bucket"]: r["ms"] for r in wf["rows"]}
    tpc = (R["driver"] or {}).get("tokens_per_cycle")
    work = R["work"]
    out = []
    head = (("每个%s %.2f ms" % (u, ref)) if zh else ("One %s takes %.2f ms" % (u, ref)))
    if tpc:
        head += ("（%.2f token/%s，即 %.2f ms/token）" % (tpc, u, ref / tpc)) if zh else \
            (" (%.2f tokens, %.2f ms/token)" % (tpc, ref / tpc))
    if work and "floor" in rows:
        fl = rows["floor"]
        busy = fl + rows.get("gpu_above_floor", 0.0)
        ach = work["achievable"]
        rates = ", ".join(x for x in [("%.0f GB/s" % ach["bandwidth_GBps"]) if ach.get("bandwidth_GBps") else "",
                                      ("%.1f TFLOP/s" % ach["compute_TFLOPs"]) if ach.get("compute_TFLOPs") else ""] if x)
        head += ("。按可达 %s 计算，这个%s的理论下限（floor）是 %.2f ms：当前用时是 floor 的 <b>%.2f×</b>，其中 GPU 忙 %.2f ms，是 floor 的 %.2f×。"
                 % (rates, u, fl, ref / fl, busy, busy / fl)) if zh else \
            (". At the achievable %s the floor is %.2f ms: the %s runs at <b>%.2f×</b> the floor, with GPU busy %.2f ms "
             "(%.2f× the floor)." % (rates, fl, u, ref / fl, busy, busy / fl))
    else:
        head += "。" if zh else "."
    out.append(head)
    C = R["cycles"]
    where = ""
    if C and not C.get("approximate") and C.get("phases"):
        mat = [p for p in C["phases"] if p["wall_ns"] >= MATERIAL_PHASE * C["wall_ns"]]
        if mat:
            low = min(mat, key=lambda p: p["util"])
            idle_ms = ms(low["wall_ns"] - low["busy_ns"]) / C["n"]
            where = ("时间线上，空闲主要落在 host 的 <b>%s</b> 阶段：这段 %.2f ms 里 GPU 只有 %.0f%% 时间在跑（空着 %.2f ms）。"
                     % (low["key"], ms(low["wall_ns"]) / C["n"], 100 * low["util"], idle_ms)) if zh else \
                (" On the timeline the idle sits mostly in the host's <b>%s</b> phase: %.2f ms with the GPU running %.0f%% "
                 "of it (%.2f ms idle)." % (low["key"], ms(low["wall_ns"]) / C["n"], 100 * low["util"], idle_ms))
    if work and "floor" in rows:
        gap = ref - rows["floor"]
        k = rows.get("gpu_above_floor", 0.0)
        idle = sum(rows.get(x, 0.0) for x in ("host_late", "submit_latency", "queued_stall", "unjoined",
                                               "idle_unclassified"))
        out.append(("超出 floor 的 %.2f ms 由两部分组成：<b>GPU kernel 慢于上限 %.2f ms（%.0f%%）</b>，<b>GPU 空闲 %.2f ms（%.0f%%）</b>。"
                    "空闲里，host 还没提交占 %.2f ms，排空后启动延迟 %.2f ms，已提交仍未执行 %.2f ms。"
                    % (gap, k, 100 * k / gap, idle, 100 * idle / gap, rows.get("host_late", 0), rows.get("submit_latency", 0),
                       rows.get("queued_stall", 0)) + where) if zh else
                   ("The %.2f ms above the floor is <b>GPU kernels slower than the floor, %.2f ms (%.0f%%)</b>, plus <b>GPU "
                    "idle, %.2f ms (%.0f%%)</b>: host late %.2f, submit→start %.2f, committed-but-idle %.2f ms."
                    % (gap, k, 100 * k / gap, idle, 100 * idle / gap, rows.get("host_late", 0),
                       rows.get("submit_latency", 0), rows.get("queued_stall", 0)) + where))
    if L:
        top = L[:3]

        def one(x):
            s = "%s %.2f ms/%s（%.0f%%" % (lever_name(x, lang), x["ms"], u, 100 * x["frac"]) if zh else \
                "%s %.2f ms/%s (%.0f%%" % (lever_name(x, lang), x["ms"], u, 100 * x["frac"])
            if x["suite_s"] is not None:
                s += ("，套件约 %.0f 秒 / %.1f%%" % (x["suite_s"], 100 * x["suite_frac"])) if zh else \
                    (", ≈ %.0f s / %.1f%% of the suite" % (x["suite_s"], 100 * x["suite_frac"]))
            return s + ("）" if zh else ")")
        out.append(("优化空间最大的三项（上限）：" if zh else "Largest headroom (upper bounds): ") +
                   ("；" if zh else "; ").join("%d) %s" % (i + 1, one(x)) for i, x in enumerate(top)) + ("。" if zh else "."))
    if cs and any(r["roof_frac"] for r in cs["rows"]):
        rr = [r for r in cs["rows"] if r["roof_frac"]]
        lo, hi = min(r["roof_frac"] for r in rr), max(r["roof_frac"] for r in rr)
        ais = [r["AI"] for r in rr if r["AI"]]
        ridge = (work["achievable"]["compute_TFLOPs"] * 1e3 / work["achievable"]["bandwidth_GBps"]) \
            if work["achievable"].get("compute_TFLOPs") and work["achievable"].get("bandwidth_GBps") else None
        detail = ("、" if zh else ", ").join("%s %.0f%%" % (r["name"], 100 * r["roof_frac"]) for r in rr[:4])
        if zh:
            s = "Roofline：各类 kernel 只达到各自上限的 %.0f–%.0f%%（%s）。" % (100 * lo, 100 * hi, detail)
            if ais and ridge:
                s += "算术强度只有 %.1f–%.1f FLOP/B，远低于拐点 %.0f FLOP/B，所以全部是<b>访存受限</b>：要提速只能让字节读得更快或读得更少，加算力没有用。" % (
                    min(ais), max(ais), ridge)
        else:
            s = "Roofline: kernel classes reach %.0f–%.0f%% of their roof (%s)." % (100 * lo, 100 * hi, detail)
            if ais and ridge:
                s += " Arithmetic intensity is %.1f–%.1f FLOP/B, far below the %.0f FLOP/B ridge: all <b>bandwidth-bound</b>, " \
                     "so the lever is reading bytes faster or fewer, not compute." % (min(ais), max(ais), ridge)
        out.append(s)
    if L:
        kern = [x for x in L if x["kind"] == "kernel"]
        idle = [x for x in L if x["kind"] == "idle"]
        kr = sum(x["realistic_ms"] or 0 for x in kern)
        ki = sum(x["ms"] for x in idle)
        dec = P["projected_decode_s"] if P else None

        def suite(v):
            if not dec:
                return ""
            return ("，套件约 %.0f 秒 / %.1f%%" % (dec * v / ref, 100 * dec * v / ref / P["suite_s"])) if zh else \
                (", ≈ %.0f s / %.1f%% of the suite" % (dec * v / ref, 100 * dec * v / ref / P["suite_s"]))
        if zh:
            s = "判断："
            if kern:
                s += "继续优化有空间，主要在 %s。" % "、".join(x["cls"] for x in kern[:2])
                if kr:
                    s += "如果每类 kernel 都达到各自上限的 60%%，每%s省 %.2f ms（%.0f%%%s）。" % (u, kr, 100 * kr / ref, suite(kr))
            if idle:
                s += "流水线类改进（消除 GPU 空闲）最多省 %.2f ms/%s（%.0f%%%s）。" % (ki, u, 100 * ki / ref, suite(ki))
        else:
            s = "Verdict: "
            if kern:
                s += "headroom remains, mainly in %s. " % ", ".join(x["cls"] for x in kern[:2])
                if kr:
                    s += "With every class at 60%% of its roof, a %s saves %.2f ms (%.0f%%%s). " % (u, kr, 100 * kr / ref, suite(kr))
            if idle:
                s += "Pipelining (removing GPU idle) saves at most %.2f ms per %s (%.0f%%%s)." % (ki, u, 100 * ki / ref,
                                                                                                   suite(ki))
        out.append(s)
    cav = []
    if cs:
        cav.append(("类别时间来自 %s%s" % (cs["source"], "，已按 trace 测到的 GPU 忙时间缩放 ×%.2f" % cs["scale"]
                                          if abs(cs["scale"] - 1) > 0.005 else "")) if zh else
                   ("class times come from %s%s" % (cs["source"], ", scaled ×%.2f to the traced GPU busy time" % cs["scale"]
                                                    if abs(cs["scale"] - 1) > 0.005 else "")))
    if wf["overhead_ms"]:
        cav.append(("trace 本身让每%s多花 %.2f ms，这部分已从「host 还没提交」里扣除（这是一个假设）" % (u, wf["overhead_ms"])) if zh else
                   ("trace overhead %.2f ms per %s removed from host-late idle (an assumption)" % (wf["overhead_ms"], u)))
    if P:
        asm = [c["cell"] for c in P["cells"] if c["run"] and c["assumed"]]
        miss = [c["cell"] for c in P["cells"] if not c["run"]]
        if asm:
            cav.append(("%s 没有实测，套用了同一组比例" % "、".join(asm)) if zh else ("assumed cells: %s" % ", ".join(asm)))
        if miss:
            cav.append(("%s 和 prefill 没有计入套件数字" % "、".join(miss)) if zh else ("not projected: %s and prefill" % ", ".join(miss)))
    if cav:
        out.append(("可信度：" + "；".join(cav) + "。") if zh else ("Confidence: " + "; ".join(cav) + "."))
    return out


def esc(x):
    return html.escape(str(x))
