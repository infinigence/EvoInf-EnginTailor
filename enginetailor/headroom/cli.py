"""Headroom report from a Metal System Trace — single run or N-arm comparison. Stdlib only, Python 3.9+.

    python -m enginetailor headroom report  --trace run.trace --driver timeline.json --out report.html
    python -m enginetailor headroom compare --spec spec.json --out compare.html
    python -m enginetailor headroom capture --attach PID --time-limit 30 --out /abs/new/dir   # or --launch -- CMD ...
    python -m enginetailor headroom export  --trace run.trace --out /abs/new/dir
    python -m enginetailor headroom workmodel --inventory inv.json --rules rules.json --achievable ach.json \
        --out wm.json

It answers four questions:
  1. How much of the window does this process keep the GPU occupied? (command-buffer occupancy)
  2. Why is it idle? Each gap is classified by joining the GPU intervals with the CPU command-buffer
     submissions: host late, submit->start latency after a drain, a stall with work already committed.
  3. What runs while it is busy? Named shader time from a shader-timeline capture, and in-buffer bubbles
     (command buffer active, no shader executing).
  4. How far is it from a floor, and what is that worth on the suite? A caller-supplied work model
     (bytes/FLOPs per cycle and achievable rates) gives the floor. The per-cycle waterfall is projected
     onto a judge e2e.json cell by cell, with each cell marked measured or assumed.

Every report writes an HTML file and a JSON twin. The JSON carries the provenance: input sha256, tool,
xctrace and Python versions, the driver's commit and environment. A missing input yields a section
marked "not available", never a zero.

Design rationale and metric definitions live in skills/metal-profile-report/references/headroom-report.md.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

from .trace import (
    acquire_lock, capture_plan, developer_env, export_all, file_record, InputError, JSON_SCHEMA, load_binder,
    TOOL, ToolError, VERSION, wait_recording, xctrace_version)
from .analysis import analyze_run, findings, fmt_ms, levers, LIMITS, load_work_model, ms, project_suite
from .text import TXT
from .render import _json_default, render_single
from .compare import aggregate_arm, flat_metrics, render_compare
from .workmodel import achievable_from, build_work_model


# ============================================================ JSON
def run_json(R):
    keep = {k: v for k, v in R.items() if k not in ("busy", "spans", "windows", "_detail")}
    for k in ("shaders", "shaders_cycles"):
        if keep.get(k) and keep[k].get("names"):
            keep[k] = dict(keep[k], names=keep[k]["names"][:200])
    keep["metrics"] = flat_metrics(R)
    keep["findings"] = [re.sub(r"<[^>]+>", "", f) for f in findings(R)]
    return keep


def envelope(kind, payload, argv):
    return {"schema": JSON_SCHEMA, "kind": kind, "tool": {"name": TOOL, "version": VERSION,
                                                          "python": platform.python_version(),
                                                          "platform": platform.platform()},
            "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "argv": argv,
            "limits": [re.sub(r"<[^>]+>", "", l) for l in LIMITS], **payload}


def write_outputs(html_text, js, out, json_out):
    """One self-contained HTML (its data is embedded as JSON); a JSON sidecar only when asked for."""
    Path(out).write_text(html_text)
    if json_out:
        Path(json_out).write_text(json.dumps(js, indent=1, default=_json_default) + "\n")
    print("wrote %s (%d bytes)%s" % (out, len(html_text), (" and %s" % json_out) if json_out else ""))


def cmd_capture(a):
    if a.command and a.command[0] == "--":
        a.command = a.command[1:]
    if bool(a.attach) == bool(a.command):
        raise InputError("capture needs exactly one of --attach PID or --launch -- CMD ...")
    out = Path(a.out).resolve()
    tpl, cmd = capture_plan(a, out)
    if a.dry_run:
        print(json.dumps({"argv": cmd, "template": str(tpl), "out": str(out), "lock": a.lock if a.command else
                          "held by the attached target (caller asserts)"}, indent=1))
        return 0
    out.mkdir(parents=True, exist_ok=False)
    receipt = {"argv": cmd, "started_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(), "xctrace": xctrace_version(),
               "developer_dir": developer_env()["DEVELOPER_DIR"], "macos": platform.mac_ver()[0]}
    if a.shader_timeline:
        receipt["template"] = load_binder().write_template(tpl)
    fd = acquire_lock(a.lock, a.lock_wait) if (a.command and a.lock) else None
    receipt["lock"] = a.lock if fd is not None else "held by the attached target (caller asserts)" if a.attach else None
    try:
        with open(out / "record.stdout", "w") as so, open(out / "record.stderr", "w") as se:
            p = subprocess.Popen(cmd, stdout=so, stderr=se, env=developer_env())
            receipt["returncode"] = wait_recording(p, a.time_limit + a.finalize_s)
            if receipt["returncode"] is None:
                receipt["status"] = "timed_out"
    finally:
        if fd is not None:
            os.close(fd)
    receipt["ended_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    trace = out / "capture.trace"
    if trace.exists():
        receipt["tables"] = export_all(trace, out / "export")
    receipt["status"] = receipt.get("status") or ("ok" if receipt.get("returncode") == 0 and trace.exists() else "failed")
    (out / "capture.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({k: receipt[k] for k in ("status", "returncode", "tables") if k in receipt}, indent=1))
    return 0 if receipt["status"] == "ok" else 3


def cmd_export(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    tables = export_all(a.trace, out)
    (out / "export.json").write_text(json.dumps({"trace": file_record(a.trace), "xctrace": xctrace_version(),
                                                 "tables": tables}, indent=1) + "\n")
    print(json.dumps(tables, indent=1))
    return 0


# ============================================================ report / compare commands
def run_src_from_args(a):
    return {"name": a.name or a.phase or "trace", "trace": a.trace, "xml": a.xml or [], "gpu_xml": a.gpu_xml,
            "submissions_xml": a.submissions_xml, "shader_xml": a.shader_xml, "timeinfo_xml": a.timeinfo_xml,
            "driver": a.driver, "phase": a.phase, "untraced_phase": a.untraced_phase, "pid": a.pid,
            "work_model": a.work_model, "kernel_classes": a.kernel_classes, "skip_cycles": a.skip_cycles,
            "export_dir": a.export_dir}


def cmd_report(a, argv):
    R = analyze_run(run_src_from_args(a), a.tmp)
    P = None
    if a.suite_e2e:
        mapping = {c: (R, False) for c in _cells(a.cells)}
        mapping.update({c: (R, True) for c in _cells(a.assume_cells)})
        if not mapping:
            raise InputError("--suite-e2e needs --cells and/or --assume-cells")
        P = project_suite(a.suite_e2e, mapping)
        R["levers"] = levers(R, P)
    meta = {"title": a.title or TXT[a.lang]["title"], "subtitle": a.subtitle or "", "lang": a.lang,
            "chips": [c for c in ["pid %s (%s)" % (R["pid"], R["pname"]),
                                  ("trace 窗口 %s" if a.lang == "zh" else "window %s") % fmt_ms(ms(R["window"]["span_ns"])),
                                  R["cycles"] and (("%d 个周期" if a.lang == "zh" else "%d cycles") % R["cycles"]["n"]),
                                  R["driver"] and R["driver"].get("phase") and "phase %s" % R["driver"]["phase"],
                                  R["driver"] and R["driver"].get("commit") and "commit %s" % R["driver"]["commit"][:12]]
                      if c]}
    js = envelope("report", {"run": run_json(R), "projection": P}, argv)
    write_outputs(render_single(R, P, meta, js), js, a.out, a.json)
    return 0


def _cells(s):
    return [c.strip() for c in (s or "").split(",") if c.strip()]


def arm_sources(spec_arm):
    """An arm's replicates: 'replicates' (each its own trace/driver), or legacy 'traces' sharing one driver."""
    common = {k: v for k, v in spec_arm.items() if k not in ("replicates", "traces", "trace", "name")}
    reps = []
    for i, r in enumerate(spec_arm.get("replicates") or []):
        reps.append(dict(common, **r))
    for t in spec_arm.get("traces") or ([spec_arm["trace"]] if spec_arm.get("trace") else []):
        reps.append(dict(common, trace=t))
    if not reps and any(spec_arm.get(k) for k in ("xml", "xml_dir", "gpu_xml")):
        reps.append(common)
    if not reps:
        raise InputError("arm %r has no trace, replicates or exported XML" % spec_arm.get("name"))
    n = spec_arm["name"]
    for i, r in enumerate(reps):
        r["name"] = n if len(reps) == 1 else "%s#%d" % (n, i + 1)
    return reps


def cmd_compare(a, argv):
    spec = json.loads(Path(a.spec).read_text())
    tmp = a.tmp
    arms = {}
    for s in spec["runs"]:
        arms[s["name"]] = aggregate_arm(s["name"], [analyze_run(r, tmp) for r in arm_sources(s)])
    if len(arms) < 2:
        raise InputError("compare needs at least two arms")
    ref = spec.get("reference") or next(iter(arms))
    if ref not in arms:
        raise InputError("reference %r not among arms %s" % (ref, list(arms)))
    P = None
    pj = spec.get("projection")
    if pj:
        mapping = {}
        for cell, v in (pj.get("cells") or {}).items():
            arm = v if isinstance(v, str) else v["arm"]
            mapping[cell] = (arms[arm]["reps"][0], bool(isinstance(v, dict) and v.get("assumed")))
        P = project_suite(pj["e2e"], mapping)
    meta = {"title": a.title or spec.get("title") or "Metal System Trace — comparison",
            "subtitle": a.subtitle or spec.get("subtitle", ""), "lang": a.lang,
            "chips": [(("%s：%d 次采集%s" % (n, A["n"], " · 参照" if n == ref else "")) if a.lang == "zh" else
                       ("%s: %d trace(s)%s" % (n, A["n"], " · reference" if n == ref else ""))) for n, A in arms.items()]}
    js = envelope("compare", {"reference": ref, "spec": file_record(a.spec), "projection": P,
                              "arms": {n: {"n": A["n"], "metrics": A["metrics"], "spread": A["spread"],
                                           "replicates": [run_json(r) for r in A["reps"]]} for n, A in arms.items()}},
                  argv)
    write_outputs(render_compare(arms, ref, P, meta, js), js, a.out, a.json)
    return 0


def cmd_workmodel(a):
    spec = json.loads(Path(a.rules).read_text())
    meta = spec if isinstance(spec, dict) else {"rules": spec}
    try:
        achievable = achievable_from(json.loads(Path(a.achievable).read_text()))
        wm = build_work_model(json.loads(Path(a.inventory).read_text()), meta["rules"], achievable,
                              unit=a.unit or meta.get("unit", "cycle"), label=a.label or meta.get("label", ""),
                              source=meta.get("source", ""))
    except ValueError as e:
        raise InputError(str(e))
    Path(a.out).write_text(json.dumps(wm, indent=1) + "\n")
    W = load_work_model(a.out)
    print(json.dumps({"out": a.out, "floor_ms": W["floor_ms"],
                      "classes": {c["name"]: {"floor_ms": c["floor_ms"], "bound": c["bound"]} for c in W["classes"]}},
                     indent=1))
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m enginetailor headroom",
                                 description="Metal System Trace -> headroom report (HTML + JSON).")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("report", help="one run")
    r.add_argument("--trace")
    r.add_argument("--xml", nargs="*", help="pre-exported table XMLs (schema read from each file)")
    r.add_argument("--gpu-xml")
    r.add_argument("--submissions-xml")
    r.add_argument("--shader-xml")
    r.add_argument("--timeinfo-xml")
    r.add_argument("--export-dir")
    r.add_argument("--driver", help="in-process driver JSON: {phases: {name: {cycle_log, starts, ...}}, roofline}")
    r.add_argument("--phase")
    r.add_argument("--untraced-phase")
    r.add_argument("--skip-cycles", type=int, default=1)
    r.add_argument("--pid")
    r.add_argument("--name")
    r.add_argument("--work-model", help="floor model JSON (see references/headroom-report.md)")
    r.add_argument("--kernel-classes", help="JSON [{name, match}] mapping shader names to classes")
    r.add_argument("--suite-e2e", help="judge e2e.json for the suite projection")
    r.add_argument("--cells", help="cells this run measures, e.g. e1k/o1024,e1k/o8192")
    r.add_argument("--assume-cells", help="cells projected with this run's fractions (marked assumed)")
    for p in (r,):
        p.add_argument("--lang", choices=("zh", "en"), default="zh")
        p.add_argument("--out", default="report.html")
        p.add_argument("--json")
        p.add_argument("--title")
        p.add_argument("--subtitle")
        p.add_argument("--tmp")
    c = sub.add_parser("compare", help="N arms from a spec")
    c.add_argument("--spec", required=True)
    c.add_argument("--lang", choices=("zh", "en"), default="zh")
    c.add_argument("--out", default="compare.html")
    c.add_argument("--json")
    c.add_argument("--title")
    c.add_argument("--subtitle")
    c.add_argument("--tmp")
    k = sub.add_parser("capture", help="record a Metal System Trace (shader timeline on) and export its tables; "
                                       "put --launch -- CMD ... last to launch instead of --attach")
    k.add_argument("--attach", type=int)
    k.add_argument("--out", required=True, help="new directory")
    k.add_argument("--time-limit", type=float, required=True, help="seconds")
    k.add_argument("--no-shader-timeline", dest="shader_timeline", action="store_false")
    k.add_argument("--lock", default=os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", "/tmp/enginetailor-metal.lock"),
                   help="flock taken for --launch (default $ENGINETAILOR_ACCELERATOR_LOCK or /tmp/enginetailor-metal.lock); "
                        "an attached target must already hold it")
    k.add_argument("--no-lock", dest="lock", action="store_const", const=None,
                   help="launch without taking the accelerator lock (non-model targets only)")
    k.add_argument("--lock-wait", type=float, default=900)
    k.add_argument("--finalize-s", type=float, default=600, help="extra time allowed for xctrace to save")
    k.add_argument("--dry-run", action="store_true")
    k.set_defaults(command=[])
    e = sub.add_parser("export", help="export the report's tables from an existing trace")
    e.add_argument("--trace", required=True)
    e.add_argument("--out", required=True, help="new directory")
    w = sub.add_parser("workmodel", help="work model JSON (--work-model) from a parameter inventory and data rules")
    w.add_argument("--inventory", required=True, help="JSON [{name, nbytes, size, ndim, shape}] "
                                                     "(workmodel.parameter_inventory)")
    w.add_argument("--rules", required=True, help="JSON rule table or {unit, label, source, rules}, e.g. "
                                                 "enginetailor/headroom/rules/inkling2-verify.json")
    w.add_argument("--achievable", required=True, help="JSON {bandwidth_GBps, compute_TFLOPs}, or a driver JSON "
                                                      "whose roofline gives the best measured rates")
    w.add_argument("--unit", help="default: the rule table's unit, else cycle")
    w.add_argument("--label")
    w.add_argument("--out", required=True)
    return ap


def legacy_argv(argv):
    """Accept the prototype's flag-only form: --trace/--gpu-xml ... or --compare spec.json."""
    if argv and argv[0] in ("report", "compare", "capture", "export", "workmodel", "-h", "--help"):
        return argv
    if "--compare" in argv:
        i = argv.index("--compare")
        rest = argv[:i] + argv[i + 2:]
        return ["compare", "--spec", argv[i + 1]] + [x for x in rest if x != "--roofline"]
    out, skip = ["report"], False
    for i, x in enumerate(argv):
        if skip:
            skip = False
            continue
        if x == "--roofline":   # prototype floors file: superseded by --work-model
            skip = True
            continue
        out.append(x)
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    launch = []
    if argv[:1] == ["capture"] and "--launch" in argv:   # everything after --launch is the target command
        i = argv.index("--launch")
        launch = argv[i + 1:]
        argv_p = argv[:i]
    else:
        argv_p = argv
    a = build_parser().parse_args(legacy_argv(argv_p))
    if a.cmd == "capture":
        a.command = launch
    try:
        if a.cmd == "report":
            if not (a.trace or a.xml or a.gpu_xml):
                raise InputError("report needs --trace, --xml or --gpu-xml")
            return cmd_report(a, argv)
        if a.cmd == "compare":
            return cmd_compare(a, argv)
        if a.cmd == "capture":
            return cmd_capture(a)
        if a.cmd == "export":
            return cmd_export(a)
        if a.cmd == "workmodel":
            return cmd_workmodel(a)
        build_parser().print_help()
        return 2
    except InputError as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    except ToolError as e:
        print("xctrace: %s" % e, file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
