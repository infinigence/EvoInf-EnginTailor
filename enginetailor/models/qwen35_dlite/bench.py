"""Paired complete-request timing of a Qwen3.5-4B + DLite source tree against a baseline commit. Protected.

    python -m enginetailor.models.qwen35_dlite.bench --model DIR --draft DIR --out DIR [--baseline-ref main]
        [--twin] [--blocks 10] [--max-blocks 14] [--calls 1]

The caller holds both Metal locks. Each visit is one fresh process (`--visit`) that loads the arm's source
tree, warms one short case, then times `--calls` speculative generations of every timing case of the frozen
workload (median per case). The candidate is this checkout; the baseline is a detached worktree at
`--baseline-ref`; `--twin` adds a second baseline arm as the A/A control. A block visits the arms in a
shuffled order and then its reverse (ABBA/BAAB). A block with swap writes, swap growth or thermal pressure
is void, and blocks continue until `--blocks` are valid or `--max-blocks` have run. The verdict is
`rank_stats.timing_verdict` with the workload's timing weights (owner 2026-10-29: agent-type ~60 %,
retrieval/documents/conversation ~40 %). Timing only; numerical correctness is `gate_final`, complete-answer
semantics is reviewed separately.
"""
import argparse
import contextlib
import importlib.util
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RANK_STATS = ROOT / "skills/enginetailor-measurement-design/scripts/rank_stats.py"
VISIT_PREFIX = "QWEN35_DLITE_VISIT_JSON "
VISIT_TIMEOUT_S = 3600


def rank_stats():
    spec = importlib.util.spec_from_file_location("rank_stats", RANK_STATS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _out(argv):
    return subprocess.run(argv, capture_output=True, text=True).stdout


def host_snapshot():
    """Swap-out pages, swap used (MB), OS thermal pressure level and load averages."""
    vm = _out(["/usr/bin/vm_stat"])
    swap = re.search(r"used = ([\d.]+)([MG])", _out(["/usr/sbin/sysctl", "-n", "vm.swapusage"]))
    thermal = re.search(r"(\d+)\s*$", _out(["/usr/bin/notifyutil", "-g", "com.apple.system.thermalpressurelevel"]))
    return {"epoch": time.time(), "swapouts": int(re.search(r"Swapouts:\s+(\d+)", vm).group(1)),
            "swap_used": float(swap.group(1)) * (1024 if swap.group(2) == "G" else 1),
            "thermal": int(thermal.group(1)) if thermal else 0, "load": list(os.getloadavg())}


def pair(block, a, b):
    """The two arms' visits of one palindromic block, as a rank_stats ABBA/BAAB block (A = a)."""
    seq = [(arm, calls) for arm, calls in zip(block["order"], block["calls"]) if arm in (a, b)]
    return {"order": "".join("A" if arm == a else "B" for arm, _ in seq), "calls": [calls for _, calls in seq]}


def visit(model, draft, calls):
    """One fresh-process visit of the source tree on sys.path[0]: warm, then time every timing case."""
    import mlx.core as mx
    from enginetailor.models.qwen35_dlite import contract
    from enginetailor.models.qwen35_dlite.engine import Engine
    data, _ = contract.workload()
    cases = [c for c in data["cases"] if c["timing"]]
    engine = Engine(model, draft)
    warm = min(cases, key=lambda c: c["prompt_tokens"])
    engine.generate(warm["prompt_token_ids"], 32, contract.EOS)
    times, outputs, accept = {}, {}, {}
    for case in cases:
        samples = []
        for _ in range(calls):
            mx.synchronize()
            start = time.perf_counter()
            gen = engine.generate(case["prompt_token_ids"], contract.MAX_NEW_TOKENS, contract.EOS)
            mx.synchronize()
            samples.append(1e3 * (time.perf_counter() - start))
        times[case["id"]] = statistics.median(samples)
        outputs[case["id"]] = gen["token_ids"]
        st = gen["stats"]
        accept[case["id"]] = round((st["accepted"] + st["rounds"]) / max(1, st["rounds"]), 3)
    print(VISIT_PREFIX + json.dumps({"times": times, "outputs": outputs, "mean_accept": accept,
                                     "peak_bytes": mx.get_peak_memory()}), flush=True)


def run_visit(tree, model, draft, calls, evidence):
    env = {**os.environ, "PYTHONPATH": str(tree), "PYTHONNOUSERSITE": "1"}
    stdout, stderr = evidence.with_suffix(".stdout.log"), evidence.with_suffix(".stderr.log")
    with stdout.open("x") as out, stderr.open("x") as err:
        proc = subprocess.run([sys.executable, "-m", "enginetailor.models.qwen35_dlite.bench", "--visit",
                               "--model", str(model), "--draft", str(draft), "--calls", str(calls)],
                              cwd=tree, env=env, stdout=out, stderr=err, text=True, timeout=VISIT_TIMEOUT_S)
    lines = [line for line in stdout.read_text().splitlines() if line.startswith(VISIT_PREFIX)]
    if proc.returncode or len(lines) != 1:
        raise RuntimeError(f"visit in {tree} failed ({proc.returncode}); full logs at {evidence}: {stderr.read_text()[-800:]}")
    return json.loads(lines[0][len(VISIT_PREFIX):])


@contextlib.contextmanager
def baseline_tree(ref):
    """A detached worktree at `ref`, removed without force so unexpected changes survive for inspection."""
    tmp = Path(tempfile.mkdtemp(prefix="enginetailor-qwen35-dlite-bench-"))
    path = tmp / "baseline"
    subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(path), ref],
                   check=True, stdout=subprocess.DEVNULL)
    try:
        yield path
    finally:
        subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", str(path)], check=True)
        tmp.rmdir()


def git(*args, cwd=ROOT):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--draft", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--baseline-ref", default="main")
    parser.add_argument("--twin", action="store_true")
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--max-blocks", type=int, default=14)
    parser.add_argument("--calls", type=int, default=1)
    parser.add_argument("--visit", action="store_true")
    args = parser.parse_args()
    if args.visit:
        visit(args.model, args.draft, args.calls)
        return 0
    if args.out is None:
        parser.error("--out is required")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("the candidate checkout must be committed before timing")
    from enginetailor.models.qwen35_dlite import contract
    data, wl_sha = contract.workload()
    weights = {c["id"]: c["weight"] for c in data["cases"] if c["timing"]}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "visits").mkdir()
    stats = rank_stats()
    rng = random.SystemRandom()
    with baseline_tree(args.baseline_ref) as base:
        trees = {"baseline": base, "candidate": ROOT}
        if args.twin:
            trees["twin"] = base
        reference, blocks = {}, []
        while sum(not b["contaminated"] for b in blocks) < args.blocks and len(blocks) < args.max_blocks:
            first = list(trees)
            rng.shuffle(first)
            order = first + first[::-1]
            before = host_snapshot()
            calls, stable, accept = [], True, []
            for visit_index, name in enumerate(order):
                evidence = args.out / "visits" / f"{len(blocks) + 1:03d}-{visit_index:02d}-{name}"
                result = run_visit(trees[name], args.model, args.draft, args.calls, evidence)
                key = "baseline" if name == "twin" else name
                reference.setdefault(key, result["outputs"])
                stable &= result["outputs"] == reference[key]
                calls.append(result["times"])
                accept.append({"arm": name, "mean_accept": result["mean_accept"], "peak_bytes": result["peak_bytes"]})
            after = host_snapshot()
            blocks.append({"order": order, "calls": calls, "stable": stable, "accept": accept, "host_before": before,
                           "host_after": after, "contaminated": stats.contaminated(before, after)})
            with (args.out / "blocks.jsonl").open("a") as journal:
                journal.write(json.dumps(blocks[-1]) + "\n")
            print(json.dumps({"block": len(blocks), "contaminated": blocks[-1]["contaminated"],
                              "ms": {n: round(sum(w * c[k] for k, w in weights.items()), 1)
                                     for n, c in zip(order, calls)}}), flush=True)
        baseline_commit = git("rev-parse", "HEAD", cwd=base)
    valid = [b for b in blocks if not b["contaminated"]]
    verdicts = {name: stats.timing_verdict([pair(b, "baseline", name) for b in valid], weights,
                                           calibration=name == "twin")
                for name in trees if name != "baseline"} if len(valid) >= 2 else {}
    loads = [s["load"][0] for b in blocks for s in (b["host_before"], b["host_after"])]
    report = {"schema": "enginetailor.qwen35_dlite.bench.v1", "candidate_commit": git("rev-parse", "HEAD"),
              "baseline_ref": args.baseline_ref, "baseline_commit": baseline_commit, "workload_sha256": wl_sha,
              "weights": weights, "calls_per_visit": args.calls, "valid_blocks": len(valid),
              "required_blocks": args.blocks, "all_stable": all(b["stable"] for b in blocks),
              "contended": max(loads) > 4.0, "max_load_1m": max(loads), "blocks": blocks, "verdicts": verdicts,
              "outputs_identical_to_baseline": reference.get("candidate") == reference.get("baseline")}
    report["admitted"] = bool(verdicts.get("candidate", {}).get("admitted")
                              and (not args.twin or verdicts.get("twin", {}).get("usable"))
                              and report["all_stable"] and len(valid) >= args.blocks)
    (args.out / "bench.json").write_text(json.dumps(report, indent=1) + "\n")
    summary = {n: {k: v[k] for k in ("workload_gain", "p_faster", "admitted", "usable") if k in v}
               for n, v in verdicts.items()}
    print(json.dumps({"valid_blocks": len(valid), "all_stable": report["all_stable"],
                      "contended": report["contended"], "verdicts": summary}))
    print("BENCH ADMIT" if report["admitted"] else "BENCH REJECT")
    return 0 if report["admitted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
