"""llama-bench-style PP / TG@depth sweep for enginetailor (and optionally SGLang / vLLM).

Mirrors the two classic llama-bench modes:

  # Prompt processing (PP) — prefill only, like:
  #   llama-bench -p 3000,5000,8000 -n 0 -d 0
  python -m enginetailor.models.qwen3.bench_pp_tg --pp-only

  # Token generation at KV depth (TG@depth) — like:
  #   llama-bench -p 0 -n 128 -d 3000,5000,8000
  python -m enginetailor.models.qwen3.bench_pp_tg --tg-only

  # Qwen3.5-2B, just 4k / 8k (common laptop sweep):
  python -m enginetailor.models.qwen3.bench_pp_tg --arch qwen35 --model Qwen/Qwen3.5-2B \\
      --depths 4096,8192 --n-gen 128 --repeats 3

  # Longer depths (may OOM on 8GB):
  python -m enginetailor.models.qwen3.bench_pp_tg --arch qwen35 --depths 3000,5000,8000,16000,32000

  # + SGLang / vLLM peers
  python -m enginetailor.models.qwen3.bench_pp_tg --arch qwen35 --engine both --json
  python -m enginetailor.models.qwen3.bench_pp_tg --arch qwen35 --engine vllm --depths 4096,8192

Definitions
-----------
PP (prompt processing)
  Wall time of one prefill of ``depth`` tokens; report ms and tok/s = depth/ms*1e3.

TG@depth (token generation with warm KV)
  Prefill ``depth`` tokens (not scored), then generate ``n_gen`` tokens; report
  ms/step and tok/s over the decode steps only (first token comes from prefill,
  so timed steps = n_gen - 1, matching llama-bench TG / ``bench_matrix``).
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from typing import Any


DEFAULT_DEPTHS = (3000, 5000, 8000)
DEFAULT_N_GEN = 128


def _ints_csv(value: str) -> list[int]:
    out = [int(x.strip()) for x in value.split(",") if x.strip()]
    if not out:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return out


def _median(xs: list[float]) -> float:
    return float(statistics.median(xs))


def _prompt(n_tokens: int, device: str, vocab: int = 32000):
    import torch

    return torch.arange(10, 10 + n_tokens, device=device) % max(vocab - 100, 1000)


def _hw() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {}
    p = torch.cuda.get_device_properties(0)
    return {
        "gpu": p.name,
        "gpu_gib": round(p.total_memory / 2**30),
        "sm": f"sm_{p.major}{p.minor}",
        "torch": torch.__version__,
    }


# ── Qwen3 (graph path) ──────────────────────────────────────────────────


def pp_ms_qwen3(
    model: Any, depth: int, repeats: int, warmup: int
) -> tuple[float, float, float, list[float]]:
    """Prefill-only median/min/max wall ms at prompt length ``depth``."""
    import torch

    from enginetailor.models.qwen3.graph_decode import GraphDecoder

    ids = _prompt(depth, model.device)
    dec = GraphDecoder(model, depth + 8)
    with torch.inference_mode():
        for _ in range(warmup):
            dec.prefill(ids)
        samples: list[float] = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dec.prefill(ids)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1e3)
        samples.sort()
    return _median(samples), samples[0], samples[-1], samples


def tg_ms_step_qwen3(
    model: Any, depth: int, n_gen: int, repeats: int
) -> tuple[float, float, float, list[float]]:
    """Decode ms/step at KV depth ``depth``, generating ``n_gen`` tokens (B=1)."""
    import torch

    from enginetailor.models.qwen3.bench_batch import batched

    prompt = _prompt(depth, model.device)
    max_len = depth + n_gen + 8
    samples: list[float] = []
    with torch.inference_mode():
        for _ in range(repeats):
            seconds_per_step = batched(model, prompt, 1, n_gen, max_len, measure=True)
            samples.append(seconds_per_step * 1e3)
        samples.sort()
    return _median(samples), samples[0], samples[-1], samples


# ── Qwen3.5 (eager hybrid GDN path) ──────────────────────────────────────


def pp_ms_qwen35(
    model: Any, depth: int, repeats: int, warmup: int
) -> tuple[float, float, float, list[float]]:
    import torch

    from enginetailor.models.qwen35.model import HybridCache

    vocab = getattr(model, "vocab_size", 32000)
    ids = _prompt(depth, model.device, vocab)
    with torch.inference_mode():
        for _ in range(warmup):
            cache = HybridCache(model, depth + 8)
            model.forward(ids, cache)
        samples: list[float] = []
        for _ in range(repeats):
            cache = HybridCache(model, depth + 8)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.forward(ids, cache)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1e3)
        samples.sort()
    return _median(samples), samples[0], samples[-1], samples


def tg_ms_step_qwen35(
    model: Any, depth: int, n_gen: int, repeats: int
) -> tuple[float, float, float, list[float]]:
    """Prefill ``depth`` (untimed), then time ``n_gen - 1`` decode steps."""
    import torch

    from enginetailor.models.qwen35.model import HybridCache

    if n_gen < 2:
        raise ValueError("n_gen must be >= 2 for TG@depth (need timed decode steps)")
    vocab = getattr(model, "vocab_size", 32000)
    prompt = _prompt(depth, model.device, vocab)
    one = torch.empty(1, dtype=torch.long, device=model.device)
    samples: list[float] = []
    with torch.inference_mode():
        for _ in range(repeats):
            cache = HybridCache(model, depth + n_gen + 8)
            logits = model.forward(prompt, cache)
            next_id = int(logits[-1].argmax())
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_gen - 1):
                one[0] = next_id
                logits = model.forward(one, cache)
                next_id = int(logits[-1].argmax())
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) / (n_gen - 1) * 1e3)
        samples.sort()
    return _median(samples), samples[0], samples[-1], samples


def run_enginetailor(
    depths: list[int],
    n_gen: int,
    do_pp: bool,
    do_tg: bool,
    repeats: int,
    warmup: int,
    model_name: str,
    arch: str,
) -> list[dict[str, Any]]:
    import torch

    device = "cuda"
    if arch == "qwen35":
        from enginetailor.models.qwen35.loader import find_model_dir, load_qwen35
        from enginetailor.models.qwen35.model import Qwen35

        cfg, weights = load_qwen35(find_model_dir(model_name), device=device, dtype=torch.bfloat16)
        model = Qwen35(cfg, weights, device)
        pp_fn, tg_fn = pp_ms_qwen35, tg_ms_step_qwen35
        config = "eager_hybrid"
    else:
        from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
        from enginetailor.models.qwen3.model import Qwen3

        cfg, weights = load_qwen3(find_model_dir(model_name), device=device, dtype=torch.bfloat16)
        model = Qwen3(cfg, weights, device)
        pp_fn, tg_fn = pp_ms_qwen3, tg_ms_step_qwen3
        config = "graph"

    print(
        f"[enginetailor] arch={arch} config={config}  "
        f"({'eager oracle forward' if 'eager' in config else 'CUDA-graph decode'})",
        flush=True,
    )
    hw = _hw()
    rows: list[dict[str, Any]] = []
    if do_pp:
        for depth in depths:
            print(f"[enginetailor] PP depth={depth} ...", flush=True)
            med, lo, hi, samples = pp_fn(model, depth, repeats, warmup)
            rows.append({
                "stack": "enginetailor",
                "arch": arch,
                "mode": "pp",
                "metric": "prefill_ms",
                "config": config,
                "depth": depth,
                "input_len": depth,
                "output_len": 0,
                "batch": 1,
                "dtype": "bfloat16",
                "ms": med,
                "tok_s": depth * 1000.0 / med,
                "min_ms": lo,
                "max_ms": hi,
                "samples_ms": samples,
                "repeats": repeats,
                "warmup": warmup,
                **hw,
            })
    if do_tg:
        for depth in depths:
            print(f"[enginetailor] TG@depth={depth} n_gen={n_gen} ...", flush=True)
            med, lo, hi, samples = tg_fn(model, depth, n_gen, repeats)
            rows.append({
                "stack": "enginetailor",
                "arch": arch,
                "mode": "tg",
                "metric": "decode_ms_step",
                "config": config,
                "depth": depth,
                "input_len": depth,
                "output_len": n_gen,
                "batch": 1,
                "dtype": "bfloat16",
                "ms_step": med,
                "ms_tok": med,
                "tok_s": 1000.0 / med,
                "per_seq_tok_s": 1000.0 / med,
                "min_ms_step": lo,
                "max_ms_step": hi,
                "samples_ms": samples,
                "repeats": repeats,
                **hw,
            })
    return rows


def _parse_result_json(stdout: str) -> list[dict[str, Any]]:
    rows = []
    for line in stdout.splitlines():
        if line.startswith("RESULT_JSON "):
            rows.append(json.loads(line[len("RESULT_JSON "):]))
    return rows


def run_sglang(
    depths: list[int],
    n_gen: int,
    do_pp: bool,
    do_tg: bool,
    model_name: str,
    mem_fraction_static: float,
    extra_args: list[str],
) -> list[dict[str, Any]]:
    """Shell out to scripts/measure_sglang.py once per (mode, depth)."""
    import os

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    measure = os.path.join(repo, "scripts/measure_sglang.py")
    rows: list[dict[str, Any]] = []

    def one(input_len: int, output_len: int, mode: str) -> None:
        print(f"[sglang] {mode} depth={input_len} out={output_len} ...", flush=True)
        cmd = [
            sys.executable, measure,
            "--model", model_name,
            "--batch", "1",
            "--input-len", str(input_len),
            "--output-len", str(output_len),
            "--dtype", "bfloat16",
            "--mem-fraction-static", str(mem_fraction_static),
        ]
        for item in extra_args:
            cmd.extend(["--extra-arg", item])
        proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
        if proc.stdout:
            print(proc.stdout, end="")
        if proc.stderr:
            print(proc.stderr, end="", file=sys.stderr)
        if proc.returncode != 0:
            rows.append({
                "stack": "sglang",
                "mode": mode,
                "depth": input_len,
                "input_len": input_len,
                "output_len": output_len,
                "error": f"exit={proc.returncode}",
            })
            return
        parsed = _parse_result_json(proc.stdout)
        for row in parsed:
            if mode == "pp" and row.get("metric") != "prefill_ms":
                continue
            if mode == "tg" and row.get("metric") != "decode_ms_step":
                continue
            row = dict(row)
            row["mode"] = mode
            row["depth"] = input_len
            rows.append(row)

    if do_pp:
        for depth in depths:
            one(depth, 1, "pp")
    if do_tg:
        for depth in depths:
            one(depth, n_gen, "tg")
    return rows


def run_vllm(
    depths: list[int],
    n_gen: int,
    do_pp: bool,
    do_tg: bool,
    model_name: str,
    gpu_memory_utilization: float,
    repeats: int,
) -> list[dict[str, Any]]:
    """Shell out to scripts/measure_vllm.py once per (mode, depth)."""
    import os

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    measure = os.path.join(repo, "scripts/measure_vllm.py")
    rows: list[dict[str, Any]] = []

    def one(input_len: int, output_len: int, mode: str, prefill_only: bool) -> None:
        print(f"[vllm] {mode} depth={input_len} out={output_len} ...", flush=True)
        cmd = [
            sys.executable, measure,
            "--model", model_name,
            "--batch", "1",
            "--input-len", str(input_len),
            "--output-len", str(output_len),
            "--dtype", "bfloat16",
            "--gpu-memory-utilization", str(gpu_memory_utilization),
            "--repeats", str(repeats),
        ]
        if prefill_only:
            cmd.append("--prefill-only")
        proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
        if proc.stdout:
            print(proc.stdout, end="")
        if proc.stderr:
            print(proc.stderr, end="", file=sys.stderr)
        if proc.returncode != 0:
            rows.append({
                "stack": "vllm",
                "mode": mode,
                "depth": input_len,
                "input_len": input_len,
                "output_len": output_len,
                "error": f"exit={proc.returncode}",
            })
            return
        for row in _parse_result_json(proc.stdout):
            row = dict(row)
            row["mode"] = mode
            row["depth"] = input_len
            rows.append(row)

    if do_pp:
        for depth in depths:
            one(depth, 1, "pp", True)
    if do_tg:
        for depth in depths:
            one(depth, n_gen, "tg", False)
    return rows


def format_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "=== PP / TG@depth (llama-bench style) ===",
        f"{'stack':<8} {'cfg':<14} {'mode':<4} {'depth':>6} "
        f"{'metric':<16} {'value':>14} {'tok/s':>10}",
        "-" * 80,
    ]
    for r in rows:
        if r.get("error"):
            lines.append(
                f"{r.get('stack','?'):<8} {'?':<14} {r.get('mode','?'):<4} "
                f"{r.get('depth',0):>6} {'ERROR':<16} {r['error']:>14}"
            )
            continue
        mode = r.get("mode", "?")
        depth = r.get("depth", r.get("input_len", 0))
        # Eager vs graph must be visible — qwen35 hybrid is eager; qwen3 uses graph.
        cfg = str(r.get("config") or r.get("engine") or "?")
        if mode == "pp" or r.get("metric") == "prefill_ms":
            val = f"{r.get('ms', float('nan')):.1f} ms"
            tps = f"{r.get('tok_s', float('nan')):.1f}"
            metric = "pp_ms"
        else:
            val = f"{r.get('ms_step', r.get('ms_tok', float('nan'))):.3f} ms/step"
            tps = f"{r.get('tok_s', float('nan')):.1f}"
            metric = "tg_ms/step"
        lines.append(
            f"{r.get('stack','?'):<8} {cfg:<14} {mode:<4} {depth:>6} "
            f"{metric:<16} {val:>14} {tps:>10}"
        )
    return "\n".join(lines)


def _git_sha() -> str:
    import subprocess
    from pathlib import Path

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def record_progress(
    rows: list[dict[str, Any]],
    *,
    model: str,
    arch: str,
    depths: list[int],
    n_gen: int,
    note: str,
    jsonl_path: str | None = None,
) -> Any:
    """Append to docs/progress.jsonl (with MFU/BW) and write a snapshot JSON."""
    from datetime import datetime, timezone
    from pathlib import Path

    if not rows:
        return None

    repo = Path(__file__).resolve().parents[3]
    out_jsonl = Path(jsonl_path) if jsonl_path else repo / "docs" / "progress.jsonl"

    hw = next((r.get("gpu") for r in rows if r.get("gpu")), "unknown")
    run = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": _git_sha(),
        "hw": hw,
        "model": model,
        "note": note or f"bench_pp_tg arch={arch} depths={depths} n_gen={n_gen}",
        "shape": {
            "matrix": True,
            "kind": "pp_tg",
            "depths": depths,
            "n_gen": n_gen,
            "arch": arch,
        },
        "rows": rows,
    }

    from enginetailor.perf_metrics import enrich_run

    run = enrich_run(run)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(run, ensure_ascii=False, sort_keys=True) + "\n")

    snap_dir = repo / "scratch" / "bench_results"
    snap_dir.mkdir(parents=True, exist_ok=True)
    stamp = run["ts"].replace(":", "").replace("-", "")
    snap = snap_dir / f"pp_tg_{stamp}.json"
    snap.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"recorded -> {out_jsonl}", flush=True)
    print(f"snapshot -> {snap}", flush=True)
    return run


def _resolve_arch_and_model(arch: str, model: str | None) -> tuple[str, str]:
    if model is None:
        if arch == "qwen35":
            return "qwen35", "Qwen/Qwen3.5-2B"
        if arch == "qwen3":
            return "qwen3", "Qwen/Qwen3-4B"
        return "qwen35", "Qwen/Qwen3.5-2B"
    m = model.lower()
    if arch == "auto":
        arch = "qwen35" if ("qwen3.5" in m or "qwen35" in m) else "qwen3"
    return arch, model


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None,
                    help="HF id or local path (default: Qwen3.5-2B for --arch qwen35)")
    ap.add_argument("--arch", choices=("auto", "qwen3", "qwen35"), default="auto",
                    help="model family: qwen3 (graph) or qwen35 (eager hybrid)")
    ap.add_argument("--depths", type=_ints_csv, default=list(DEFAULT_DEPTHS),
                    help="CSV KV / prompt depths (default 3000,5000,8000). "
                         "For 4k/8k only: --depths 4096,8192")
    ap.add_argument("--n-gen", type=int, default=DEFAULT_N_GEN, help="TG output tokens (default 128)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--pp-only", action="store_true")
    ap.add_argument("--tg-only", action="store_true")
    ap.add_argument("--engine", choices=("enginetailor", "sglang", "vllm", "both", "all"), default="enginetailor")
    ap.add_argument("--mem-fraction-static", type=float, default=0.7,
                    help="SGLang mem fraction (raise for long context)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.8,
                    help="vLLM GPU memory utilization")
    ap.add_argument("--sglang-extra", action="append", default=[],
                    help="extra arg passed through to scripts/measure_sglang.py --extra-arg")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-record", action="store_true",
                    help="do not write progress.jsonl / snapshot (default: record)")
    ap.add_argument("--jsonl", default=None,
                    help="override progress.jsonl path")
    ap.add_argument("--note", default="",
                    help="note stored on the progress ledger run")
    args = ap.parse_args(argv)

    if args.pp_only and args.tg_only:
        ap.error("--pp-only and --tg-only are mutually exclusive")
    do_pp = not args.tg_only
    do_tg = not args.pp_only
    do_record = not args.no_record

    arch, model = _resolve_arch_and_model(args.arch, args.model)

    if max(args.depths) > 8192:
        print(
            f"warning: max depth {max(args.depths)} > 8192; "
            "may OOM on 8GB — try --depths 4096,8192 first",
            file=sys.stderr,
        )

    print(
        f"bench_pp_tg arch={arch} model={model} depths={args.depths} "
        f"n_gen={args.n_gen} engine={args.engine}",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    if args.engine == "both":
        engines = ["enginetailor", "sglang"]
    elif args.engine == "all":
        engines = ["enginetailor", "sglang", "vllm"]
    else:
        engines = [args.engine]

    for eng in engines:
        try:
            if eng == "enginetailor":
                rows.extend(
                    run_enginetailor(
                        args.depths, args.n_gen, do_pp, do_tg,
                        args.repeats, args.warmup, model, arch,
                    )
                )
            elif eng == "sglang":
                rows.extend(
                    run_sglang(
                        args.depths, args.n_gen, do_pp, do_tg, model,
                        args.mem_fraction_static, args.sglang_extra,
                    )
                )
            else:
                rows.extend(
                    run_vllm(
                        args.depths, args.n_gen, do_pp, do_tg, model,
                        args.gpu_memory_utilization, args.repeats,
                    )
                )
        except Exception as e:
            print(f"[FAIL] {eng}: {type(e).__name__}: {e}", flush=True)
            rows.append({
                "stack": eng,
                "mode": "?",
                "depth": 0,
                "error": f"{type(e).__name__}: {e}",
            })

    if do_record:
        for r in rows:
            r.setdefault("model", model)
            r.setdefault("dtype", "bfloat16")
            r.setdefault("gate", "n/a")
        run = record_progress(
            rows,
            model=model,
            arch=arch,
            depths=args.depths,
            n_gen=args.n_gen,
            note=args.note,
            jsonl_path=args.jsonl,
        )
        if run is not None:
            rows = run["rows"]
    else:
        # Still attach estimates for console display.
        from enginetailor.perf_metrics import attach_perf_estimate
        hw = next((r.get("gpu") for r in rows if r.get("gpu")), None)
        rows = [attach_perf_estimate(r, model=model, hw=hw) for r in rows]

    if args.json:
        print(json.dumps({
            "rows": rows, "depths": args.depths, "n_gen": args.n_gen,
            "arch": arch, "model": model,
        }, ensure_ascii=False))
    else:
        print(format_table(rows))
        # Show MFU/BW summary if recorded estimates are present on rows.
        pe_rows = [r for r in rows if isinstance(r.get("perf_estimate"), dict)]
        if pe_rows:
            print("\n=== MFU / Effective BW (estimated) ===")
            for r in pe_rows:
                pe = r["perf_estimate"]
                if pe.get("mfu") is None:
                    print(
                        f"  {r.get('stack')} {r.get('mode')} d={r.get('depth')}: "
                        f"N/A ({pe.get('reason')})"
                    )
                    continue
                print(
                    f"  {r.get('stack'):<8} {r.get('mode'):<4} d={r.get('depth'):>5}  "
                    f"MFU={pe['mfu']*100:6.2f}%  "
                    f"EffBW={pe['effective_bw_gbs']:7.1f} GB/s  "
                    f"BWutil={pe['bw_utilization']*100:5.1f}%  "
                    f"[{pe.get('device_slug')}]"
                )
    return 0 if not any(r.get("error") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
