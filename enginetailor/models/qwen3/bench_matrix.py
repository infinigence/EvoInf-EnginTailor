"""Multi-shape enginetailor benchmark harness.

    python -m enginetailor.models.qwen3.bench_matrix --batch 1,16,64 --shape 64:256,2048:64
    python -m enginetailor.models.qwen3.bench_matrix --prefill-len 64,128,256,2048 --json

This is a measurement harness, not an acceptance gate. Correctness remains the
teacher-forced `python -m enginetailor.models.qwen3.gate` path; this module records the workload
matrix that the progress ledger needs for targeting the next optimization.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any, Iterable


def _ints_csv(value: str) -> list[int]:
    out = [int(x.strip()) for x in value.split(",") if x.strip()]
    if not out:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return out


def _pairs(value: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise argparse.ArgumentTypeError("pairs must look like IN:OUT,IN:OUT")
        a, b = item.split(":", 1)
        pairs.append((int(a), int(b)))
    if not pairs:
        raise argparse.ArgumentTypeError("expected at least one IN:OUT pair")
    return pairs


def _prompt(n_tokens: int, device: str):
    import torch

    return torch.arange(10, 10 + n_tokens, device=device) % 32000


def decode_ms_step(model: Any, input_len: int, output_len: int, batch: int, repeats: int) -> tuple[float, float, float]:
    """Median/min/max decode ms per generated step for one fixed shape."""
    import torch

    from enginetailor.models.qwen3.bench_batch import batched

    prompt = _prompt(input_len, model.device)
    max_len = input_len + output_len + 8
    samples: list[float] = []
    with torch.inference_mode():
        for _ in range(repeats):
            seconds_per_step = batched(model, prompt, batch, output_len, max_len, measure=True)
            samples.append(seconds_per_step * 1e3)
    samples.sort()
    return statistics.median(samples), samples[0], samples[-1]


def prefill_ms(model: Any, input_len: int, repeats: int, warmup: int) -> tuple[float, float, float]:
    import torch

    from enginetailor.models.qwen3.graph_decode import GraphDecoder

    ids = _prompt(input_len, model.device)
    dec = GraphDecoder(model, input_len + 8)
    with torch.inference_mode():
        for _ in range(warmup):
            dec.prefill(ids)
        torch.cuda.synchronize()
        samples: list[float] = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dec.prefill(ids)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1e3)
        samples.sort()
    return statistics.median(samples), samples[0], samples[-1]


def _decode_rows(model: Any, batches: Iterable[int], pairs: Iterable[tuple[int, int]], repeats: int) -> list[dict]:
    rows = []
    for input_len, output_len in pairs:
        for batch in batches:
            med, lo, hi = decode_ms_step(model, input_len, output_len, batch, repeats)
            rows.append({
                "stack": "enginetailor",
                "config": "batched_graph",
                "metric": "decode_ms_step",
                "gate": "not-run",
                "dtype": "bfloat16",
                "batch": batch,
                "input_len": input_len,
                "output_len": output_len,
                "ms_step": med,
                "ms_tok": med,
                "tok_s": batch * 1000.0 / med,
                "per_seq_tok_s": 1000.0 / med,
                "min_ms_step": lo,
                "max_ms_step": hi,
                "repeats": repeats,
            })
    return rows


def _prefill_rows(model: Any, lens: Iterable[int], repeats: int, warmup: int) -> list[dict]:
    rows = []
    for input_len in lens:
        med, lo, hi = prefill_ms(model, input_len, repeats, warmup)
        rows.append({
            "stack": "enginetailor",
            "config": "graph_prefill",
            "metric": "prefill_ms",
            "gate": "not-run",
            "dtype": "bfloat16",
            "batch": 1,
            "input_len": input_len,
            "output_len": 1,
            "ms": med,
            "tok_s": input_len * 1000.0 / med,
            "min_ms": lo,
            "max_ms": hi,
            "repeats": repeats,
            "warmup": warmup,
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--batch", type=_ints_csv, default=[1, 16, 64], help="CSV batch sizes for decode")
    ap.add_argument("--shape", type=_pairs, default=[(64, 256), (2048, 64)], help="CSV IN:OUT decode shapes")
    ap.add_argument("--prefill-len", type=_ints_csv, default=[64, 128, 256, 2048], help="CSV prompt lengths for TTFT/prefill")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--decode-only", action="store_true")
    ap.add_argument("--prefill-only", action="store_true")
    ap.add_argument("--json", action="store_true", help="print one JSON object with rows")
    args = ap.parse_args()

    if args.decode_only and args.prefill_only:
        ap.error("--decode-only and --prefill-only are mutually exclusive")

    import torch

    from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
    from enginetailor.models.qwen3.model import Qwen3

    device = "cuda"
    cfg, weights = load_qwen3(find_model_dir(args.model), device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        hw = {"gpu": p.name, "gpu_gib": round(p.total_memory / 2**30), "sm": f"sm_{p.major}{p.minor}"}
    else:
        hw = {}

    rows: list[dict] = []
    if not args.prefill_only:
        rows.extend(_decode_rows(model, args.batch, args.shape, args.repeats))
    if not args.decode_only:
        rows.extend(_prefill_rows(model, args.prefill_len, args.repeats, args.warmup))
    for row in rows:
        row.update(hw)
        row["torch"] = torch.__version__

    if args.json:
        print(json.dumps({"rows": rows}, ensure_ascii=False))
        return 0

    print("=== enginetailor multi-shape benchmark ===")
    for row in rows:
        if row["metric"] == "decode_ms_step":
            print(
                f"decode B={row['batch']} in={row['input_len']} out={row['output_len']} "
                f"{row['ms_step']:.3f} ms/step  agg={row['tok_s']:.1f} tok/s"
            )
        else:
            print(
                f"prefill in={row['input_len']} {row['ms']:.3f} ms  "
                f"{row['tok_s']:.1f} tok/s"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
