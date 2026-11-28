"""Parameterized SGLang one-batch benchmark.

    python scripts/measure_sglang.py --model /path/to/Qwen3-4B --batch 16 --input-len 2048 --output-len 64

The script prints SGLang's native report and one machine-readable RESULT_JSON
line for progress ingestion.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Mapping


def _number_from(results, *names: str) -> float | None:
    """Find a numeric SGLang metric across known return layouts."""
    if isinstance(results, Mapping):
        for name in names:
            value = results.get(name)
            if isinstance(value, (int, float)):
                return float(value)
        for value in results.values():
            found = _number_from(value, *names)
            if found is not None:
                return found
    elif isinstance(results, list):
        for value in results:
            found = _number_from(value, *names)
            if found is not None:
                return found
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--input-len", type=int, default=64)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument(
        "--quantization",
        default=None,
        help="SGLang online quant method (e.g. fp8). Passed to one_batch --quantization.",
    )
    ap.add_argument("--mem-fraction-static", type=float, default=0.5)
    ap.add_argument("--extra-arg", action="append", default=[], help="extra SGLang CLI argument; repeat for multiple args")
    ap.add_argument("--model-type", default="Qwen3ForCausalLM", help="kept for compatibility; ignored by current SGLang CLI")
    args = ap.parse_args()

    config = "default"
    if args.quantization:
        config = f"sglang_{args.quantization}"

    import torch
    import sglang

    model = args.model
    tokenizer = args.tokenizer or model
    print("=== SGLang benchmark ===")
    print(
        f"model={model} input={args.input_len} output={args.output_len} "
        f"batch={args.batch} dtype={args.dtype} "
        f"quantization={args.quantization or 'none'}"
    )
    print(f"sglang={getattr(sglang, '__version__', '?')} torch={torch.__version__} cuda={torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_properties(0).name}")
    sys.stdout.flush()

    bench_mod = "sglang.benchmark.one_batch"
    result_fd, result_path = tempfile.mkstemp(prefix="sglang-one-batch-", suffix=".jsonl")
    os.close(result_fd)
    os.unlink(result_path)
    cmd = [
        sys.executable,
        "-m",
        bench_mod,
        "--model-path",
        model,
        "--tokenizer-path",
        tokenizer,
        "--batch-size",
        str(args.batch),
        "--input-len",
        str(args.input_len),
        "--output-len",
        str(args.output_len),
        "--dtype",
        args.dtype,
        "--mem-fraction-static",
        str(args.mem_fraction_static),
        "--result-filename",
        result_path,
    ]
    if args.quantization:
        cmd.extend(["--quantization", args.quantization])
    for item in args.extra_arg:
        cmd.extend(shlex.split(item))
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr)

    results = []
    if os.path.exists(result_path):
        with open(result_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    results.append(json.loads(line))
        os.unlink(result_path)
    row = {
        "stack": "sglang",
        "config": config,
        "gate": "n/a",
        "version": getattr(sglang, "__version__", "?"),
        "dtype": args.dtype,
        "quantization": args.quantization,
        "batch": args.batch,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "metric": "decode_ms_step",
        "raw": results,
    }
    prefill_row = {
        "stack": "sglang",
        "config": config,
        "gate": "n/a",
        "version": getattr(sglang, "__version__", "?"),
        "dtype": args.dtype,
        "quantization": args.quantization,
        "batch": args.batch,
        "input_len": args.input_len,
        "output_len": 1,
        "metric": "prefill_ms",
        "raw": results,
    }
    latency = _number_from(results, "median_decode_latency", "decode_median_latency", "median_latency")
    throughput = _number_from(results, "median_decode_throughput", "decode_median_throughput", "median_throughput")
    prefill_latency = _number_from(results, "prefill_latency")
    prefill_throughput = _number_from(results, "prefill_throughput")
    if latency is not None:
        row["ms_step"] = latency * 1e3
        row["ms_tok"] = row["ms_step"]
    if throughput is not None:
        row["tok_s"] = throughput
        row["per_seq_tok_s"] = throughput / args.batch
    if prefill_latency is not None:
        prefill_row["ms"] = prefill_latency * 1e3
    if prefill_throughput is not None:
        prefill_row["tok_s"] = prefill_throughput
    print("SGLang done")
    print(json.dumps(results, indent=2))
    print("RESULT_JSON " + json.dumps(row, sort_keys=True))
    if prefill_latency is not None or prefill_throughput is not None:
        print("RESULT_JSON " + json.dumps(prefill_row, sort_keys=True))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
