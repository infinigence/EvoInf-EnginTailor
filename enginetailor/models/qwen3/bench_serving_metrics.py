"""Real-prompt serving metrics: TTFT, TPOT, Generation TPS.

Default workload (single-stream chat, greedy):

    prompt = "summarize the story of War and Peace into 1000 words article"

Definitions (batch=1, after CUDA-graph warm-up):

  TTFT            wall time until the first output token is produced (prefill)
  TPOT            mean inter-token latency after the first token
                  = decode_s / max(n_out - 1, 1)
  Generation TPS  decode throughput after first token
                  = max(n_out - 1, 0) / decode_s

Also reports e2e latency and e2e tok/s = n_out / (ttft_s + decode_s).

    python -m enginetailor.models.qwen3.bench_serving_metrics
    python -m enginetailor.models.qwen3.bench_serving_metrics --max-new 1600 --repeats 3 --json
    python -m enginetailor.models.qwen3.bench_serving_metrics --ignore-eos   # fixed output length
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from typing import Any

import torch
from tokenizers import Tokenizer

from enginetailor.models.qwen3.graph_decode import GraphDecoder
from enginetailor.kv_cache import KVCache
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3
from enginetailor.models.qwen3.run import EOS_IDS, chat_prompt

DEFAULT_PROMPT = "summarize the story of War and Peace into 1000 words article"
# ~1000 English words ≈ 1.3–1.5 tok/word for Qwen; give headroom past EOS/truncation.
DEFAULT_MAX_NEW = 1600


def summarize_metrics(
    ttft_s: float,
    decode_s: float,
    n_out: int,
) -> dict[str, float]:
    """Derive TTFT / TPOT / Generation TPS from one timed generate."""
    n_after = max(n_out - 1, 0)
    tpot_s = (decode_s / n_after) if n_after > 0 else float("nan")
    gen_tps = (n_after / decode_s) if decode_s > 0 and n_after > 0 else 0.0
    e2e_s = ttft_s + decode_s
    e2e_tps = (n_out / e2e_s) if e2e_s > 0 and n_out > 0 else 0.0
    return {
        "ttft_ms": ttft_s * 1e3,
        "tpot_ms": tpot_s * 1e3 if tpot_s == tpot_s else float("nan"),
        "generation_tps": gen_tps,
        "e2e_s": e2e_s,
        "e2e_tps": e2e_tps,
        "n_out": float(n_out),
    }


@torch.inference_mode()
def _generate_graph(
    dec: GraphDecoder,
    input_ids: torch.Tensor,
    max_new: int,
    ignore_eos: bool,
    capture: bool,
) -> tuple[list[int], float, float]:
    """One generate. Returns (token_ids, ttft_s, decode_s)."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    next_id = dec.prefill(input_ids)
    torch.cuda.synchronize()
    ttft_s = time.perf_counter() - t0
    if capture:
        dec.capture(next_id)

    out = [next_id]
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(max_new - 1):
        if not ignore_eos and next_id in EOS_IDS:
            break
        next_id = dec.step(next_id)
        out.append(next_id)
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - t1
    return out, ttft_s, decode_s


@torch.inference_mode()
def _generate_eager(
    model: Qwen3,
    input_ids: torch.Tensor,
    max_len: int,
    max_new: int,
    ignore_eos: bool,
) -> tuple[list[int], float, float]:
    cache = KVCache(
        model.n_layers, max_len, model.n_kv, model.head_dim, model.device, model.dtype
    )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    logits = model.forward(input_ids, cache)
    next_id = int(logits[-1].argmax())
    torch.cuda.synchronize()
    ttft_s = time.perf_counter() - t0

    out = [next_id]
    one = torch.empty(1, dtype=torch.long, device=model.device)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(max_new - 1):
        if not ignore_eos and next_id in EOS_IDS:
            break
        one[0] = next_id
        logits = model.forward(one, cache)
        next_id = int(logits[-1].argmax())
        out.append(next_id)
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - t1
    return out, ttft_s, decode_s


def _median(xs: list[float]) -> float:
    return float(statistics.median(xs))


def run_bench(
    prompt: str = DEFAULT_PROMPT,
    max_new: int = DEFAULT_MAX_NEW,
    mode: str = "graph",
    repeats: int = 3,
    warmup: int = 1,
    ignore_eos: bool = False,
    print_text: bool = False,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for bench_serving_metrics")

    device = "cuda"
    model_dir = find_model_dir("Qwen/Qwen3-4B")
    cfg, weights = load_qwen3(model_dir, device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))

    ids = tok.encode(chat_prompt(prompt)).ids
    input_ids = torch.tensor(ids, device=device)
    max_len = len(ids) + max_new + 8

    last_text = ""
    last_out: list[int] = []
    samples: list[dict[str, float]] = []

    if mode == "graph":
        dec = GraphDecoder(model, max_len)
        # Warm-up: capture decode graph (and prefill graph) once; not scored.
        for i in range(max(warmup, 1)):
            out, _, _ = _generate_graph(
                dec, input_ids, max_new=min(max_new, 32), ignore_eos=True, capture=(i == 0)
            )
            last_out = out
        for _ in range(repeats):
            out, ttft_s, decode_s = _generate_graph(
                dec, input_ids, max_new=max_new, ignore_eos=ignore_eos, capture=False
            )
            last_out = out
            samples.append(summarize_metrics(ttft_s, decode_s, len(out)))
    else:
        for _ in range(warmup):
            out, _, _ = _generate_eager(
                model, input_ids, max_len, max_new=min(max_new, 32), ignore_eos=True
            )
            last_out = out
        for _ in range(repeats):
            out, ttft_s, decode_s = _generate_eager(
                model, input_ids, max_len, max_new=max_new, ignore_eos=ignore_eos
            )
            last_out = out
            samples.append(summarize_metrics(ttft_s, decode_s, len(out)))

    last_text = tok.decode([t for t in last_out if t not in EOS_IDS])
    if print_text:
        print(last_text)
        print()

    def col(key: str) -> list[float]:
        return [s[key] for s in samples]

    n_outs = [int(s["n_out"]) for s in samples]
    result: dict[str, Any] = {
        "prompt": prompt,
        "prompt_tokens": len(ids),
        "max_new": max_new,
        "mode": mode,
        "ignore_eos": ignore_eos,
        "repeats": repeats,
        "warmup": warmup,
        "n_out_median": int(_median([float(n) for n in n_outs])),
        "n_out_min": min(n_outs),
        "n_out_max": max(n_outs),
        "ttft_ms_median": _median(col("ttft_ms")),
        "ttft_ms_min": min(col("ttft_ms")),
        "ttft_ms_max": max(col("ttft_ms")),
        "tpot_ms_median": _median(col("tpot_ms")),
        "tpot_ms_min": min(col("tpot_ms")),
        "tpot_ms_max": max(col("tpot_ms")),
        "generation_tps_median": _median(col("generation_tps")),
        "generation_tps_min": min(col("generation_tps")),
        "generation_tps_max": max(col("generation_tps")),
        "e2e_s_median": _median(col("e2e_s")),
        "e2e_tps_median": _median(col("e2e_tps")),
        "samples": samples,
        "text_chars_last": len(last_text),
        "text_preview": last_text[:240],
    }
    return result


def _print_human(r: dict[str, Any]) -> None:
    print("=== serving metrics (real prompt) ===")
    print(f"prompt: {r['prompt']!r}")
    print(f"prompt_tokens={r['prompt_tokens']}  max_new={r['max_new']}  mode={r['mode']}  "
          f"ignore_eos={r['ignore_eos']}  repeats={r['repeats']}")
    print(
        f"n_out median={r['n_out_median']}  "
        f"(min={r['n_out_min']} max={r['n_out_max']})"
    )
    print(
        f"TTFT            {r['ttft_ms_median']:8.2f} ms  "
        f"(min={r['ttft_ms_min']:.2f} max={r['ttft_ms_max']:.2f})"
    )
    print(
        f"TPOT            {r['tpot_ms_median']:8.3f} ms  "
        f"(min={r['tpot_ms_min']:.3f} max={r['tpot_ms_max']:.3f})"
    )
    print(
        f"Generation TPS  {r['generation_tps_median']:8.1f} tok/s  "
        f"(min={r['generation_tps_min']:.1f} max={r['generation_tps_max']:.1f})"
    )
    print(
        f"e2e             {r['e2e_s_median']:8.2f} s   "
        f"e2e_tps={r['e2e_tps_median']:.1f} tok/s"
    )
    if r.get("text_preview"):
        print(f"text_preview: {r['text_preview']!r}...")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW)
    ap.add_argument("--mode", choices=("graph", "eager"), default="graph")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--ignore-eos", action="store_true",
                    help="force exactly --max-new output tokens (stable shape)")
    ap.add_argument("--print-text", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    result = run_bench(
        prompt=args.prompt,
        max_new=args.max_new,
        mode=args.mode,
        repeats=args.repeats,
        warmup=args.warmup,
        ignore_eos=args.ignore_eos,
        print_text=args.print_text,
    )
    if args.json:
        # Drop bulky samples text if not needed — keep samples for stats.
        print(json.dumps(result, indent=2))
    else:
        _print_human(result)


if __name__ == "__main__":
    main()
