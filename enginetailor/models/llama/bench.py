"""B=1 PP / TG micro-benchmark for the Llama-3.1-8B enginetailor port.

    python -m enginetailor.models.llama.bench [--pp 4096,8192] [--tg 4096] [--decode 64] [--path fast|oracle]

`tip_board` does not know Llama yet, so this is the hand-rolled median-of-5 bench
the TASK metric block allows. It reports, for B=1 bf16:

  * PP@N  — prefill N tokens in one forward; wall ms (median of 5) and ms/tok.
  * TG@N  — after a length-N prefill, per-token decode latency ms/tok
            (median of 5 over `--decode` steps, prefill/warmup excluded).

`--path fast` (default) times the shipped candidate (`forward_fast`, fused norm
+ causal-SDPA prefill); `--path oracle` times the reference `forward`. Greedy /
deterministic; random token ids (latency is shape-, not content-, bound).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch

from enginetailor.kv_cache import KVCache
from enginetailor.checkpoint import find_model_dir, load_safetensors_checkpoint as load_hf
from enginetailor.models.llama.model import Llama

DEFAULT_REPO = "meta-llama/Llama-3.1-8B-Instruct"


def _new_cache(model, max_len):
    return KVCache(model.n_layers, max_len, model.n_kv, model.head_dim,
                   model.device, model.dtype)


@torch.inference_mode()
def bench_pp(model, fwd, n_tokens, repeats=5, seed=0):
    generator = torch.Generator(device=model.device).manual_seed(seed)
    ids = torch.randint(
        0, model.vocab_size, (n_tokens,), generator=generator, device=model.device)
    # warmup (also triggers any lazy JIT / autotune)
    fwd(ids, _new_cache(model, n_tokens + 4))
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        cache = _new_cache(model, n_tokens + 4)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        fwd(ids, cache)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times), min(times), max(times), times


@torch.inference_mode()
def bench_tg(model, fwd, ctx_len, decode_steps=64, repeats=5, seed=0):
    generator = torch.Generator(device=model.device).manual_seed(seed)
    prompt = torch.randint(
        0, model.vocab_size, (ctx_len,), generator=generator, device=model.device)
    one = torch.empty(1, dtype=torch.long, device=model.device)
    # warmup: full prefill + a few decodes
    cache = _new_cache(model, ctx_len + decode_steps + 4)
    logits = fwd(prompt, cache)
    nxt = int(logits[-1].argmax())
    for _ in range(4):
        one[0] = nxt
        nxt = int(fwd(one, cache)[-1].argmax())
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        cache = _new_cache(model, ctx_len + decode_steps + 4)
        nxt = int(fwd(prompt, cache)[-1].argmax())  # fresh prefill each rep
        one[0] = nxt
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(decode_steps):
            one[0] = nxt
            nxt = int(fwd(one, cache)[-1].argmax())
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / decode_steps * 1e3)
    return statistics.median(times), min(times), max(times), times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pp", default="4096")
    ap.add_argument("--tg", default="4096")
    ap.add_argument("--decode", type=int, default=64)
    ap.add_argument("--path", choices=["fast", "oracle"], default="fast")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-pct", type=float, default=0.5)
    ap.add_argument("--noise-ms", type=float, default=0.3)
    ap.add_argument(
        "--require-noise",
        action="store_true",
        help="exit nonzero when any max-min span exceeds the noise budget",
    )
    ap.add_argument(
        "--json-out",
        help="write metadata and every raw repeat to this JSON artifact",
    )
    args = ap.parse_args()

    device = "cuda"
    repo = os.environ.get("ENGINETAILOR_MODEL_REPO", DEFAULT_REPO)
    model_dir = find_model_dir(repo)
    print(f"loading {repo} from {model_dir} ...")
    t0 = time.perf_counter()
    cfg, weights = load_hf(model_dir, device=device, dtype=torch.bfloat16)
    model = Llama(cfg, weights, device)
    p = torch.cuda.get_device_properties(0)
    print(f"loaded in {time.perf_counter()-t0:.0f}s  gpu {p.name} sm_{p.major}{p.minor}  "
          f"path={args.path} norm={model.norm_backend}")

    fwd = model.forward_fast if args.path == "fast" else model.forward
    artifact = {
        "schema": "enginetailor.llama_pp_tg.v1",
        "model_repo": repo,
        "model_dir": model_dir,
        "gpu": p.name,
        "compute_capability": f"sm_{p.major}{p.minor}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "dtype": "bf16",
        "batch": 1,
        "path": args.path,
        "norm_backend": model.norm_backend,
        "repeats": args.repeats,
        "decode_steps": args.decode,
        "seed": args.seed,
        "noise_budget_pct": args.noise_pct,
        "noise_budget_ms": args.noise_ms,
        "measurements": [],
    }

    def record(metric, context_tokens, med, lo, hi, samples):
        allowed_span = max(med * args.noise_pct / 100.0, args.noise_ms)
        noise_ok = hi - lo <= allowed_span
        artifact["measurements"].append({
            "metric": metric,
            "context_tokens": context_tokens,
            "median": med,
            "min": lo,
            "max": hi,
            "samples": samples,
            "observed_span": hi - lo,
            "allowed_span": allowed_span,
            "noise_ok": noise_ok,
        })
        if not noise_ok:
            print(
                f"    NOISE FAIL: span {hi - lo:.3f} ms > "
                f"allowed {allowed_span:.3f} ms"
            )

    print("=" * 72)
    for n in [int(x) for x in args.pp.split(",") if x]:
        med, lo, hi, samples = bench_pp(
            model, fwd, n, args.repeats, seed=args.seed + n)
        print(f"  PP@{n:<6d} {med:8.2f} ms  ({med/n*1e3:6.1f} us/tok)   "
              f"min {lo:.2f} / max {hi:.2f}   median of {args.repeats}")
        record("prefill_ms", n, med, lo, hi, samples)
    for n in [int(x) for x in args.tg.split(",") if x]:
        med, lo, hi, samples = bench_tg(
            model, fwd, n, args.decode, args.repeats, seed=args.seed + n)
        print(f"  TG@{n:<6d} {med:8.3f} ms/tok  ({1000/med:6.1f} tok/s)   "
              f"min {lo:.3f} / max {hi:.3f}   median of {args.repeats} x {args.decode} steps")
        record("decode_ms_per_token", n, med, lo, hi, samples)
    print("=" * 72)
    artifact["all_noise_ok"] = all(
        measurement["noise_ok"] for measurement in artifact["measurements"])
    if args.json_out:
        output = Path(args.json_out).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(artifact, indent=2) + "\n")
        print(f"raw artifact: {output}")
    if args.require_noise and not artifact["all_noise_ok"]:
        print("BENCH INVALID — repeat noise exceeded the declared budget.")
        sys.exit(1)


if __name__ == "__main__":
    main()
