#!/usr/bin/env python3
"""Compare engines using **Ollama's official timing standard**.

Ollama docs (https://docs.ollama.com/api/usage) define:

  prompt_tps = prompt_eval_count / prompt_eval_duration_ns * 1e9
  gen_tps    = eval_count        / eval_duration_ns        * 1e9

Community / ``ollama/cmd/bench`` call these **prefill** and **generate**.
This harness mirrors that: one request with prompt length ``depth`` and
``num_predict = n_gen``, then report those two rates (plus TTFT ≈ prompt eval).

    # Ollama as reference + enginetailor peer (default)
    python -m enginetailor.models.llama.bench_ostd --depths 4096,8192 --n-gen 128

    # Ollama only
    python -m enginetailor.models.llama.bench_ostd --engine ollama --depths 4096,8192

    # Ollama + enginetailor + vLLM + SGLang
    python -m enginetailor.models.llama.bench_ostd --engine all --depths 4096,8192

Notes
-----
* **GPU only** by default: Ollama is skipped/fails if ``size_vram=0`` (CPU).
  Pass ``--allow-cpu`` only for debugging — results are not comparable to CUDA.
* Prompts are packed so HF tokenizer length == target depth (Ollama
  ``prompt_eval_count`` verified to match).
* Ollama model default: ``qwen3.5:2b-bf16`` (F16 GGUF).
* enginetailor / vLLM / SGLang use the same HF Qwen3.5-2B bf16 weights.
* Metrics are Ollama-standard; backends still differ (llama.cpp vs PyTorch).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
MODEL_HF_DEFAULT = "Qwen/Qwen3.5-2B"
MODEL_DIR_DEFAULT = Path.home() / (
    ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/"
    "15852e8c16360a2fea060d615a32b45270f8a8fc"
)
OLLAMA_MODEL_DEFAULT = "qwen3.5:2b-bf16"
DEFAULT_DEPTHS = (4096, 8192)
DEFAULT_N_GEN = 128


def ollama_base_url() -> str:
    """Default :11434 (user GPU install). Override with OLLAMA_HOST."""
    import os

    h = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").strip()
    if h.startswith("http://") or h.startswith("https://"):
        return h.rstrip("/")
    return f"http://{h}"


def _ints_csv(s: str) -> list[int]:
    out = [int(x.strip()) for x in s.split(",") if x.strip()]
    if not out:
        raise argparse.ArgumentTypeError("need at least one int")
    return out


def _median(xs: list[float]) -> float:
    return float(statistics.median(xs))


def _model_dir() -> Path:
    import os

    return Path(os.environ.get("ENGINETAILOR_MODEL_DIR", MODEL_DIR_DEFAULT))


def _encode_len(text: str) -> int:
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(_model_dir()), trust_remote_code=True)
        return len(tok.encode(text, add_special_tokens=False))
    except Exception:
        from tokenizers import Tokenizer

        return len(Tokenizer.from_file(str(_model_dir() / "tokenizer.json")).encode(text).ids)


def _decode_ids(ids: list[int]) -> str:
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(_model_dir()), trust_remote_code=True)
        return tok.decode(ids, skip_special_tokens=False)
    except Exception:
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(_model_dir() / "tokenizer.json")).decode(ids)


def pack_prompt(n_tokens: int, *, salt: int = 0) -> tuple[str, list[int]]:
    """Build text whose tokenizer length is exactly ``n_tokens``.

    Prefer mild ``Hello world.`` repetition + char trim (exact length; Ollama
    ``raw=True`` returns timers with matching ``prompt_eval_count``).

    ``salt`` must differ across warmup/repeat trials — Ollama prompt-caches
    identical prefixes, which inflates later ``prompt_eval`` rates (PP cache
    pollution; especially visible as 8k PP ≫ 4k PP).

    Avoid mono-token pads like `` next`` / `` Hello`` — snap Ollama often
    returns ``done=false`` without timers on those endings.
    """
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(_model_dir()), trust_remote_code=True)

        def enc(t: str) -> list[int]:
            return tok.encode(t, add_special_tokens=False)

        def dec(i: list[int]) -> str:
            return tok.decode(i, skip_special_tokens=False)
    except Exception:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(_model_dir() / "tokenizer.json"))

        def enc(t: str) -> list[int]:
            return tok.encode(t).ids

        def dec(i: list[int]) -> str:
            return tok.decode(i)

    # Unique nonce so each trial is a cache miss (keep ASCII / stable tokens).
    nonce = f"Bench salt {salt} uid {salt * 10007 + 13}. "
    unit = "Hello world. "
    text = nonce + unit * (n_tokens + 8)
    ids = enc(text)
    while len(ids) > n_tokens and text:
        over = len(ids) - n_tokens
        cut = max(1, min(len(text) - 1, over * 3))
        text = text[:-cut]
        ids = enc(text)
    while len(ids) < n_tokens:
        text += unit
        ids = enc(text)
    while len(ids) > n_tokens and text:
        text = text[:-1]
        ids = enc(text)
    if len(ids) != n_tokens:
        raise RuntimeError(f"pack_prompt failed: want={n_tokens} got={len(ids)} salt={salt}")
    return text, ids


def _row(
    *,
    stack: str,
    depth: int,
    n_gen: int,
    prompt_tokens: int,
    gen_tokens: int,
    prompt_s: float,
    gen_s: float,
    dtype: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit both Ollama-standard rates and progress.jsonl-compatible metrics."""
    prompt_tps = prompt_tokens / prompt_s if prompt_s > 0 else 0.0
    gen_tps = gen_tokens / gen_s if gen_s > 0 else 0.0
    # Two ledger rows: PP + TG, so WebUI charts work unchanged.
    pp = {
        "stack": stack,
        "mode": "pp",
        "metric": "prefill_ms",
        "config": "ollama_std",
        "depth": depth,
        "batch": 1,
        "input_len": depth,
        "output_len": 0,
        "dtype": dtype,
        "ms": prompt_s * 1e3,
        "tok_s": prompt_tps,
        "prompt_eval_count": prompt_tokens,
        "prompt_eval_duration_s": prompt_s,
        "prompt_tps": prompt_tps,
        "gate": "n/a",
        "standard": "ollama",
    }
    tg = {
        "stack": stack,
        "mode": "tg",
        "metric": "decode_ms_step",
        "config": "ollama_std",
        "depth": depth,
        "batch": 1,
        "input_len": depth,
        "output_len": n_gen,
        "dtype": dtype,
        "ms_step": (gen_s / gen_tokens * 1e3) if gen_tokens else None,
        "ms_tok": (gen_s / gen_tokens * 1e3) if gen_tokens else None,
        "tok_s": gen_tps,
        "eval_count": gen_tokens,
        "eval_duration_s": gen_s,
        "gen_tps": gen_tps,
        "gate": "n/a",
        "standard": "ollama",
    }
    if extra:
        pp.update({k: v for k, v in extra.items() if not k.startswith("_")})
        tg.update({k: v for k, v in extra.items() if not k.startswith("_")})
    return {"_pair": (pp, tg), "prompt_tps": prompt_tps, "gen_tps": gen_tps}


# ── Ollama (reference) ──────────────────────────────────────────────────


def ollama_generate(
    model: str,
    prompt: str,
    num_predict: int,
    num_ctx: int,
    host: str | None = None,
    raw: bool = True,
) -> dict[str, Any]:
    """Call /api/generate; prefer non-stream final JSON with Ollama timers."""
    host = (host or ollama_base_url()).rstrip("/")
    body = {
        "model": model,
        "prompt": prompt,
        "raw": raw,
        "stream": False,
        "think": False,
        "options": {
            "num_predict": num_predict,
            "temperature": 0,
            "top_k": 1,
            "top_p": 1.0,
            "repeat_penalty": 1.0,
            "presence_penalty": 0.0,
            "num_ctx": num_ctx,
        },
    }
    data = json.dumps(body).encode()
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                f"{host}/api/generate",
                data=data,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=1800) as resp:
                raw_body = resp.read().decode()
            lines = [ln for ln in raw_body.splitlines() if ln.strip()]
            obj = json.loads(lines[-1])
            if not obj.get("done"):
                # Fallback stream=true
                body_s = dict(body)
                body_s["stream"] = True
                req = urllib.request.Request(
                    f"{host}/api/generate",
                    data=json.dumps(body_s).encode(),
                    headers={"Content-Type": "application/json"},
                )
                obj = None
                with urllib.request.urlopen(req, timeout=1800) as resp:
                    for line in resp:
                        line = line.strip()
                        if line:
                            obj = json.loads(line)
                if not obj or not obj.get("done"):
                    # Last resort: raw=False (chat template may add a few tokens).
                    if raw:
                        return ollama_generate(
                            model, prompt, num_predict, num_ctx, host=host, raw=False
                        )
                    raise RuntimeError(
                        f"ollama incomplete (attempt {attempt+1}): keys={list((obj or {}).keys())} done={(obj or {}).get('done')}"
                    )
            if not obj.get("prompt_eval_duration"):
                raise RuntimeError(
                    f"ollama missing prompt timer (attempt {attempt+1}): "
                    f"pc={obj.get('prompt_eval_count')} pe={obj.get('prompt_eval_duration')}"
                )
            # Ollama may omit eval_duration when eval_count<=1.
            if num_predict > 1 and not obj.get("eval_duration"):
                raise RuntimeError(
                    f"ollama missing eval timer (attempt {attempt+1}): "
                    f"ec={obj.get('eval_count')} ee={obj.get('eval_duration')}"
                )
            return obj
        except Exception as e:
            last_err = e
            time.sleep(2)
    raise RuntimeError(f"ollama_generate failed: {last_err}")


def ollama_ps(host: str | None = None) -> dict[str, Any]:
    host = (host or ollama_base_url()).rstrip("/")
    with urllib.request.urlopen(f"{host}/api/ps", timeout=10) as r:
        return json.loads(r.read().decode())


def ollama_placement(host: str | None = None) -> str:
    """Return 'gpu' / 'cpu' / 'mixed' / 'unknown' from /api/ps size_vram."""
    try:
        ps = ollama_ps(host)
        models = ps.get("models") or []
        if not models:
            return "unknown"
        m = models[0]
        size = int(m.get("size") or 0)
        vram = int(m.get("size_vram") or 0)
        if size <= 0:
            return "unknown"
        if vram <= 0:
            return "cpu"
        if vram >= size * 0.9:
            return "gpu"
        return "mixed"
    except Exception:
        return "unknown"

def run_ollama(
    depths: list[int],
    n_gen: int,
    repeats: int,
    warmup: int,
    model: str,
    *,
    require_gpu: bool = True,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    host = ollama_base_url()
    urllib.request.urlopen(f"{host}/api/tags", timeout=5).read()

    # Warm-load + report placement (GPU-only by default for fair comparisons).
    ollama_generate(model, "warmup", 1, 512, host=host)
    place = ollama_placement(host)
    print(f"[ollama] host={host} placement={place} (from /api/ps size_vram)", flush=True)
    if place == "cpu" or (require_gpu and place not in ("gpu", "mixed")):
        msg = (
            f"Ollama placement={place!r} — GPU required for benchmarks "
            f"(size_vram=0 means CPU). Fix WSL Ollama GPU (non-snap binary + "
            f"NVIDIA device nodes), or pass --allow-cpu to override."
        )
        if require_gpu:
            raise RuntimeError(msg)
        print(f"[ollama] WARNING: {msg}", flush=True)

    for depth in depths:
        num_ctx = depth + n_gen + 64
        print(f"[ollama] depth={depth} n_gen={n_gen} ...", flush=True)
        # Distinct text per call — shared text pollutes Ollama prompt cache.
        salt = 0
        for w in range(warmup):
            text, ids = pack_prompt(depth, salt=salt)
            salt += 1
            print(f"  warmup{w}: packed={len(ids)} salt={salt-1}", flush=True)
            ollama_generate(model, text, n_gen, num_ctx, host=host)

        pp_s_list, tg_s_list, pc_list, ec_list = [], [], [], []
        for i in range(repeats):
            text, ids = pack_prompt(depth, salt=salt)
            salt += 1
            data = ollama_generate(model, text, n_gen, num_ctx, host=host)
            pc = int(data.get("prompt_eval_count") or 0)
            ec = int(data.get("eval_count") or 0)
            pe = float(data.get("prompt_eval_duration") or 0) / 1e9
            ee = float(data.get("eval_duration") or 0) / 1e9
            print(
                f"  try{i}: salt={salt-1} pc={pc} pp={pe:.3f}s ({pc/pe:.1f} t/s)  "
                f"ec={ec} gen={ee:.3f}s ({ec/ee:.1f} t/s)",
                flush=True,
            )
            pp_s_list.append(pe)
            tg_s_list.append(ee)
            pc_list.append(pc)
            ec_list.append(ec)

        pair = _row(
            stack="ollama",
            depth=depth,
            n_gen=n_gen,
            prompt_tokens=int(_median([float(x) for x in pc_list])),
            gen_tokens=int(_median([float(x) for x in ec_list])),
            prompt_s=_median(pp_s_list),
            gen_s=_median(tg_s_list),
            dtype="F16",
            extra={
                "version": "ollama",
                "gpu": f"ollama-{place}",
                "placement": place,
            },
        )
        rows.extend(pair["_pair"])

    try:
        body = json.dumps({"model": model, "keep_alive": 0}).encode()
        req = urllib.request.Request(
            f"{host}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=60).read()
    except Exception:
        pass
    time.sleep(2)
    return rows


# ── enginetailor (same Ollama-standard split) ───────────────────────────────────


def run_enginetailor(
    depths: list[int],
    n_gen: int,
    repeats: int,
    warmup: int,
    mode: str = "eager",
) -> list[dict[str, Any]]:
    """Ollama-standard split for enginetailor. mode='eager' times the reference
    `forward` decode loop; mode='graph' times the captured CUDA-graph replay
    (prefill + capture are one-time setup, excluded from the gen timing, same
    as the acceptance gate). Rows are tagged stack='enginetailor' / 'enginetailor-graph'."""
    import sys as _sys

    if str(REPO) not in _sys.path:
        _sys.path.insert(0, str(REPO))
    import torch
    from enginetailor.models.qwen35.loader import find_model_dir, load_qwen35
    from enginetailor.models.qwen35.model import HybridCache, Qwen35

    if not torch.cuda.is_available():
        raise RuntimeError("enginetailor bench requires CUDA (GPU-only policy)")
    device = "cuda"
    cfg, weights = load_qwen35(find_model_dir(MODEL_HF_DEFAULT), device=device, dtype=torch.bfloat16)
    model = Qwen35(cfg, weights, device)
    gpu = torch.cuda.get_device_properties(0).name
    stack = "enginetailor-graph" if mode == "graph" else "enginetailor"
    rows: list[dict[str, Any]] = []

    if mode == "graph":
        from enginetailor.models.qwen35.graph_decode import GraphDecoderQwen35

    for depth in depths:
        text, ids = pack_prompt(depth)
        ids_t = torch.tensor(ids, device=device, dtype=torch.long)
        print(f"[{stack}] depth={depth} n_gen={n_gen} ids={len(ids)} ...", flush=True)

        def once_eager() -> tuple[float, float, int]:
            cache = HybridCache(model, depth + n_gen + 8)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                logits = model.forward(ids_t, cache)
                next_id = int(logits[-1].argmax())
            torch.cuda.synchronize()
            prompt_s = time.perf_counter() - t0
            # First generated token already produced; count it in gen like Ollama eval_count.
            out_n = 1
            one = torch.empty(1, dtype=torch.long, device=device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                for _ in range(n_gen - 1):
                    one[0] = next_id
                    logits = model.forward(one, cache)
                    next_id = int(logits[-1].argmax())
                    out_n += 1
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - t0
            # Match Ollama: eval_count == n_gen. Our timed loop is n_gen-1 steps;
            # scale gen_s to n_gen steps (include first token at same per-step cost).
            if out_n > 1:
                gen_s = gen_s * (n_gen / (n_gen - 1))
            return prompt_s, gen_s, n_gen

        # One decoder per depth: capture the graph once, reuse across repeats
        # (re-prefill in place). Capturing a second graph would alias the first's
        # pinned conv/recurrent buffers -> garbage. See GraphDecoderQwen35.
        dec = None
        if mode == "graph":
            dec = GraphDecoderQwen35(model, depth + n_gen + 8)

        def once_graph() -> tuple[float, float, int]:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            next_id = dec.prefill(ids_t)
            torch.cuda.synchronize()
            prompt_s = time.perf_counter() - t0
            dec.capture(next_id)  # one-time setup (warmup + record), untimed
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            # Sync-free autoregression: the captured step feeds its own argmax
            # back and advances idx on device, so this is a pure replay loop
            # with no per-token host stall (vs step()'s int(argmax) readback).
            dec.generate(next_id, n_gen)
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - t0
            # First token came from prefill logits; scale n_gen-1 timed steps to
            # n_gen to match Ollama's eval_count == n_gen.
            gen_s = gen_s * (n_gen / (n_gen - 1))
            return prompt_s, gen_s, n_gen

        once = once_graph if mode == "graph" else once_eager

        for _ in range(warmup):
            once()
        pp_s_list, tg_s_list = [], []
        for i in range(repeats):
            pe, ee, ec = once()
            print(
                f"  try{i}: pc={len(ids)} pp={pe:.3f}s ({len(ids)/pe:.1f} t/s)  "
                f"ec={ec} gen={ee:.3f}s ({ec/ee:.1f} t/s)",
                flush=True,
            )
            pp_s_list.append(pe)
            tg_s_list.append(ee)

        pair = _row(
            stack=stack,
            depth=depth,
            n_gen=n_gen,
            prompt_tokens=len(ids),
            gen_tokens=n_gen,
            prompt_s=_median(pp_s_list),
            gen_s=_median(tg_s_list),
            dtype="bfloat16",
            extra={"gpu": gpu, "torch": torch.__version__, "enginetailor_mode": mode},
        )
        rows.extend(pair["_pair"])
    return rows


def format_table(rows: list[dict[str, Any]]) -> str:
    # Collapse pp/tg pairs for display
    by: dict[tuple[str, int], dict[str, Any]] = {}
    for r in rows:
        if r.get("error"):
            continue
        key = (r["stack"], int(r["depth"]))
        by.setdefault(key, {"stack": r["stack"], "depth": r["depth"]})
        if r["mode"] == "pp":
            by[key]["prompt_tps"] = r.get("prompt_tps") or r.get("tok_s")
            by[key]["prompt_ms"] = r.get("ms")
            by[key]["dtype"] = r.get("dtype")
        else:
            by[key]["gen_tps"] = r.get("gen_tps") or r.get("tok_s")
            by[key]["ms_tok"] = r.get("ms_tok")
            by[key]["dtype"] = r.get("dtype")

    lines = [
        "=== Ollama-standard bench (prompt_eval vs eval) ===",
        f"{'stack':<8} {'dtype':<10} {'depth':>6} {'prompt_t/s':>12} {'gen_t/s':>10} {'ms/tok':>10}",
        "-" * 64,
    ]
    for (stack, depth) in sorted(by.keys(), key=lambda x: (x[1], x[0])):
        c = by[(stack, depth)]
        lines.append(
            f"{stack:<8} {str(c.get('dtype')):<10} {depth:>6} "
            f"{c.get('prompt_tps', 0):>12.1f} {c.get('gen_tps', 0):>10.1f} "
            f"{(c.get('ms_tok') or 0):>10.2f}"
        )
    return "\n".join(lines)


def _git_sha() -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True
        ).strip()
    except Exception:
        return "unknown"


def record(rows: list[dict[str, Any]], *, model: str, note: str, depths: list[int], n_gen: int) -> Path:
    from enginetailor.perf_metrics import enrich_run

    hw = next((r.get("gpu") for r in rows if r.get("gpu") and r["gpu"] != "ollama-runner"), None)
    if hw is None:
        hw = next((r.get("gpu") for r in rows if r.get("gpu")), "unknown")

    run = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": _git_sha(),
        "hw": hw,
        "model": model,
        "note": note or f"ollama-std depths={depths} n_gen={n_gen}",
        "shape": {
            "matrix": True,
            "kind": "ollama_std",
            "depths": depths,
            "n_gen": n_gen,
            "standard": "ollama",
        },
        "rows": rows,
    }
    run = enrich_run(run)
    out = REPO / "docs" / "progress.jsonl"
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(run, ensure_ascii=False, sort_keys=True) + "\n")
    snap = REPO / "scratch" / "bench_results"
    snap.mkdir(parents=True, exist_ok=True)
    path = snap / f"ollama_std_{run['ts'].replace(':','').replace('-','')}.json"
    path.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"recorded -> {out}", flush=True)
    print(f"snapshot -> {path}", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depths", type=_ints_csv, default=list(DEFAULT_DEPTHS))
    ap.add_argument("--n-gen", type=int, default=DEFAULT_N_GEN)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument(
        "--engine",
        choices=("ollama", "enginetailor", "both", "all"),
        default="both",
        help="both = ollama + enginetailor (default). all reserved for later peers.",
    )
    ap.add_argument(
        "--enginetailor-engine",
        choices=("eager", "graph", "both"),
        default="eager",
        help="eager = reference forward decode (baseline); graph = captured "
        "CUDA-graph replay; both = run each and tag rows enginetailor / enginetailor-graph.",
    )
    ap.add_argument("--ollama-model", default=OLLAMA_MODEL_DEFAULT)
    ap.add_argument("--hf-model", default=MODEL_HF_DEFAULT)
    ap.add_argument("--note", default="")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Permit Ollama CPU runs (default: GPU-only; reject size_vram=0).",
    )
    args = ap.parse_args(argv)

    engines: list[str]
    if args.engine == "both":
        engines = ["ollama", "enginetailor"]
    elif args.engine == "all":
        engines = ["ollama", "enginetailor"]  # vllm/sglang can be added same standard later
        print("note: --engine all currently runs ollama+enginetailor (Ollama-standard peers)", flush=True)
    else:
        engines = [args.engine]

    print(
        f"bench_ollama_std depths={args.depths} n_gen={args.n_gen} "
        f"engines={engines} ollama={args.ollama_model} "
        f"require_gpu={not args.allow_cpu}",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    for eng in engines:
        try:
            if eng == "ollama":
                rows.extend(
                    run_ollama(
                        args.depths,
                        args.n_gen,
                        args.repeats,
                        args.warmup,
                        args.ollama_model,
                        require_gpu=not args.allow_cpu,
                    )
                )
            elif eng == "enginetailor":
                enginetailor_modes = ["eager", "graph"] if args.enginetailor_engine == "both" else [args.enginetailor_engine]
                for m in enginetailor_modes:
                    rows.extend(run_enginetailor(args.depths, args.n_gen, args.repeats, args.warmup, mode=m))
        except Exception as e:
            print(f"[FAIL] {eng}: {type(e).__name__}: {e}", flush=True)
            rows.append({"stack": eng, "mode": "?", "depth": 0, "error": f"{type(e).__name__}: {e}"})

    print(format_table(rows))

    if not args.no_record and any(not r.get("error") for r in rows):
        # Prefer HF model id for MFU estimates on enginetailor rows; ollama F16 still tagged.
        record(
            [r for r in rows if not r.get("error")],
            model=args.hf_model,
            note=args.note or f"vs {args.ollama_model} (ollama-standard timers)",
            depths=args.depths,
            n_gen=args.n_gen,
        )
    return 0 if not any(r.get("error") for r in rows) else 1


if __name__ == "__main__":
    # Allow `python -m enginetailor.models.llama.bench_ostd`
    raise SystemExit(main())
