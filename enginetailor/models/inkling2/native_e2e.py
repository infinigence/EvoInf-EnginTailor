# SPDX-License-Identifier: Apache-2.0
"""In-process E2E bench for the in-tree Inkling-2 engine (no server, no oMLX).

Same workload, cells, envelope and output schema as ``e2e.py`` (the oMLX HTTP
bench), so stored baselines, the ``--baseline`` comparison and the trusted
judge's ledger read both alike:

* prompts: ``testdata/inkling2-e2e-prompts.json`` (formal Wealth of Nations
  windows), chat-templated to exactly 1024 / 10240 / 102400 tokens;
* outputs 1024 (``quick``) and 8192 (``full`` adds them); greedy; EOS ignored;
  thinking budget 0 (forced close sequence); a fresh cache per request;
* TTFT = request start to the first generated token (prefill and its sync);
  TPOT = decode time / (n - 1); request latency = TTFT + decode time;
* the per-request garble filter (layer C) from ``e2e.garble_check``.

Timing comes from the engine's own clock (``native.generate``); there is no
HTTP or SSE framing to subtract. ``mtp`` is null: this is the MTP-off engine.

    python -m enginetailor.models.inkling2.native_e2e --model-dir ~/ApxInf-Model/Inkling-2-Mini \
        --tier full --repeats 3 --out runs/<slug>/e2e.json [--baseline <stored.json>]

Runs under the bundled interpreter that has ``mlx``/``mlx_lm`` (``native.python_env``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "testdata" / "inkling2-e2e-prompts.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def garble_check(text: str) -> dict:
    # Imported lazily: e2e.py pulls the HTTP runner, which needs nothing heavy.
    from .e2e import garble_check as check
    return check(text)


def summarize(records: list[dict]) -> dict:
    cells: dict = {}
    for r in records:
        cells.setdefault(f"{r['prompt']}/o{r['out_tokens']}", []).append(r)
    out = {}
    for key, rs in cells.items():
        med = lambda f: statistics.median([x[f] for x in rs])  # noqa: E731
        out[key] = {"n": len(rs), "ttft_s": med("ttft_s"), "prefill_tok_s": med("prefill_tok_s"),
                    "request_latency_s": med("request_latency_s"), "tpot_ms": med("tpot_ms"),
                    "decode_tok_s": med("decode_tok_s"), "tpot_ms_samples": [x["tpot_ms"] for x in rs],
                    "ttft_s_samples": [x["ttft_s"] for x in rs], "mtp_accept_rate": None,
                    "mtp_tok_per_cycle": None, "peak_memory_gb": max(x["peak_memory_gb"] for x in rs),
                    "garbled": sum(x["quality"]["garbled"] for x in rs)}
    return out


def suite_latency(summary: dict) -> float:
    return sum(cell["request_latency_s"] for cell in summary.values())


def compare(summary: dict, result: dict, baseline_path: Path) -> dict:
    base = json.loads(Path(baseline_path).read_text())
    if base["prompts_sha256"] != result["prompts_sha256"]:
        raise SystemExit("baseline was measured on a different prompt file")
    cmp = {"baseline": str(baseline_path), "baseline_label": base.get("label"), "cells": {}}
    shared = [k for k in summary if k in base["summary"]]
    for k in shared:
        bv, v = base["summary"][k], summary[k]
        cmp["cells"][k] = {f: (v[f] / bv[f] - 1.0) if v.get(f) and bv.get(f) else None
                           for f in ("ttft_s", "tpot_ms", "prefill_tok_s", "decode_tok_s",
                                     "mtp_accept_rate", "request_latency_s")}
    mine = sum(summary[k]["request_latency_s"] for k in shared)
    theirs = sum(base["summary"][k]["request_latency_s"] for k in shared)
    cmp["suite_request_latency_s"] = {"cells": shared, "candidate": mine, "baseline": theirs,
                                      "change": mine / theirs - 1.0}
    return cmp


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tier", choices=["quick", "full"], default="quick")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="native-mtpoff")
    ap.add_argument("--baseline")
    ap.add_argument("--cells", help="comma list like e1k/o1024 to restrict")
    ap.add_argument("--prefill-step", type=int, default=2048)
    a = ap.parse_args(argv)

    import mlx.core as mx

    from . import native

    spec = json.loads(PROMPTS.read_text())
    model, tokenizer, _ = native.load(a.model_dir)
    outs = [1024] + ([8192] if a.tier == "full" else [])
    cells = [(p, o) for o in outs for p in spec["prompts"]]
    if a.cells:
        want = set(a.cells.split(","))
        cells = [(p, o) for p, o in cells if f"{p['id']}/o{o}" in want]
    prompt_ids = {}
    for p in spec["prompts"]:
        messages = [{"role": "system", "content": spec["system"]},
                    {"role": "user", "content": spec["instruction"] + p["text"]}]
        ids = native.prompt_ids(tokenizer, messages)
        if len(ids) != p["tokens"]:
            raise SystemExit(f"{p['id']}: in-tree tokenizer counts {len(ids)}, frozen {p['tokens']}")
        prompt_ids[p["id"]] = ids

    # Warm-up: compile and kernel caches, the same role as the HTTP bench's 64-token request.
    native.generate(model, tokenizer, prompt_ids[spec["prompts"][0]["id"]], 64, prefill_step=a.prefill_step)

    records = []
    for rep in range(a.repeats):
        for p, o in cells:
            g = native.generate(model, tokenizer, prompt_ids[p["id"]], o, prefill_step=a.prefill_step)
            if len(g.tokens) != o:
                raise SystemExit(f"{p['id']}: generated {len(g.tokens)}, wanted {o}")
            rec = {"prompt": p["id"], "prompt_tokens": g.prompt_tokens, "out_tokens": len(g.tokens),
                   "finish_reason": "length", "ttft_s": g.ttft_s,
                   "prefill_tok_s": g.prompt_tokens / g.ttft_s, "tpot_ms": g.tpot_ms,
                   "decode_tok_s": (len(g.tokens) - 1) / g.decode_s,
                   "request_latency_s": g.ttft_s + g.decode_s, "peak_memory_gb": g.peak_memory_gb,
                   "usage": {"prompt_tokens": g.prompt_tokens, "completion_tokens": len(g.tokens),
                             "time_to_first_token": g.ttft_s, "generation_duration": g.decode_s},
                   "mtp": None, "quality": garble_check(g.text), "text": g.text, "repeat": rep}
            records.append(rec)
            print(f"r{rep} {p['id']:>6} o{o:<5} ttft {g.ttft_s:.2f}s prefill {rec['prefill_tok_s']:.0f} tok/s "
                  f"tpot {g.tpot_ms:.2f} ms peak {g.peak_memory_gb:.1f} GB", flush=True)
            mx.clear_cache()
    summary = summarize(records)
    result = {"schema": "enginetailor.inkling2-e2e.v1", "label": a.label, "engine": "enginetailor-native",
              "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "model_id": "Inkling-2-Mini",
              "model_dir": a.model_dir, "settings": {"mtp_enabled": False, "prefill_step": a.prefill_step},
              "prompts_sha256": _sha256(PROMPTS), "tier": a.tier, "repeats": a.repeats,
              "summary": summary, "suite_request_latency_s": suite_latency(summary), "records": records}
    if a.baseline:
        result["comparison"] = compare(summary, result, Path(a.baseline))
        print(json.dumps(result["comparison"], indent=1))
    Path(a.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps({k: {f: v[f] for f in ("ttft_s", "tpot_ms", "request_latency_s", "garbled")}
                      for k, v in summary.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
