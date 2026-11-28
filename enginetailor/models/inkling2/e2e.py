"""End-to-end serving benchmark for Inkling-2-Mini on oMLX (formal long-context prompts).

Cells: prompt {e1k, e10k, e100k} x output {1024, 8192} tokens, batch 1, greedy,
ignore_eos, thinking_budget 0, fresh cache.  Per request it records

* TTFT (server ``time_to_first_token``; client first-content-delta as second reading)
* prefill tok/s = prompt_tokens / server TTFT
* TPOT = server generation_duration / (completion_tokens - 1); client last-first delta reading
* MTP acceptance, parsed from the server log line ``MTP[n] ... accept=a/b`` of that request

Baseline policy ("measure once, compare many"):
  --save-baseline FILE   store this run as the reference
  --baseline FILE        compare this run's cells against the stored reference.
  --sentinel             with --baseline: run only the sentinel cell (e1k/o1024 by default) and
                         exit 2 if its TPOT or TTFT drifts more than --drift from the stored value.
                         Run it on the REFERENCE configuration immediately before and after a
                         candidate; the stored baseline is usable for that candidate only if both
                         bracketing sentinels pass. Otherwise re-measure the baseline.

Tiers: --tier quick = 3 prompts x 1024 out (~2-3 min); --tier full adds 8192 out.

Run from the worktree root with the lane venv and the credentials env sourced:
  python -m enginetailor.models.inkling2.e2e --tier quick --repeats 3 --out runs/e2e/<name>.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import re
import statistics
import sys
import time
from pathlib import Path

from enginetailor.models.inkling2 import contracts
from enginetailor.models.inkling2.runner import Message, Server

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "testdata" / "inkling2-e2e-prompts.json"
MTP_RE = re.compile(r"MTP\[(\d+)\] finish=(\w+) tokens=(\d+) cycles=(\d+) tok/cycle=([\d.]+) "
                    r"accept=(\d+)/(\d+)")


def stream_chat(rt, api_key, model_id, messages, max_tokens):
    payload = {
        "model": model_id, "messages": [m.to_dict() for m in messages],
        "max_tokens": max_tokens, "temperature": contracts.TEMPERATURE, "top_p": contracts.TOP_P,
        "seed": contracts.SEED, "ignore_eos": True, "thinking_budget": contracts.THINKING_BUDGET,
        "stream": True, "stream_options": {"include_usage": True},
    }
    conn = http.client.HTTPConnection(rt.host, rt.port, timeout=3600)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    t0 = time.monotonic()
    conn.request("POST", "/v1/chat/completions", json.dumps(payload), headers)
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:500]!r}")
    first = last = None
    deltas, usage, finish, pieces = 0, {}, None, []
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        ev = json.loads(data)
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("content"):
                pieces.append(d["content"])
            if d.get("content") or d.get("reasoning_content"):
                now = time.monotonic()
                first = first or now
                last = now
                deltas += 1
            finish = ch.get("finish_reason") or finish
    conn.close()
    end = time.monotonic()
    return {"client_ttft_s": (first - t0) if first else None,
            "client_decode_s": (last - first) if first else None,
            "client_wall_s": end - t0, "content_deltas": deltas, "usage": usage,
            "finish_reason": finish, "text": "".join(pieces)}


def garble_check(text: str) -> dict:
    """Layer C fast filter: catches broken output, not subtly wrong output.

    Fails on any U+FFFD, on degenerate repetition (distinct word 4-grams below
    half), or when under 60% of whitespace-separated words are plain letters.
    Fluent text can still be semantically wrong; that is layer B's job.
    """
    words = text.split()
    grams = [tuple(words[i:i + 4]) for i in range(max(0, len(words) - 3))]
    distinct = len(set(grams)) / len(grams) if grams else 0.0
    alpha = sum(bool(re.fullmatch(r"[A-Za-z][A-Za-z'’-]*[.,;:!?)\]\"”]*", w.lstrip('("“[')))
                for w in words) / len(words) if words else 0.0
    replacement = text.count("\ufffd")
    return {"words": len(words), "distinct_4gram_ratio": round(distinct, 4),
            "alpha_word_fraction": round(alpha, 4), "replacement_chars": replacement,
            "garbled": bool(replacement or distinct < 0.5 or alpha < 0.6)}


def mtp_since(log: Path, offset: int, tokens: int):
    """Sum every MTP segment line logged during one request.

    Requests run strictly one at a time, so all lines between the request's start and
    end offsets belong to it. oMLX can park a batch-1 request mid-decode and resume it,
    and then logs one line per segment (finish=parked ... finish=length). Tokens decoded
    outside MTP after a park are not on any line, so the covered-token fraction is
    reported next to the acceptance rate.
    """
    with log.open("rb") as fh:
        fh.seek(offset)
        chunk = fh.read().decode("utf-8", "replace")
    hits = list(MTP_RE.finditer(chunk))
    if not hits:
        return None
    a = sum(int(m.group(6)) for m in hits)
    b = sum(int(m.group(7)) for m in hits)
    cyc = sum(int(m.group(4)) for m in hits)
    covered = sum(int(m.group(3)) for m in hits)
    return {"segments": len(hits), "parked_segments": sum(m.group(2) == "parked" for m in hits),
            "cycles": cyc, "mtp_tokens": covered, "mtp_covered_fraction": covered / tokens,
            "tok_per_cycle": covered / cyc if cyc else None, "accepted": a, "drafted": b,
            "accept_rate": a / b if b else None}


def one(server, rt, key, model_id, prompt, spec, out_tokens, log):
    messages = [Message(role="system", content=spec["system"]),
                Message(role="user", content=spec["instruction"] + prompt["text"])]
    n = len(server.tokenize_chat(model_id, messages))
    if n != prompt["tokens"]:
        raise RuntimeError(f"{prompt['id']}: served tokenizer counts {n}, frozen {prompt['tokens']}")
    off = log.stat().st_size if log else 0
    r = stream_chat(rt, key, model_id, messages, out_tokens)
    u = r["usage"]
    ct = int(u.get("completion_tokens", 0))
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    if ct != out_tokens:
        raise RuntimeError(f"{prompt['id']}: generated {ct}, wanted {out_tokens}")
    if cached:
        raise RuntimeError(f"{prompt['id']}: {cached} cached prompt tokens; cache must be cold")
    ttft = u.get("time_to_first_token")
    gen = u.get("generation_duration")
    time.sleep(1.0)   # let the final MTP line reach the log before the next request starts
    rec = {
        "prompt": prompt["id"], "prompt_tokens": int(u.get("prompt_tokens", 0)),
        "out_tokens": ct, "finish_reason": r["finish_reason"],
        "ttft_s": ttft, "prefill_tok_s": (n / ttft) if ttft else None,
        "tpot_ms": (gen / (ct - 1) * 1e3) if gen else None,
        "decode_tok_s": ((ct - 1) / gen) if gen else None,
        # Primary-metric unit: what one user of this cell waits for.
        "request_latency_s": (ttft + gen) if (ttft is not None and gen is not None) else None,
        "client_ttft_s": r["client_ttft_s"],
        "client_tpot_ms": (r["client_decode_s"] / max(1, r["content_deltas"] - 1) * 1e3)
        if r["client_decode_s"] else None,
        "client_wall_s": r["client_wall_s"],
        "mtp": mtp_since(log, off, ct) if log else None,
        "usage": u,
        "quality": garble_check(r["text"]),
        "text": r["text"],
    }
    return rec


def summarize(records):
    cells = {}
    for r in records:
        cells.setdefault(f"{r['prompt']}/o{r['out_tokens']}", []).append(r)
    out = {}
    for k, rs in cells.items():
        med = lambda f: statistics.median([x[f] for x in rs if x[f] is not None]) if any(x[f] is not None for x in rs) else None
        acc = [x["mtp"]["accept_rate"] for x in rs if x["mtp"] and x["mtp"]["accept_rate"] is not None]
        out[k] = {"n": len(rs), "ttft_s": med("ttft_s"), "prefill_tok_s": med("prefill_tok_s"),
                  "request_latency_s": med("request_latency_s"),
                  "tpot_ms": med("tpot_ms"), "decode_tok_s": med("decode_tok_s"),
                  "tpot_ms_samples": [x["tpot_ms"] for x in rs],
                  "ttft_s_samples": [x["ttft_s"] for x in rs],
                  "mtp_accept_rate": statistics.median(acc) if acc else None,
                  "garbled": sum(x["quality"]["garbled"] for x in rs if "quality" in x),
                  "mtp_tok_per_cycle": statistics.median([x["mtp"]["tok_per_cycle"] for x in rs if x["mtp"]]) if any(x["mtp"] for x in rs) else None}
    return out


def suite_latency(summary: dict) -> float | None:
    """Primary metric: sum over cells of the median request latency (equal weights).

    TTFT + generation duration per request; one prefill and one decode term per
    cell, so prefill-side and decode-side gains both count in seconds a user waits.
    """
    values = [cell.get("request_latency_s") for cell in summary.values()]
    return sum(values) if values and all(v is not None for v in values) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["quick", "full"], default="quick")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="original")
    ap.add_argument("--model", help="served model id (default: the first one the server lists)")
    ap.add_argument("--server-log", type=Path,
                    help="the measured server's own log (<base-path>/logs/server.log); "
                         "default ~/.omlx/logs/server.log. MTP fields come from this file, "
                         "so it must belong to the one server being measured")
    ap.add_argument("--save-baseline")
    ap.add_argument("--baseline")
    ap.add_argument("--drift", type=float, default=0.02, help="sentinel tolerance (fraction)")
    ap.add_argument("--cells", help="comma list like e1k/o1024 to restrict")
    ap.add_argument("--sentinel", action="store_true")
    ap.add_argument("--sentinel-cell", default="e1k/o1024")
    a = ap.parse_args()

    spec = json.loads(PROMPTS.read_text())
    rt = contracts.runtime_from_env()
    key = contracts.read_omlx_api_key()
    server = Server(rt, api_key=key)
    served = sorted(server.served_model_ids())
    model_id = a.model or served[0]
    if model_id not in served:
        raise SystemExit(f"server does not serve {model_id!r}; it serves {served}")
    # oMLX writes its own log to ~/.omlx/logs/server.log; stdout capture may not carry MTP lines
    log = a.server_log or (Path.home() / ".omlx/logs/server.log")
    if a.server_log and not log.is_file():
        raise SystemExit(f"--server-log {log} does not exist")
    if not log.exists():
        logp = Path("runs/omlx/current-log")
        log = Path(logp.read_text().strip()) if logp.exists() else None
    outs = [1024] + ([8192] if a.tier == "full" else [])
    cells = [(p, o) for o in outs for p in spec["prompts"]]
    if a.sentinel:
        if not a.baseline:
            raise SystemExit("--sentinel needs --baseline")
        a.cells = a.sentinel_cell
    if a.cells:
        want = set(a.cells.split(","))
        cells = [(p, o) for p, o in cells if f"{p['id']}/o{o}" in want]

    # warm-up: one short request so that the first measured cell is not paying cold start
    one(server, rt, key, model_id, spec["prompts"][0], spec, 64, None)
    records = []
    for rep in range(a.repeats):
        for p, o in cells:
            rec = one(server, rt, key, model_id, p, spec, o, log)
            rec["repeat"] = rep
            records.append(rec)
            m = rec["mtp"]
            print(f"r{rep} {p['id']:>6} o{o:<5} ttft {rec['ttft_s']:.2f}s prefill {rec['prefill_tok_s']:.0f} tok/s "
                  f"tpot {rec['tpot_ms']:.2f} ms" + (f" mtp {m['accept_rate']:.1%} ({m['tok_per_cycle']:.2f} tok/cyc)" if m else ""),
                  flush=True)
    summary = summarize(records)
    result = {"schema": "enginetailor.inkling2-e2e.v1", "label": a.label,
              "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "model_id": model_id, "settings": server.model_settings(model_id),
              "prompts_sha256": contracts.sha256_file(PROMPTS), "tier": a.tier,
              "repeats": a.repeats, "summary": summary,
              "suite_request_latency_s": suite_latency(summary), "records": records}
    if a.baseline:
        base = json.loads(Path(a.baseline).read_text())
        if base["prompts_sha256"] != result["prompts_sha256"]:
            raise SystemExit("baseline was measured on a different prompt file")
        cmp = {"baseline": a.baseline, "baseline_label": base["label"], "cells": {}}
        for k, v in summary.items():
            if k in base["summary"]:
                bv = base["summary"][k]
                cmp["cells"][k] = {f: (v[f] / bv[f] - 1.0) if v[f] and bv[f] else None
                                   for f in ("ttft_s", "tpot_ms", "prefill_tok_s", "decode_tok_s",
                                             "mtp_accept_rate", "request_latency_s")}
        shared = [k for k in summary if k in base["summary"]]
        mine = sum(summary[k]["request_latency_s"] for k in shared)
        theirs = sum(base["summary"][k]["request_latency_s"] for k in shared)
        cmp["suite_request_latency_s"] = {"cells": shared, "candidate": mine, "baseline": theirs,
                                          "change": mine / theirs - 1.0}
        if a.sentinel:
            c = cmp["cells"][a.sentinel_cell]
            cmp["sentinel_ok"] = all(abs(c[f]) <= a.drift for f in ("tpot_ms", "ttft_s"))
        result["comparison"] = cmp
        print(json.dumps(cmp, indent=1))
    Path(a.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    if a.save_baseline:
        Path(a.save_baseline).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1))
    if a.sentinel and not result["comparison"]["sentinel_ok"]:
        print("SENTINEL STALE: stored baseline not usable in this window", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
