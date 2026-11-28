"""Metal System Trace windows inside one authorized oMLX request (acceptance item 6).

One streaming request runs on the frozen E2E workload (greedy, ignore_eos,
thinking budget 0, cold cache). While it runs, the metal-profile-report helper
attaches ``xctrace`` (Metal System Trace) to the oMLX server PID for bounded
windows, chosen from the stored baseline's TTFT so that each window lies
strictly inside one phase:

  e100k/o1024: prefill window starting at 10 s (TTFT ~48 s), and a decode
               window starting at TTFT + 8 s (long-context decode, ~29 ms TPOT).
  e1k/o1024:   decode window starting at TTFT + 4 s (short-context decode).

The request's output and timings are kept beside the traces, and the request
is checked with the garble filter.  Instrumented timings are evidence of
*where* time goes, never a speed result.

Usage (worktree root, lane venv, credentials env sourced, GPU otherwise idle):
  python -m enginetailor.models.inkling2.profile_capture --out runs/<slug>/profile/<new-dir>
"""

from __future__ import annotations

import argparse
import os
import datetime as dt
import fcntl
import hashlib
import http.client
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
from enginetailor.models.inkling2 import contracts
from enginetailor.models.inkling2 import e2e as e2e_bench
from enginetailor.models.inkling2.runner import Message, Server

HELPER = Path.home() / ".claude/skills/metal-profile-report/scripts/metal_profile.py"
DEVELOPER_DIR = "/Applications/Xcode.app/Contents/Developer"
OMLX_BINARY = Path(contracts.SERVER_BINARY)
# (prompt id, output tokens, [(window name, trigger, delay s, window s)]).
# Trigger "start" counts from request submission; "first" counts from the first
# streamed content token.  Offsets taken from an untraced baseline are wrong:
# attaching xctrace stretched the 100k prefill from 48.6 s to 71.7 s, so a window
# placed by wall clock landed in prefill while labelled decode.
PLAN = [
    ("e100k", 1024, [("prefill-100k", "start", 10.0, 8.0), ("decode-100k", "first", 8.0, 5.0)]),
    ("e1k", 1024, [("decode-1k", "first", 4.0, 5.0)]),
]


def stream(rt, key, model_id, messages, max_tokens, first_token=None):
    """Same request shape as the bench, but signalling the first content delta."""
    payload = {"model": model_id, "messages": [m.to_dict() for m in messages],
               "max_tokens": max_tokens, "temperature": contracts.TEMPERATURE,
               "top_p": contracts.TOP_P, "seed": contracts.SEED, "ignore_eos": True,
               "thinking_budget": contracts.THINKING_BUDGET, "stream": True,
               "stream_options": {"include_usage": True}}
    connection = http.client.HTTPConnection(rt.host, rt.port, timeout=3600)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    started = time.monotonic()
    connection.request("POST", "/v1/chat/completions", json.dumps(payload), headers)
    response = connection.getresponse()
    if response.status != 200:
        raise SystemExit(f"HTTP {response.status}: {response.read()[:300]!r}")
    pieces = []
    for raw in response:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        event = json.loads(data)
        for choice in event.get("choices") or []:
            content = (choice.get("delta") or {}).get("content")
            if content:
                if not pieces and first_token is not None:
                    first_token.set()
                pieces.append(content)
    connection.close()
    return {"wall_s": time.monotonic() - started, "text": "".join(pieces)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def server_pid() -> int:
    out = subprocess.run(["pgrep", "-x", "omlx-server"], capture_output=True, text=True).stdout.split()
    if len(out) != 1:
        raise SystemExit(f"expected exactly one omlx-server process, found {out}")
    return int(out[0])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    deadline = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)).isoformat()
    spec = json.loads(e2e_bench.PROMPTS.read_text())
    prompts = {p["id"]: p for p in spec["prompts"]}
    rt = contracts.runtime_from_env()
    key = contracts.read_omlx_api_key()
    server = Server(rt, api_key=key)
    model_id = server.served_model_ids()[0]
    pid = server_pid()
    receipt = {"commit": commit, "omlx_binary_sha256": sha256(OMLX_BINARY), "pid": pid,
               "model_id": model_id, "settings": server.model_settings(model_id),
               "deadline": deadline, "requests": []}
    # Run under the shared accelerator lock (orchestrate.lock_run); this lock
    # only keeps two captures of this tool from overlapping.
    capture_lock = out.parent / ".profile-capture.lock"
    capture_lock.touch()
    with capture_lock.open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        e2e_bench.one(server, rt, key, model_id, prompts["e1k"], spec, 64, None)  # warm-up
        for prompt_id, tokens, windows in PLAN:
            prompt = prompts[prompt_id]
            messages = [Message(role="system", content=spec["system"]),
                        Message(role="user", content=spec["instruction"] + prompt["text"])]
            result: dict = {}
            first_token = threading.Event()
            worker = threading.Thread(target=lambda: result.update(
                stream(rt, key, model_id, messages, tokens, first_token)))
            started = time.monotonic()
            worker.start()
            captures = []
            for name, trigger, offset, window in windows:
                reference = started if trigger == "start" else None
                if trigger == "first":
                    if not first_token.wait(timeout=1800):
                        raise SystemExit(f"{name}: no first token within 30 min")
                    reference = time.monotonic()
                delay = reference + offset - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                if not worker.is_alive():
                    raise SystemExit(f"{name}: request finished before its window")
                target = out / name
                argv = [sys.executable, str(HELPER), "collect", "--backend", "xctrace",
                        "--pid", str(pid), "--template", "Metal System Trace",
                        "--window", str(window), "--timeout", str(window + 60),
                        "--source", str(OMLX_BINARY), "--source-commit", commit,
                        "--case", f"{model_id}/{prompt_id}/o{tokens}/{name}",
                        "--developer-dir", DEVELOPER_DIR, "--out", str(target),
                        "--authority", "owner-approved-2026-11-22-acceptance-item-6",
                        "--lock", str(out / ".helper.lock"), "--deadline", deadline, "--execute"]
                t0 = time.monotonic() - started
                proc = subprocess.run(argv, capture_output=True, text=True)
                captures.append({"name": name, "start_s": round(t0, 2),
                                 "end_s": round(time.monotonic() - started, 2),
                                 "exit": proc.returncode, "stdout": proc.stdout[-2000:],
                                 "stderr": proc.stderr[-2000:]})
                print(name, "exit", proc.returncode, f"{t0:.1f}s", flush=True)
            worker.join()
            text = result.pop("text", "")
            (out / f"{prompt_id}-o{tokens}.txt").write_text(text)
            receipt["requests"].append({"prompt": prompt_id, "out_tokens": tokens, "stream": result,
                                        "quality": e2e_bench.garble_check(text),
                                        "captures": captures})
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1, default=str))
    print(json.dumps([{"prompt": r["prompt"], "ttft": r["stream"].get("client_ttft_s"),
                       "garbled": r["quality"]["garbled"],
                       "captures": [(c["name"], c["exit"]) for c in r["captures"]]}
                      for r in receipt["requests"]]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
