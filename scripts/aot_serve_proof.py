#!/usr/bin/env python
"""Serve-proof for the Phase-1 isolated-execution AOT path.

Boots ``enginetailor.serve_openai`` (qwen3, c16) in a child interpreter with the
``aot_block_env`` block harness active (via the ``scripts/aot_block_site``
``sitecustomize`` shim) and ``ENGINETAILOR_SGL_JIT_AOT=1``, then:

  1. polls ``/health`` and records the c16 serving mode;
  2. drives the OpenAI c16 workload — 16 distinct concurrent ``/v1/completions``
     plus a "capital of France -> Paris" accuracy probe;
  3. snapshots the *server* process ``/proc/<pid>/maps`` and asserts the AOT
     ``.so`` is mapped while the blocked runtime-JIT objects
     (``sgl_kernel_jit_*``, ``libnvvm``, ``tileiras`` and — full scope —
     ``libtvm_ffi``) are NOT;
  4. confirms zero JIT compilation happened (the empty ``TVM_FFI_CACHE_DIR``
     stays empty) and reports any harness ``BlockedByHarness`` errors seen in the
     server log.

Because the harness makes runtime JIT impossible (loud failure), a *successful*
c16 serve here is itself proof the four SGL JIT ops executed via the AOT ``.so``.

    python scripts/aot_serve_proof.py --scope full --arch qwen3 \
        --out runs/<slug>/evidence/serve-proof-full.json \
        --server-log runs/<slug>/evidence/serve-full.stderr.log

Non-destructive: spawns/kills one local server, writes only the paths you pass.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_SITE = _REPO / "scripts" / "aot_block_site"
_AOT_SO = _REPO / "vendor" / "sgl_jit_aot" / "prebuilt" / "sm_100" / "libenginetailor_sgl_jit_aot.so"

# 16 distinct prompts = the c16 concurrency workload; index 0 is the accuracy probe.
_PROMPTS = [
    "What is the capital of France? /no_think",
    "List three prime numbers greater than ten.",
    "Translate 'good morning' into Spanish.",
    "What color do you get by mixing blue and yellow?",
    "Name a planet in our solar system.",
    "What is two plus two?",
    "Who wrote the play Romeo and Juliet?",
    "What is the chemical symbol for water?",
    "Name the largest ocean on Earth.",
    "What language is primarily spoken in Brazil?",
    "How many days are there in a week?",
    "What is the opposite of hot?",
    "Name a fruit that is yellow.",
    "What gas do plants absorb from the air?",
    "What is the freezing point of water in Celsius?",
    "Name the closest star to Earth.",
]


def _harness_env(scope: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_SITE), str(_REPO), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env["ENGINETAILOR_AOT_BLOCK"] = "1"
    env["ENGINETAILOR_AOT_BLOCK_TVMFFI"] = "1" if scope == "full" else "0"
    env["ENGINETAILOR_SGL_JIT_AOT"] = "1"
    return env


def _get(url: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _completion(base: str, prompt: str, max_tokens: int) -> str:
    body = json.dumps(
        {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
    ).encode()
    req = urllib.request.Request(
        base + "/v1/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read().decode())
    return payload["choices"][0]["text"]


def _maps_of_interest(pid: int) -> dict:
    interest = ("libenginetailor_sgl_jit_aot", "libtvm_ffi", "libnvvm", "tileiras",
                "sgl_kernel_jit_", "libnvrtc", "libcutlass", "_cutlass")
    found: dict[str, list[str]] = {k: [] for k in interest}
    try:
        with open(f"/proc/{pid}/maps") as fh:
            seen = set()
            for line in fh:
                parts = line.split()
                if not parts:
                    continue
                path = parts[-1]
                if not path.startswith("/") or ".so" not in path or path in seen:
                    continue
                seen.add(path)
                base = os.path.basename(path)
                for key in interest:
                    if key in base:
                        found[key].append(path)
    except OSError as exc:
        found["_error"] = [repr(exc)]
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scope", choices=("build-only", "full"), required=True)
    ap.add_argument("--arch", default="qwen3")
    ap.add_argument("--port", type=int, default=18150)
    ap.add_argument("--capacity", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--out", required=True)
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--boot-timeout", type=float, default=300.0)
    args = ap.parse_args(argv)

    base = f"http://127.0.0.1:{args.port}"
    env = _harness_env(args.scope)
    log_path = Path(args.server_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    result: dict = {"scope": args.scope, "arch": args.arch, "port": args.port}
    # Record the backend-selecting env so the proof is self-describing / reproducible.
    result["env"] = {
        k: env.get(k)
        for k in (
            "ENGINETAILOR_SGL_JIT_AOT", "ENGINETAILOR_AOT_BLOCK", "ENGINETAILOR_AOT_BLOCK_TVMFFI",
            "ENGINETAILOR_MLP_BACKEND", "ENGINETAILOR_PREFILL_MLP_BACKEND", "ENGINETAILOR_BATCHED_SWIGLU",
            "ENGINETAILOR_BP_SRC_SWIGLU", "ENGINETAILOR_QK_BACKEND", "ENGINETAILOR_ROPE_BACKEND",
        )
        if env.get(k) is not None
    }

    with open(log_path, "w") as logf:
        proc = subprocess.Popen(
            [sys.executable, "-m", "enginetailor.serve_openai", "--arch", args.arch,
             "--capacity", str(args.capacity), "--max-len", str(args.max_len),
             "--host", "127.0.0.1", "--port", str(args.port)],
            cwd=str(_REPO), env=env, stdout=logf, stderr=subprocess.STDOUT,
        )
        try:
            # 1) wait for /health
            health = None
            deadline = time.time() + args.boot_timeout
            while time.time() < deadline:
                if proc.poll() is not None:
                    result["error"] = f"server exited early rc={proc.returncode}"
                    break
                try:
                    health = _get(base + "/health")
                    break
                except (urllib.error.URLError, ConnectionError, OSError):
                    time.sleep(1.0)
            result["health"] = health
            result["server_pid"] = proc.pid

            if health is not None:
                # snapshot maps while the server is live and warm
                result["maps"] = _maps_of_interest(proc.pid)

                # 2) c16 concurrent workload
                t0 = time.time()
                outputs: dict[int, str] = {}
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.capacity) as ex:
                    futs = {
                        ex.submit(_completion, base, p, args.max_tokens): i
                        for i, p in enumerate(_PROMPTS)
                    }
                    for fut in concurrent.futures.as_completed(futs):
                        i = futs[fut]
                        try:
                            outputs[i] = fut.result()
                        except Exception as exc:  # noqa: BLE001
                            outputs[i] = f"<ERROR: {type(exc).__name__}: {exc}>"
                result["workload_wall_s"] = round(time.time() - t0, 3)
                result["n_requests"] = len(_PROMPTS)
                result["n_ok"] = sum(
                    1 for v in outputs.values() if not v.startswith("<ERROR")
                )
                result["paris_probe"] = {
                    "prompt": _PROMPTS[0],
                    "output": outputs.get(0, ""),
                    "contains_paris": "Paris" in outputs.get(0, ""),
                }
                result["sample_outputs"] = {str(i): outputs[i] for i in range(min(5, len(outputs)))}
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)

    # 3) post-conditions from the server log + cache dir
    log_text = log_path.read_text(errors="ignore")
    result["server_log_tail"] = "\n".join(log_text.splitlines()[-40:])
    result["blocked_by_harness_in_log"] = "BlockedByHarness" in log_text
    result["swiglu_fell_back"] = "dg_swiglu unavailable" in log_text
    # zero JIT compilation: the harness cache dir must have produced no op .so
    cache_dir = env.get("TVM_FFI_CACHE_DIR")
    jit_so = []
    if cache_dir and Path(cache_dir).is_dir():
        jit_so = [str(p) for p in Path(cache_dir).rglob("sgl_kernel_jit_*.so")]
    result["harness_cache_dir"] = cache_dir
    result["jit_so_compiled_under_harness"] = jit_so

    maps = result.get("maps", {})
    aot_mapped = bool(maps.get("libenginetailor_sgl_jit_aot"))
    jit_op_mapped = bool(maps.get("sgl_kernel_jit_"))
    nvvm_mapped = bool(maps.get("libnvvm"))
    tileiras_mapped = bool(maps.get("tileiras"))
    tvmffi_mapped = bool(maps.get("libtvm_ffi"))

    verdict_ok = (
        result.get("health") is not None
        and result.get("health", {}).get("mode") == "cbatch"
        and result.get("n_ok") == result.get("n_requests")
        and result.get("paris_probe", {}).get("contains_paris")
        and aot_mapped
        and not jit_op_mapped
        and not nvvm_mapped
        and not tileiras_mapped
        and not result["blocked_by_harness_in_log"]
        and not jit_so
    )
    if args.scope == "full":
        verdict_ok = verdict_ok and not tvmffi_mapped
    result["checks"] = {
        "health_cbatch": result.get("health", {}).get("mode") == "cbatch" if result.get("health") else False,
        "all_requests_ok": result.get("n_ok") == result.get("n_requests"),
        "paris": bool(result.get("paris_probe", {}).get("contains_paris")),
        "aot_so_mapped": aot_mapped,
        "jit_op_so_absent": not jit_op_mapped,
        "libnvvm_absent": not nvvm_mapped,
        "tileiras_absent": not tileiras_mapped,
        "libtvm_ffi_absent": not tvmffi_mapped,
        "no_blocked_import_errors": not result["blocked_by_harness_in_log"],
        "zero_jit_compiled": not jit_so,
    }
    result["verdict"] = "SERVE-PROOF PASS" if verdict_ok else "SERVE-PROOF FAIL"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result["checks"], indent=2))
    print(f"scope={args.scope} swiglu_fell_back={result['swiglu_fell_back']} "
          f"-> {result['verdict']}  (out={out})")
    return 0 if verdict_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
