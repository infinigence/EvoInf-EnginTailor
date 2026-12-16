"""Freeze the workload, the stock originals and the FP32 oracle. Protected; run once per target.

    python -m enginetailor.models.qwen35_dlite.reference workload  --short SUITE --prepared DIR --tokenizer DIR
    python -m enginetailor.models.qwen35_dlite.reference originals --model DIR
    python -m enginetailor.models.qwen35_dlite.reference oracle    --model DIR
    python -m enginetailor.models.qwen35_dlite.reference calibrate --model DIR --draft DIR

`originals` are stock mlx-lm greedy answers (BF16, single-row decode, EOS or 256 tokens).
`oracle` re-runs the same weights with FP32 activations along each original answer and
records the FP32 argmax and its top-1/top-2 margin at every answer position. `calibrate`
scores stock BF16 (single-row decode and 8-row verification) against that oracle. Every
device stage holds both Metal locks via orchestrate.lock_run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from . import contract

REF = contract.TARGET_DIR / "reference"
ORIGINALS = REF / "originals.json"
ORACLE = REF / "oracle.json"
CALIBRATION = REF / "calibration.json"

# Owner 2026-10-29: agent-type work (agent long context, tool use, coding) about 60 %,
# retrieval, documents and conversation about 40 %. Ten timing cases carry the weights;
# every other case is a zero-weight guard measured in final qualification.
TIMING_WEIGHTS = {
    "qwen35_4b-agent-4096": 0.15, "qwen35_4b-agent-8192": 0.15,
    "tool-zh-search": 0.075, "tool-en-route": 0.075, "code-en-test": 0.075, "code-zh-fix": 0.075,
    "retrieve-en-summary": 0.10, "history-zh-plan": 0.10,
    "qwen35_4b-documents-2048": 0.10, "qwen35_4b-documents-8192": 0.10,
}


def git_head():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=contract.ROOT, capture_output=True, text=True).stdout.strip()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    print(f"wrote {path} sha256 {contract.sha256(path)}", flush=True)


def build_workload(short_suite, prepared, tokenizer_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    cases = []
    suite = json.loads(Path(short_suite).read_text())
    for c in suite["cases"]:
        cases.append({"id": c["id"], "group": "short", "category": c["category"], "language": c["language"],
                      "messages": c["messages"], "tools": c.get("tools"), "rubric": c.get("rubric", "")})
    for p in sorted(Path(prepared, "suites").glob("*.json")):
        s = json.loads(p.read_text())
        c = s["cases"][0]
        cases.append({"id": c["id"], "group": "long", "category": c["category"], "language": "en",
                      "messages": c["messages"], "tools": None, "rubric": "",
                      "expected_prompt_tokens": c["expected_prompt_tokens"], "corpus_provenance": c["provenance"]})
    for c in cases:
        text = tok.apply_chat_template(c["messages"], tools=c["tools"], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(text, add_special_tokens=False)
        if c.get("expected_prompt_tokens") and len(ids) != c["expected_prompt_tokens"]:
            raise ValueError(f"{c['id']}: {len(ids)} tokens, prepared corpus says {c['expected_prompt_tokens']}")
        c.update(prompt_token_ids=ids, prompt_tokens=len(ids),
                 prompt_ids_sha256=hashlib.sha256(contract.canonical(ids)).hexdigest(),
                 weight=TIMING_WEIGHTS.get(c["id"], 0.0), timing=c["id"] in TIMING_WEIGHTS)
    if {c["id"] for c in cases if c["timing"]} != set(TIMING_WEIGHTS):
        raise ValueError("timing weights name a case outside the workload")
    data = {"schema": "enginetailor.qwen35_dlite.workload.v1", "model": contract.MODEL, "revision": contract.REVISION,
            "generation": {"sampling": "greedy", "enable_thinking": False, "max_new_tokens": contract.MAX_NEW_TOKENS,
                           "stop": "EOS 248044/248046 or token budget"},
            "sources": {"short_suite": str(short_suite), "short_suite_sha256": contract.sha256(short_suite),
                        "prepared_sweep_sha256": contract.sha256(Path(prepared) / "sweep.json"),
                        "chat_template_sha256": contract.MODEL_FILES["chat_template.jinja"]},
            "weights_rule": "Owner 2026-10-29: agent-type ~60 %, retrieval/documents/conversation ~40 %",
            "cases": cases}
    write(contract.WORKLOAD_PATH, data)


def stock_generate(model, prompt_ids, budget):
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    out = []
    for tok, _ in generate_step(mx.array(prompt_ids, dtype=mx.int32), model, max_tokens=budget,
                                sampler=lambda logits: mx.argmax(logits, axis=-1), prefill_step_size=512):
        out.append(int(tok))
        if out[-1] in contract.EOS:
            break
    return out


def env_record():
    import mlx.core as mx
    import importlib.metadata as md
    return {"platform": platform.platform(), "device": mx.device_info(), "python": sys.version.split()[0],
            "mlx": md.version("mlx"), "mlx_lm": md.version("mlx-lm"), "source_commit": git_head()}


def originals(model_dir):
    import mlx.core as mx
    from mlx_lm import load
    contract.check_files(model_dir, contract.MODEL_FILES, "model")
    mx.set_cache_limit(1 << 30)
    data, wl_sha = contract.workload()
    model, tok = load(str(model_dir))
    rows = []
    for c in data["cases"]:
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        ids = stock_generate(model, c["prompt_token_ids"], contract.MAX_NEW_TOKENS)
        rows.append({"id": c["id"], "token_ids": ids, "text": tok.decode(ids), "tokens": len(ids),
                     "finish_reason": "eos" if ids[-1] in contract.EOS else "length",
                     "seconds": round(time.perf_counter() - t0, 2), "peak_gb": round(mx.get_peak_memory() / 1e9, 2)})
        print(json.dumps({k: v for k, v in rows[-1].items() if k not in ("token_ids", "text")}), flush=True)
    write(ORIGINALS, {"schema": "enginetailor.qwen35_dlite.originals.v1", "arm": "stock mlx-lm generate_step, BF16, greedy",
                      "workload_sha256": wl_sha, "environment": env_record(),
                      "model_files": contract.MODEL_FILES, "cases": rows})


def fp32_rows(model, prompt_ids, answer_ids):
    """FP32-activation forward over prompt + answer; FP32 argmax and margin at each answer position."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    inner = model.language_model.model
    cache = model.make_cache()
    seq = list(prompt_ids) + list(answer_ids[:-1])
    start = len(prompt_ids) - 1
    W = inner.embed_tokens.weight

    def run(chunk, keep_from):
        h = inner.embed_tokens(mx.array(chunk, dtype=mx.int32)[None]).astype(mx.float32)
        fa = create_attention_mask(h, cache[inner.fa_idx])
        ssm = create_ssm_mask(h, cache[inner.ssm_idx])
        for layer, c in zip(inner.layers, cache):
            h = layer(h, mask=ssm if layer.is_linear else fa, cache=c)
        if keep_from is None:
            mx.eval([x for c in cache for x in c.state if isinstance(x, mx.array)])
            return None
        h = inner.norm(h[0, keep_from:])
        best = None
        for v0 in range(0, W.shape[0], 32768):
            logits = h @ W[v0:v0 + 32768].astype(mx.float32).T
            top2 = mx.topk(logits, 2, axis=-1)
            arg = mx.argmax(logits, axis=-1) + v0
            m = mx.max(logits, axis=-1)
            part = (m, arg, top2)
            mx.eval(part)
            if best is None:
                best = [m, arg, mx.sort(top2, axis=-1)]
            else:
                better = m > best[0]
                best[1] = mx.where(better, arg, best[1])
                best[0] = mx.maximum(m, best[0])
                best[2] = mx.sort(mx.concatenate([best[2], top2], axis=-1), axis=-1)[:, -2:]
            mx.eval(best)
        return [int(x) for x in best[1].tolist()], [float(x) for x in (best[2][:, -1] - best[2][:, -2]).tolist()]

    for s in range(0, start, 512):
        run(seq[s:min(s + 512, start)], None)
    return run(seq[start:], 0)


def oracle(model_dir):
    import mlx.core as mx
    from mlx_lm import load
    mx.set_cache_limit(1 << 30)
    data, wl_sha = contract.workload()
    orig = json.loads(ORIGINALS.read_text())
    if orig["workload_sha256"] != wl_sha:
        raise ValueError("originals were made from another workload")
    by_id = {r["id"]: r for r in orig["cases"]}
    model, _ = load(str(model_dir))
    rows = []
    for c in data["cases"]:
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        answer = by_id[c["id"]]["token_ids"]
        argmax, margin = fp32_rows(model, c["prompt_token_ids"], answer)
        rows.append({"id": c["id"], "language": c["language"], "trajectory": answer, "fp32_argmax": argmax,
                     "fp32_margin": [round(m, 4) for m in margin],
                     "trajectory_agreement": sum(a == b for a, b in zip(argmax, answer)) / len(answer),
                     "seconds": round(time.perf_counter() - t0, 1), "peak_gb": round(mx.get_peak_memory() / 1e9, 2)})
        print(json.dumps({k: v for k, v in rows[-1].items() if k not in ("trajectory", "fp32_argmax", "fp32_margin")}), flush=True)
    write(ORACLE, {"schema": "enginetailor.qwen35_dlite.oracle.v1",
                   "arm": "same BF16 weights, FP32 activations and logits, teacher-forced on the originals",
                   "workload_sha256": wl_sha, "originals_sha256": contract.sha256(ORIGINALS),
                   "environment": env_record(), "cases": rows})


def calibrate(model_dir, draft_dir):
    """Stock BF16 single-row and the engine's 8-row verification path against the FP32 oracle."""
    import mlx.core as mx
    from mlx_lm import load
    from . import gate
    from .engine import Engine
    data, wl_sha = contract.workload()
    ora = json.loads(ORACLE.read_text())
    cases = {c["id"]: c for c in data["cases"]}
    model, _ = load(str(model_dir))
    single = {}
    for row in ora["cases"]:
        cache = model.make_cache()
        c = cases[row["id"]]
        ids = mx.array(c["prompt_token_ids"], dtype=mx.int32)
        for s in range(0, ids.size - 1, 512):
            model(ids[s:min(s + 512, ids.size - 1)][None], cache=cache)
            mx.eval([x for k in cache for x in k.state if isinstance(x, mx.array)])
        preds, tok = [], ids[-1:]
        for nxt in row["trajectory"]:
            logits = model(tok[None], cache=cache)
            preds.append(int(mx.argmax(logits[0, -1]).item()))
            tok = mx.array([nxt], dtype=mx.int32)
        single[row["id"]] = preds
    del model
    mx.clear_cache()
    engine = Engine(model_dir, draft_dir)
    verify = gate.teacher_forced(engine, data["cases"], ora["cases"])
    result = {"schema": "enginetailor.qwen35_dlite.calibration.v1", "workload_sha256": wl_sha,
              "oracle_sha256": contract.sha256(ORACLE), "environment": env_record(),
              "stock_single_row": gate.score(ora["cases"], single),
              "engine_8_row_verify": gate.score(ora["cases"], verify),
              "corrupted_control": gate.score(ora["cases"], {k: [(t + 1) % contract.VOCAB for t in v] for k, v in verify.items()})}
    for key in ("stock_single_row", "engine_8_row_verify", "corrupted_control"):
        r = result[key]
        print(key, r["passed"], round(r["agreement"], 5), {k: round(v["agreement"], 5) for k, v in r["languages"].items()},
              "confident", round(r["confident_agreement"], 5), flush=True)
    write(CALIBRATION, result)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("workload", "originals", "oracle", "calibrate"))
    ap.add_argument("--short", type=Path)
    ap.add_argument("--prepared", type=Path)
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--draft", type=Path)
    a = ap.parse_args()
    if a.action == "workload":
        build_workload(a.short, a.prepared, a.tokenizer)
    elif a.action == "originals":
        originals(a.model)
    elif a.action == "oracle":
        oracle(a.model)
    else:
        calibrate(a.model, a.draft)


if __name__ == "__main__":
    main()
