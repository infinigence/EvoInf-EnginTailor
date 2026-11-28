# SPDX-License-Identifier: Apache-2.0
"""Layer B semantic check for the in-tree Inkling-2 engine (no server).

The probes, their insertion rule, the answer matcher, the three conditions and
the verdict are imported from ``semantic.py`` unchanged; only the question is
answered by the in-process engine instead of an oMLX server:

* ``faithful``   -- needle present, full window: must answer;
* ``no-needle``  -- needle removed: must not answer;
* ``local-only`` -- only the last ``LOCAL_TOKENS`` tokens: deep probes must fail.

Answers stop at the model's end-of-sampling token (``eos_token_id``) or after
``semantic.MAX_ANSWER_TOKENS``, greedy, thinking budget 0, fresh cache.

    python -m enginetailor.models.inkling2.native_semantic --model-dir <ckpt> --out <semantic.json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time


def answer(model, tokenizer, eos: int, messages: list[dict], max_tokens: int) -> dict:
    import mlx.core as mx

    from . import native

    ids = native.prompt_ids(tokenizer, messages)
    cache = model.make_cache()
    prompt = mx.array([ids])
    start = time.perf_counter()
    for i in range(0, prompt.shape[1] - 1, 2048):
        model(prompt[:, i: min(i + 2048, prompt.shape[1] - 1)], cache=cache)
        mx.eval([c.state for c in cache])
    logits = model(prompt[:, -1:], cache=cache)
    forced = native.forced_prefix(tokenizer)
    out: list[int] = []
    ttft = None
    while len(out) < len(forced) + max_tokens:
        token = forced[len(out)] if len(out) < len(forced) else int(mx.argmax(logits[0, -1]).item())
        if ttft is None:
            ttft = time.perf_counter() - start
        if len(out) >= len(forced) and token == eos:
            break
        out.append(token)
        logits = model(mx.array([[token]]), cache=cache)
        mx.eval(logits)
    mx.clear_cache()
    return {"text": tokenizer.decode(out[len(forced):]), "prompt_tokens": len(ids), "ttft_s": ttft}


def local_tail(tokenizer, text: str, local_tokens: int) -> str:
    """The shortest suffix of ``text`` whose user turn tokenizes to >= ``local_tokens``."""
    from . import native

    def count(passage: str) -> int:
        return len(native.prompt_ids(tokenizer, [{"role": "user", "content": passage}]))
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(text[mid:]) >= local_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[lo:]


def main(argv: list[str] | None = None) -> int:
    from . import native, semantic

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", help="window ids to run (default all)")
    a = ap.parse_args(argv)
    model, tokenizer, config = native.load(a.model_dir)
    eos = int(config.get("eos_token_id"))
    windows = {p["id"]: p["text"] for p in json.loads(semantic.PROMPTS.read_text())["prompts"]}
    rows, started = [], time.monotonic()
    for window, depth, sentence, question, answers in semantic.PROBES:
        if a.only and window not in a.only:
            continue
        base = windows[window]
        with_needle, _ = semantic.insert(base, depth, sentence)
        tail = local_tail(tokenizer, with_needle, semantic.LOCAL_TOKENS)
        row = {"window": window, "depth": depth, "question": question, "answers": list(answers),
               "needle_in_local_tail": sentence in tail}
        for condition, passage in (("faithful", with_needle), ("no-needle", base), ("local-only", tail)):
            messages = [{"role": "system", "content": semantic.SYSTEM},
                        {"role": "user", "content": semantic.QUESTION_PREFIX + passage + "\n\nQuestion: " + question}]
            reply = answer(model, tokenizer, eos, messages, semantic.MAX_ANSWER_TOKENS)
            reply["answered"] = semantic.answered(str(reply["text"]), answers)
            row[condition] = reply
            print(f"{window} d={depth} {condition:10s} answered={reply['answered']!s:5s} "
                  f"{str(reply['text'])[:60]!r}", flush=True)
        rows.append(row)
    faithful = sum(r["faithful"]["answered"] for r in rows)
    leaked = sum(r["no-needle"]["answered"] for r in rows)
    deep = [r for r in rows if not r["needle_in_local_tail"]]
    local_hits = sum(r["local-only"]["answered"] for r in deep)
    passed = faithful == len(rows) and leaked == 0 and local_hits == 0 and len(deep) > 0
    summary = {"probes": len(rows), "faithful_answered": faithful, "no_needle_answered": leaked,
               "deep_probes": len(deep), "local_only_answered_deep": local_hits,
               "elapsed_seconds": round(time.monotonic() - started, 1)}
    a.out.write_text(json.dumps({"schema": "enginetailor.inkling2-semantic.v1", "engine": "enginetailor-native",
                                 "model_dir": a.model_dir, "summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary))
    print(f"SEMANTIC {'PASS' if passed else 'FAIL'}: faithful {faithful}/{len(rows)}, "
          f"no-needle leaks {leaked}, local-only hits on deep probes {local_hits}/{len(deep)}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
