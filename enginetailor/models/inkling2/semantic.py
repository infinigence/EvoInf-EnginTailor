"""Layer B: long-context semantic retrieval on the formal E2E windows.

The gate (layer A) judges per-step decisions over 128 tokens; it cannot see a
runtime whose full-attention layers lose distant context, because 20 of the 24
layers are SWA-1024 and the local layers alone still write fluent English.
This check asks questions whose answers sit at chosen depths of the formal
Wealth of Nations windows (1k / 10k / 100k tokens).

The answers are *synthetic*: one sentence in the book's register is inserted
at a paragraph boundary per depth, with a fictional name or number.  The book
itself is surely in the model's training data; a fictional fact cannot be
recalled from memory, only read from the prompt.

Every run scores three conditions on the same server:

* ``faithful``   -- needle present, full window.            Must answer.
* ``no-needle``  -- needle removed.                         Must NOT answer
  (proves the answer comes from the prompt, not from the question).
* ``local-only`` -- needle present, but only the last 1024 tokens of the
  window before the question.  Simulates a runtime that sees only the SWA
  window; needles deeper than that must fail.  This is the negative control
  for the failure mode garble checks miss.

Verdict: SEMANTIC PASS iff faithful answers every probe, no-needle answers
none, and local-only misses every probe placed outside the last 1024 tokens.

Run from the worktree root with the lane venv and the credentials env sourced:
  python -m enginetailor.models.inkling2.semantic --out runs/e2e/semantic-<label>.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from enginetailor.models.inkling2 import contracts
from enginetailor.models.inkling2.runner import Message, Server

PROMPTS = Path(__file__).resolve().parent / "testdata" / "inkling2-e2e-prompts.json"
SYSTEM = "You answer questions about a document. Reply with the answer only."
QUESTION_PREFIX = ("Read the following passage from The Wealth of Nations. "
                   "It may contain details you have not seen before.\n\n")
MAX_ANSWER_TOKENS = 128
LOCAL_TOKENS = 1024

# (window, depth fraction, inserted sentence, question, accepted answers)
PROBES = [
    ("e1k", 0.5,
     "A pin-maker of Leith, one Andrew Callender, was reported by his neighbours to "
     "finish 3,170 pins in a single day without any assistance.",
     "According to the passage, how many pins did Andrew Callender finish in a single day?",
     ("3,170", "3170")),
    ("e10k", 0.1,
     "The clerk of the customs at Port Glasgow recorded that the brig Margaret Lindsay "
     "landed 417 hogsheads of tobacco in a single season.",
     "According to the passage, how many hogsheads of tobacco did the brig Margaret Lindsay land?",
     ("417",)),
    ("e10k", 0.5,
     "In the parish of Dunbarney the annual wages of a ploughman were fixed by custom "
     "at 23 shillings above those of a common thresher.",
     "According to the passage, by how many shillings did a ploughman's wages in "
     "Dunbarney exceed a common thresher's?",
     ("23",)),
    ("e10k", 0.9,
     "A carrier named Robert Wishart was said to have conveyed goods between Perth "
     "and Stirling for nineteen years without the loss of a single parcel.",
     "According to the passage, what was the name of the carrier who conveyed goods "
     "between Perth and Stirling?",
     ("Wishart",)),
    ("e100k", 0.1,
     "A merchant of Montrose, Mr. Alexander Ogilvy, is said to have kept his "
     "warehouse rent at 64 pounds a year through three successive leases.",
     "According to the passage, at how many pounds a year did Alexander Ogilvy keep "
     "his warehouse rent?",
     ("64",)),
    ("e100k", 0.5,
     "The weavers of Dunfermline once petitioned the magistrates to fix the price of "
     "a web of damask at 38 shillings, which the magistrates refused.",
     "According to the passage, at how many shillings did the weavers of Dunfermline "
     "ask to fix the price of a web of damask?",
     ("38",)),
    ("e100k", 0.9,
     "A corn-factor of Haddington, named James Tweedie, is said to have refused all "
     "sales of meal during the dearth of that year.",
     "According to the passage, what was the name of the corn-factor of Haddington?",
     ("Tweedie",)),
]


def insert(text: str, depth: float, sentence: str) -> tuple[str, int]:
    """Insert one paragraph at the paragraph boundary nearest ``depth``."""
    target = int(len(text) * depth)
    after = text.find("\n\n", target)
    before = text.rfind("\n\n", 0, target)
    candidates = [i for i in (before, after) if i > 0]
    at = min(candidates, key=lambda i: abs(i - target)) if candidates else target
    return text[:at] + "\n\n      " + sentence + text[at:], at


def answered(text: str, answers: tuple[str, ...]) -> bool:
    normalized = re.sub(r"\s+", " ", text)
    return any(re.search(r"(?<![\w,])" + re.escape(a) + r"(?![\w])", normalized) for a in answers)


def local_tail(server: Server, model_id: str, text: str) -> str:
    """The shortest suffix of ``text`` whose user turn tokenizes to >= LOCAL_TOKENS."""
    def count(passage: str) -> int:
        return len(server.tokenize_chat(model_id, [Message("user", passage)]))
    lo, hi = 0, len(text)
    while lo < hi:  # largest start with count(text[start:]) >= LOCAL_TOKENS
        mid = (lo + hi + 1) // 2
        if count(text[mid:]) >= LOCAL_TOKENS:
            lo = mid
        else:
            hi = mid - 1
    return text[lo:]


def ask(server: Server, model_id: str, passage: str, question: str) -> dict[str, object]:
    messages = [Message("system", SYSTEM),
                Message("user", QUESTION_PREFIX + passage + "\n\nQuestion: " + question)]
    result = server.chat(model_id, messages, max_tokens=MAX_ANSWER_TOKENS, temperature=0.0,
                         top_p=1.0, seed=contracts.SEED, ignore_eos=False,
                         thinking_budget=0, logprobs=False)
    if result.cached_tokens:
        raise RuntimeError("semantic probe reused cached prompt tokens")
    return {"text": result.text, "prompt_tokens": result.prompt_tokens,
            "ttft_s": result.server_ttft_seconds}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", help="window ids to run (default all)")
    parser.add_argument("--model", help="served model id (default: the original arm)")
    args = parser.parse_args()
    runtime = contracts.runtime_from_env()
    server = Server(runtime, api_key=contracts.read_omlx_api_key())
    model_id = args.model or contracts.CHECKPOINTS["original"].model_id
    windows = {p["id"]: p["text"] for p in json.loads(PROMPTS.read_text())["prompts"]}
    rows, started = [], time.monotonic()
    for window, depth, sentence, question, answers in PROBES:
        if args.only and window not in args.only:
            continue
        base = windows[window]
        with_needle, at = insert(base, depth, sentence)
        tail = local_tail(server, model_id, with_needle)
        needle_in_tail = sentence in tail
        row = {"window": window, "depth": depth, "question": question, "answers": list(answers),
               "needle_in_local_tail": needle_in_tail}
        for condition, passage in (("faithful", with_needle), ("no-needle", base),
                                   ("local-only", tail)):
            reply = ask(server, model_id, passage, question)
            reply["answered"] = answered(str(reply["text"]), answers)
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
    args.out.write_text(json.dumps({"schema": "enginetailor.inkling2-semantic.v1",
                                    "model_id": model_id, "base_url": runtime.base_url,
                                    "summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary))
    print(f"SEMANTIC {'PASS' if passed else 'FAIL'}: faithful {faithful}/{len(rows)}, "
          f"no-needle leaks {leaked}, local-only hits on deep probes {local_hits}/{len(deep)}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
