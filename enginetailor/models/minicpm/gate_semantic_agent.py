"""Trusted correctness layer for the MiniCPM5-2B M4 agent target.

The registered stability layer (`gate.py`) measures top-1 token agreement under
teacher forcing. That is trajectory identity against a frozen reference, and on
this corpus it came out inverted against meaning: the arm that passed carried
the only rubric violation, and the arm that failed had zero factual errors.
This layer is the other half of the owner's 2026-11-03 amendment. Both layers
hold a veto; neither alone qualifies a candidate.

It adds nothing new to the house protocol. `orchestrate.semantic_compare`
already collects paired public/candidate free-running answers, pins the
snapshot and both commits, and validates a per-case review that accepts
equivalent wording, rejects a lost required answer, and treats an error already
present in the frozen original as not a regression. This adapter binds that
protocol to this experiment's corpus and adds one machine rejection the
protocol only recorded as a diagnostic.

**Why unreadable output must fail before a human reads it.** The protocol logs
`replacement_characters` and `unexpected_controls` per answer and leaves the
verdict to a reviewer. probe-7 produced exactly the output that motivates
closing that: the real int8 ANE wavefront answered a JSON extraction task with
`30)040p"asspress(vP"", ( only` and a Chinese summarization task with 88 tokens
of mixed-script fragments carrying U+FFFD and bidi override controls. A
reviewer would have rejected both, but a layer that needs a human to notice
that text is not language is not a gate. `check_readable` rejects what is
mechanically decidable, and every rejection quotes the offending answer so the
verdict is checkable.

**What this layer deliberately does not try to decide.** A first draft of this
check also scored the share of letters-or-digits, on the theory that collapsed
output is mostly punctuation. Measured against probe-7's receipts that
statistic is worse than useless: the English collapse scores 0.64 while
baseline's correct JSON answer scores 0.62 and a correct Chinese table answer
scores 0.35, so a floor that rejects the collapse rejects two good answers
first. It was removed rather than tuned. Mojibake is decidable from character
classes; "this is fluent but wrong" is not, and that one stays the reviewer's
call under the protocol's own policy.
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from orchestrate import semantic_compare as semantic  # noqa: E402

from .contract import SUITE_PATH  # noqa: E402

# An answer with any replacement character or any bidi/format control has
# already lost its text; one is not a style choice. These two fire on 1 of the
# 48 answers probe-7 collected, and that one is the Chinese collapse.
BIDI_CONTROLS = frozenset("‪‫‬‭‮⁦⁧⁨⁩")


def unreadable(text):
    """Reasons this answer is not language, or an empty list.

    Returned as reasons rather than a boolean so a rejection can say which
    check fired and the receipt can carry it.
    """
    reasons = []
    if "�" in text:
        reasons.append(f"{text.count(chr(0xfffd))} replacement characters")
    controls = [c for c in text if unicodedata.category(c) == "Cc" and c not in "\n\r\t"]
    if controls:
        reasons.append(f"{len(controls)} unexpected control characters")
    bidi = [c for c in text if c in BIDI_CONTROLS]
    if bidi:
        reasons.append(f"{len(bidi)} bidi override controls")
    return reasons


def check_readable(answers):
    """Reject any collapsed answer, quoting it. Runs on the candidate only:
    the public arm is the rollback path, and if it is unreadable the apparatus
    is broken rather than the candidate, which is a different error."""
    failures = []
    for row in answers:
        reasons = unreadable(row["text"])
        if reasons:
            failures.append({"id": row["id"], "reasons": reasons,
                             "excerpt": row["text"][:200]})
    if failures:
        for item in failures:
            print(f"UNREADABLE {item['id']}: {'; '.join(item['reasons'])}\n"
                  f"  {item['excerpt']!r}", flush=True)
        raise ValueError(
            "candidate produced unreadable output on: "
            + ", ".join(item["id"] for item in failures))
    return failures


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # This target's corpus is not optional and not selectable: the stability
    # layer scores the same suite, and two layers reading different corpora
    # would not be two views of one candidate.
    if "--suite" in argv:
        raise ValueError("this experiment's suite is fixed by its contract")
    semantic.SCRIPT = Path(__file__).resolve()
    argv = [*argv, "--runtime", "minicpm-mlx", "--suite", str(SUITE_PATH)]
    code = semantic.main(argv)
    if "--check-review" in argv and code == 0:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--output", type=Path, required=True)
        args, _ = parser.parse_known_args(argv)
        result = json.loads((args.output / "candidate.json").read_text())
        check_readable(result["answers"])
        print("SEMANTIC PASS", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
