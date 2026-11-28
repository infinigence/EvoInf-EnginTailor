# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced acceptance gate for the in-tree Inkling-2 engine (MTP off).

``gate.py`` judges an oMLX server over HTTP and requires the anchor arm's MTP
draft to be on, so it cannot judge an in-process MTP-off engine. This gate
changes only the *producer* of the trajectory; the judgement is the same code
and the same bar:

* the frozen suite (``inkling2-prompts.json``, p1024/p4096/p16384), the same
  chat envelope, thinking budget 0, greedy, ``MAX_TOKENS`` generated tokens;
* the engine generates in-process (two phases, so the engine and the BF16
  reference never share memory): this process writes the pieces and prompt ids,
  frees the model, then calls ``gate.teacher_forced`` -- the pinned
  ``reference_scorer.py`` in its own interpreter, unchanged;
* ``gate.load_oracle`` and ``gate.load_reference`` verify the oracle and the
  reference pin exactly as the HTTP gate does;
* the thresholds are ``contracts.TOP1_FLOOR`` (98 %), ``CONTROL_CEILING`` (50 %)
  and ``CONTROL_CORRUPTION_FRACTION``; ``--negative-control`` corrupts the
  same pieces with ``gate._corrupt``.

It prints exactly one verdict line: ``GATE PASS|FAIL`` or ``CONTROL PASS|FAIL``.

Two interpreters are involved, as in the HTTP lane: the engine runs under the
bundled ``mlx`` interpreter (``native.python_env``), the scorer under the
reference interpreter pinned in ``inkling2-reference.json``.

    # phase 1, engine interpreter: generate the suite
    python -m enginetailor.models.inkling2.native_gate generate --model-dir <ckpt> --out <traj.json>
    # phase 2, lane interpreter: judge it
    python -m enginetailor.models.inkling2.native_gate judge --trajectory <traj.json> [--negative-control]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

SCHEMA = "enginetailor.inkling2-native-trajectory.v1"


def generate(model_dir: str, out: Path) -> int:
    """Phase 1: run the engine on the frozen suite; record pieces, ids and the engine identity."""
    from . import contracts, native

    model, tokenizer, _ = native.load(model_dir)
    records = []
    for prompt, messages in native.suite_messages():
        ids = native.prompt_ids(tokenizer, messages)
        if len(ids) != int(prompt["tokens"]):
            raise SystemExit(f"{prompt['id']}: in-tree tokenizer counts {len(ids)}, frozen {prompt['tokens']}")
        g = native.generate(model, tokenizer, ids, contracts.MAX_TOKENS)
        records.append({"id": str(prompt["id"]), "prompt_ids": ids, "token_ids": g.tokens,
                        "tokens": [tokenizer.decode([t]) for t in g.tokens], "text": g.text,
                        "messages": messages, "ttft_s": g.ttft_s, "tpot_ms": g.tpot_ms})
        print(json.dumps({"id": prompt["id"], "tokens": len(g.tokens), "ttft_s": round(g.ttft_s, 3)}), flush=True)
    sources = sorted(Path(__file__).resolve().parent.rglob("*.py"))
    engine = hashlib.sha256(b"".join(p.read_bytes() for p in sources if "__pycache__" not in p.parts)).hexdigest()
    out.write_text(json.dumps({"schema": SCHEMA, "model_dir": model_dir, "engine_sources_sha256": engine,
                               "max_tokens": contracts.MAX_TOKENS, "records": records}, ensure_ascii=False))
    print(f"wrote {out}")
    return 0


def judge(trajectory: Path, negative_control: bool) -> int:
    """Phase 2: the HTTP gate's own scorer and thresholds over the in-process trajectory."""
    from . import contracts, gate

    data = json.loads(trajectory.read_text())
    if data.get("schema") != SCHEMA:
        raise RuntimeError(f"trajectory schema {data.get('schema')!r} != {SCHEMA!r}")
    expected = {str(p["id"]) for p in contracts.build_prompts()}
    records = data["records"]
    if {r["id"] for r in records} != expected:
        raise RuntimeError(f"trajectory must cover exactly {sorted(expected)}")
    for r in records:
        if len(r["tokens"]) != contracts.MAX_TOKENS:
            raise RuntimeError(f"{r['id']}: {len(r['tokens'])} tokens, not {contracts.MAX_TOKENS}")
    oracle = gate.load_oracle()
    reference = gate.load_reference()

    def item(record: dict, key: str, pieces: list[str]) -> dict:
        return {"id": key, "messages": record["messages"], "server_prompt_ids": record["prompt_ids"],
                "pieces": pieces}

    items = [item(r, r["id"], list(r["tokens"])) for r in records]
    corrupted = []
    if negative_control:
        for r in records:
            key = f"{r['id']}:corrupted"
            corrupted.append(key)
            items.append(item(r, key, gate._corrupt(list(r["tokens"]), contracts.CONTROL_CORRUPTION_FRACTION)))
    scores = gate.teacher_forced(reference, items)
    faithful = gate._summarize(scores, [r["id"] for r in records])
    free_running = gate._agreement_over_suite(oracle, [{"id": r["id"], "tokens": r["tokens"]} for r in records])
    evidence = {"engine": "enginetailor-native (MTP off)", "trajectory": str(trajectory),
                "engine_sources_sha256": data.get("engine_sources_sha256"),
                "oracle_sha256": contracts.ORACLE_SHA256, "reference": reference,
                "scoring": "teacher-forced on the candidate trajectory", "faithful": faithful,
                "free_running_vs_frozen_oracle": free_running}
    if negative_control:
        control = gate._summarize(scores, corrupted)
        gate._dump({**evidence, "mode": "negative-control", "corrupted": control,
                    "control_ceiling_percent": contracts.CONTROL_CEILING})
        if faithful["top1_percent"] < contracts.TOP1_FLOOR:
            print(f"CONTROL FAIL: the faithful run already agreed only {faithful['top1_percent']:.3f}%")
            return 1
        if control["top1_percent"] > contracts.CONTROL_CEILING:
            print(f"CONTROL FAIL: corrupted outputs retained {control['top1_percent']:.3f}% top-1, "
                  f"above the {contracts.CONTROL_CEILING}% ceiling")
            return 1
        print(f"CONTROL PASS: corrupted outputs convicted at {control['top1_percent']:.3f}% top-1 "
              f"(ceiling {contracts.CONTROL_CEILING}%), faithful run at {faithful['top1_percent']:.3f}%")
        return 0
    gate._dump({**evidence, "mode": "faithful", "floor_percent": contracts.TOP1_FLOOR})
    if faithful["top1_percent"] < contracts.TOP1_FLOOR:
        print(f"GATE FAIL: teacher-forced top1={faithful['top1_percent']:.3f}% over "
              f"{faithful['positions']} positions, floor {contracts.TOP1_FLOOR}%")
        return 1
    print(f"GATE PASS: teacher-forced top1={faithful['top1_percent']:.3f}% over {faithful['positions']} "
          f"positions, floor {contracts.TOP1_FLOOR}%, engine=enginetailor-native mtp=off")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="phase", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--model-dir", required=True)
    g.add_argument("--out", type=Path, required=True)
    j = sub.add_parser("judge")
    j.add_argument("--trajectory", type=Path, required=True)
    j.add_argument("--negative-control", action="store_true")
    a = ap.parse_args(argv)
    if a.phase == "generate":
        return generate(a.model_dir, a.out)
    marker = "CONTROL FAIL" if a.negative_control else "GATE FAIL"
    try:
        return judge(a.trajectory, a.negative_control)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"{marker}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
