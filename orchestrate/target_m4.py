"""Delivery adapter for the qualified MLX text path; no runtime modification."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys


def load():
    spec = json.loads(Path(os.environ["ENGINETAILOR_TARGET_SPEC"]).read_text())
    delivery = spec["delivery"]
    generation = delivery["generation"]
    if (spec["precision"] != "bf16" or generation.get("sampling") != "greedy"
            or generation.get("thinking") is not False
            or generation.get("stop") != "checkpoint EOS or token budget"
            or generation["max_context"] != spec["scope"]["max_context"]):
        raise ValueError("MLX delivery adapter requires the qualified BF16 greedy non-thinking contract")
    from enginetailor.models.mlx.m4.support import resolve_snapshot
    snapshot = resolve_snapshot(delivery["checkpoint"]["repo_id"], spec["model_revision"])
    if snapshot.manifest_sha256 != delivery["checkpoint"]["manifest_sha256"]:
        raise ValueError("checkpoint contents differ from the qualified target")
    return spec, snapshot


def check(spec, snapshot):
    import mlx.core as mx
    d = spec["delivery"]
    hardware = mx.device_info()
    if {"device_name": hardware["device_name"], "memory_bytes": hardware["memory_size"]} != d["hardware"]:
        raise ValueError(f"hardware differs from qualified target: {hardware}")
    version = sys.version.split()[0]
    if version != d["python"] and not version.startswith(d["python"] + "."):
        raise ValueError("Python version differs from target")
    root = Path(os.environ["ENGINETAILOR_TARGET_SPEC"]).parent
    for line in (root / d["requirements"]).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, expected = line.strip().split("==", 1)
        if importlib.metadata.version(name) != expected:
            raise ValueError(f"dependency differs from lock: {name}")
    return {"status": "PASS", "hardware": d["hardware"], "snapshot_sha256": snapshot.manifest_sha256,
            "selected_variant": spec["selected_variant"], "python": version}


def infer(spec, snapshot, cases):
    from enginetailor.models.mlx.m4.engine import MlxRunner
    from enginetailor.models.mlx.m4.support import build_no_think_chat_ids, load_tokenizer, greedy_tokens
    tokenizer = load_tokenizer(snapshot)
    generation = spec["delivery"]["generation"]
    eos = json.loads((snapshot.path / "generation_config.json").read_text())["eos_token_id"]
    eos = set(eos if isinstance(eos, list) else [eos])
    runner = MlxRunner(snapshot, variant=spec["selected_variant"])
    try:
        if set(runner.weight_dtypes) != {"bfloat16"}:
            raise ValueError("this delivery adapter requires the qualified BF16 weights")
        answers = []
        for case in cases:
            prompt = build_no_think_chat_ids(tokenizer, case["question"])
            if len(prompt) + generation["max_new_tokens"] > generation["max_context"]:
                raise ValueError("question exceeds target context budget")
            tokens = greedy_tokens(runner.new_session, prompt, generation["max_new_tokens"], eos)
            answers.append({"id": case["id"], "prompt_token_ids": prompt, "token_ids": tokens,
                            "text": tokenizer.decode(tokens, skip_special_tokens=True),
                            "raw_text": tokenizer.decode(tokens, skip_special_tokens=False),
                            "finish_reason": "eos" if tokens and tokens[-1] in eos else "length"})
        return {"selected_variant": spec["selected_variant"], "snapshot_sha256": snapshot.manifest_sha256,
                "generation": generation, "answers": answers}
    finally:
        runner.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "infer"))
    parser.add_argument("--prompt")
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    spec, snapshot = load()
    report = check(spec, snapshot)
    if args.action == "check":
        print("CHECK_JSON " + json.dumps(report, sort_keys=True))
        return
    if args.questions:
        suite = json.loads(args.questions.read_text())
        for key in ("max_new_tokens", "max_context"):
            if suite[key] != spec["delivery"]["generation"][key]:
                raise ValueError("question suite generation differs from target")
        cases = suite["cases"]
    else:
        if not args.prompt:
            parser.error("infer requires a question")
        cases = [{"id": "question", "question": args.prompt}]
    result = infer(spec, snapshot, cases)
    if args.output:
        with args.output.open("x") as out:
            json.dump(result, out, ensure_ascii=False, indent=2)
            out.write("\n")
    for answer in result["answers"]:
        print(answer["text"])


if __name__ == "__main__":
    main()
