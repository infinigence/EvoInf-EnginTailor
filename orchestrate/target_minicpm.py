"""Delivery adapter for the fixed MiniCPM5 BF16 M4 text target.

The target entry owns the device lease. Gate and benchmark implementation bytes
are unchanged; their immutable original trajectory JSON is supplied separately
through ENGINETAILOR_MINICPM_REFERENCE_CORPUS, checked against the trusted digest.
No reference corpus or source from the full research checkout is imported.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

GENERATION = {"sampling": "greedy", "thinking": False, "max_new_tokens": 256,
              "max_context": 4096, "stop": "checkpoint EOS or token budget"}
SYSTEM = ("You are a local assistant. Follow the requested output format. Be concise. "
          "Do not execute tools yourself. Answer directly without reasoning commentary.")


def validate_spec(spec):
    from enginetailor.models.minicpm.contract import MODEL, REVISION
    delivery = spec["delivery"]
    if (spec.get("family") != "minicpm" or spec.get("precision") != "bf16"
            or spec.get("model_revision") != REVISION
            or spec.get("selected_variant") != "candidate"
            or delivery["checkpoint"].get("repo_id") != MODEL
            or delivery.get("generation") != GENERATION
            or delivery.get("python") != "3.14"
            or delivery.get("hardware") != {"device_name": "Apple M4", "memory_bytes": 17179869184}
            or spec.get("scope", {}).get("batch") != 1
            or spec.get("scope", {}).get("max_context") != 4096):
        raise ValueError("delivery is outside the fixed MiniCPM5 M4 BF16 agent target")


def load():
    from enginetailor.models.minicpm.contract import snapshot_identity
    spec_path = Path(os.environ["ENGINETAILOR_TARGET_SPEC"]).resolve()
    spec = json.loads(spec_path.read_text())
    validate_spec(spec)
    raw = os.environ.get("ENGINETAILOR_MODEL_DIR")
    if not raw:
        raise ValueError("supply the complete pinned local checkpoint")
    snapshot = Path(raw).expanduser().resolve()
    identity = snapshot_identity(snapshot)
    if identity["manifest_sha256"] != spec["delivery"]["checkpoint"]["manifest_sha256"]:
        raise ValueError("checkpoint contents differ from the qualified target")
    return spec, snapshot, identity, spec_path.parent


def check(spec, identity, root):
    import mlx.core as mx
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise ValueError("this delivery requires macOS arm64")
    observed = mx.device_info()
    hardware = {"device_name": observed["device_name"], "memory_bytes": observed["memory_size"]}
    if hardware != spec["delivery"]["hardware"]:
        raise ValueError(f"hardware differs from the qualified target: {hardware}")
    version = sys.version.split()[0]
    if not version.startswith(spec["delivery"]["python"] + "."):
        raise ValueError("Python version differs from target")
    for raw in (root / spec["delivery"]["requirements"]).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.count("==") != 1:
            raise ValueError("dependency lock requires exact package==version records")
        name, expected = line.split("==")
        if importlib.metadata.version(name) != expected:
            raise ValueError(f"dependency differs from lock: {name}")
    return {"status": "PASS", "hardware": hardware, "snapshot_sha256": identity["manifest_sha256"],
            "selected_variant": spec["selected_variant"], "python": version}


def external_corpus(environ=None):
    """Choose raw validation data only; source and trusted digest cannot change."""
    from enginetailor.models.minicpm.contract import REFERENCE_SHA256, sha256_file
    environ = os.environ if environ is None else environ
    raw = environ.get("ENGINETAILOR_MINICPM_REFERENCE_CORPUS")
    if not raw:
        raise ValueError("gate/bench require ENGINETAILOR_MINICPM_REFERENCE_CORPUS pointing "
                         "to this experiment's frozen external oracle.json")
    path = Path(raw).expanduser().resolve()
    if not path.is_file() or sha256_file(path) != REFERENCE_SHA256:
        raise ValueError("external validation corpus differs from the frozen trusted digest")
    return path


def validate_questions(path):
    from enginetailor.models.minicpm.contract import read_suite
    # The supported real-question mode is the original sixteen-case bilingual
    # workload; arbitrary suite cardinalities/settings are intentionally refused.
    suite = read_suite(path)
    if suite["generation"] != GENERATION:
        raise ValueError("question suite generation differs from the qualified target")
    return suite


def infer(spec, snapshot, identity, suite):
    from enginetailor.models.minicpm.contract import fixed_inputs, load_tokenizer
    from enginetailor.models.minicpm.engine import Engine
    tokenizer = load_tokenizer(snapshot)
    inputs = fixed_inputs(suite, snapshot, tokenizer=tokenizer)
    if inputs["generation"] != spec["delivery"]["generation"]:
        raise ValueError("inference generation differs from target")
    eos = set(inputs["eos_token_ids"])
    engine = Engine(snapshot, variant=spec["selected_variant"])
    try:
        if set(engine.weight_dtypes) != {"bfloat16"}:
            raise ValueError("qualified BF16 weights are required")
        answers = []
        for case in inputs["cases"]:
            session = engine.new_session()
            tokens = [session.prefill_top1(case["prompt_token_ids"])]
            while tokens[-1] not in eos and len(tokens) < GENERATION["max_new_tokens"]:
                tokens.append(session.decode_top1(tokens[-1]))
            engine.synchronize()
            # Native XML delimiters and EOS are special tokens; stripping them
            # would make the real tool-structure comparison lose information.
            raw_text = tokenizer.decode(tokens, skip_special_tokens=False)
            answers.append({"id": case["id"], "prompt_token_ids": case["prompt_token_ids"],
                            "token_ids": tokens, "text": raw_text, "raw_text": raw_text,
                            "finish_reason": "eos" if tokens[-1] in eos else "length"})
            del session
        return {"selected_variant": spec["selected_variant"], "snapshot_sha256": identity["manifest_sha256"],
                "generation": inputs["generation"], "answers": answers}
    finally:
        engine.close()


def validation_action(action, snapshot, *, variant, repeats=5):
    """Execute the unchanged judge, configuring only its verified data location."""
    path = external_corpus()
    if action == "bench":
        from enginetailor.models.minicpm import bench as module
    else:
        from enginetailor.models.minicpm import gate as module
    previous = module.REFERENCE_PATH
    module.REFERENCE_PATH = path
    try:
        if action == "bench":
            module.run(snapshot, variant=variant, repeats=repeats)
            return 0
        _, code = module.run(snapshot, variant=variant, corrupt=action == "control")
        return code
    finally:
        module.REFERENCE_PATH = previous


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "infer", "gate", "control", "bench"))
    parser.add_argument("--candidate-variant", choices=("candidate",), default="candidate")
    parser.add_argument("--repeats", type=int, default=5)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--prompt")
    inputs.add_argument("--questions", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.action != "infer" and (args.prompt or args.questions or args.output):
        parser.error("prompt/questions/output are only valid for infer")
    if args.action == "infer" and not (args.prompt or args.questions):
        parser.error("infer requires a prompt or the declared real-question suite")
    if args.action != "bench" and args.repeats != 5:
        parser.error("repeats is only valid for bench")
    if args.repeats < 1:
        parser.error("repeats must be positive")
    spec, snapshot, identity, root = load()
    report = check(spec, identity, root)
    if args.action == "check":
        print("CHECK_JSON " + json.dumps(report, sort_keys=True))
        return 0
    if args.action in {"gate", "control", "bench"}:
        return validation_action(args.action, snapshot, variant=spec["selected_variant"], repeats=args.repeats)
    if args.questions:
        suite = validate_questions(args.questions)
    else:
        suite = {"generation": GENERATION, "cases": [{"id": "question", "messages": [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": args.prompt}]}]}
    result = infer(spec, snapshot, identity, suite)
    if args.output:
        destination = args.output.expanduser().resolve()
        if destination.is_relative_to(root):
            raise ValueError("write answers outside the immutable source")
        with destination.open("x") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    for answer in result["answers"]:
        print(answer["text"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f"MiniCPM delivery: {exc}", file=sys.stderr)
        raise SystemExit(1)
