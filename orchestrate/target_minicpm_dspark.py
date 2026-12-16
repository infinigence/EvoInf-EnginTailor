"""Public official BF16 DSpark modes for the fixed MiniCPM5 M4 target.

The public entry owns the single device lock. All engines and judges import
from this immutable target tree; the experiment oracle stays external.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

from orchestrate import target_minicpm as off


MODES = {"default": "dspark-off", "supported": ["dspark-off", "dspark-on"], "benchmark_scope": "joint"}


def auxiliary_pin():
    from enginetailor.models.minicpm import dspark_contract as c
    return {"repo_id": c.DRAFT_MODEL, "revision": c.DRAFT_REVISION,
            "weights_sha256": c.DRAFT_SHA256, "weights_bytes": c.DRAFT_SIZE,
            "config_sha256": c.DRAFT_CONFIG_SHA256, "precision": "bf16",
            "tensors": 62, "parameters": 323776001, "block_size": c.BLOCK_SIZE,
            "target_layer_ids": c.TAPS, "lookup": False}


def validate_spec(spec):
    off.validate_spec(spec)
    delivery = spec["delivery"]
    if (delivery.get("schema_version") != 2 or delivery.get("modes") != MODES
            or delivery.get("auxiliary_checkpoint") != auxiliary_pin()):
        raise ValueError("delivery is outside reviewed default-OFF official BF16 DSpark support")


def public_mode(spec, environ=None):
    validate_spec(spec)
    env = os.environ if environ is None else environ
    mode = env.get("ENGINETAILOR_TARGET_MODE", spec["delivery"]["modes"]["default"])
    if mode not in MODES["supported"]:
        raise ValueError("unsupported public DSpark mode")
    return mode


def auxiliary_snapshot(spec, *, required, environ=None):
    from enginetailor.models.minicpm.dspark_contract import draft_identity
    validate_spec(spec)
    env = os.environ if environ is None else environ
    raw = env.get("ENGINETAILOR_TARGET_AUXILIARY_DIR")
    if not raw:
        if required:
            raise ValueError("supply --draft-snapshot for the pinned official BF16 drafter")
        return None, None
    path = Path(raw).expanduser().resolve(strict=True)
    return path, draft_identity(path)


def external_corpus(environ=None):
    from enginetailor.models.minicpm.dspark_contract import REFERENCE_SHA256
    from enginetailor.models.minicpm.contract import sha256_file
    env = os.environ if environ is None else environ
    raw = env.get("ENGINETAILOR_MINICPM_REFERENCE_CORPUS")
    if not raw:
        raise ValueError("joint gate/control need the new experiment's external frozen oracle.json")
    path = Path(raw).expanduser().resolve(strict=True)
    if sha256_file(path) != REFERENCE_SHA256:
        raise ValueError("external oracle differs from the new DSpark experiment digest")
    return path


def infer(spec, snapshot, identity, suite, *, mode, draft_snapshot=None, draft_identity=None):
    if mode not in MODES["supported"]:
        raise ValueError("unsupported public DSpark mode")
    if mode == "dspark-off":
        result = off.infer(spec, snapshot, identity, suite)
        return {**result, "mode": mode, "draft": None}
    if draft_snapshot is None or draft_identity is None:
        raise ValueError("official BF16 draft required for ON inference")
    from enginetailor.models.minicpm.contract import fixed_inputs, load_tokenizer
    from enginetailor.models.minicpm.dspark import DSparkEngine
    from enginetailor.models.minicpm.gate_dspark import check_answer
    tokenizer = load_tokenizer(snapshot)
    inputs = fixed_inputs(suite, snapshot, tokenizer=tokenizer)
    if inputs["generation"] != spec["delivery"]["generation"]:
        raise ValueError("inference generation differs from qualified target")
    engine = DSparkEngine(snapshot, draft_snapshot, variant="candidate", block_size=7, lookup=False)
    try:
        if (engine.target_engine.weight_dtypes != {"bfloat16"}
                or engine.draft.weight_dtypes != {"bfloat16"}
                or engine.block_size != 7 or engine.lookup is not False):
            raise ValueError("actual target/draft selection differs from public BF16 contract")
        answers = []
        for case in inputs["cases"]:
            generated = engine.generate(case["prompt_token_ids"], max_new_tokens=256,
                                        eos_token_ids=inputs["eos_token_ids"])
            tokens = generated["token_ids"]
            check_answer(tokens, inputs["eos_token_ids"], 256)
            reason = "eos" if tokens[-1] in inputs["eos_token_ids"] else "length"
            if generated.get("finish_reason") != reason or (reason == "length" and len(tokens) != 256):
                raise ValueError("public ON answer stopped outside the declared policy")
            stats = generated["stats"]
            if any(type(stats.get(key)) is not int or stats[key] < 0 for key in
                   ("proposal_calls", "proposed_tokens", "verify_calls", "accepted_proposals", "fallback_calls")):
                raise ValueError("actual ON participation counters are required")
            if (stats["proposed_tokens"] != 7 * stats["proposal_calls"]
                    or (len(tokens) > 1 and (not stats["proposal_calls"] or not stats["verify_calls"]))):
                raise ValueError("public ON inference did not execute seven-proposal drafting")
            engine.target_engine.synchronize()
            raw = tokenizer.decode(tokens, skip_special_tokens=False)
            answers.append({"id": case["id"], "prompt_token_ids": case["prompt_token_ids"],
                            "token_ids": tokens, "text": raw, "raw_text": raw,
                            "finish_reason": reason, "stats": stats})
        peak = engine.target_engine.mx.get_peak_memory()
        if peak > 17179869184:
            raise ValueError("public ON inference exceeds16GiB")
        return {"selected_variant": "candidate", "mode": mode, "draft": draft_identity,
                "snapshot_sha256": identity["manifest_sha256"], "generation": inputs["generation"],
                "peak_memory_bytes": peak, "answers": answers}
    finally:
        engine.close()


def validation_action(action, snapshot, draft_snapshot, *, root, mode="dspark-off", repeats=5):
    if mode not in MODES["supported"]:
        raise ValueError("unsupported public DSpark mode")
    if action == "bench":
        from enginetailor.models.minicpm.bench_dspark import run
        raw = os.environ.get("ENGINETAILOR_TARGET_EVIDENCE_DIR")
        destination = Path(raw).expanduser().resolve() if raw else Path(tempfile.mkdtemp(prefix="enginetailor-dspark-bench-"))
        if destination.is_relative_to(root):
            raise ValueError("benchmark evidence must stay outside immutable target source")
        destination.mkdir(parents=True, exist_ok=True)
        normal = run(snapshot, draft_snapshot, destination / "normal-eos", runtime_worktree=root, repeats=repeats)
        fixed = run(snapshot, draft_snapshot, destination / "fixed64", runtime_worktree=root, repeats=repeats, fixed64=True)
        from enginetailor.models.minicpm.contract import sha256_file
        records = []
        for protocol, study in (("normal-eos", normal), ("fixed64", fixed)):
            for arm in study["arms"]:
                measured = [row for row in study["rows"] if row["repeat"] == arm["repeat"] and row["mode"] == arm["mode"]]
                for row in [*arm["warmup"], *measured]:
                    mode = "dspark-" + row["mode"]
                    key = f"{protocol}/{mode}/{row['repeat']}/{'warmup' if row['warmup'] else 'measured'}/{row['id']}"
                    records.append({**row, "record_id": key, "case_id": row["id"], "protocol": protocol, "mode": mode})
        record_path = destination / "review-records.json"
        payload = {"target_commit": normal["source_commit"], "modes": MODES["supported"], "records": records,
                   "source_artifacts": [{"path": f"{protocol}/comparison.json",
                       "sha256": sha256_file(destination / protocol / "comparison.json")}
                       for protocol in ("normal-eos", "fixed64")]}
        with record_path.open("x") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print("MODE_BENCHMARK_JSON " + json.dumps({"status": "PASS", "modes": MODES["supported"],
              "normal_eos": normal["summary"], "fixed64": fixed["summary"],
              "review_artifact": {"path": record_path.name, "sha256": sha256_file(record_path)},
              "scope": "both full16x5 OFF/ON comparisons, all arm warmups retained; no speed admission"}, sort_keys=True))
        return 0
    from enginetailor.models.minicpm import gate_dspark_final
    reference = external_corpus()
    if mode == "dspark-off":
        _, code = gate_dspark_final.run_untapped(snapshot, runtime_worktree=root,
            corrupt=action == "control", reference_path=reference)
    else:
        _, code = gate_dspark_final.run(snapshot, draft_snapshot, runtime_worktree=root,
            corrupt=action == "control", reference_path=reference)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "infer", "gate", "control", "bench"))
    parser.add_argument("--candidate-variant", choices=("candidate",), default="candidate")
    parser.add_argument("--repeats", type=int, default=5)
    questions = parser.add_mutually_exclusive_group()
    questions.add_argument("--prompt")
    questions.add_argument("--questions", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.action != "infer" and (args.prompt or args.questions or args.output):
        parser.error("prompt/questions/output are only valid for infer")
    if args.action == "infer" and not (args.prompt or args.questions):
        parser.error("infer requires a prompt or the declared real-question suite")
    if args.repeats != 5:
        parser.error("the complete five-repeat benchmark protocol is fixed")
    spec, snapshot, identity, root = off.load()
    mode = public_mode(spec)
    draft, draft_record = auxiliary_snapshot(spec, required=(mode == "dspark-on" or args.action in {"gate", "control", "bench"}))
    report = {**off.check(spec, identity, root), "mode": mode, "draft": draft_record}
    if args.action == "check":
        print("CHECK_JSON " + json.dumps(report, sort_keys=True))
        return 0
    if args.action in {"gate", "control", "bench"}:
        return validation_action(args.action, snapshot, draft, root=root, mode=mode, repeats=args.repeats)
    suite = off.validate_questions(args.questions) if args.questions else {
        "generation": off.GENERATION, "cases": [{"id": "question", "messages": [
            {"role": "system", "content": off.SYSTEM}, {"role": "user", "content": args.prompt}]}]}
    result = infer(spec, snapshot, identity, suite, mode=mode, draft_snapshot=draft, draft_identity=draft_record)
    if args.output:
        destination = args.output.expanduser().resolve()
        if destination.is_relative_to(root):
            raise ValueError("write answers outside immutable source")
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
        print(f"MiniCPM DSpark delivery: {exc}", file=sys.stderr)
        raise SystemExit(1)
