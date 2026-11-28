"""Public entry adapter for the fixed BF16 text-agent212 experiment."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

from orchestrate.target_agent_text_consumer import (
    _case_filename, _measure_case, check_deadline, deadline_guard, digest,
    file_digest, inherited_metal_lock_fd, memory_observations, normalized_rows,
    prepare_inputs, run_owned_process, selected_stream, write_exclusive,
    numerical_agreement, validate_row,
)
from orchestrate.target_agent_text_protocol import (
    PAIRS, PERFORMANCE_IDS, PROTOCOL, TARGET_ID, canonical_hash, decide_pairs,
    numerical_decision, round_case_ids,
)

REVIEW_SCHEMA = "enginetailor.public_text_agent_review.v1"
COLLECTION_SCHEMA = "enginetailor.public_text_agent_collection.v1"
BUNDLE_SCHEMA = "enginetailor.public_text_agent_inputs.v1"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SNAPSHOT_SHA256 = "1db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f"
PAYLOAD_KEYS = ("token_ids", "text", "raw_text", "finish_reason")
SELECTED_MODULES = (
    "orchestrate.target_agent_text", "orchestrate.target_agent_text_consumer",
    "orchestrate.target_agent_text_protocol", "enginetailor.models.mlx.contracts",
    "enginetailor.models.mlx.snapshot", "enginetailor.models.mlx.m4.support",
    "enginetailor.models.mlx.m4.engine", "enginetailor.models.mlx.m4.runtime",
    "enginetailor.models.mlx.m4.kernels", "enginetailor.models.mlx.m4.prefill_schedule",
)


def require_projected_imports(root):
    for name in SELECTED_MODULES:
        module = importlib.import_module(name)
        expected = root.joinpath(*name.split(".")).with_suffix(".py")
        if Path(module.__file__).resolve(strict=True) != expected:
            raise ValueError("selected import did not come from the immutable public target: " + name)


def validate_spec(spec):
    delivery = spec["delivery"]
    review = delivery["qualification_review"]
    bundle = spec["text_agent_inputs"]
    generation = {"max_new_tokens": 1024, "max_context": 32768,
                  "sampling": "greedy", "thinking": False,
                  "stop": "checkpoint EOS or token budget"}
    if (spec.get("schema_version") != 3 or spec.get("branch") != "target/" + TARGET_ID or spec.get("precision") != "bf16"
            or spec.get("model_revision") != MODEL_REVISION
            or delivery.get("checkpoint", {}).get("repo_id") != "Qwen/Qwen3-0.6B"
            or delivery["checkpoint"].get("manifest_sha256") != SNAPSHOT_SHA256
            or delivery.get("hardware") != {"device_name": "Apple M4", "memory_bytes": 17179869184}
            or delivery.get("python") != "3.14"
            or delivery.get("requirements") != "environments/requirements-mac.lock"
            or spec.get("selected_variant") != "fusion" or delivery.get("schema_version") != 1
            or delivery.get("generation") != generation
            or spec.get("scope", {}).get("max_context") != 32768
            or set(review) != {"schema", "selected_api", "suite_sha256", "inputs_sha256", "protocol_sha256"}
            or review.get("schema") != REVIEW_SCHEMA
            or review.get("selected_api") not in {"Session.prefill_top1/decode_top1", "MlxRunner.stream_tokens"}
            or review.get("protocol_sha256") != canonical_hash(PROTOCOL)
            or review.get("inputs_sha256") != canonical_hash(bundle)
            or bundle.get("schema") != BUNDLE_SCHEMA
            or bundle.get("eos_token_ids") != [151643, 151645]):
        raise ValueError("public text-agent spec differs from its fixed experiment")
    data = bundle["materialized"]
    manifest, requests = data["manifest"], data["requests"]
    ids = [r["id"] for r in requests]
    cohort = round_case_ids(ids)
    if (manifest.get("instance_count") != 212 or [r["id"] for r in manifest["rows"]] != ids
            or review["suite_sha256"] != data["binding"].get("manifest.json")
            or set(bundle["prepared"]) != set(ids) or set(bundle["numerical"]) != set(cohort)):
        raise ValueError("public input bundle lacks the exact full212/round32 coverage")
    for request, metadata in zip(requests, manifest["rows"]):
        cap = metadata["max_new_tokens"]
        prepared = bundle["prepared"][request["id"]]
        prompt = prepared["prompt_ids"]
        if (type(cap) is not int or cap not in {256, 512, 1024}
                or request.get("generation") != {"do_sample": False, "enable_thinking": False,
                    "add_generation_prompt": True, "max_new_tokens": cap}
                or digest(request) != metadata["request_sha256"]
                or not prompt or len(prompt) != metadata["input_tokens"]
                or metadata["required_context_tokens"] != len(prompt) + cap
                or len(prompt) + cap > 32768
                or any(type(token) is not int or not 0 <= token < 151936 for token in prompt)):
            raise ValueError("public per-request input, context or generation contract changed")
        if request["id"] in bundle["numerical"]:
            teacher = bundle["numerical"][request["id"]]
            if (not teacher or len(teacher) > cap
                    or any(type(token) is not int or not 0 <= token < 151936 for token in teacher)):
                raise ValueError("public numerical trajectory is incomplete or exceeds its cap")
    return bundle


def load():
    root = Path(os.environ["ENGINETAILOR_TARGET_SPEC"]).resolve().parent
    require_projected_imports(root)
    spec = json.loads((root / "target-spec.json").read_text())
    validate_spec(spec)
    if any(name.startswith(("ENGINETAILOR_MLX_", "MLX_")) for name in os.environ):
        raise ValueError("runtime selection overrides are forbidden")
    from enginetailor.models.mlx.m4.support import resolve_snapshot
    snapshot = resolve_snapshot(spec["delivery"]["checkpoint"]["repo_id"], spec["model_revision"])
    if snapshot.manifest_sha256 != spec["delivery"]["checkpoint"]["manifest_sha256"]:
        raise ValueError("public checkpoint differs from the frozen experiment")
    return spec, snapshot


def check(spec, snapshot):
    import mlx.core as mx
    from enginetailor.models.mlx.m4.support import environment_manifest, package_versions
    delivery = spec["delivery"]
    hardware = mx.device_info()
    actual = {"device_name": hardware["device_name"], "memory_bytes": hardware["memory_size"]}
    if actual != delivery["hardware"]:
        raise ValueError("public target hardware differs from its reviewed scope")
    version = sys.version.split()[0]
    if not version.startswith(delivery["python"] + "."):
        raise ValueError("Python version differs from target")
    root = Path(os.environ["ENGINETAILOR_TARGET_SPEC"]).parent
    for line in (root / delivery["requirements"]).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, expected = line.strip().split("==", 1)
        if importlib.metadata.version(name) != expected:
            raise ValueError("dependency differs from lock: " + name)
    manifest = spec["text_agent_inputs"]["materialized"]["manifest"]
    versions = package_versions()
    if any(versions[name] != manifest[name + "_version"] for name in ("transformers", "tokenizers")):
        raise ValueError("tokenizer libraries differ from materialization")
    return {"status": "PASS", "hardware": actual, "python": version,
            "versions": versions, "environment": environment_manifest(),
            "snapshot_sha256": snapshot.manifest_sha256}


def identity(spec, snapshot, environment):
    root = Path(os.environ["ENGINETAILOR_TARGET_SPEC"]).parent
    return {"source_commit": spec["source_commit"],
        "delivery_source_commit": spec["delivery_source_commit"],
        "manifest_sha256": file_digest(root / "target-manifest.json"),
        "snapshot_sha256": snapshot.manifest_sha256,
        "selected_variant": spec["selected_variant"],
        "eos_token_ids": spec["text_agent_inputs"]["eos_token_ids"],
        **spec["delivery"]["qualification_review"],
        "environment": environment, "environment_sha256": canonical_hash(environment)}


def collect(spec, snapshot, output, ids, *, teacher=False, warmup=False):
    """One fresh model process; every complete row is retained before proceeding."""
    inherited_metal_lock_fd()
    check_deadline()
    bundle = validate_spec(spec)
    data = bundle["materialized"]
    environment = check(spec, snapshot)
    binding = identity(spec, snapshot, environment)
    expected = round_case_ids([r["id"] for r in data["requests"]]) if teacher else (
        list(PERFORMANCE_IDS) if warmup else [r["id"] for r in data["requests"]])
    if list(ids) != expected:
        raise ValueError("collection scope/order differs from its declared action")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_exclusive(output / "request.json", {"schema": COLLECTION_SCHEMA, "binding": binding,
        "case_ids": list(ids), "teacher": teacher, "warmup": warmup,
        "started_at_ns": time.time_ns()})
    from transformers import AutoTokenizer
    from mlx.utils import tree_flatten
    from enginetailor.models.mlx.m4.engine import MlxRunner
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot.path), local_files_only=True, trust_remote_code=False)
    prepared = prepare_inputs(data, tokenizer, snapshot.path)
    if prepared != bundle["prepared"]:
        raise ValueError("public native chat-template prompts differ from frozen inputs")
    config = json.loads((snapshot.path / "config.json").read_text())
    raw_eos = json.loads((snapshot.path / "generation_config.json").read_text())["eos_token_id"]
    eos = set(raw_eos if isinstance(raw_eos, list) else [raw_eos])
    if (config["vocab_size"] != 151936 or sorted(eos) != bundle["eos_token_ids"]
            or any(type(t) is not int or not 0 <= t < 151936 for t in eos)):
        raise ValueError("checkpoint vocabulary or EOS invalid")
    requests = {r["id"]: r for r in data["requests"]}
    metadata = {r["id"]: r for r in data["manifest"]["rows"]}
    runner = MlxRunner(snapshot, variant="fusion")
    try:
        dtypes = dict(Counter(str(v.dtype).rsplit(".", 1)[-1].lower()
                              for _, v in tree_flatten(runner.model.parameters())))
        api = "MlxRunner.stream_tokens" if callable(getattr(runner, "stream_tokens", None)) else "Session.prefill_top1/decode_top1"
        if (runner.variant != "fusion" or set(dtypes) != {"bfloat16"}
                or runner.weight_dtypes != dict(sorted(dtypes.items()))
                or api != spec["delivery"]["qualification_review"]["selected_api"]):
            raise ValueError("actual selected runtime API or parameter precision differs")
        preparation = runner.memory_stats()
        for phase in (["warmup", "cases"] if warmup else ["cases"]):
            for case_id in ids:
                check_deadline()
                request, meta = requests[case_id], metadata[case_id]
                if meta["required_context_tokens"] > config["max_position_embeddings"]:
                    raise ValueError("request exceeds checkpoint context; truncation forbidden")
                cap = request["generation"]["max_new_tokens"]
                trajectory = bundle["numerical"][case_id] if teacher else None
                runner.reset_peak_memory()
                stream_factory = lambda: selected_stream(runner, prepared[case_id]["prompt_ids"], eos,
                    max_new_tokens=cap, vocab_size=151936, teacher_tokens=trajectory)
                row = _measure_case(request, prepared[case_id], meta, tokenizer, eos,
                    stream_factory, runner.mx.synchronize, runner.memory_stats, None)
                row.update(selected_api=api, phase=phase, runtime_weight_dtypes=dtypes,
                           runtime_preparation_memory=preparation)
                if teacher and not row["error"]:
                    row.update(finish_reason="teacher_forced", reference_token_ids=trajectory)
                    row["agreement"] = numerical_agreement(row["token_ids"], trajectory, vocab_size=151936)
                    row["negative_control"] = numerical_agreement(row["token_ids"], trajectory, corrupt=True, vocab_size=151936)
                write_exclusive(output / _case_filename(case_id, phase), row)
                memory_observations(row)
                print("TEXT_AGENT_PUBLIC_CASE " + json.dumps({"id": case_id, "phase": phase,
                    "finish_reason": row["finish_reason"], "error": row["error"]}), flush=True)
                if row["error"]:
                    raise ValueError("failed request retained; retry is forbidden")
    finally:
        runner.close()
    from enginetailor.models.mlx.snapshot import snapshot_manifest
    if snapshot_manifest(snapshot.path)[0] != binding["snapshot_sha256"]:
        raise ValueError("checkpoint changed during public collection")
    artifacts = {p.relative_to(output).as_posix(): file_digest(p)
                 for p in sorted(output.rglob("*")) if p.is_file()}
    write_exclusive(output / "receipt.json", {"schema": COLLECTION_SCHEMA, "status": "completed",
        "artifacts": artifacts, "binding": binding, "finished_at_ns": time.time_ns()})
    return load_collection(output, ids, teacher=teacher, warmup=warmup)


def load_collection(output, ids, *, teacher=False, warmup=False):
    output = Path(output)
    receipt = json.loads((output / "receipt.json").read_text())
    request = json.loads((output / "request.json").read_text())
    names = {"request.json"} | {_case_filename(i, phase) for i in ids
        for phase in (["warmup", "cases"] if warmup else ["cases"])}
    actual = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file() or p.is_symlink()}
    if (receipt.get("schema") != COLLECTION_SCHEMA or receipt.get("status") != "completed"
            or request.get("schema") != COLLECTION_SCHEMA or request.get("case_ids") != list(ids)
            or request.get("teacher") is not teacher or request.get("warmup") is not warmup
            or request.get("binding") != receipt.get("binding")
            or set(receipt.get("artifacts", {})) != names or actual != names | {"receipt.json"}):
        raise ValueError("public collection coverage, role or binding differs")
    for name, expected in receipt["artifacts"].items():
        path = output / name
        if path.resolve(strict=True) != path.absolute() or file_digest(path) != expected:
            raise ValueError("public collection artifact changed or escaped its directory")
    result = {"binding": receipt["binding"], "receipt": receipt, "rows": [], "warmup_rows": []}
    for phase, key in (("cases", "rows"), ("warmup", "warmup_rows")):
        if phase == "warmup" and not warmup:
            continue
        for case_id in ids:
            row = json.loads((output / _case_filename(case_id, phase)).read_text())
            if row.get("id") != case_id or row.get("phase") != phase or row.get("error"):
                raise ValueError("public output is incomplete or reordered")
            memory_observations(row)
            validate_row(row, {"vocab_size": 151936, "eos_token_ids": receipt["binding"]["eos_token_ids"],
                               "role": "teacher_forced" if teacher else "candidate"})
            result[key].append(row)
    return result


def benchmark(spec, snapshot, evidence):
    output = evidence / "draw"
    output.mkdir(parents=True, exist_ok=False)
    write_exclusive(output / "request.json", {"protocol": PROTOCOL,
        "protocol_sha256": canonical_hash(PROTOCOL), "mode": "qualify", "same_source": True})
    arms, bindings = [], []
    fd = inherited_metal_lock_fd()
    for pair, order in enumerate(PAIRS):
        for position, letter in enumerate(order):
            arm = output / f"arm{len(arms):02d}"
            run_owned_process([sys.executable, "-m", "orchestrate.target_agent_text", "arm",
                               "--variant", "fusion", "--output", str(arm)], fd,
                              timeout=min(900, check_deadline()))
            data = load_collection(arm, PERFORMANCE_IDS, warmup=True)
            bindings.append(data["binding"])
            arms.append({"pair": pair, "position": position,
                "role": "base" if letter == "A" else "candidate", "rows": normalized_rows(data)})
    if any(binding != bindings[0] for binding in bindings):
        raise ValueError("public execution identity changed between arms")
    result = decide_pairs(arms)
    write_exclusive(output / "summary.json", result)
    write_exclusive(output / "receipt.json", {"status": "completed", "binding": bindings[0],
        "artifacts": {name: file_digest(output / name) for name in ("request.json", "summary.json")},
        "arm_receipts": {f"arm{i:02d}": file_digest(output / f"arm{i:02d}" / "receipt.json") for i in range(12)}})
    if not result["guardrails_passed"]:
        raise ValueError("public qualification guardrails failed; no redraw")
    print("BENCHMARK_JSON " + json.dumps({"status": "PASS", "mode": "qualify",
        "same_source": True, "speed_admission": False, "receipt_sha256": file_digest(output / "receipt.json")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "infer", "gate", "control", "bench", "arm"))
    parser.add_argument("--variant", default="fusion", choices=("fusion",))
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    deadline = time.monotonic() + 7200
    for key in ("ENGINETAILOR_TARGET_COMMAND_DEADLINE_MONOTONIC", "ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"):
        if key in os.environ:
            value = float(os.environ[key])
            if not math.isfinite(value):
                raise ValueError("public command deadline must be finite")
            deadline = min(deadline, value)
    os.environ["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"] = str(deadline)
    with deadline_guard():
        spec, snapshot = load()
        if args.action == "check":
            inherited_metal_lock_fd()
            print("CHECK_JSON " + json.dumps(check(spec, snapshot)), flush=True)
            return
        evidence_raw = os.environ.get("ENGINETAILOR_TARGET_EVIDENCE_DIR")
        evidence = Path(evidence_raw).resolve() if evidence_raw else None
        bundle = spec["text_agent_inputs"]
        ids = [r["id"] for r in bundle["materialized"]["requests"]]
        if args.action == "infer":
            if args.prompt is not None or not args.questions or args.output is None:
                raise ValueError("this fixed workload requires --questions with the reviewed materialized bundle and --output")
            if json.loads(args.questions.read_text()) != bundle:
                raise ValueError("public requests differ from the immutable reviewed workload")
            data = collect(spec, snapshot, args.output.with_suffix(".collection"), ids)
            write_exclusive(args.output, {"binding": data["binding"], "answers": data["rows"]})
        elif args.action == "arm":
            if args.output is None:
                raise ValueError("arm output required")
            collect(spec, snapshot, args.output, PERFORMANCE_IDS, warmup=True)
        else:
            if evidence is None:
                raise ValueError("public gate/control/bench require an external evidence directory")
            root = Path(os.environ["ENGINETAILOR_TARGET_SPEC"]).resolve().parent
            if evidence.is_relative_to(root):
                raise ValueError("public evidence must remain outside the immutable target")
            evidence.mkdir(parents=True, exist_ok=True)
            cohort = round_case_ids(ids)
            if args.action == "gate":
                data = collect(spec, snapshot, evidence / "numerical", cohort, teacher=True)
                decision = numerical_decision(data["rows"], cohort)
                write_exclusive(evidence / "gate.json", decision)
                if not decision["passed"]:
                    raise ValueError("public numerical gate failed")
                print("GATE PASS", flush=True)
            elif args.action == "control":
                inherited_metal_lock_fd()
                data = load_collection(evidence / "numerical", cohort, teacher=True)
                decision = numerical_decision(data["rows"], cohort, corrupt=True)
                write_exclusive(evidence / "control.json", decision)
                if not decision["control_passed"]:
                    raise ValueError("public corrupt-output control failed")
                print("CONTROL PASS", flush=True)
            else:
                benchmark(spec, snapshot, evidence)


if __name__ == "__main__":
    main()
