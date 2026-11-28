"""Versioned, oracle-only MPS collection with bounded process lifetimes.

The unchanged reference computes every forward and argmax. The coordinator
owns direct model children and transports exact BF16 cache bytes. Collection
timings include process, model-load and transport overhead, never engine speed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from enginetailor.models.mlx import agent_text_eval as collector

SCHEMA = "enginetailor.agent_text_oracle_lifetime.v1"
ROLES = ("numerical_reference", "oracle_teacher_forced")
CHUNK, DECODE_CALLS = 512, 16
LAYERS, HEADS, DIM = 28, 8, 128
ROW_BYTES = HEADS * DIM * 2
DRIVER_LIMIT = 10 * 1024**3
WATERMARKS = {"PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.8"}
ORACLE_PATHS = ("enginetailor/models/mlx/m4/reference.py", "enginetailor/checkpoint.py", "enginetailor/kv_cache.py")
TIMING_BOUNDARY = "collector start through child model loads, forwards, exact KV transport, reaping and full decoding; collector overhead only, not engine performance"


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_samples(item):
    samples = item["samples"]
    require(isinstance(samples, list) and 1 <= len(samples) <= 256, "memory sample coverage differs")
    for sample in samples:
        require(all(type(sample[k]) is int and sample[k] >= 0 for k in
                    ("active_bytes", "driver_bytes", "process_maxrss_bytes")), "invalid memory sample")
        require(sample["driver_bytes"] <= DRIVER_LIMIT, "sampled driver allocation exceeds 10 GiB")
    require(item["source_intact"] is True, "child source validation missing")


def validate_request(request, binding):
    require(set(request) == {"id", "prompt", "cap", "eos", "teacher", "vocab_size", "reference_tokens"},
            "request fields differ")
    require(request["id"] in binding["case_ids"] and request["vocab_size"] == binding["vocab_size"]
            and request["eos"] == binding["eos_token_ids"], "request identity differs")
    require(request["teacher"] is (binding["role"] == "oracle_teacher_forced"), "request role differs")
    require(type(request["cap"]) is int and 0 < request["cap"] <= 32768, "invalid output cap")
    require(isinstance(request["prompt"], list) and 0 < len(request["prompt"]) <= 32768
            and len(request["prompt"]) + request["cap"] <= 40960, "invalid prompt capacity")
    require(isinstance(request["reference_tokens"], list)
            and len(request["reference_tokens"]) <= request["cap"]
            and bool(request["reference_tokens"]) == request["teacher"], "invalid teacher trajectory")
    require(all(type(x) is int and 0 <= x < request["vocab_size"]
                for x in request["prompt"] + request["reference_tokens"]), "invalid request tokens")


def segment_limit(request):
    count = len(request["reference_tokens"]) if request["teacher"] else request["cap"]
    return math.ceil(len(request["prompt"]) / CHUNK) + math.ceil((count - 1) / DECODE_CALLS)


def now():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_pending(pending, path):
    # The committed name appears only after the writer has closed/fsynced it.
    # Failed pending files are deliberately left as evidence, never replayed.
    os.chmod(pending, 0o444)
    os.link(pending, path)
    sync_directory(path.parent)
    pending.unlink()
    sync_directory(path.parent)


def publish_json(path, value):
    pending = path.with_name(path.name + ".pending")
    with pending.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    publish_pending(pending, path)


def read_json(path, expected_sha256=None):
    require(path.is_file() and not path.is_symlink(), "missing or linked metadata: " + str(path))
    require(path.stat().st_size <= 8 * 1024**2, "metadata exceeds 8 MiB file bound")
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    require(expected_sha256 is None or actual == expected_sha256, "metadata hash differs: " + str(path))
    return json.loads(raw), actual


def validate_environment():
    expected = WATERMARKS
    require(all(os.environ.get(k) == v for k, v in expected.items()), "pinned lower-watermark policy required")
    require(not any(k.startswith("PYTORCH_MPS") and k not in expected for k in os.environ)
            and not os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"), "unreviewed MPS override")
    require(sys.platform == "darwin" and sys.byteorder == "little", "only pinned little-endian macOS is supported")


def lifetime_policy():
    return {"schema": SCHEMA, "module": "enginetailor.models.mlx.agent_text_oracle_lifetime",
            "helper_sha256": collector.file_digest(collector.__file__),
            "prefill_calls_per_child": 1, "prefill_chunk_size": CHUNK,
            "decode_calls_per_child": DECODE_CALLS, "driver_limit_bytes": DRIVER_LIMIT,
            "watermarks": WATERMARKS, "cache_dtype": "torch.bfloat16",
            "cache_geometry": [LAYERS, HEADS, DIM], "cache_capacity": "input_tokens + max_new_tokens",
            "torch_version": "2.12.1", "torch_git_version": "7269437d655783a26cba32aa88195b741ff496aa",
            "argmax": "producing process", "restore": "one CPU layer prefix at a time",
            "timing_authority": "collector overhead only; never engine performance"}


def check_sources(binding):
    require(binding["collector_sha256"] == collector.file_digest(__file__), "collector source changed")
    require(binding["oracle_lifetime"] == lifetime_policy(), "oracle lifetime policy or helper changed")
    require(set(binding["oracle_sha256"]) == set(ORACLE_PATHS), "oracle source coverage differs")
    for name, expected in binding["oracle_sha256"].items():
        require(collector.file_digest(ROOT / name) == expected, "oracle source changed: " + name)


def layout(start, end):
    return {"dtype": "torch.bfloat16", "shape": [end - start, HEADS, DIM],
            "stride": [HEADS * DIM, DIM, 1], "storage_offset": start * HEADS * DIM}


def describe(tensor):
    return {"dtype": str(tensor.dtype), "shape": list(tensor.shape),
            "stride": list(tensor.stride()), "storage_offset": tensor.storage_offset()}


def prefix_binding(buffer, length, torch):
    view = buffer[:length]
    require(describe(view) == layout(0, length), "live prefix layout differs")
    cpu = view.to("cpu")
    raw = memoryview(cpu.view(torch.uint8).numpy()).cast("B")
    digest = hashlib.sha256(raw).hexdigest()
    del raw, cpu
    return {**layout(0, length), "sha256": digest}


def initial_state():
    return {"offset": 0, "tokens": [], "next_input": None, "cache_len": 0}


def finished(state, request):
    count = len(request["reference_tokens"]) if request["teacher"] else request["cap"]
    return state["offset"] == len(request["prompt"]) and (
        len(state["tokens"]) == count or
        (not request["teacher"] and state["tokens"][-1] in request["eos"]))


def next_input(state, request):
    if not state["tokens"] or finished(state, request):
        return None
    return request["reference_tokens"][len(state["tokens"]) - 1] if request["teacher"] else state["tokens"][-1]


def validate_state(state, request):
    require(set(state) == {"offset", "tokens", "next_input", "cache_len"}, "state fields differ")
    offset, tokens = state["offset"], state["tokens"]
    count = len(request["reference_tokens"]) if request["teacher"] else request["cap"]
    require(type(offset) is int and 0 <= offset <= len(request["prompt"]), "invalid prompt position")
    require(isinstance(tokens, list) and len(tokens) <= count and all(
        type(x) is int and 0 <= x < request["vocab_size"] for x in tokens), "invalid predictions")
    require((offset == len(request["prompt"])) == bool(tokens), "prediction/prefill boundary differs")
    require(type(state["cache_len"]) is int and state["cache_len"] == offset + max(0, len(tokens) - 1),
            "invalid KV offset")
    require(state["next_input"] == next_input(state, request), "next input differs from trajectory")
    require(request["teacher"] or not any(x in request["eos"] for x in tokens[:-1]), "free generation continued after EOS")


def validate_transition(before, item, request):
    state = item["state"]
    validate_state(state, request)
    require(not finished(before, request) if before["tokens"] else True, "segment follows completed state")
    count = len(before["tokens"])
    require(state["tokens"][:count] == before["tokens"], "prediction history changed")
    calls = item["forward_calls"]
    if before["offset"] < len(request["prompt"]):
        start = before["offset"]
        length = min(CHUNK, len(request["prompt"]) - start)
        require(calls == [{"phase": "prefill", "offset": start, "count": length,
                          "input_layout": {"dtype": "torch.int64", "shape": [length],
                                           "stride": [1], "storage_offset": start}}], "prefill call changed")
        require(state["offset"] == start + length and len(state["tokens"]) == int(state["offset"] == len(request["prompt"])),
                "prefill progression changed")
    else:
        require(1 <= len(calls) <= DECODE_CALLS and state["offset"] == before["offset"] and
                len(state["tokens"]) == count + len(calls), "decode call bound/progression changed")
        for i, call in enumerate(calls):
            index = count + i - 1
            token = request["reference_tokens"][index] if request["teacher"] else state["tokens"][index]
            require(call == {"phase": "decode", "index": index, "input": token}, "teacher/free input indexing changed")
        require(len(calls) == DECODE_CALLS or finished(state, request), "unexpected early decode handoff")
    require(item["done"] == finished(state, request), "terminal marker differs")


def read_chain(arm_path, length, binding_sha256, request, expected_tip, *, payloads=True):
    """Only committed names are read. No pending files can become state."""
    chain, previous_sha, state = [], None, initial_state()
    capacity = len(request["prompt"]) + request["cap"]
    for segment in range(length):
        if payloads:
            collector.check_deadline()
        item, sha = read_json(arm_path / f"segment-{segment:03d}.json")
        require(item["schema"] == SCHEMA and item["segment"] == segment and item["source_intact"] is True,
                "segment identity differs")
        require(item["binding_sha256"] == binding_sha256 and item["request_sha256"] == collector.digest(request)
                and item["reference_tokens_sha256"] == collector.digest(request["reference_tokens"]), "state root differs")
        require(item["predecessor_sha256"] == previous_sha, "broken metadata hash chain")
        require(item["cache_layout"] == layout(0, capacity), "cache capacity/layout differs")
        validate_transition(state, item, request)
        delta = item["delta"]
        start, end = state["cache_len"], item["state"]["cache_len"]
        require(delta["start"] == start and delta["end"] == end and 0 < end - start <= CHUNK,
                "delta has gap, overlap or unbounded range")
        require(delta["filename"] == f"delta-{segment:03d}.bin", "unexpected delta path")
        size = (end - start) * ROW_BYTES
        require(len(delta["tensors"]) == 2 * LAYERS, "delta tensor coverage differs")
        for index, entry in enumerate(delta["tensors"]):
            kind, layer = ("k", index) if index < LAYERS else ("v", index - LAYERS)
            require(entry["kind"] == kind and entry["layer"] == layer and entry["layout"] == layout(start, end)
                    and entry["byte_offset"] == index * size and entry["byte_count"] == size, "delta tensor layout differs")
        blob = arm_path / delta["filename"]
        require(delta["bytes"] == size * 2 * LAYERS, "delta byte count differs")
        require(all(valid_sha(entry["sha256"]) for entry in delta["tensors"]) and valid_sha(delta["sha256"]),
                "delta digest representation differs")
        if payloads:
            require(blob.is_file() and not blob.is_symlink() and blob.stat().st_size == delta["bytes"],
                    "delta payload byte count differs")
            require(collector.file_digest(blob) == delta["sha256"], "delta file hash differs")
        require(len(item["prefix_bindings"]) == 2 * LAYERS and all(
            {k: value[k] for k in layout(0, end)} == layout(0, end) for value in item["prefix_bindings"]),
            "prefix bindings differ")
        require(all(valid_sha(value["sha256"]) for value in item["prefix_bindings"]), "prefix digest differs")
        validate_samples(item)
        if segment:
            require(item["restored_prefix_bindings"] == chain[-1]["prefix_bindings"] and
                    item["prior_prefix_bindings_after_forward"] == chain[-1]["prefix_bindings"] and
                    item["restored_exact"] is True, "restore/append prefix evidence differs")
        else:
            require(item["restored_prefix_bindings"] == [] and item["prior_prefix_bindings_after_forward"] == []
                    and item["restored_exact"] is None, "initial restore evidence differs")
        chain.append(item)
        previous_sha, state = sha, item["state"]
    require(previous_sha == expected_tip, "expected chain tip differs")
    return chain


def restore(cache, chain, arm_path, torch, observe):
    """Assemble one CPU layer prefix, then copy to its offset-zero destination."""
    if not chain:
        return []
    restored = []
    length = chain[-1]["state"]["cache_len"]
    for index in range(2 * LAYERS):
        kind, layer = ("k", index) if index < LAYERS else ("v", index - LAYERS)
        buffer = getattr(cache, kind)[layer]
        raw = bytearray(length * ROW_BYTES)
        for item in chain:
            collector.check_deadline()
            delta, entry = item["delta"], item["delta"]["tensors"][index]
            part = memoryview(raw)[delta["start"] * ROW_BYTES:delta["end"] * ROW_BYTES]
            with (arm_path / delta["filename"]).open("rb") as stream:
                stream.seek(entry["byte_offset"])
                require(stream.readinto(part) == len(part), "short delta read")
            require(hashlib.sha256(part).hexdigest() == entry["sha256"], "delta tensor hash differs")
            del part
        require(hashlib.sha256(raw).hexdigest() == chain[-1]["prefix_bindings"][index]["sha256"],
                "assembled CPU prefix differs")
        cpu = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(length, HEADS, DIM)
        destination = buffer[:length]
        require(describe(destination) == layout(0, length), "restore destination layout differs")
        destination.copy_(cpu)
        torch.mps.synchronize()
        del destination, cpu, raw
        restored.append(prefix_binding(buffer, length, torch))
        require(restored[-1] == chain[-1]["prefix_bindings"][index], "restored full prefix differs")
        observe(f"restored_{kind}_{layer}")
    cache.len = length
    return restored


def save_delta(cache, previous_length, chain, arm_path, segment, torch, observe):
    """Save only appended BF16 bytes; never rewrite or delete an older blob."""
    filename = f"delta-{segment:03d}.bin"
    path = arm_path / filename
    pending = path.with_name(filename + ".pending")
    entries, prefixes, prior_prefixes = [], [], []
    blob_hash = hashlib.sha256()
    with pending.open("xb") as stream:
        for kind in ("k", "v"):
            for layer, buffer in enumerate(getattr(cache, kind)):
                collector.check_deadline()
                index = len(entries)
                if chain:
                    prior_prefixes.append(prefix_binding(buffer, previous_length, torch))
                    require(prior_prefixes[-1] == chain[-1]["prefix_bindings"][index],
                            "forward changed previously initialized KV bytes")
                prefixes.append(prefix_binding(buffer, cache.len, torch))
                view = buffer[previous_length:cache.len]
                require(describe(view) == layout(previous_length, cache.len), "delta source layout differs")
                cpu = view.to("cpu")
                raw = memoryview(cpu.view(torch.uint8).numpy()).cast("B")
                entry = {"kind": kind, "layer": layer, "layout": describe(view),
                         "byte_offset": stream.tell(), "byte_count": len(raw),
                         "sha256": hashlib.sha256(raw).hexdigest()}
                require(stream.write(raw) == len(raw), "short delta write")
                blob_hash.update(raw)
                entries.append(entry)
                del raw, cpu, view
                observe(f"saved_{kind}_{layer}")
        stream.flush()
        os.fsync(stream.fileno())
    require(path.with_name(filename + ".pending").stat().st_size == (cache.len - previous_length) * ROW_BYTES * 2 * LAYERS,
            "saved delta size differs")
    publish_pending(pending, path)
    require(collector.file_digest(path) == blob_hash.hexdigest(), "committed blob hash differs")
    return {"filename": filename, "start": previous_length, "end": cache.len,
            "bytes": path.stat().st_size, "sha256": blob_hash.hexdigest(), "tensors": entries}, prefixes, prior_prefixes

def child(args):
    output = Path(args.output).resolve(strict=True)
    manifest, _ = read_json(output / "manifest.json")
    binding, binding_sha = manifest["binding"], manifest["binding_sha256"]
    require(collector.digest(binding) == binding_sha == args.binding_sha256, "collection binding differs")
    check_sources(binding)
    require(args.case_hash in {collector.digest(case) for case in binding["case_ids"]}, "unknown case hash")
    arm_path = output / "transport" / args.case_hash
    execution, _ = read_json(arm_path / "execution.json", args.execution_sha256)
    require(execution["binding_sha256"] == binding_sha, "execution collection binding differs")
    require(os.getppid() == execution["supervisor_pid"], "child is not owned by this supervisor")
    require(float(os.environ["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"]) <= execution["deadline_monotonic"],
            "child deadline extended")
    request, _ = read_json(arm_path / "request.json")
    validate_request(request, binding)
    require(collector.digest(request) == execution["request_sha256"]
            and collector.digest(request["id"]) == args.case_hash, "request binding differs")
    require(0 <= args.segment < segment_limit(request), "child segment outside bound")
    dispatch, _ = read_json(arm_path / f"dispatch-{args.segment:03d}.json")
    require(dispatch == {"binding_sha256": binding_sha, "predecessor_sha256": args.predecessor_sha256,
                         "supervisor_pid": os.getppid(), "segment": args.segment}, "dispatch binding differs")
    started = time.monotonic()
    result = {"schema": SCHEMA, "segment": args.segment, "started_at": now(),
              "pid": os.getpid(), "parent_pid": os.getppid(), "binding_sha256": binding_sha,
              "request_sha256": collector.digest(request), "reference_tokens_sha256": collector.digest(request["reference_tokens"]),
              "predecessor_sha256": args.predecessor_sha256, "samples": [], "forward_calls": []}
    try:
        chain = read_chain(arm_path, args.segment, binding_sha, request, args.predecessor_sha256)
        state = json.loads(json.dumps(chain[-1]["state"])) if chain else initial_state()
        require(not (state["tokens"] and finished(state, request)), "completed segment cannot be resumed")
        previous_length = state["cache_len"]
        import torch
        from enginetailor.checkpoint import load_safetensors_checkpoint
        from enginetailor.kv_cache import KVCache
        from enginetailor.models.mlx.m4.reference import Qwen3

        require(torch.__version__ == binding["oracle_lifetime"]["torch_version"] and torch.version.git_version == binding["oracle_lifetime"]["torch_git_version"],
                "PyTorch pin changed")
        require(torch.backends.mps.is_available(), "MPS backend is unavailable")

        def observe(label):
            torch.mps.synchronize()
            sample = {"label": label, "elapsed_seconds": time.monotonic() - started,
                      "active_bytes": int(torch.mps.current_allocated_memory()),
                      "driver_bytes": int(torch.mps.driver_allocated_memory()),
                      "process_maxrss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}
            result["samples"].append(sample)
            require(sample["driver_bytes"] <= DRIVER_LIMIT, "sampled driver allocation exceeds 10 GiB")

        collector.check_deadline()
        cfg, weights = load_safetensors_checkpoint(execution["snapshot_path"], device="mps", dtype=torch.bfloat16)
        model = Qwen3(cfg, weights, "mps")
        require((model.n_layers, model.n_kv, model.head_dim, str(model.dtype)) == (LAYERS, HEADS, DIM, "torch.bfloat16"),
                "checkpoint dimensions/dtype differ")
        observe("model_loaded")
        with torch.inference_mode():
            capacity = len(request["prompt"]) + request["cap"]
            cache = KVCache(model.n_layers, capacity, model.n_kv, model.head_dim, model.device, model.dtype)
            require(all(describe(value) == layout(0, capacity) for kind in ("k", "v") for value in getattr(cache, kind)),
                    "fresh cache layout differs")
            result["cache_layout"] = layout(0, capacity)
            result["restored_prefix_bindings"] = restore(cache, chain, arm_path, torch, observe)
            result["restored_exact"] = True if chain else None
            observe("loaded_and_restored")
            if state["offset"] < len(request["prompt"]):
                # Allocate the complete prompt before slicing: preserve view offset.
                input_ids = torch.tensor(request["prompt"], dtype=torch.long, device="mps")
                start = state["offset"]
                ids = input_ids[start:start + CHUNK]
                collector.check_deadline()
                logits = model.forward(ids, cache)
                state["offset"] += len(ids)
                result["forward_calls"].append({"phase": "prefill", "offset": start, "count": len(ids),
                                                 "input_layout": describe(ids)})
                if state["offset"] == len(request["prompt"]):
                    state["tokens"].append(int(logits[-1].argmax()))
                observe("prefill_forward")
                del logits, ids, input_ids
            else:
                count = len(request["reference_tokens"]) if request["teacher"] else request["cap"]
                for _ in range(DECODE_CALLS):
                    if len(state["tokens"]) == count or (not request["teacher"] and state["tokens"][-1] in request["eos"]):
                        break
                    collector.check_deadline()
                    index = len(state["tokens"]) - 1
                    token = request["reference_tokens"][index] if request["teacher"] else state["tokens"][-1]
                    if not result["forward_calls"]:
                        require(token == state["next_input"], "restored next input differs")
                    logits = model.forward(torch.tensor([token], dtype=torch.long, device="mps"), cache)
                    state["tokens"].append(int(logits[-1].argmax()))
                    result["forward_calls"].append({"phase": "decode", "index": index, "input": token})
                    observe("decode_forward")
                    del logits
            state["cache_len"] = cache.len
            state["next_input"] = next_input(state, request)
            result.update(state=state, done=finished(state, request))
            validate_transition(chain[-1]["state"] if chain else initial_state(), result, request)
            result["delta"], result["prefix_bindings"], result["prior_prefix_bindings_after_forward"] = save_delta(
                cache, previous_length, chain, arm_path, args.segment, torch, observe)
            observe("state_saved")
        check_sources(binding)
        result.update(source_intact=True, finished_at=now(), elapsed_seconds=time.monotonic() - started)
        publish_json(arm_path / f"segment-{args.segment:03d}.json", result)
        print(json.dumps({"case": request["id"], "segment": args.segment, "done": result["done"],
                          "cache_len": state["cache_len"], "delta_bytes": result["delta"]["bytes"]}), flush=True)
    except BaseException as exc:
        result.update(error={"type": type(exc).__name__, "message": str(exc)}, finished_at=now(),
                      elapsed_seconds=time.monotonic() - started)
        publish_json(arm_path / f"segment-{args.segment:03d}.failure.json", result)
        raise


def transport_files(arm_path):
    """Only compact committed JSON belongs in the durable transport manifest."""
    result = {}
    for path in sorted(arm_path.glob("*.json")):
        if path.name in {"manifest.json", "cleanup.json"}:
            continue
        require(not path.is_symlink() and path.stat().st_size <= 8 * 1024**2, "unbounded or linked transport metadata")
        result[path.name] = collector.file_digest(path)
    require(sum((arm_path / name).stat().st_size for name in result) <= 64 * 1024**2,
            "transport metadata exceeds 64 MiB per case")
    return result


def validate_transport(output, row, binding, *, payloads=False):
    """Validate the digest-linked metadata even after successful scratch removal."""
    expected_path = f"transport/{collector.digest(row['id'])}/manifest.json"
    link = row["oracle_lifetime"]
    require(set(link) == {"schema", "transport_manifest", "transport_manifest_sha256"}
            and link["schema"] == SCHEMA and link["transport_manifest"] == expected_path,
            "row transport identity differs")
    arm_path = Path(output) / Path(expected_path).parent
    require(not (Path(output) / "transport").is_symlink() and not arm_path.is_symlink(), "linked transport directory")
    manifest, _ = read_json(arm_path / "manifest.json", link["transport_manifest_sha256"])
    require(manifest["schema"] == SCHEMA and manifest["binding_sha256"] == collector.digest(binding)
            and manifest["case_id"] == row["id"] and manifest["artifacts"] == transport_files(arm_path),
            "transport manifest coverage or binding differs")
    request, _ = read_json(arm_path / "request.json")
    validate_request(request, binding)
    require(request["id"] == row["id"] and request["prompt"] == row["prompt_ids"]
            and request["cap"] == row["request"]["generation"]["max_new_tokens"], "transport input differs from row")
    execution, _ = read_json(arm_path / "execution.json")
    require(execution["binding_sha256"] == collector.digest(binding)
            and execution["request_sha256"] == collector.digest(request)
            and type(execution["supervisor_pid"]) is int and execution["supervisor_pid"] > 0
            and math.isfinite(execution["deadline_monotonic"]), "execution binding differs")
    require(row["timing"]["boundary"] == TIMING_BOUNDARY, "oracle collection timing misrepresented")
    count = manifest["segments"]
    require(type(count) is int and 0 <= count <= segment_limit(request), "invalid segment count")
    chain = read_chain(arm_path, count, collector.digest(binding), request, manifest["tip_sha256"], payloads=payloads)
    for index, item in enumerate(chain):
        dispatch, _ = read_json(arm_path / f"dispatch-{index:03d}.json")
        reaped, _ = read_json(arm_path / f"reaped-{index:03d}.json")
        require(dispatch == {"binding_sha256": collector.digest(binding),
                            "predecessor_sha256": item["predecessor_sha256"],
                            "supervisor_pid": execution["supervisor_pid"], "segment": index},
                "dispatch provenance differs")
        require(item["parent_pid"] == execution["supervisor_pid"] and item["pid"] != item["parent_pid"]
                and reaped["pid"] == item["pid"] and reaped["success"] is True
                and reaped["segment_sha256"] == collector.file_digest(arm_path / f"segment-{index:03d}.json"),
                "child ownership or successful reaping evidence differs")
    if row["error"] is None:
        require(manifest["status"] == "completed" and chain and chain[-1]["done"]
                and chain[-1]["state"]["tokens"] == row["token_ids"], "transport terminal output differs")
        if request["teacher"]:
            require(request["reference_tokens"] == row["reference_token_ids"], "teacher trajectory differs from row")
        expected = {"request.json", "execution.json"}
        for index in range(count):
            expected.update(f"{kind}-{index:03d}.json" for kind in ("dispatch", "segment", "reaped"))
        require(set(manifest["artifacts"]) == expected, "successful transport includes incomplete or unexpected records")
        require(manifest["final_prefix_bindings"] == chain[-1]["prefix_bindings"]
                and manifest["delta_bytes"] == sum(item["delta"]["bytes"] for item in chain),
                "final cache integrity differs")
    else:
        require(manifest["status"] == "failed", "failed row lacks failed transport status")
    return chain


def load_collection(path, require_complete=True):
    """The old receipt schema plus explicit oracle-lifetime admission checks."""
    data = collector.load_collection(path, require_complete=require_complete)
    binding = data["manifest"]["binding"]
    require(binding["role"] in ROLES and binding["warmup"] is False
            and binding["selection"] == "pytorch_mps"
            and binding["oracle_prefill"] == {"strategy": "fixed_chunks", "chunk_size": CHUNK},
            "lifetime collection is only the fixed512 oracle")
    check_sources(binding)
    for row in data["rows"]:
        validate_transport(path, row, binding)
    return data


def cleanup_success(output, row, binding):
    """Delete only exact owned deltas after reloading the published successful row."""
    output = Path(output)
    path = output / collector._case_filename(row["id"])
    require(not path.parent.is_symlink(), "linked case directory cannot authorize scratch cleanup")
    original, _ = read_json(output / "manifest.json")
    require(original["binding"] == binding and original["binding_sha256"] == collector.digest(binding),
            "scratch cleanup collection binding differs")
    envelope, _ = read_json(path)
    require(row["error"] is None and envelope == {"row": row, "sha256": collector.digest(row),
            "binding_sha256": collector.digest(binding)}, "scratch cleanup requires the exact published successful row")
    collector.validate_row(envelope["row"], binding)
    chain = validate_transport(output, envelope["row"], binding)
    arm_path = output / "transport" / collector.digest(row["id"])
    owned = {item["delta"]["filename"]: item["delta"] for item in chain}
    require(not list(arm_path.glob("*.pending")) and not list(arm_path.glob("*.failure.json")),
            "failed or pending scratch must be preserved")
    require({p.name for p in arm_path.glob("*.bin")} <= set(owned), "unknown payload cannot be cleaned")
    # Validate every remaining payload before deleting any. A restart may only
    # finish removal for this already committed successful row.
    for name, delta in owned.items():
        blob = arm_path / name
        if blob.exists():
            require(not blob.is_symlink() and blob.stat().st_size == delta["bytes"]
                    and collector.file_digest(blob) == delta["sha256"], "cleanup payload integrity differs")
    for name in owned:
        (arm_path / name).unlink(missing_ok=True)
    sync_directory(arm_path)
    if not (arm_path / "cleanup.json").exists():
        publish_json(arm_path / "cleanup.json", {"schema": SCHEMA, "status": "successful_scratch_removed",
            "row_sha256": collector.digest(row), "transport_manifest_sha256": row["oracle_lifetime"]["transport_manifest_sha256"],
            "delta_bytes": sum(delta["bytes"] for delta in owned.values()), "recorded_at": now()})


def case_stream(output, request, binding, snapshot, memory_state):
    """One supervisor creates and reaps one direct child at a time."""
    arm_path = output / "transport" / collector.digest(request["id"])
    # An interrupted or failed attempt is never restarted as fresh evidence.
    arm_path.mkdir(parents=True, exist_ok=False)
    publish_json(arm_path / "request.json", request)
    execution = {"binding_sha256": collector.digest(binding), "request_sha256": collector.digest(request),
        "snapshot_path": str(snapshot), "supervisor_pid": os.getpid(),
        "deadline_monotonic": float(os.environ["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"])}
    publish_json(arm_path / "execution.json", execution)
    tip, chain, yielded, error = None, [], 0, None
    try:
        for segment in range(segment_limit(request)):
            collector.check_deadline()
            publish_json(arm_path / f"dispatch-{segment:03d}.json", {
                "binding_sha256": collector.digest(binding), "predecessor_sha256": tip,
                "supervisor_pid": os.getpid(), "segment": segment})
            command = [sys.executable, "-P", str(Path(__file__).resolve()), "segment",
                "--output", str(output), "--case-hash", collector.digest(request["id"]),
                "--segment", str(segment), "--lock-fd", str(collector._LOCK_FD),
                "--binding-sha256", collector.digest(binding),
                "--execution-sha256", collector.file_digest(arm_path / "execution.json")]
            if tip is not None:
                command += ["--predecessor-sha256", tip]
            collector.run_owned_process(command, collector._LOCK_FD, timeout=120)
            tip = collector.file_digest(arm_path / f"segment-{segment:03d}.json")
            item, _ = read_json(arm_path / f"segment-{segment:03d}.json", tip)
            publish_json(arm_path / f"reaped-{segment:03d}.json", {"success": True, "pid": item["pid"],
                "segment_sha256": tip, "finished_at": now()})
            chain = read_chain(arm_path, segment + 1, collector.digest(binding), request, tip)
            for sample in item["samples"]:
                for key in ("active_bytes", "driver_bytes", "process_maxrss_bytes"):
                    memory_state[key] = max(memory_state[key], sample[key])
            tokens = item["state"]["tokens"]
            for token in tokens[yielded:]:
                yield token
            yielded = len(tokens)
            if item["done"]:
                break
        else:
            raise RuntimeError("bounded process count exhausted")
    except BaseException as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        publish_json(arm_path / "manifest.json", {"schema": SCHEMA,
            "binding_sha256": collector.digest(binding), "case_id": request["id"],
            "status": "failed" if error else "completed", "error": error,
            "segments": len(chain), "tip_sha256": collector.file_digest(arm_path / f"segment-{len(chain)-1:03d}.json") if chain else None,
            "final_prefix_bindings": chain[-1]["prefix_bindings"] if chain else [],
            "delta_bytes": sum(item["delta"]["bytes"] for item in chain),
            "artifacts": transport_files(arm_path), "recorded_at": now()})


def collect(materialized, output, runtime_worktree, expected_commit, snapshot, *,
            role="numerical_reference", case_ids=None, reference=None, resume=True):
    """Collect immutable oracle rows under the caller's real Metal lease."""
    require(collector._LOCK_FD is not None, "collect requires the common Metal lease")
    collector.validate_lock_fd(collector._LOCK_FD)
    collector.check_deadline()
    validate_environment()
    require(role in ROLES and (role == "oracle_teacher_forced") == (reference is not None),
            "only oracle roles are allowed; teacher forcing requires its frozen reference")
    require(not any(name.startswith(("ENGINETAILOR_MLX_", "MLX_")) for name in os.environ),
            "runtime selection overrides are forbidden")
    from enginetailor.models.mlx.contracts import DEFAULT_MODEL, DEFAULT_REVISION
    from enginetailor.models.mlx.snapshot import resolve_snapshot, snapshot_manifest
    from enginetailor.models.mlx.m4.support import package_versions
    from transformers import AutoTokenizer

    root, output = Path(runtime_worktree).resolve(strict=True), Path(output).resolve()
    snapshot = Path(snapshot).expanduser().resolve(strict=True)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ENGINETAILOR_MODEL_DIR=str(snapshot))
    source = collector._source_binding(root, expected_commit)
    snap = resolve_snapshot(DEFAULT_MODEL, DEFAULT_REVISION)
    require(snap.path.resolve() == snapshot, "resolved snapshot differs")
    snapshot_hash, snapshot_files = snapshot_manifest(snapshot)
    data = collector.load_materialized(materialized)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False)
    versions = package_versions()
    require(all(versions[name] == data["manifest"][name + "_version"] for name in ("transformers", "tokenizers")),
            "tokenizer versions differ from materialization")
    prepared = collector.prepare_inputs(data, tokenizer, snapshot)
    all_ids = [row["id"] for row in data["requests"]]
    ids = list(case_ids) if case_ids is not None else all_ids
    require(ids and len(set(ids)) == len(ids) and not set(ids) - set(all_ids), "invalid case selection")
    references = {}
    if reference is not None:
        original = collector.load_collection(reference)
        original_binding = original["manifest"]["binding"]
        if "oracle_lifetime" in original_binding:
            original = load_collection(reference)
        require(original_binding["role"] == "numerical_reference" and original_binding["materialized"] == data["binding"]
                and original_binding["snapshot"]["manifest_sha256"] == snapshot_hash, "teacher reference binding differs")
        references = {row["id"]: row for row in original["rows"]}
        require(all(case in references and references[case]["error"] is None for case in ids), "missing trusted teacher trajectory")
    config = json.loads((snapshot / "config.json").read_text())
    eos = json.loads((snapshot / "generation_config.json").read_text())["eos_token_id"]
    eos = sorted({int(x) for x in eos} if isinstance(eos, list) else {int(eos)})
    vocab = int(config["vocab_size"])
    require(eos and all(0 <= token < vocab for token in eos), "invalid EOS contract")
    binding = {"role": role, "source": source, "materialized": data["binding"],
        "snapshot": {"model": DEFAULT_MODEL, "revision": DEFAULT_REVISION,
            "manifest_sha256": snapshot_hash, "files": [list(row) for row in snapshot_files]},
        "case_ids": ids, "warmup": False, "generation": collector.GENERATION,
        "collector_sha256": collector.file_digest(__file__), "suite_scoring_sha256": collector.file_digest(collector.SUITE_ROOT / "suite.py"),
        "oracle_sha256": {name: collector.file_digest(ROOT / name) for name in ORACLE_PATHS},
        "versions": versions, "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
            "packages": versions, "mlx_variant": "pytorch_mps", "device_observation": "MPS availability checked by each child; coordinator imports no accelerator runtime"},
        "reference_receipt_sha256": collector.file_digest(Path(reference) / "receipt.json") if reference else None,
        "numerical_threshold": 0.98, "selection": "pytorch_mps", "eos_token_ids": eos,
        "oracle_prefill": {"strategy": "fixed_chunks", "chunk_size": CHUNK}, "oracle_lifetime": lifetime_policy(),
        "vocab_size": vocab, "context_policy": "no truncation; required input+cap <= checkpoint max_position_embeddings; hardware support unqualified"}
    check_sources(binding)
    if output.exists() and not resume:
        raise ValueError("fresh output already exists; overwrite forbidden")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        previous = load_collection(output, require_complete=False)
        require(previous["manifest"]["binding"] == binding, "resume binding differs")
        if previous["receipt"] is not None:
            for row in previous["rows"]:
                cleanup_success(output, row, binding)
            return previous
    else:
        require(not any(output.iterdir()), "nonempty output lacks original manifest")
        publish_json(output / "manifest.json", {"schema": collector.SCHEMA, "binding": binding,
            "binding_sha256": collector.digest(binding), "started_at": now(), "hardware_qualified": False,
            "full_suite": ids == all_ids, "protocol": "oracle-only exact BF16 state transport; complete greedy response; no engine timing claim"})
    requests = {row["id"]: row for row in data["requests"]}
    metadata = {row["id"]: row for row in data["manifest"]["rows"]}
    for case in ids:
        collector.check_deadline()
        path = output / collector._case_filename(case)
        if path.exists():
            envelope, _ = read_json(path)
            require(envelope["row"]["error"] is None, "failed case cannot be retried")
            cleanup_success(output, envelope["row"], binding)
            continue
        require(not (output / "transport" / collector.digest(case)).exists(), "incomplete case cannot be retried")
        require(metadata[case]["required_context_tokens"] <= int(config["max_position_embeddings"]), "context truncation forbidden")
        prompt, cap = prepared[case]["prompt_ids"], requests[case]["generation"]["max_new_tokens"]
        teacher = references[case]["token_ids"] if references else []
        require(not references or references[case]["prompt_ids"] == prompt, "teacher prompt differs")
        request = {"id": case, "prompt": prompt, "cap": cap, "eos": eos,
            "teacher": bool(references), "vocab_size": vocab, "reference_tokens": teacher}
        validate_request(request, binding)
        memory = {"active_bytes": 0, "driver_bytes": 0, "process_maxrss_bytes": 0}
        row = collector._measure_case(requests[case], prepared[case], metadata[case], tokenizer, set(eos),
            lambda: case_stream(output, request, binding, snapshot, memory), lambda: None,
            lambda: dict(memory), data["keys"][case]["scoring"])
        row["timing"]["boundary"] = TIMING_BOUNDARY
        row.update(selected_api="unchanged PyTorch/MPS Qwen3.forward; bounded lifetime collector v1", phase="cases",
            runtime_weight_dtypes={"bfloat16": "trusted MPS loader dtype"},
            runtime_preparation_memory={"scope": "per-child samples; no parent model"})
        manifest_path = f"transport/{collector.digest(case)}/manifest.json"
        require((output / manifest_path).is_file(), "transport failure preserved before row publication")
        row["oracle_lifetime"] = {"schema": SCHEMA, "transport_manifest": manifest_path,
            "transport_manifest_sha256": collector.file_digest(output / manifest_path)}
        if teacher and row["error"] is None:
            row.update(finish_reason="teacher_forced", reference_token_ids=teacher,
                agreement=collector.numerical_agreement(row["token_ids"], teacher, vocab_size=vocab),
                negative_control=collector.numerical_agreement(row["token_ids"], teacher, corrupt=True, vocab_size=vocab))
        collector.validate_row(row, binding)
        validate_transport(output, row, binding)
        path.parent.mkdir(exist_ok=True)
        publish_json(path, {"row": row, "sha256": collector.digest(row), "binding_sha256": collector.digest(binding)})
        # Reload both names before deleting any scratch; errors retain all bytes.
        load_collection(output, require_complete=False)
        if row["error"]:
            raise RuntimeError(f"case {case} failed; original attempt preserved")
        cleanup_success(output, row, binding)
        print("AGENT_TEXT_CASE_JSON " + json.dumps({"id": case, "role": role, "output_tokens": len(row["token_ids"]),
            "finish_reason": row["finish_reason"], "collector_overhead_ms": row["timing"]["e2e_ms"]}), flush=True)
    require(collector._source_binding(root, expected_commit) == source and snapshot_manifest(snapshot)[0] == snapshot_hash,
            "source or snapshot changed during collection")
    require(collector.load_materialized(materialized)["binding"] == data["binding"], "materialized inputs changed")
    check_sources(binding)
    artifacts = {"manifest.json": collector.file_digest(output / "manifest.json")}
    artifacts.update({collector._case_filename(case): collector.file_digest(output / collector._case_filename(case)) for case in ids})
    publish_json(output / "receipt.json", {"schema": collector.SCHEMA, "status": "completed",
        "binding_sha256": collector.digest(binding), "artifacts": artifacts, "completed_at": now()})
    return load_collection(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("collect")
    for name in ("materialized", "output", "runtime-worktree", "expected-commit", "snapshot"):
        run.add_argument("--" + name, required=True)
    run.add_argument("--role", choices=ROLES, default="numerical_reference")
    run.add_argument("--case-id", action="append", dest="case_ids")
    run.add_argument("--reference")
    run.add_argument("--no-resume", action="store_true")
    run.add_argument("--lock-fd", type=int)
    run.add_argument("--deadline-utc")
    run.add_argument("--timeout-seconds", type=float)
    segment = commands.add_parser("segment", help=argparse.SUPPRESS)
    for name in ("output", "case-hash", "binding-sha256", "execution-sha256"):
        segment.add_argument("--" + name, required=True)
    segment.add_argument("--predecessor-sha256")
    segment.add_argument("--segment", type=int, required=True)
    segment.add_argument("--lock-fd", type=int, required=True)
    args = parser.parse_args(argv)
    validate_environment()
    if args.command == "segment":
        collector.check_deadline()
        with collector.metal_lock(args.lock_fd), collector.deadline_guard():
            child(args)
        return 0
    with collector.metal_lock(args.lock_fd), collector.deadline_guard(args.deadline_utc):
        if args.timeout_seconds is not None:
            require(math.isfinite(args.timeout_seconds) and args.timeout_seconds > 1, "invalid collector timeout")
            original = float(os.environ["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"])
            os.environ["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"] = str(min(original, time.monotonic() + args.timeout_seconds))
        # This process is the sole supervisor. Do not wrap it in a second
        # model-process group or invoke another collect supervisor from it.
        with collector.deadline_guard():
            result = collect(args.materialized, args.output, args.runtime_worktree, args.expected_commit,
                args.snapshot, role=args.role, case_ids=args.case_ids, reference=args.reference, resume=not args.no_resume)
    print("AGENT_TEXT_COLLECTION_JSON " + json.dumps({"output": str(Path(args.output).resolve()),
        "role": args.role, "rows": len(result["rows"]), "receipt_sha256": collector.file_digest(Path(args.output) / "receipt.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
