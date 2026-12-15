"""Trusted experiment bindings. Optimizers may not alter this file."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

MODEL = "openbmb/MiniCPM5-2B"
REVISION = "f97400052a43d642bbc6e9975e2397e3ae6a6b52"
ROOT = Path(__file__).resolve().parents[3]
SUITE_PATH = ROOT / "targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json"
REFERENCE_PATH = ROOT / "targets/minicpm5-2b-m4-bf16-agent-v1/reference/oracle.json"
# Set exactly once after independent capture, before optimization dispatch.
REFERENCE_SHA256 = "490237f1d57776d0a4f3f02b50316999eb884dd6010add899fec7c62f1fd04f0"
CATEGORIES = ("tool_use", "coding", "retrieval", "conversation")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def snapshot_identity(path):
    path = Path(path).resolve()
    cfg = json.loads((path / "config.json").read_text())
    expected = {"model_type": "llama", "hidden_size": 2048,
                "num_hidden_layers": 42, "num_attention_heads": 16,
                "num_key_value_heads": 2, "vocab_size": 130560}
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError("checkpoint is outside the fixed MiniCPM5-2B architecture")
    if path.name != REVISION:
        raise ValueError("snapshot directory must bind the pinned model revision")
    files = sorted(set(path.glob("*.safetensors")) | set(path.glob("*.json")) |
                   set(path.glob("*.jinja")) | set(path.glob("*.model")))
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("missing checkpoint weights")
    index = path / "model.safetensors.index.json"
    if index.exists():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards.issubset({p.name for p in files}):
            raise ValueError("checkpoint shard is missing")
    records = [{"name": p.name, "bytes": p.stat().st_size,
                "sha256": sha256_file(p)} for p in files]
    return {"path": str(path), "model": MODEL, "revision": REVISION,
            "manifest_sha256": canonical_hash(records), "files": records}


def load_tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True,
                                         trust_remote_code=False)


def read_suite(path=SUITE_PATH):
    suite = json.loads(Path(path).read_text())
    if suite.get("schema_version", suite.get("schema")) != 1:
        raise ValueError("expected schema-1 real-question suite")
    cases = suite.get("cases", [])
    ids = [c.get("id") for c in cases]
    if len(cases) != 16 or len(set(ids)) != 16 or not all(ids):
        raise ValueError("exactly 16 uniquely identified cases are required")
    for language in ("zh", "en"):
        for category in CATEGORIES:
            if sum(c.get("language") == language and c.get("category") == category
                   for c in cases) != 2:
                raise ValueError("suite must have two cases per language/category")
    generation = suite.get("generation", {"sampling": suite.get("sampling"),
        "thinking": suite.get("enable_thinking"), "max_new_tokens": suite.get("max_new_tokens"),
        "max_context": suite.get("max_context"), "stop": "checkpoint EOS or token budget"})
    if generation.get("max_new_tokens") != 256 or generation.get("max_context") != 4096:
        raise ValueError("suite must pin 256 output tokens and 4096 context")
    if generation.get("thinking") is not False or generation.get("sampling") != "greedy":
        raise ValueError("experiment requires greedy non-thinking generation")
    if any(not c.get("messages") or not c.get("rubric") for c in cases):
        raise ValueError("every case needs real messages and a review rubric")
    return {**suite, "generation": generation}


def fixed_inputs(suite, snapshot_path, *, tokenizer=None):
    tokenizer = tokenizer or load_tokenizer(snapshot_path)
    config = json.loads((Path(snapshot_path) / "config.json").read_text())
    eos = config["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]
    cases = []
    for case in suite["cases"]:
        kwargs = {"enable_thinking": False, "tokenize": True, "return_dict": False,
                  "add_generation_prompt": True}
        if case.get("tools"):
            kwargs["tools"] = case["tools"]
        ids = tokenizer.apply_chat_template(case["messages"], **kwargs)
        if not isinstance(ids, list):
            ids = ids["input_ids"]
        if not ids or len(ids) + 256 > 4096:
            raise ValueError(f"case {case['id']} exceeds the pinned context budget")
        cases.append({**case, "prompt_token_ids": ids})
    return {"generation": suite["generation"], "eos_token_ids": eos, "cases": cases}


def validate_corpus_data(corpus, suite, *, suite_sha256, inputs, snapshot_manifest_sha256):
    if corpus.get("schema_version") != 1 or corpus.get("suite_sha256") != suite_sha256:
        raise ValueError("reference suite binding mismatch")
    if corpus.get("snapshot", {}).get("manifest_sha256") != snapshot_manifest_sha256:
        raise ValueError("reference checkpoint binding mismatch")
    if corpus.get("generation") != inputs["generation"] or corpus.get("eos_token_ids") != inputs["eos_token_ids"]:
        raise ValueError("reference generation binding mismatch")
    expected = {c["id"]: c for c in inputs["cases"]}
    cases = corpus.get("cases", [])
    if len(cases) != len(expected) or {c.get("id") for c in cases} != set(expected):
        raise ValueError("reference must cover each real question exactly once")
    for case in cases:
        original = expected[case["id"]]
        if any(case.get(k) != original[k] for k in ("prompt_token_ids", "language", "category")):
            raise ValueError("reference prompt/language/category mismatch")
        tokens = case.get("token_ids", [])
        if not tokens or len(tokens) > 256 or any(type(t) is not int or not 0 <= t < 130560 for t in tokens):
            raise ValueError("invalid reference trajectory")
        eos = inputs["eos_token_ids"]
        expected_finish = "eos" if tokens[-1] in eos else "length"
        if any(t in eos for t in tokens[:-1]) or (expected_finish == "length" and len(tokens) != 256):
            raise ValueError("reference has an invalid stopping boundary")
        if case.get("finish_reason") != expected_finish or not isinstance(case.get("text"), str):
            raise ValueError("reference answer is incomplete")
        payload = {k: case[k] for k in ("token_ids", "text", "finish_reason")}
        if case.get("output_sha256") != canonical_hash(payload):
            raise ValueError("reference output hash mismatch")
    return corpus


def validate_corpus(corpus_path, suite_path, snapshot_path, *, expected_sha256=None):
    expected_sha256 = expected_sha256 or REFERENCE_SHA256
    if expected_sha256 == "UNFROZEN" or sha256_file(corpus_path) != expected_sha256:
        raise ValueError("frozen reference corpus hash mismatch or not yet frozen")
    suite = read_suite(suite_path)
    inputs = fixed_inputs(suite, snapshot_path)
    corpus = json.loads(Path(corpus_path).read_text())
    return validate_corpus_data(corpus, suite, suite_sha256=sha256_file(suite_path),
                                inputs=inputs, snapshot_manifest_sha256=snapshot_identity(snapshot_path)["manifest_sha256"])
