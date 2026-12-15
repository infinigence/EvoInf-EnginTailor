"""Public delivery adapter for pinned Qwen3-4B BF16 on one broker-owned SM103."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys


GENERATION = {"sampling": "greedy", "thinking": False, "max_new_tokens": 160,
              "max_context": 2048, "stop": "checkpoint EOS or token budget"}
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"


def load():
    spec = json.loads(Path(os.environ["ENGINETAILOR_TARGET_SPEC"]).read_text())
    if (spec["model_revision"] != REVISION or spec["precision"] != "bf16"
            or spec["selected_variant"] != "public"
            or spec["delivery"]["checkpoint"]["repo_id"] != "Qwen/Qwen3-4B"
            or spec["delivery"]["generation"] != GENERATION):
        raise ValueError("Qwen CUDA delivery requires the pinned public BF16 greedy contract")
    # Ambient experimental switches cannot change a published default.
    for key in list(os.environ):
        if key.startswith("ENGINETAILOR_") and key not in {"ENGINETAILOR_TARGET_SPEC", "ENGINETAILOR_MODEL_DIR"}:
            os.environ.pop(key)
    return spec


def snapshot(spec):
    from enginetailor.models.mlx.snapshot import snapshot_manifest
    root = Path(os.environ["ENGINETAILOR_MODEL_DIR"]).expanduser().resolve(strict=True)
    config = json.loads((root / "config.json").read_text())
    if (config.get("model_type"), config.get("hidden_size"), config.get("num_hidden_layers")) != ("qwen3", 2560, 36):
        raise ValueError("checkpoint is not the qualified Qwen3-4B architecture")
    digest, _ = snapshot_manifest(root)
    if digest != spec["delivery"]["checkpoint"]["manifest_sha256"]:
        raise ValueError("checkpoint contents differ from the qualified target")
    return root, digest


def bind_cache(spec):
    """Keep derived DeepGEMM sources outside the immutable delivered tree."""
    commit = spec.get("source_commit", "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("delivery requires an exact runtime source commit")
    from enginetailor.backends import dg_swiglu
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    vendor = cache / "enginetailor/qwen3" / commit / "vendor"
    # These are initialization paths consumed by the existing unchanged builder,
    # not kernel overrides. The source patch remains in the delivered native tree.
    dg_swiglu._VENDOR = vendor
    dg_swiglu._PKG = vendor / dg_swiglu._PKG.name
    return dg_swiglu


def prepare(spec):
    dg = bind_cache(spec)
    dg.build()
    if not spec["scope"].get("required_native_swiglu", False):
        return {"status": "PASS", "native_required": False, "prefill_cache": str(dg._PKG)}
    from enginetailor.backends import native_swiglu as native
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    artifact = cache / "enginetailor/swiglu/sm_103" / native.source_digest() / "libenginetailor_swiglu.so"
    if not artifact.is_file():
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", ENGINETAILOR_SWIGLU_ARCH="sm_103")
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        subprocess.run(["bash", str(native._NATIVE_ROOT / "build.sh")], env=env, check=True)
    native._verify_sm103_artifact(artifact)
    return {"status": "PASS", "artifact": str(artifact), "source_sha256": native.source_digest(),
            "prefill_cache": str(dg._PKG)}


def check(spec, root, digest):
    import torch

    from enginetailor.capability import class_token

    if os.environ.get("CUDA_VISIBLE_DEVICES") in {None, "", "-1"} or not torch.cuda.is_available():
        raise ValueError("run through the published entry's GPU broker")
    if torch.cuda.device_count() != 1:
        raise ValueError("one admitted device required")
    p = torch.cuda.get_device_properties(0)
    observed = {"device_name": class_token((p.major, p.minor)), "memory_bytes": p.total_memory}
    if (p.major, p.minor) != (10, 3) or observed != spec["delivery"]["hardware"]:
        raise ValueError(f"hardware differs from the qualified SM103 target: {observed}")
    d = spec["delivery"]
    dg = bind_cache(spec)
    stamp = dg._PKG / ".enginetailor-swiglu-stamp"
    expected_stamp = dg._stamp_key(dg._apply_impl((dg._PATCH_DIR / "sm100_store_cd_swiglu.cuh").read_text()))
    if not stamp.is_file() or stamp.read_text() != expected_stamp:
        raise ValueError("source-fused prefill cache unavailable; run run.py prepare first")
    if not sys.version.split()[0].startswith(d["python"] + "."):
        raise ValueError("Python differs from the target lock")
    base = Path(os.environ["ENGINETAILOR_TARGET_SPEC"]).parent
    for line in (base / d["requirements"]).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, expected = line.strip().split("==", 1)
        if importlib.metadata.version(name) != expected:
            raise ValueError(f"dependency differs from target lock: {name}")
    from enginetailor.backends import native_swiglu as native
    info = native.availability()
    if spec["scope"].get("required_native_swiglu", False) and not native.sm103_decode_available():
        raise ValueError("qualified native SwiGLU unavailable; run run.py prepare before device work")
    return {"status": "PASS", "hardware": observed, "snapshot_sha256": digest,
            "selected_variant": "public", "native_swiglu": info, "torch": torch.__version__,
            "prefill_cache": str(dg._PKG)}


def inputs(cases, tokenizer, generation):
    ids = [case["id"] for case in cases]
    if not cases or len(set(ids)) != len(ids):
        raise ValueError("questions require nonempty unique case ids")
    result = []
    for case in cases:
        question = case["question"]
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be nonempty text")
        envelope = ("<|im_start|>user\n" + question + " /no_think"
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        prompt = tokenizer.encode(envelope).ids
        if not prompt or len(prompt) + generation["max_new_tokens"] > generation["max_context"]:
            raise ValueError("question exceeds the qualified context budget")
        result.append({"id": case["id"], "prompt_token_ids": prompt})
    return result


def infer(spec, root, digest, cases):
    import torch
    from tokenizers import Tokenizer
    from enginetailor.models.qwen3.loader import load_qwen3
    from enginetailor.models.qwen3.model import Qwen3
    from enginetailor.models.qwen3.graph_decode import GraphDecoder
    from enginetailor.backends import native_swiglu as native
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    prepared = inputs(cases, tokenizer, GENERATION)
    eos = json.loads((root / "generation_config.json").read_text())["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]
    if not eos or any(type(i) is not int or i < 0 for i in eos):
        raise ValueError("checkpoint must declare valid EOS tokens")
    cfg, weights = load_qwen3(str(root), device="cuda", dtype=torch.bfloat16)
    if any(w.is_floating_point() and w.dtype != torch.bfloat16 for w in weights.values()):
        raise ValueError("selected weights must remain BF16")
    model = Qwen3(cfg, weights, "cuda")
    answers, before = [], native.CALL_COUNT
    with torch.inference_mode():
        for case in prepared:
            decoder = GraphDecoder(model, GENERATION["max_context"])
            try:
                token = int(decoder.prefill(torch.tensor(case["prompt_token_ids"], device="cuda")))
                tokens = [token]
                if token not in eos:
                    decoder.capture(token)
                    for _ in range(GENERATION["max_new_tokens"] - 1):
                        token = int(decoder.step(token))
                        tokens.append(token)
                        if token in eos:
                            break
                answers.append({**case, "token_ids": tokens, "text": tokenizer.decode(tokens, skip_special_tokens=True),
                                "raw_text": tokenizer.decode(tokens, skip_special_tokens=False),
                                "finish_reason": "eos" if tokens[-1] in eos else "length"})
            finally:
                torch.cuda.synchronize()
                del decoder
    calls = native.CALL_COUNT - before
    if spec["scope"].get("required_native_swiglu", False) and any(len(a["token_ids"]) > 1 for a in answers) and calls <= 0:
        raise ValueError("public decode did not reach the required native implementation")
    return {"selected_variant": "public", "snapshot_sha256": digest, "generation": GENERATION,
            "native_prepare_calls": calls, "answers": answers}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "infer", "gate", "control", "bench"))
    parser.add_argument("--variant", default="public")
    parser.add_argument("--prompt")
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    spec = load()
    if args.variant != spec["selected_variant"]:
        parser.error("implementation differs from the published selection")
    if args.action == "prepare":
        print("PREPARE_JSON " + json.dumps(prepare(spec), sort_keys=True)); return
    root, digest = snapshot(spec)
    report = check(spec, root, digest)
    if args.action == "check":
        print("CHECK_JSON " + json.dumps(report, sort_keys=True)); return
    if args.action in {"gate", "control"}:
        from enginetailor.models.qwen3 import gate
        sys.argv = [gate.__file__, "128"]
        if args.action == "control": sys.argv.append("--negative-control")
        # Same protected judge, in this initialized process so cache ownership
        # does not revert to a writable vendor directory inside the source tree.
        gate.main()
        return
    if args.action == "bench":
        scope = spec["scope"]
        from enginetailor.models.qwen3 import bench_pp_tg
        cmd = ["--arch", "qwen3",
               "--model", "Qwen/Qwen3-4B", "--depths", ",".join(map(str, scope["depths"])),
               "--n-gen", str(scope["steps"]), "--warmup", str(scope["warmup"]),
               "--repeats", str(scope["repeats"]), "--engine", "enginetailor", "--json", "--no-record"]
        output = io.StringIO()
        with redirect_stdout(output):
            code = bench_pp_tg.main(cmd)
        text = output.getvalue()
        print(text, end="")
        if code: raise SystemExit(code)
        rows = [json.loads(line) for line in text.splitlines() if line.startswith('{"rows":')]
        if len(rows) != 1 or len(rows[0]["rows"]) != 2 * len(scope["depths"]):
            raise ValueError("benchmark lacks the complete declared workload board")
        print("BENCHMARK_JSON " + json.dumps(rows[0])); return
    if args.questions:
        suite = json.loads(args.questions.read_text())
        if any(suite[k] != GENERATION[k] for k in ("max_new_tokens", "max_context")):
            raise ValueError("question suite generation differs from the target")
        cases = suite["cases"]
    elif args.prompt:
        cases = [{"id": "question", "question": args.prompt}]
    else:
        parser.error("infer requires a question")
    result = infer(spec, root, digest, cases)
    if args.output:
        with args.output.open("x") as out:
            json.dump(result, out, ensure_ascii=False, indent=2); out.write("\n")
    for answer in result["answers"]: print(answer["text"])


if __name__ == "__main__":
    main()
