"""Independent Transformers/PyTorch BF16 MPS oracle and one-time capture."""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import platform
import subprocess
import time
from pathlib import Path

from .contract import (SUITE_PATH, canonical_hash, fixed_inputs, load_tokenizer,
                       read_suite, sha256_file, snapshot_identity)


class Reference:
    def __init__(self, snapshot_path):
        import torch
        from transformers import LlamaForCausalLM
        if not torch.backends.mps.is_available():
            raise RuntimeError("the registered oracle requires Apple MPS")
        self.torch = torch
        # Explicit architecture and eager attention: no remote code or model-factory fallback.
        self.model = LlamaForCausalLM.from_pretrained(
            str(snapshot_path), local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="eager").to("mps").eval()
        self.cache = None

    def _forward(self, ids):
        torch = self.torch
        with torch.inference_mode():
            result = self.model(input_ids=torch.tensor([ids], dtype=torch.long, device="mps"),
                                past_key_values=self.cache, use_cache=True, logits_to_keep=1)
            self.cache = result.past_key_values
            token = int(result.logits[0, -1].argmax().item())
            torch.mps.synchronize()
            return token

    def prefill_top1(self, prompt_ids):
        self.cache = None
        return self._forward(prompt_ids)

    def decode_top1(self, token):
        return self._forward([token])

    def close(self):
        self.cache = None
        self.model = None
        gc.collect()
        self.torch.mps.empty_cache()


def capture(snapshot, suite_path, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("a frozen original corpus is never overwritten")
    suite = read_suite(suite_path)
    tokenizer = load_tokenizer(snapshot)
    inputs = fixed_inputs(suite, snapshot, tokenizer=tokenizer)
    identity = snapshot_identity(snapshot)
    root = Path(__file__).resolve().parents[3]
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    model = Reference(snapshot)
    records = []
    try:
        for case in inputs["cases"]:
            started = time.time()
            token = model.prefill_top1(case["prompt_token_ids"])
            tokens = []
            for index in range(256):
                tokens.append(token)
                if token in inputs["eos_token_ids"] or index == 255:
                    break
                token = model.decode_top1(token)
            answer = {"token_ids": tokens, "text": tokenizer.decode(tokens, skip_special_tokens=True),
                      "finish_reason": "eos" if tokens[-1] in inputs["eos_token_ids"] else "length"}
            records.append({"id": case["id"], "language": case["language"],
                            "category": case["category"], "prompt_token_ids": case["prompt_token_ids"],
                            **answer, "output_sha256": canonical_hash(answer)})
            print(json.dumps({"case": case["id"], "tokens": len(tokens),
                              "seconds": time.time() - started, "finish_reason": answer["finish_reason"]}), flush=True)
    finally:
        model.close()
    corpus = {"schema_version": 1, "suite_sha256": sha256_file(suite_path),
              "snapshot": identity, "source_commit": source,
              "oracle_source_sha256": sha256_file(__file__),
              "hardware": {"platform": platform.platform(), "machine": platform.machine(),
                           "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()},
              "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "tokenizers")},
              "generation": inputs["generation"], "eos_token_ids": inputs["eos_token_ids"], "cases": records}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(corpus, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    receipt = {"schema_version": 1, "corpus": str(output), "corpus_sha256": sha256_file(output),
               "suite_sha256": corpus["suite_sha256"], "source_commit": source,
               "snapshot_manifest_sha256": identity["manifest_sha256"]}
    with output.with_suffix(".receipt.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(json.dumps(receipt), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--suite", default=str(SUITE_PATH))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    capture(args.snapshot, args.suite, args.output)


if __name__ == "__main__":
    main()
