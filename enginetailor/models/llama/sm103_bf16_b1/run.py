"""Standalone local-snapshot CLI. No legacy model, serving or registry import."""

from __future__ import annotations

import argparse
import json

import torch

from enginetailor.checkpoint import verify_snapshot

from .engine import Binding, LlamaB1
from .generate import generate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--sha256-manifest", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--plain",
        action="store_true",
        help="tokenize raw prompt instead of applying the checkpoint chat template",
    )
    parser.add_argument(
        "--unfused-prefill",
        action="store_true",
        help="explicit rollback: disable FlashInfer RoPE and source-fused SwiGLU",
    )
    args = parser.parse_args(argv)
    if args.max_new_tokens < 0 or (args.capacity is not None and args.capacity <= 0):
        parser.error("token count must be nonnegative and capacity positive")
    snapshot = verify_snapshot(args.snapshot, args.sha256_manifest)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("this deployment entry requires an NVIDIA SM103 CUDA device")
    if (
        torch.cuda.get_device_capability(device) != (10, 3)
        or "SM103" not in torch.cuda.get_device_name(device).upper()
    ):
        raise RuntimeError(
            "this target requires SM103 (sm_103); CPU fixtures use the Python API"
        )
    config = json.loads((snapshot / "config.json").read_text())
    rope_scaling = config.get("rope_scaling") or {}
    expected_dims = dict(
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        hidden_size=4096,
        intermediate_size=14336,
        vocab_size=128256,
    )
    if (
        config.get("model_type") != "llama"
        or any(config.get(k) != v for k, v in expected_dims.items())
        or rope_scaling.get("rope_type", rope_scaling.get("type")) != "llama3"
    ):
        raise ValueError(
            "deployment requires Llama-3.1-8B architecture and llama3 RoPE"
        )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot), local_files_only=True, trust_remote_code=False
    )
    if args.plain:
        ids = tokenizer.encode(args.prompt)
    else:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            add_generation_prompt=True,
            tokenize=True,
        )
    binding = Binding(
        norm="flashinfer",
        prefill_rope=not args.unfused_prefill,
        source_swiglu=not args.unfused_prefill,
        decode_graph=True,
    )
    engine = LlamaB1.load(snapshot, binding=binding, device=device)
    eos = tokenizer.eos_token_id
    generation_path = snapshot / "generation_config.json"
    if generation_path.exists():
        eos = json.loads(generation_path.read_text()).get("eos_token_id", eos)
    eos = () if eos is None else ([eos] if isinstance(eos, int) else eos)
    result = generate(
        engine,
        torch.tensor(ids, device=device, dtype=torch.long),
        max_new_tokens=args.max_new_tokens,
        capacity=args.capacity,
        eos_token_ids=eos,
    )
    print(tokenizer.decode(result.token_ids, skip_special_tokens=True))
    return result


if __name__ == "__main__":
    main()
