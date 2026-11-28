"""Local Qwen3 snapshot, BF16, one request on a SM103. No implicit downloads."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json

import torch

from enginetailor.checkpoint import verify_snapshot

from .engine import Binding, Qwen3B1
from .generate import generate


def _prompt_ids(tokenizer, prompt: str, *, plain: bool) -> list[int]:
    if plain:
        ids = tokenizer.encode(prompt)
    else:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
        )
    if isinstance(ids, Mapping):
        ids = ids.get("input_ids")
    if (
        not isinstance(ids, (list, tuple))
        or not ids
        or any(type(token) is not int or token < 0 for token in ids)
    ):
        raise TypeError("tokenizer must return a nonempty flat sequence of token IDs")
    return list(ids)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--sha256-manifest", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument(
        "--norm",
        choices=("reference", "torch_fused", "flashinfer"),
        default="flashinfer",
    )
    parser.add_argument(
        "--rope", choices=("reference", "flashinfer"), default="flashinfer"
    )
    parser.add_argument("--qk", choices=("separate", "sgl-fused"), default="separate")
    parser.add_argument("--prefill-qk-store", action="store_true")
    parser.add_argument(
        "--mlp",
        choices=("torch", "flashinfer-swiglu", "sgl-swiglu"),
        default="flashinfer-swiglu",
    )
    parser.add_argument("--no-graph", action="store_true")
    args = parser.parse_args(argv)
    if args.max_new_tokens < 0 or (args.capacity is not None and args.capacity <= 0):
        parser.error("token count must be nonnegative and capacity positive")
    snapshot = verify_snapshot(args.snapshot, args.sha256_manifest)
    device = torch.device(args.device)
    if (
        device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability(device) != (10, 3)
        or "SM103" not in torch.cuda.get_device_name(device).upper()
    ):
        raise RuntimeError(
            "deployment requires SM103 (sm_103); CPU fixtures use the Python API"
        )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot), local_files_only=True, trust_remote_code=False
    )
    ids = _prompt_ids(tokenizer, args.prompt, plain=args.plain)
    binding = Binding(
        norm=args.norm,
        rope=args.rope,
        qk=args.qk,
        prefill_mlp=args.mlp,
        decode_mlp=args.mlp,
        prefill_qk_store=args.prefill_qk_store,
        decode_graph=not args.no_graph,
    )
    engine = Qwen3B1.load(snapshot, binding=binding, device=device)
    eos = tokenizer.eos_token_id
    config = snapshot / "generation_config.json"
    if config.exists():
        eos = json.loads(config.read_text()).get("eos_token_id", eos)
    eos = () if eos is None else ((eos,) if isinstance(eos, int) else eos)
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
