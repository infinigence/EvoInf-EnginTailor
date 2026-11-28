"""Run Qwen3.5-2B end to end (eager oracle path).

    python -m enginetailor.models.qwen35.run "What is the capital of France?"
"""

from __future__ import annotations

import os
import sys
import time

import torch
from tokenizers import Tokenizer

from enginetailor.models.qwen35.loader import find_model_dir, load_qwen35
from enginetailor.models.qwen35.model import HybridCache, Qwen35

EOS_IDS = {248044, 151643, 151645}  # Qwen3.5 eos + legacy specials


def chat_prompt(user):
    return f"<|im_start|>user\n{user}\n<|im_start|>assistant\n"


def main():
    user = sys.argv[1] if len(sys.argv) > 1 else "What is the capital of France?"
    max_new = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    device = "cuda"
    repo = os.environ.get("ENGINETAILOR_MODEL_REPO", "Qwen/Qwen3.5-2B")

    model_dir = find_model_dir(repo)
    print(f"loading {repo} from {model_dir} ...")
    t0 = time.perf_counter()
    cfg, weights = load_qwen35(model_dir, device=device, dtype=torch.bfloat16)
    model = Qwen35(cfg, weights, device)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    torch.cuda.synchronize()
    print(f"loaded in {time.perf_counter() - t0:.1f}s  layers={model.n_layers}\n")

    ids = tok.encode(chat_prompt(user)).ids
    input_ids = torch.tensor(ids, device=device)
    max_len = len(ids) + max_new + 8
    cache = HybridCache(model, max_len)

    print(f"user> {user}\nassistant> ", end="", flush=True)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = model.forward(input_ids, cache)
        next_id = int(logits[-1].argmax())
    torch.cuda.synchronize()
    prefill_t = time.perf_counter() - t0
    out = [next_id]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    one = torch.empty(1, dtype=torch.long, device=device)
    with torch.inference_mode():
        for _ in range(max_new - 1):
            if next_id in EOS_IDS:
                break
            one[0] = next_id
            logits = model.forward(one, cache)
            next_id = int(logits[-1].argmax())
            out.append(next_id)
    torch.cuda.synchronize()
    decode_t = time.perf_counter() - t0

    text = tok.decode([t for t in out if t not in EOS_IDS]).strip()
    print(text.replace("\n", " "))
    n_dec = max(len(out) - 1, 1)
    print(
        f"\n[prefill {len(ids)} tok in {prefill_t:.2f}s | "
        f"decode {n_dec} tok in {decode_t:.2f}s = {n_dec / decode_t:.1f} tok/s]",
        flush=True,
    )


if __name__ == "__main__":
    main()
