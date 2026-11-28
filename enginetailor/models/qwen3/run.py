"""Run Qwen3-4B end to end: load weights, prefill a prompt, decode tokens.

    python -m enginetailor.models.qwen3.run "Explain what a KV cache is in one sentence."

This is the whole engine loop, in plain sight:
  prefill  -- run the prompt through the model once, fill the KV cache, take the
              last token's logits, pick the next token.
  decode   -- feed that one token back, attend over the whole cache, repeat.

Greedy sampling by default (deterministic). It reports prefill time and decode
tokens/sec so you can feel where the time goes -- decode is the token-at-a-time
part that dominates real serving.
"""

from __future__ import annotations

import os
import sys
import time

import torch
from tokenizers import Tokenizer

from enginetailor.models.qwen3.graph_decode import GraphDecoder
from enginetailor.kv_cache import KVCache
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3
from enginetailor.ops.sampling import sample

EOS_IDS = {151645, 151643}  # <|im_end|>, <|endoftext|>


def chat_prompt(user):
    # Qwen3 chat format. The tokenizer maps <|im_start|>/<|im_end|> to their
    # special ids automatically.
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def main():
    user = sys.argv[1] if len(sys.argv) > 1 else "Give me a haiku about GPUs."
    max_new = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    mode = sys.argv[3] if len(sys.argv) > 3 else "graph"  # "graph" (fast) | "eager"
    temperature = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0  # 0 = greedy
    top_p = float(sys.argv[5]) if len(sys.argv) > 5 else 0.9
    top_k = 40
    device = "cuda"

    # Sampling runs on the eager path (RNG inside a CUDA graph is a separate,
    # advanced topic); the fast graph path stays greedy-deterministic.
    if temperature > 0.0 and mode == "graph":
        print("(temperature > 0 -> using eager path; graph path is greedy)")
        mode = "eager"
    gen = torch.Generator(device=device).manual_seed(0)

    def pick(logits):
        if temperature > 0.0:
            return int(sample(logits[-1:], temperature, top_k, top_p, gen)[0])
        return int(logits[-1].argmax())

    model_dir = find_model_dir("Qwen/Qwen3-4B")
    print(f"loading Qwen3-4B from {model_dir} ...")
    t0 = time.perf_counter()
    cfg, weights = load_qwen3(model_dir, device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    torch.cuda.synchronize()
    print(f"loaded in {time.perf_counter() - t0:.1f}s\n")

    ids = tok.encode(chat_prompt(user)).ids
    input_ids = torch.tensor(ids, device=device)
    max_len = len(ids) + max_new + 8
    print(f"user> {user}\nassistant> ", end="", flush=True)

    if mode == "graph":
        # CUDA-graph decode: captured once, replayed per token (~17x faster).
        dec = GraphDecoder(model, max_len)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        next_id = dec.prefill(input_ids)
        dec.capture(next_id)
        torch.cuda.synchronize(); prefill_t = time.perf_counter() - t0
        out = [next_id]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(max_new - 1):
            if next_id in EOS_IDS:
                break
            next_id = dec.step(next_id)
            out.append(next_id)
        torch.cuda.synchronize(); decode_t = time.perf_counter() - t0
    else:
        # eager token-at-a-time (the launch-bound teaching baseline).
        cache = KVCache(model.n_layers, max_len, model.n_kv, model.head_dim, device, torch.bfloat16)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.inference_mode():
            logits = model.forward(input_ids, cache)
            next_id = pick(logits)
        torch.cuda.synchronize(); prefill_t = time.perf_counter() - t0
        out = [next_id]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.inference_mode():
            one = torch.empty(1, dtype=torch.long, device=device)
            for _ in range(max_new - 1):
                if next_id in EOS_IDS:
                    break
                one[0] = next_id
                logits = model.forward(one, cache)
                next_id = pick(logits)
                out.append(next_id)
        torch.cuda.synchronize(); decode_t = time.perf_counter() - t0

    text = tok.decode([t for t in out if t not in EOS_IDS])
    n_dec = len(out)
    print(text)
    print(
        f"\n[{mode} | prefill {len(ids)} tok in {prefill_t*1e3:.0f} ms | "
        f"decode {n_dec} tok in {decode_t:.2f}s = {n_dec/max(decode_t,1e-9):.1f} tok/s]"
    )


if __name__ == "__main__":
    main()
