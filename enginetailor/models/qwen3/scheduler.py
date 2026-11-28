"""Continuous batching: keep the decode batch full under a stream of requests.

    python -m enginetailor.models.qwen3.scheduler

Fixed batching (bench_batch.py) decodes B sequences that all start and end
together. Real serving isn't like that: requests arrive over time and finish at
different lengths. Continuous batching runs a fixed pool of `capacity` slots and,
every step, evicts finished sequences and admits waiting ones into the freed
slots -- so the expensive batched decode stays full instead of draining.

The decode step is the captured CUDA graph from BatchedGraphDecoder (always B
slots wide). The scheduler just decides, per slot per step: who's active, what
token feeds in, and at what position. Idle slots are parked (token 0, pos 0) and
their output ignored.
"""

from __future__ import annotations

import os
import sys
import time
from collections import deque

import torch
from tokenizers import Tokenizer

from enginetailor.models.qwen3.graph_decode import BatchedGraphDecoder
from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
from enginetailor.models.qwen3.model import Qwen3
from enginetailor.models.qwen3.run import EOS_IDS, chat_prompt


class Scheduler:
    def __init__(self, model, capacity, max_len, max_new=200):
        self.model = model
        self.B = capacity
        self.max_len = max_len
        self.max_new = max_new
        self.dec = BatchedGraphDecoder(model, capacity, max_len)
        self.dec.capture([0] * capacity)  # capture the decode graph (empty state)

        self.slot_req = [None] * capacity        # req_id occupying each slot
        self.tok = [0] * capacity                # current input token per slot
        self.pos = [0] * capacity                # current sequence length per slot
        self.outputs = {}                        # req_id -> generated token ids
        self.queue = deque()                     # waiting (req_id, prompt_ids)
        self.n_tokens = 0                        # total decoded (throughput)

    def submit(self, req_id, prompt_ids):
        self.queue.append((req_id, prompt_ids))

    def _admit(self):
        for s in range(self.B):
            if self.slot_req[s] is None and self.queue:
                req_id, ids = self.queue.popleft()
                length, first = self.dec.prefill_slot(s, ids)
                self.slot_req[s] = req_id
                self.pos[s] = length
                self.tok[s] = first
                self.outputs[req_id] = [first]

    def _busy(self):
        return any(r is not None for r in self.slot_req) or self.queue

    @torch.inference_mode()
    def run(self):
        self._admit()
        while self._busy():
            for s in range(self.B):
                if self.slot_req[s] is None:  # park idle slots
                    self.tok[s], self.pos[s] = 0, 0
            nxt = self.dec.replay(self.tok, self.pos)
            for s in range(self.B):
                rid = self.slot_req[s]
                if rid is None:
                    continue
                t = nxt[s]
                self.outputs[rid].append(t)
                self.tok[s] = t
                self.pos[s] += 1
                self.n_tokens += 1
                done = (t in EOS_IDS or len(self.outputs[rid]) >= self.max_new
                        or self.pos[s] >= self.max_len - 1)
                if done:
                    self.slot_req[s] = None  # free the slot
            self._admit()  # refill freed slots immediately
        return self.outputs


def main():
    device = "cuda"
    capacity = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    model_dir = find_model_dir("Qwen/Qwen3-4B")
    cfg, weights = load_qwen3(model_dir, device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))

    questions = [
        "What is the capital of France? /no_think",
        "Name a primary color. /no_think",
        "What is 2+2? /no_think",
        "What language is spoken in Brazil? /no_think",
        "What is the tallest mountain on Earth? /no_think",
        "Who wrote Romeo and Juliet? /no_think",
        "What gas do plants breathe in? /no_think",
        "What is the chemical symbol for water? /no_think",
    ]
    sched = Scheduler(model, capacity, max_len=160, max_new=48)
    for i, q in enumerate(questions):
        sched.submit(i, torch.tensor(tok.encode(chat_prompt(q)).ids, device=device))

    print(f"serving {len(questions)} requests through {capacity} slots (continuous batching)\n")
    torch.cuda.synchronize(); t0 = time.perf_counter()
    outputs = sched.run()
    torch.cuda.synchronize(); dt = time.perf_counter() - t0

    # Self-check: every submitted request produced an answer; no slot left busy.
    assert len(outputs) == len(questions), (
        f"scheduler dropped requests: got {len(outputs)} / {len(questions)}"
    )
    assert all(rid is None for rid in sched.slot_req), "slots not freed after run"
    assert all(len(outputs[i]) >= 1 for i in range(len(questions))), "empty output"
    # Cross-talk smoke: full decoded answers must not all be identical.
    answers = [
        tok.decode([t for t in outputs[i] if t not in EOS_IDS]).strip()
        for i in range(len(questions))
    ]
    assert len(set(answers)) > 1, (
        "all requests produced identical answers — likely a slot / KV bug"
    )

    for i, q in enumerate(questions):
        ans = tok.decode([t for t in outputs[i] if t not in EOS_IDS]).strip().replace("\n", " ")
        print(f"  Q: {q.replace(' /no_think','')}\n  A: {ans}\n")
    print(f"[{len(questions)} requests, {sched.n_tokens} tokens in {dt:.2f}s "
          f"= {sched.n_tokens/dt:.0f} tok/s, capacity={capacity}]")
    print("scheduler self-check: PASS")


if __name__ == "__main__":
    main()
