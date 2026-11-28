"""Teacher-forced reference scoring of a candidate trajectory (independent of oMLX).

Runs in the oracle environment (torch + transformers), never in the gate's own
process, and imports nothing from oMLX, MLX or this package.  The forward pass
is transformers' publisher implementation ``Inkling2LoopForConditionalGeneration``
on the BF16 reference checkpoint, eager attention, prefill in 1024-token chunks
-- the same producer as the frozen oracle (``testdata/inkling2-oracle.json``).

For every prompt the candidate's 128 generated pieces are walked in order.  At
each position the expected token is the workload rule the oracle used:

* while a forced close sequence is pending, the forced token;
* otherwise the reference argmax given the *candidate's* prefix, and if that
  argmax is the think-start token the close sequence is queued after it.

A position matches when the candidate's piece equals the decoded expected
token.  The next input is the candidate's own token (teacher forcing on the
candidate trajectory): the expected id when the piece matched, else the
reference top-k token that decodes to the candidate's piece; a piece no
top-k token decodes to (for example a corrupted value) is unresolved, scored a
mismatch, and the expected id is fed in its place.

The prompt is tokenized here with the checkpoint's own chat template and must
equal the ids the server reported, so a tokenizer drift fails loudly instead of
being scored.

Usage: python -I reference_scorer.py REQUEST_JSON RESULT_JSON
"""

import json
import sys
import time
from pathlib import Path

FORCE = (200010, 200001, 200004)  # <|end_message|><|message_model|><|content_text|>
THINK_START = 200008               # <|content_thinking|>
CHUNK = 1024
TOPK = 50
SCHEMA = "enginetailor.inkling2-tf-score.v1"


def main(request_path: str, result_path: str) -> int:
    # Heavy imports stay inside main: this module runs only in the reference
    # interpreter, and the lane's own import sweep has no torch.
    import torch
    from transformers import AutoTokenizer, DynamicCache, Inkling2LoopForConditionalGeneration

    request = json.loads(Path(request_path).read_text())
    checkpoint = request["checkpoint"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    started = time.time()
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map=device, attn_implementation="eager"
    ).eval()
    load_seconds = time.time() - started

    @torch.no_grad()
    def step(ids, cache, position):
        inputs = torch.tensor([ids], device=device)
        positions = torch.arange(position, position + len(ids), device=device)[None]
        out = model(input_ids=inputs, position_ids=positions, past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
        return out.logits[0, -1].float()

    results = {}
    for item in request["prompts"]:
        encoded = tokenizer.apply_chat_template(item["messages"], tokenize=True)
        prompt_ids = list(encoded if isinstance(encoded, list) else encoded["input_ids"])
        if prompt_ids != list(item["server_prompt_ids"]):
            raise SystemExit(
                f"prompt {item['id']}: reference chat tokenization differs from the "
                f"server's ({len(prompt_ids)} vs {len(item['server_prompt_ids'])} ids)"
            )
        cache = DynamicCache(config=model.config.get_text_config())
        for start in range(0, len(prompt_ids), CHUNK):
            logits = step(prompt_ids[start:start + CHUNK], cache, start)
        position, queue, rows = len(prompt_ids), list(FORCE), []
        for index, piece in enumerate(item["pieces"]):
            top = torch.topk(logits, TOPK)
            reference_top1 = int(top.indices[0])
            if queue:
                expected, forced = queue.pop(0), True
            else:
                expected, forced = reference_top1, False
                if expected == THINK_START:
                    queue = list(FORCE)
            expected_piece = tokenizer.decode([expected])
            match = piece == expected_piece
            if match:
                fed, rank = expected, 0 if not forced else None
            else:
                fed, rank = expected, None
                for r, token in enumerate(top.indices.tolist()):
                    if tokenizer.decode([token]) == piece:
                        fed, rank = token, r
                        break
            gap = float(top.values[0] - logits[fed]) if not forced else None
            rows.append({"i": index, "match": match, "forced": forced, "rank": rank,
                         "resolved": match or rank is not None, "gap": gap,
                         "expected": expected_piece})
            logits = step([fed], cache, position)
            position += 1
        matches = sum(row["match"] for row in rows)
        results[item["id"]] = {
            "positions": len(rows),
            "matches": matches,
            "top1_percent": 100.0 * matches / len(rows) if rows else 0.0,
            "mismatches": [row for row in rows if not row["match"]],
        }
    Path(result_path).write_text(json.dumps({
        "schema": SCHEMA,
        "implementation": "transformers Inkling2LoopForConditionalGeneration, eager, BF16, "
                          "teacher-forced on the candidate trajectory",
        "torch": torch.__version__,
        "device": device,
        "load_seconds": round(load_seconds, 1),
        "elapsed_seconds": round(time.time() - started, 1),
        "prompts": results,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
