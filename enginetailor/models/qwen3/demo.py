"""Run the whole loop for every op. This is what SGLang makes you spin up a GPU
cluster to do; here it runs in a couple of seconds, on GPU if you have one and
CPU if you don't.

    python -m enginetailor.models.qwen3.demo            # auto-detect: cuda if available, else cpu
    python -m enginetailor.models.qwen3.demo cpu        # force cpu

For each op it prints check (correct?) + bench (fast?) for every variant, versus
the reference oracle. That table is the entire optimize-a-kernel feedback loop.
"""

import sys

import torch

from enginetailor.ops.registry import OP_REGISTRY

# Compatibility for callers that imported the old demo plan. The inventory and
# shapes now come from the canonical registry instead of a second hand-kept list.
PLAN = [(registered.op, registered.demo_shape) for registered in OP_REGISTRY]


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else ("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print("enginetailor :: op harness  (comprehend -> change -> verify -> measure)")
    print(f"device = {device}")
    print("=" * 72)
    for op, shape in PLAN:
        print()
        op.report({**shape, "device": device})
    print()
    print("Each row: does it match the reference (OK/FAIL) and how fast (xN).")
    print("To optimize: add a variant to the op, rerun this. Green + >1.00x = win.")


if __name__ == "__main__":
    main()
