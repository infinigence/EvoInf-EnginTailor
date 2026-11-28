"""Sampling -- the last step of the transformer: logits -> a token id.

Greedy (argmax) is deterministic and boring. Real generation samples from the
distribution, shaped by three knobs:

  temperature  divides the logits. <1 sharpens (more greedy), >1 flattens (more
               random), 0 == pure greedy.
  top_k        keep only the k highest-prob tokens, renormalize.
  top_p        keep the smallest set of tokens whose probability sums to >= p
               ("nucleus"), renormalize.

Unlike rmsnorm/attention, this op is STOCHASTIC, so you can't check it against a
reference by numerical equality. You verify it by its *properties* instead --
see the self-test in __main__. That distinction (deterministic -> equality test,
stochastic -> property test) is worth carrying to any op you write.
"""

from __future__ import annotations

import torch


def sample(logits, temperature=1.0, top_k=0, top_p=1.0, generator=None):
    """logits: (B, vocab). Returns (B,) sampled token ids."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1)  # greedy

    logits = logits.float() / temperature

    if top_k and top_k > 0:
        k = min(top_k, logits.shape[-1])
        kth = torch.topk(logits, k, dim=-1).values[:, -1:]  # (B,1)
        logits = logits.masked_fill(logits < kth, float("-inf"))

    probs = logits.softmax(dim=-1)

    if top_p < 1.0:
        sp, si = probs.sort(dim=-1, descending=True)
        cum = sp.cumsum(dim=-1)
        # Keep a token if the cumulative mass BEFORE it is still < top_p; this
        # always keeps the top-1 and stops once the nucleus fills.
        keep = (cum - sp) < top_p
        sp = sp * keep
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
        probs = probs / probs.sum(dim=-1, keepdim=True)

    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    logits = torch.randn(1, 1000, device=dev)
    g = torch.Generator(device=dev)

    # property 1: temperature 0 == argmax
    greedy = int(sample(logits, temperature=0.0)[0])
    assert greedy == int(logits.argmax()), "temp=0 must equal argmax"

    # property 2: top_k=1 (any temp) == argmax (only one token survives)
    tk1 = int(sample(logits, temperature=1.0, top_k=1, generator=g.manual_seed(1))[0])
    assert tk1 == int(logits.argmax()), "top_k=1 must equal argmax"

    # property 3: diversity grows with temperature
    def distinct(temp, top_p=1.0):
        draws = [int(sample(logits, temperature=temp, top_p=top_p,
                            generator=g.manual_seed(i))[0]) for i in range(200)]
        return len(set(draws))

    lo, hi = distinct(0.3), distinct(1.5)
    assert lo < hi, f"higher temp should be more diverse ({lo} !< {hi})"

    # property 4: top_p keeps the nucleus small
    tp = distinct(1.0, top_p=0.5)
    assert tp <= distinct(1.0, top_p=1.0), "top_p<1 must not increase diversity"

    print(f"sampling self-test PASSED  "
          f"(greedy={greedy}, distinct@0.3={lo}, @1.5={hi}, @top_p0.5={tp})")
