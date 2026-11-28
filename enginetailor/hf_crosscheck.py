"""Independent cross-check of a NEW family oracle against a reference stack.

A bring-up worker writes both the oracle and the candidate.  Comparing the two
proves only that they agree with each other.  In ``runs/llama31-8b-sm100-bringup``
that is exactly what happened: the reported 127/128 was candidate-vs-its-own
new oracle, while the oracle itself agreed with Hugging Face on 125/128 = 97.7%
— below the bar.  The bring-up was ENABLE'd and then overturned in review.

So a new oracle owes one number: **its own agreement with an independently
loaded reference implementation.**  This module is the shared machinery for
producing that number, in the two comparison classes the repo actually uses:

    discrete   token top-1 agreement          (LLM families: bar 0.98)
    continuous relative L2 + cosine           (VLA / world models: 8e-3, 0.999)

It is a library, not a gate.  A family wires it from its own
``enginetailor/gate_<fam>.py`` (or a ``gate_<fam>_hf.py`` bootstrap) — there is no
registry here, and nothing in this file knows about any specific model.  See
``enginetailor/gate_llama_hf.py`` for a worked example of the surrounding flow: load the
reference, record a trajectory, free it, then build the enginetailor path.

The verdict line is deliberately ``HF BOOTSTRAP PASS|FAIL``, which does NOT
match ``orchestrate/acceptance_runner.py``'s verdict pattern.  A bootstrap
check is not an acceptance authority (``orchestrate/gate_registry.py:17-19``).
"""

from __future__ import annotations

from dataclasses import dataclass

TOP1_BAR = 0.98
REL_L2_BAR = 8e-3
COSINE_BAR = 0.999


@dataclass(frozen=True)
class Check:
    label: str
    metric: str
    value: float
    bar: float
    n: int
    ok: bool
    detail: str = ""

    def line(self) -> str:
        verdict = "PASS" if self.ok else "FAIL"
        if self.metric == "top1":
            got = f"{int(round(self.value * self.n))}/{self.n} = {self.value:.1%}"
            bar = f"bar {self.bar:.0%}"
        else:
            got = f"{self.value:.3e} over n={self.n}"
            bar = f"bar {self.bar:.3e}"
        tail = f"; {self.detail}" if self.detail else ""
        return f"  {verdict}  {self.label}: {got} ({bar}){tail}"


def compare_tokens(
    predicted: list[int],
    reference: list[int],
    *,
    label: str,
    bar: float = TOP1_BAR,
) -> Check:
    """Teacher-forced top-1 agreement. `predicted` and `reference` are aligned."""

    if not reference:
        raise ValueError("reference trajectory is empty")
    if len(predicted) != len(reference):
        raise ValueError(
            f"length mismatch: predicted {len(predicted)} vs reference {len(reference)}"
        )
    agree = sum(int(a == b) for a, b in zip(predicted, reference))
    mismatches = [i for i, (a, b) in enumerate(zip(predicted, reference)) if a != b]
    fraction = agree / len(reference)
    shown = mismatches[:8]
    detail = ""
    if mismatches:
        more = "" if len(mismatches) <= 8 else f" (+{len(mismatches) - 8} more)"
        detail = f"mismatch steps {shown}{more}"
    return Check(
        label=label,
        metric="top1",
        value=fraction,
        bar=bar,
        n=len(reference),
        ok=fraction >= bar,
        detail=detail,
    )


def compare_tensors(
    candidate,
    reference,
    *,
    label: str,
    rel_l2_bar: float = REL_L2_BAR,
    cosine_bar: float = COSINE_BAR,
) -> list[Check]:
    """Continuous-output agreement: relative L2 and cosine, both must pass.

    Use this when the family emits actions, latents, or frames rather than
    tokens — top-1 does not apply (see enginetailor/gate_pi05.py, enginetailor/gate_walloss.py).
    """

    import torch

    a = candidate.detach().to(torch.float32).flatten()
    b = reference.detach().to(torch.float32).flatten()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: candidate {a.shape} vs reference {b.shape}")
    denom = torch.linalg.vector_norm(b)
    if float(denom) == 0.0:
        raise ValueError("reference tensor is all zeros; cannot form a relative error")
    rel_l2 = float(torch.linalg.vector_norm(a - b) / denom)
    cosine = float(
        torch.nn.functional.cosine_similarity(a[None], b[None], dim=1).squeeze()
    )
    n = int(a.numel())
    return [
        Check(f"{label} rel-L2", "rel_l2", rel_l2, rel_l2_bar, n, rel_l2 <= rel_l2_bar),
        Check(f"{label} cosine", "cosine", cosine, cosine_bar, n, cosine >= cosine_bar),
    ]


def report(checks: list[Check], *, title: str, reference: str) -> int:
    """Print the uniform block and return a process exit code.

    `reference` names what was compared against — the whole point is that it is
    NOT the oracle under test (e.g. "transformers 4.x AutoModelForCausalLM").
    """

    if not checks:
        raise ValueError("no checks to report")
    print("=" * 72)
    print(f"enginetailor :: {title}")
    print(f"  reference implementation: {reference}")
    print("=" * 72)
    for check in checks:
        print(check.line())
    print("=" * 72)
    if all(c.ok for c in checks):
        print("HF BOOTSTRAP PASS — this oracle is eligible to become infrastructure.")
        return 0
    print("HF BOOTSTRAP FAIL — do not accept or optimize against this oracle.")
    return 1
