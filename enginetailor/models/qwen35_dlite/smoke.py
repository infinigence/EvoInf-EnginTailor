"""CPU-only checks of the Qwen3.5-4B + DLite rule and its control; no model, Metal or target qualification implied."""
from . import contract, gate


def oracle_case(case_id, language, argmax, margins):
    return {"id": case_id, "language": language, "trajectory": argmax, "fp32_argmax": argmax, "fp32_margin": margins}


def main():
    cases = [oracle_case("zh", "zh", list(range(100)), [2.0] * 100), oracle_case("en", "en", list(range(100)), [2.0] * 100)]
    exact = {c["id"]: list(c["fp32_argmax"]) for c in cases}
    assert gate.score(cases, exact)["passed"]
    two_off = {k: [t + (1 if i < 2 else 0) for i, t in enumerate(v)] for k, v in exact.items()}
    assert gate.score(cases, two_off)["passed"]
    one_language_drift = {"zh": [t + (1 if i < 3 else 0) for i, t in enumerate(exact["zh"])], "en": exact["en"]}
    assert not gate.score(cases, one_language_drift)["passed"]
    shifted = {k: [(t + 1) % contract.VOCAB for t in v] for k, v in exact.items()}
    assert not gate.score(cases, shifted)["passed"]
    print("QWEN35 DLITE CPU SMOKE PASS; the Metal gate remains separate")


if __name__ == "__main__":
    main()
