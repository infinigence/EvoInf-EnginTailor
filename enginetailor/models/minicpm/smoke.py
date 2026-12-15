"""CPU-only contract/scorer rehearsal; never hardware qualification."""
from .gate import score


def main():
    cases = [{"id": lang, "language": lang, "token_ids": [1, 2, 3]} for lang in ("zh", "en")]
    assert score(cases, {c["id"]: c["token_ids"] for c in cases})["passed"]
    assert not score(cases, {c["id"]: [4, 5, 6] for c in cases})["passed"]
    print("MiniCPM trusted scorer CPU smoke PASS (not target qualification)")


if __name__ == "__main__":
    main()
