"""CPU-only request and probability contract smoke; no model qualification."""
from .contract import validate_probabilities, validate_record, read_json


def main():
    row = {"state": "Checkout is unavailable.", "questions": {"outage": {"type": "noul"}}}
    validate_record(row)
    validate_probabilities(row, {"outage": {"true": .75, "false": .25}})
    bad = [{"outage": {"true": float("nan"), "false": .25}},
           {"outage": {"true": True, "false": 0}}, {},
           {"outage": {"true": .75, "false": .3}}]
    for probabilities in bad:
        try:
            validate_probabilities(row, probabilities)
        except ValueError:
            continue
        raise AssertionError("invalid probabilities were accepted")
    for text in ['{"id":1,"id":2}', '{"x":NaN}']:
        try:
            read_json(text)
        except ValueError:
            continue
        raise AssertionError("invalid JSON accepted")
    for field in ("max_state_tokens", "truncate", "images", "videos"):
        try:
            validate_record(row | {field: 1})
        except ValueError:
            continue
        raise AssertionError("unsupported request field accepted")
    print("SMOKE PASS; Clef CPU contract checks only")


if __name__ == "__main__":
    main()
