"""Run complete Clef decisions (text, or text with images) from a local request JSON file."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

from .contract import DEFAULT_SNAPSHOT, read_json, validate_record


def _request_authority(record):
    contract_path = Path(__file__).resolve().parents[3] / ".task-contract.json"
    protocol = read_json(contract_path.read_text()).get("request_protocol", {}) if contract_path.is_file() else {}
    scope = protocol.get("validation_scope")
    ledger = os.environ.get("ENGINETAILOR_REQUEST_BUDGET")
    if scope in {"exploration", "reassessment"} and not ledger:
        raise ValueError("exploration/reassessment model calls require the shared round request ledger")
    if scope == "reassessment" and os.environ.get("ENGINETAILOR_REQUEST_ROLE") != "verifier":
        raise ValueError("reassessment workers have zero actual model requests")
    if scope == "final_best" and os.environ.get("ENGINETAILOR_REQUEST_ROLE") != "verifier":
        raise ValueError("final-best model calls are reserved for the independent verifier")
    if ledger:
        from .request_budget import require_authorized_call
        require_authorized_call(record)

def predict(model, record):
    _request_authority(record)
    from .prediction import predict as pure_predict
    return pure_predict(model, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", default=DEFAULT_SNAPSHOT)
    parser.add_argument("--request", required=True, help="JSON file or '-' for stdin; record or {id,record}")
    parser.add_argument("--stock", action="store_true")
    args = parser.parse_args()
    request = read_json(sys.stdin.read() if args.request == "-" else Path(args.request).read_text())
    record = request.get("record", request)
    validate_record(record)
    if args.stock:
        from .loader import load_stock as selected_load
    else:
        from .engine import load as selected_load
    import mlx.core as mx

    started = time.perf_counter()
    model, identity = selected_load(args.snapshot)
    mx.synchronize()
    load_s = time.perf_counter() - started
    started = time.perf_counter()
    result = predict(model, record)
    mx.synchronize()
    result.update(id=request.get("id"), request_ms=1000 * (time.perf_counter() - started),
                  load_seconds=load_s, peak_memory_bytes=mx.get_peak_memory(), identity=identity)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
