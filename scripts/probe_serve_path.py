#!/usr/bin/env python3
"""Convict HTTP inference bypasses and eager-decode fallback.

The server must already be running. The probe snapshots ``/debug/metrics``,
sends one cache-cold prompt with a random nonce, then requires the expected
model-backed request and graph-replay counters to increase. It is deliberately
orthogonal to semantic accuracy: run the pinned accuracy checker as well.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
import uuid
from typing import Any

_GRAPH_PATHS = {
    "batched_graph_decode": (
        "batched_graph_requests",
        "batched_graph_replays",
    ),
    "serialized_graph_decode": (
        "serialized_graph_requests",
        "serialized_graph_replays",
    ),
}


def _json_request(
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: float,
) -> dict[str, Any]:
    data = None
    headers = {}
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
        method = "POST"
    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method=method,
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode())
    if not isinstance(body, dict):
        raise ValueError(f"{url} returned a non-object JSON payload")
    return body


def _counter(metrics: dict[str, Any], name: str) -> int:
    value = metrics.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"metric {name!r} is not an integer: {value!r}")
    return value


def probe(
    base_url: str,
    *,
    expect: str,
    max_tokens: int,
    timeout: float,
) -> tuple[bool, dict[str, Any]]:
    root = base_url.rstrip("/")
    before = _json_request(f"{root}/debug/metrics", timeout=timeout)
    observed_path = str(before.get("serve_path", ""))
    expected_path = observed_path if expect == "auto" else expect
    if expected_path not in _GRAPH_PATHS:
        return False, {
            "error": f"expected graph path, got {expected_path!r}",
            "before": before,
        }

    nonce = uuid.uuid4().hex
    response = _json_request(
        f"{root}/v1/completions",
        payload={
            "prompt": (
                "Unfamiliar path probe "
                f"{nonce}: write one short sentence about watermelon."
            ),
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
        },
        timeout=timeout,
    )
    after = _json_request(f"{root}/debug/metrics", timeout=timeout)
    request_counter, replay_counter = _GRAPH_PATHS[expected_path]
    deltas = {
        request_counter: (
            _counter(after, request_counter) - _counter(before, request_counter)
        ),
        replay_counter: (
            _counter(after, replay_counter) - _counter(before, replay_counter)
        ),
        "eager_decode_forward_calls": (
            _counter(after, "eager_decode_forward_calls")
            - _counter(before, "eager_decode_forward_calls")
        ),
    }
    choices = response.get("choices")
    response_shape_ok = (
        isinstance(choices, list)
        and len(choices) == 1
        and isinstance(choices[0], dict)
        and isinstance(choices[0].get("text"), str)
    )
    ok = (
        observed_path == expected_path
        and str(after.get("serve_path", "")) == expected_path
        and deltas[request_counter] == 1
        and deltas[replay_counter] >= 1
        and deltas["eager_decode_forward_calls"] == 0
        and response_shape_ok
    )
    return ok, {
        "expected_path": expected_path,
        "observed_path_before": observed_path,
        "observed_path_after": after.get("serve_path"),
        "deltas": deltas,
        "response_shape_ok": response_shape_ok,
        "prompt_nonce": nonce,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18132")
    parser.add_argument(
        "--expect",
        choices=["auto", *_GRAPH_PATHS],
        default="batched_graph_decode",
    )
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args(argv)
    if args.max_tokens < 2:
        parser.error("--max-tokens must be >=2 so at least one decode replay occurs")

    try:
        ok, report = probe(
            args.url,
            expect=args.expect,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
        )
    except (
        OSError,
        ValueError,
        json.JSONDecodeError,
        urllib.error.URLError,
    ) as exc:
        report = {"error": f"{type(exc).__name__}: {exc}"}
        ok = False
    print(json.dumps(report, indent=2, sort_keys=True))
    print(
        "SERVE PATH PASS — model-backed graph replay observed; eager decode stayed off."
        if ok
        else "SERVE PATH FAIL — graph replay was not proven or eager decode ran."
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
