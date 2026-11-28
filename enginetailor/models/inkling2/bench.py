"""Frozen-suite decode measurement for the Inkling-2-Mini / oMLX lane.

The primary metric is ``suite_tpot_ms`` -- median over repeat blocks of the
work-weighted time per generated token after the first.  Weighted, because the
three prompts cost different amounts of prefill but the same amount of decode,
and averaging per-prompt rates would let the short prompt dominate the number.

Three things this module refuses to do:

* report a paired gain without an A/A twin measured in the same window set;
* treat a server-side timing field as exact -- ``generation_duration`` is
  rounded to a hundredth of a second by oMLX, so the resolution is recorded
  next to every number derived from it and the client wall clock is kept as an
  independent second reading;
* call a stage a "bottleneck" from one aggregate -- the profile splits prefill
  from decode and reports the decode bytes-per-second that batch-1 generation
  implies, which is the only roofline this lane can measure from outside the
  engine.

The timing envelope differs from the gate's in exactly one way: the bench does
not request log probabilities.  That shrinks the response and keeps the client
clock clean; the primary metric reads the server's own generation duration, so
the difference cannot reach the number.  The gate, whose job is the comparison
rather than the clock, does request them.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import time
from pathlib import Path

from enginetailor.models.inkling2 import contracts
from enginetailor.models.inkling2.contracts import ARMS, MAX_TOKENS
from enginetailor.models.inkling2.gate import build_messages, draft_state
from enginetailor.models.inkling2.runner import Server

# oMLX rounds its Usage timing fields to a hundredth of a second.
SERVER_TIMING_RESOLUTION_SECONDS = 0.01
# An A/A twin this far from 1.0 makes the window unusable for a paired claim.
TWIN_TOLERANCE = 0.005
SECONDS_PER_MS = 1e-3


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _measure_prompt(server: Server, model_id: str, prompt: dict) -> dict[str, object]:
    messages = build_messages(str(prompt["text"]))
    prompt_tokens = server.tokenize_chat(model_id, messages)
    if len(prompt_tokens) != int(prompt["tokens"]):
        raise RuntimeError(
            f"prompt {prompt['id']} tokenized to {len(prompt_tokens)}, not the "
            f"frozen {prompt['tokens']}"
        )
    started = time.monotonic()
    result = server.chat(
        model_id,
        messages,
        max_tokens=MAX_TOKENS,
        temperature=contracts.TEMPERATURE,
        top_p=contracts.TOP_P,
        seed=contracts.SEED,
        ignore_eos=contracts.IGNORE_EOS,
        thinking_budget=contracts.THINKING_BUDGET,
        logprobs=False,
    )
    dispatch_seconds = time.monotonic() - started
    if result.completion_tokens != MAX_TOKENS:
        raise RuntimeError(
            f"prompt {prompt['id']} generated {result.completion_tokens} tokens, "
            f"not the frozen {MAX_TOKENS}"
        )
    if result.cached_tokens:
        raise RuntimeError(
            f"prompt {prompt['id']} reused {result.cached_tokens} cached prompt "
            "tokens; every request must start from a cold cache"
        )
    if contracts.THINKING_BUDGET == 0 and result.reasoning_tokens:
        raise RuntimeError(
            f"prompt {prompt['id']} produced {result.reasoning_tokens} reasoning "
            "tokens under a zero thinking budget; the channel split moved, so this "
            "block is not measuring the same workload as the others"
        )
    return {
        "id": prompt["id"],
        "declared_tokens": prompt["tokens"],
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "reasoning_tokens": result.reasoning_tokens,
        "logprobs_requested": False,
        "gaps": result.completion_tokens - 1,
        "server_generation_seconds": result.server_generation_seconds,
        "server_ttft_seconds": result.server_ttft_seconds,
        "server_generation_tps": result.server_generation_tps,
        "wall_seconds": result.wall_seconds,
        "request_seconds": dispatch_seconds,
    }


def _suite_tpot(records: list[dict[str, object]]) -> dict[str, object]:
    """Work-weighted time per generated token after the first."""
    durations = [r["server_generation_seconds"] for r in records]
    gaps = sum(int(r["gaps"]) for r in records)
    if gaps <= 0:
        raise RuntimeError("the suite generated too few tokens to form a TPOT")
    if any(duration is None for duration in durations):
        server_seconds = None
        server_tpot_ms = None
    else:
        server_seconds = sum(float(duration) for duration in durations)
        server_tpot_ms = server_seconds / gaps / SECONDS_PER_MS
    wall_seconds = sum(float(r["wall_seconds"]) for r in records)
    return {
        "gaps": gaps,
        "server_generation_seconds": server_seconds,
        "server_tpot_ms": server_tpot_ms,
        "wall_seconds": wall_seconds,
        "wall_tpot_ms": wall_seconds / gaps / SECONDS_PER_MS,
        "ttft_seconds_median": statistics.median(
            [
                float(r["server_ttft_seconds"])
                for r in records
                if r["server_ttft_seconds"] is not None
            ]
            or [float("nan")]
        ),
        "server_timing_resolution_seconds": SERVER_TIMING_RESOLUTION_SECONDS,
    }


def _weight_bytes(arm: str) -> int:
    checkpoint = contracts.checkpoint_for(arm)
    total = sum(size for _, size, _ in checkpoint.shards)
    if arm != contracts.MTP_OFF_ARM:
        total += checkpoint.draft_size
    return total


def _block(server: Server, arm: str, quick: bool) -> dict[str, object]:
    model_id = contracts.checkpoint_for(arm).model_id
    prompts = contracts.build_prompts()
    if quick:
        prompts = prompts[:1]
    records = [_measure_prompt(server, model_id, prompt) for prompt in prompts]
    tpot = _suite_tpot(records)
    weight_bytes = _weight_bytes(arm)
    decode_seconds = tpot["server_generation_seconds"] or tpot["wall_seconds"]
    return {
        "arm": arm,
        "model_id": model_id,
        "prompts": records,
        "tpot": tpot,
        "suite_tpot_ms": tpot["server_tpot_ms"] or tpot["wall_tpot_ms"],
        "weight_bytes": weight_bytes,
        "decode_seconds_over_suite": decode_seconds,
        # Batch-1 decode must stream every weight once per token, so this is the
        # engine's implied bytes-moved rate and the only roofline anchor an
        # external lane can produce without Metal counters.
        "implied_weight_bandwidth_gb_s": (
            weight_bytes * tpot["gaps"] / decode_seconds / 1e9
            if decode_seconds > 0
            else None
        ),
    }


def _twin(server: Server, arm: str, quick: bool) -> dict[str, object]:
    """A/A twin over a balanced schedule, so drift cannot look like a gain."""
    order = ("A", "A", "A", "A")
    samples = []
    for position, label in enumerate(order, 1):
        sample = _block(server, arm, quick)
        sample.update({"twin_arm": label, "ordinal": position})
        samples.append(sample)
    first = statistics.median([float(s["suite_tpot_ms"]) for s in samples[:2]])
    second = statistics.median([float(s["suite_tpot_ms"]) for s in samples[2:]])
    ratio = second / first
    return {
        "schedule": list(order),
        "samples": [float(s["suite_tpot_ms"]) for s in samples],
        "first_half_median_ms": first,
        "second_half_median_ms": second,
        "ratio": ratio,
        "drift_fraction": abs(ratio - 1.0),
        "usable": abs(ratio - 1.0) <= TWIN_TOLERANCE,
        "tolerance": TWIN_TOLERANCE,
    }


def execute(
    *,
    arm: str,
    blocks: int,
    twin: bool,
    quick: bool,
    out: Path | None,
) -> dict[str, object]:
    runtime = contracts.runtime_from_env()
    server = Server(runtime, api_key=contracts.read_omlx_api_key())
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {list(ARMS)}")
    served = server.served_model_ids()
    model_id = contracts.checkpoint_for(arm).model_id
    if model_id not in served:
        raise RuntimeError(
            f"the server does not serve {model_id!r}; it serves {sorted(served)}"
        )
    draft = draft_state(server, model_id)
    checkpoint = contracts.checkpoint_for(arm)
    provenance = contracts.verify_checkpoint(arm, runtime, content=True)

    if blocks < 1:
        raise ValueError("blocks must be at least 1")
    cooldown = float(os.environ.get("ENGINETAILOR_INKLING2_BLOCK_DELAY", "0" if quick else "10"))
    measured = []
    for index in range(blocks):
        block = _block(server, arm, quick)
        block["block"] = index + 1
        measured.append(block)
        if cooldown and index + 1 < blocks:
            time.sleep(cooldown)

    samples = [float(block["suite_tpot_ms"]) for block in measured]
    result: dict[str, object] = {
        "schema": "enginetailor.inkling2-bench.v1",
        "generated_utc": _now(),
        "arm": arm,
        "model_id": model_id,
        "revision": checkpoint.revision,
        "quick": quick,
        "blocks": blocks,
        "block_delay_seconds": cooldown,
        "suite_tpot_ms": statistics.median(samples),
        "suite_tpot_ms_samples": samples,
        "suite_tpot_ms_min": min(samples),
        "suite_tpot_ms_max": max(samples),
        "blocks_detail": measured,
        "draft": draft,
        "provenance": provenance,
        "peak_gb_s": float(os.environ.get("ENGINETAILOR_INKLING2_PEAK_GB_S", "0")) or None,
    }
    peak = result["peak_gb_s"]
    if peak:
        bandwidth = statistics.median(
            [
                float(block["implied_weight_bandwidth_gb_s"])
                for block in measured
                if block["implied_weight_bandwidth_gb_s"] is not None
            ]
        )
        result["implied_weight_bandwidth_gb_s"] = bandwidth
        result["weight_bandwidth_utilisation"] = bandwidth / float(peak)
    if twin:
        result["twin"] = _twin(server, arm, quick)

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"bench-{arm}.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, default=str) + "\n"
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="frozen-suite decode measurement")
    parser.add_argument("--arm", default="original", choices=list(ARMS))
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--twin", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        result = execute(
            arm=args.arm,
            blocks=args.blocks,
            twin=args.twin,
            quick=args.quick,
            out=args.out,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, sort_keys=True))
        return 1
    twin = result.get("twin")
    print(
        json.dumps(
            {
                "arm": result["arm"],
                "model_id": result["model_id"],
                "blocks": result["blocks"],
                "suite_tpot_ms": result["suite_tpot_ms"],
                "suite_tpot_ms_samples": result["suite_tpot_ms_samples"],
                "twin": twin,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
