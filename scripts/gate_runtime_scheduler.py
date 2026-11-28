#!/usr/bin/env python3
"""Run a live model-backed Runtime scheduler SLA and KV-reclamation gate."""

from __future__ import annotations

import argparse
import json
import queue
import time
from pathlib import Path

from enginetailor.engine_plan import SLAEnvelope, TargetSpec
from enginetailor.runtime import (
    GenerationRequest,
    evaluate_scheduler_sla,
    scheduler_sla_from_execution_plan,
)
from enginetailor.serve_openai import Engine


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--arch", required=True, choices=("llama", "qwen3"))
    parser.add_argument("--model")
    parser.add_argument("--hardware", default="SM100")
    parser.add_argument("--capacity", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument(
        "--kv-layout",
        default="paged",
        choices=("paged", "contiguous"),
    )
    parser.add_argument(
        "--attention-backend",
        default="flashinfer",
        choices=("compatibility", "reference", "flashinfer"),
    )
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--max-ttft-ms", type=float, default=2_000)
    parser.add_argument("--max-itl-ms", type=float, default=1_000)
    parser.add_argument("--min-generation-tps", type=float, default=1.0)
    parser.add_argument("--max-timeout-rate", type=float, default=0.0)
    parser.add_argument("--max-kv-utilization", type=float, default=1.0)
    return parser.parse_args()


def _collect(output: queue.Queue, sentinel: object) -> list[tuple[str, str | None]]:
    events: list[tuple[str, str | None]] = []
    while True:
        item = output.get(timeout=60)
        if item is sentinel:
            return events
        if isinstance(item, BaseException):
            raise item
        if not isinstance(item, tuple) or len(item) != 2:
            raise RuntimeError(f"scheduler emitted malformed item: {item!r}")
        events.append(item)


def main() -> int:
    args = _arguments()
    if args.capacity < 2:
        raise ValueError("live continuous scheduler gate requires capacity >= 2")
    model_dir = str(Path(args.model_dir).resolve())
    model = args.model or Path(model_dir).name
    prompts = args.prompt or ["Hello from ENGINETAILOR", "Explain one plus one"]
    target = TargetSpec(
        model=model,
        revision="",
        hardware=args.hardware,
        workload="ENGINETAILOR live scheduler SLA gate",
        arch=args.arch,
        precision="bf16",
        device_kind="cuda",
        capacity=args.capacity,
        max_len=args.max_len,
        served_model_name=model,
        sla=SLAEnvelope(
            max_queue_depth=len(prompts),
            max_ttft_ms=args.max_ttft_ms,
            max_timeout_rate=args.max_timeout_rate,
            max_itl_ms=args.max_itl_ms,
            min_generation_tps=args.min_generation_tps,
            max_kv_cache_utilization=(
                args.max_kv_utilization if args.kv_layout == "paged" else None
            ),
        ),
    )
    environ = {"ENGINETAILOR_KV_LAYOUT": args.kv_layout, "ENGINETAILOR_SERVE_CBATCH": "1"}
    if args.kv_layout == "paged":
        environ.update(
            {
                "ENGINETAILOR_KV_PAGE_SIZE": str(args.page_size),
                "ENGINETAILOR_KV_ATTENTION_BACKEND": args.attention_backend,
                "ENGINETAILOR_KV_PREFIX_CACHE": "1",
            }
        )
    if args.arch == "llama" and args.kv_layout == "paged":
        environ["ENGINETAILOR_LLAMA_DECODE"] = "eager"

    engine = Engine.from_target(target, model_dir=model_dir, environ=environ)
    started = time.perf_counter()
    try:
        outputs = [
            engine.cbatch.submit_request(
                GenerationRequest(
                    request_id=f"live-{index}",
                    prompt=prompt,
                    max_tokens=args.max_tokens,
                )
            )
            for index, prompt in enumerate(prompts)
        ]
        results = [_collect(output, engine.cbatch._SENTINEL) for output in outputs]
        engine.cbatch.drain(60_000)
        metrics = engine.cbatch.metrics_snapshot()
        sla = scheduler_sla_from_execution_plan(engine.execution_plan)
        report = evaluate_scheduler_sla(metrics, sla)
        page_stats = None
        reclaimed = True
        if engine.paged_kv_storage is not None:
            page_stats = engine.paged_kv_storage.pool.stats()
            engine.paged_kv_storage.runtime.assert_consistent()
            reclaimed = page_stats.free_pages == page_stats.total_pages
        completed = metrics.completed == len(prompts) and metrics.failed == 0
        passed = report.passed and reclaimed and completed
        print(
            json.dumps(
                {
                    "kind": "enginetailor.runtime-scheduler-live-gate",
                    "passed": passed,
                    "model": model,
                    "arch": args.arch,
                    "hardware": args.hardware,
                    "kv_layout": args.kv_layout,
                    "attention_backend": args.attention_backend,
                    "elapsed_seconds": time.perf_counter() - started,
                    "results": results,
                    "metrics": metrics.__dict__,
                    "sla": sla.__dict__,
                    "sla_report": report.__dict__,
                    "page_stats": (None if page_stats is None else page_stats.__dict__),
                    "kv_reclaimed": reclaimed,
                },
                sort_keys=True,
            )
        )
        return 0 if passed else 1
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
