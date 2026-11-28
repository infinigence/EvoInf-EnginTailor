"""One-load stage and CUDA-kernel census for the pinned Wall-OSS workload.

This is measurement infrastructure, not an acceptance judge.  It labels the
unmodified official eager path with process-local ``record_function`` regions,
exports a Kineto trace, and attributes CUDA kernels to the CPU region that
launched them by correlation id.

Usage:

    python -m enginetailor.models.walloss.profile
"""

from __future__ import annotations

import json
import os
import re
import statistics
import time
from collections import defaultdict
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


SLUG = "walloss05-sm100-enginetailor-bringup"
RUN_DIR = Path("runs") / SLUG
JSON_PATH = RUN_DIR / "profile_walloss.json"
TRACE_PATH = RUN_DIR / "profile_walloss_trace.json"
WARMUPS = 2


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


class _Labels(AbstractContextManager):
    """Install process-local profiler labels and restore every patched method."""

    def __init__(self, official_model: Any):
        self.model = official_model
        self._undo: list[Any] = []
        self.action_step = 0
        self.transformer_step = 0
        self.role_sites: dict[str, int] = defaultdict(int)

    def _patch(self, owner: Any, name: str, replacement: Any) -> None:
        original = getattr(owner, name)
        setattr(owner, name, replacement)
        self._undo.append(lambda: setattr(owner, name, original))

    def _simple(self, owner: Any, name: str, label: str) -> None:
        from torch.profiler import record_function

        original = getattr(owner, name)

        def wrapped(*args: Any, **kwargs: Any):
            with record_function(label):
                return original(*args, **kwargs)

        self._patch(owner, name, wrapped)

    @staticmethod
    def _role_for_module(name: str) -> str | None:
        if name.endswith("self_attn.qkv_proj_experts.1"):
            return "action.attn.qkv_proj"
        if name.endswith("self_attn.o_proj_experts.1"):
            return "action.attn.o_proj"
        if name.endswith("moe.experts.1.gate_up_proj"):
            return "action.mlp.gate_up"
        if name.endswith("moe.experts.1.down_proj"):
            return "action.mlp.down"
        if name.endswith("input_layernorms.1"):
            return "action.rmsnorm"
        if name.endswith("post_attention_layernorms.1"):
            return "action.rmsnorm"
        if name == "model.norms.1":
            return "action.rmsnorm"
        return None

    def __enter__(self):
        import torch.nn.functional as functional
        from torch.profiler import record_function

        self._simple(
            self.model,
            "_prepare_flow_action_inputs",
            "stage::prepare_inputs",
        )
        self._simple(
            self.model,
            "_execute_flow_action",
            "stage::action_execute",
        )
        self._simple(
            self.model,
            "_finalize_flow_action_output",
            "stage::final_unnormalize",
        )
        self._simple(self.model.visual, "forward", "stage::vision")
        self._simple(
            self.model,
            "_prepare_flow_postfix",
            "stage::postfix_setup",
        )

        action_step_original = self.model.action_preprocessor.step

        def action_step(*args: Any, **kwargs: Any):
            index = self.action_step
            self.action_step += 1
            with record_function(
                f"stage::flow_step_{index:02d}_action_preprocessor"
            ):
                return action_step_original(*args, **kwargs)

        self._patch(self.model.action_preprocessor, "step", action_step)

        transformer_original = self.model.model.forward

        def transformer(*args: Any, **kwargs: Any):
            index = self.transformer_step
            self.transformer_step += 1
            suffix = (
                "joint_prefix_kv_transformer"
                if index == 0
                else "suffix_transformer"
            )
            with record_function(f"stage::flow_step_{index:02d}_{suffix}"):
                return transformer_original(*args, **kwargs)

        self._patch(self.model.model, "forward", transformer)

        self._simple(
            self.model.action_preprocessor.action_proj_back,
            "forward",
            "role::action.output_projection",
        )

        for module_name, module in self.model.named_modules():
            role = self._role_for_module(module_name)
            if role is None:
                continue
            self.role_sites[role] += 1
            original = module.forward

            def role_forward(
                *args: Any,
                _original: Any = original,
                _role: str = role,
                **kwargs: Any,
            ):
                with record_function(f"role::{_role}"):
                    return _original(*args, **kwargs)

            self._patch(module, "forward", role_forward)

        sdpa_original = functional.scaled_dot_product_attention

        def sdpa(*args: Any, **kwargs: Any):
            with record_function("role::action.attention_core"):
                return sdpa_original(*args, **kwargs)

        self._patch(functional, "scaled_dot_product_attention", sdpa)
        return self

    def __exit__(self, *exc: Any) -> bool:
        for undo in reversed(self._undo):
            undo()
        return False


def _correlation(event: Mapping[str, Any]) -> Any:
    args = event.get("args") or {}
    return args.get(
        "correlation",
        args.get("External id", args.get("Ext id")),
    )


def _trace_census(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    events = data.get("traceEvents", [])
    annotations = [
        event
        for event in events
        if event.get("cat") == "user_annotation"
        and (
            str(event.get("name", "")).startswith("stage::")
            or str(event.get("name", "")).startswith("role::")
        )
        and event.get("dur") is not None
    ]
    kernels = [
        event
        for event in events
        if "kernel" in str(event.get("cat", "")).lower()
        and event.get("dur") is not None
    ]
    launches: dict[Any, Mapping[str, Any]] = {}
    for event in events:
        category = str(event.get("cat", "")).lower()
        if category in {"cuda_runtime", "cuda_driver", "runtime"}:
            correlation = _correlation(event)
            if correlation is not None:
                launches[correlation] = event

    by_thread: dict[Any, list[Mapping[str, Any]]] = defaultdict(list)
    for annotation in annotations:
        by_thread[annotation.get("tid")].append(annotation)
    for values in by_thread.values():
        values.sort(key=lambda event: float(event.get("ts", 0)))

    def annotation_at(
        timestamp: float, thread: Any, prefix: str
    ) -> str | None:
        containing = []
        for annotation in by_thread.get(thread, []):
            name = str(annotation.get("name", ""))
            start = float(annotation.get("ts", 0))
            duration = float(annotation.get("dur", 0))
            if name.startswith(prefix) and start <= timestamp <= start + duration:
                containing.append(annotation)
        if not containing:
            return None
        # The shortest containing range is the innermost label.
        chosen = min(containing, key=lambda event: float(event.get("dur", 0)))
        return str(chosen["name"])[len(prefix) :]

    by_stage_us: dict[str, float] = defaultdict(float)
    by_stage_launches: dict[str, int] = defaultdict(int)
    by_role_us: dict[str, float] = defaultdict(float)
    by_role_launches: dict[str, int] = defaultdict(int)
    by_kernel_us: dict[str, float] = defaultdict(float)
    by_kernel_launches: dict[str, int] = defaultdict(int)
    total_us = 0.0
    correlated = 0
    for kernel in kernels:
        duration = float(kernel.get("dur", 0))
        total_us += duration
        kernel_name = str(kernel.get("name", "unknown"))
        by_kernel_us[kernel_name] += duration
        by_kernel_launches[kernel_name] += 1
        launch = launches.get(_correlation(kernel))
        if launch is None:
            stage = "unattributed"
            role = "unattributed"
        else:
            correlated += 1
            timestamp = float(launch.get("ts", 0))
            thread = launch.get("tid")
            stage = annotation_at(timestamp, thread, "stage::") or "unattributed"
            role = annotation_at(timestamp, thread, "role::") or "unattributed"
        by_stage_us[stage] += duration
        by_stage_launches[stage] += 1
        by_role_us[role] += duration
        by_role_launches[role] += 1

    def records(
        durations: Mapping[str, float], counts: Mapping[str, int]
    ) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "gpu_ms": duration / 1e3,
                "launches": int(counts[name]),
                "gpu_busy_share_pct": (
                    duration / total_us * 100.0 if total_us else 0.0
                ),
            }
            for name, duration in sorted(
                durations.items(), key=lambda item: item[1], reverse=True
            )
        ]

    stage_records = records(by_stage_us, by_stage_launches)
    role_records = records(by_role_us, by_role_launches)
    kernel_records = records(by_kernel_us, by_kernel_launches)[:20]

    step_records = []
    for index in range(10):
        pattern = re.compile(rf"^flow_step_{index:02d}_")
        matching = [
            record for record in stage_records if pattern.match(record["name"])
        ]
        step_records.append(
            {
                "step": index,
                "gpu_ms": sum(record["gpu_ms"] for record in matching),
                "launches": sum(record["launches"] for record in matching),
                "components": [record["name"] for record in matching],
            }
        )

    return {
        "total_kernel_gpu_ms": total_us / 1e3,
        "total_kernel_launches": len(kernels),
        "correlated_kernel_launches": correlated,
        "correlation_coverage_pct": (
            correlated / len(kernels) * 100.0 if kernels else 0.0
        ),
        "stages": stage_records,
        "roles": role_records,
        "flow_steps": step_records,
        "top_kernels": kernel_records,
    }


def main() -> int:
    import torch
    from torch.profiler import ProfilerActivity, profile

    from enginetailor.models.walloss.loader import load_walloss, make_seeded_inputs
    from enginetailor.models.walloss.model import WallOSSModel

    if not torch.cuda.is_available():
        raise RuntimeError("profile_walloss requires the leased CUDA device")
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    load_started = time.perf_counter()
    bundle = load_walloss()
    inputs = make_seeded_inputs(bundle)
    model = WallOSSModel(bundle)
    load_seconds = time.perf_counter() - load_started

    for _ in range(WARMUPS):
        model.forward(inputs)
    torch.cuda.synchronize()

    wall_samples_ms = []
    for _ in range(3):
        torch.cuda.synchronize()
        started = time.perf_counter()
        model.forward(inputs)
        torch.cuda.synchronize()
        wall_samples_ms.append((time.perf_counter() - started) * 1e3)
    wall_ms = statistics.median(wall_samples_ms)

    with _Labels(bundle.adapter._model) as labels:
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        ) as prof:
            model.forward(inputs)
            torch.cuda.synchronize()
    prof.export_chrome_trace(str(TRACE_PATH))
    census = _trace_census(TRACE_PATH)
    gpu_busy_ms = float(census["total_kernel_gpu_ms"])
    wall_gap_ms = wall_ms - gpu_busy_ms

    payload = {
        "schema_version": 1,
        "kind": "enginetailor.walloss.profile",
        "slug": SLUG,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "load_seconds": load_seconds,
        "target": {
            "checkpoint_revision": bundle.checkpoint_revision,
            "wall_x_commit": bundle.source_commit,
            "gpu": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "attention_backend": bundle.manifest.get("attention_backend"),
            "tf32": {
                "matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                "cudnn": bool(torch.backends.cudnn.allow_tf32),
            },
        },
        "measurement": {
            "warmups": WARMUPS,
            "wall_samples_ms": wall_samples_ms,
            "wall_median_ms": wall_ms,
            "summed_kernel_gpu_busy_ms": gpu_busy_ms,
            "wall_minus_summed_kernel_ms": wall_gap_ms,
            "wall_gap_share_pct": wall_gap_ms / wall_ms * 100.0,
            "note": (
                "wall is an uninstrumented synchronized median-of-3; GPU busy "
                "is the sum of kernel durations from one labeled profiler pass"
            ),
        },
        "role_site_counts": dict(labels.role_sites),
        "census": census,
        "limitations": [
            "flow-step totals include labeled action preprocessing and transformer kernels; solver update kernels outside those nested regions remain under action_execute or unattributed",
            "step 0 intentionally combines the VL prefix/KV prefill with the first action update",
            "summed kernel time measures GPU busy, not elapsed GPU timeline span",
        ],
        "artifacts": {
            "json": str(JSON_PATH),
            "trace": str(TRACE_PATH),
        },
    }
    _write_json_atomic(JSON_PATH, payload)

    print("=" * 88)
    print("enginetailor :: Wall-OSS-0.5 stage/kernel census")
    print("=" * 88)
    print(f"load_seconds:              {load_seconds:.1f}")
    print(f"wall_samples_ms:           {[round(v, 3) for v in wall_samples_ms]}")
    print(f"wall_median_ms:            {wall_ms:.3f}")
    print(f"summed_kernel_gpu_busy_ms: {gpu_busy_ms:.3f}")
    print(
        f"wall_minus_kernel_ms:      {wall_gap_ms:.3f} "
        f"({wall_gap_ms / wall_ms * 100.0:.1f}%)"
    )
    print(
        "kernel_launches:           "
        f"{census['total_kernel_launches']} "
        f"(correlated {census['correlation_coverage_pct']:.1f}%)"
    )
    print("\nflow steps (labeled GPU kernels)")
    for row in census["flow_steps"]:
        print(
            f"  step {row['step']:02d}: {row['gpu_ms']:8.3f} ms, "
            f"{row['launches']:4d} launches"
        )
    print("\ntop stages")
    for row in census["stages"][:16]:
        print(
            f"  {row['name']:<48} {row['gpu_ms']:9.3f} ms "
            f"{row['launches']:5d} launches"
        )
    print("\ntop roles")
    for row in census["roles"][:16]:
        print(
            f"  {row['name']:<48} {row['gpu_ms']:9.3f} ms "
            f"{row['launches']:5d} launches"
        )
    print("\ntop 20 kernels")
    for index, row in enumerate(census["top_kernels"], 1):
        print(
            f"  {index:2d}. {row['gpu_ms']:9.3f} ms "
            f"{row['launches']:5d}x  {row['name']}"
        )
    print(f"\nJSON:  {JSON_PATH}")
    print(f"trace: {TRACE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
