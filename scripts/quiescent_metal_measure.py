#!/usr/bin/env python3
"""Admit one Metal benchmark only after the macOS host is quiescent.

This is protected measurement infrastructure.  It never interprets a model
result as correct and never changes or stops another process.  The benchmark
is passed as argv after ``--`` and is launched exactly once with
``shell=False`` only after:

1. three natural calibration windows pass conservative safety caps;
2. an unlocked 60-second precheck passes calibrated limits; and
3. a 180-second confirmation passes while this process owns the Metal lock.

The sidecar continues through the benchmark and a locked postcheck.  Any
contamination invalidates the whole set; raw samples are never trimmed.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import plistlib
import re
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from enginetailor.models.mlx.runner import DEFAULT_MLX_VARIANT

SCHEMA = "enginetailor.macos_quiescent_metal_measure.v1"
EXPECTED_BENCHMARK_SCHEMA = "enginetailor.mlx_lm_stock_generate_benchmark.v2"
EXPECTED_BENCHMARK_STATUS = "MEASURED_STOCK_EXACT"
EXPECTED_PRODUCT_AB_SCHEMA = "enginetailor.mlx_lm_product_ab_benchmark.v2"
EXPECTED_PRODUCT_AB_STATUS = "MEASURED_PRODUCT_AB_EXACT"
EXPECTED_GENERATION_STREAM = "mlx_lm.generate.generation_stream"
EXPECTED_GENERATION_ENTRYPOINT = "mlx_lm.generate.generate_step"
MEASUREMENT_EXACT_BASELINE = "exact-baseline"
MEASUREMENT_PRODUCT_AB = "product-ab"
MEASUREMENT_KINDS = (MEASUREMENT_EXACT_BASELINE, MEASUREMENT_PRODUCT_AB)
PRODUCT_AB_BLOCK_ORDERS = (
    "ABBA",
    "BAAB",
    "ABBA",
    "BAAB",
    "ABBA",
    "BAAB",
)
PRODUCT_AB_BLOCKS = len(PRODUCT_AB_BLOCK_ORDERS)
PRODUCT_AB_SAMPLES_PER_ARM = PRODUCT_AB_BLOCKS * 2
PRODUCT_AB_RAW_SAMPLE_COUNT = PRODUCT_AB_BLOCKS * 4
PRODUCT_AB_STABILITY_SEMANTICS = (
    "six_recomputed_paired_block_candidate_over_accepted_ratios"
)
MEASURED_EXACT_BASELINE = "MEASURED_EXACT_BASELINE"
MEASURED_PRODUCT_AB = "MEASURED_PRODUCT_AB"
# Backward-compatible name for callers that imported the original success status.
MEASURED = MEASURED_EXACT_BASELINE
NO_WINDOW = "NO_QUIESCENT_WINDOW"
CONTAMINATED = "INVALIDATED_HOST_CONTAMINATION"
UNSTABLE = "UNSTABLE_EXACT_BASELINE"
UNSTABLE_PRODUCT_AB = "UNSTABLE_PRODUCT_AB"
BENCHMARK_FAILED = "BENCHMARK_FAILED"
SIDECAR_FAILED = "SIDECAR_FAILED"

_ACCELERATOR_PROCESS_RE = re.compile(
    r"^(?:\S*/)?python(?:3(?:\.\d+)?)?(?:\s+-\S+)*\s+-m\s+"
    r"(?:enginetailor\.(?:bench|gate|profile)_mlx(?:_stock)?|mlx_lm)(?:\s|$)",
    re.IGNORECASE,
)
_DRAWIO_EXPORT_RE = re.compile(
    r"(?:^|[/\s])drawio(?=\s|$).*?(?:^|\s)-x(?=\s|$)"
)
_NUMBER_RE = re.compile(r"-?(?:\d+(?:\.\d*)?|\.\d+)")


class Clock(Protocol):
    def monotonic(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


class Sampler(Protocol):
    def sample(self, *, allowed_roots: frozenset[int]) -> "HostSample": ...


class Lock(Protocol):
    def acquire(self) -> bool: ...

    def release(self) -> None: ...


@dataclass(frozen=True)
class HostSample:
    monotonic_seconds: float
    created_at_utc: str
    cpu_idle_percent: float
    load1_per_logical_cpu: float
    disk_mib_per_second: float
    memory_free_percent: float
    swapins_delta: int
    swapouts_delta: int
    pageouts_delta: int
    thermal_warning: bool
    performance_warning: bool
    power_warning: bool
    ac_power: bool
    lock_available: bool
    max_foreign_cpu_percent: float
    foreign_accelerator_processes: tuple[str, ...] = ()
    drawio_export_processes: tuple[str, ...] = ()
    gpu_busy_count: int | None = None
    gpu_last_submission_pid: int | None = None
    gpu_submissions_since_last_check: int | None = None
    sampler_elapsed_ms: float = 0.0


@dataclass(frozen=True)
class AdmissionLimits:
    min_cpu_idle_p05: float = 50.0
    max_load1_per_logical_cpu_p95: float = 0.75
    max_disk_mib_per_second_p95: float = 10.0
    min_memory_free_percent_p05: float = 25.0
    max_foreign_cpu_percent_p95: float = 25.0
    max_foreign_cpu_percent_median: float = 10.0


@dataclass(frozen=True)
class StabilityResult:
    passed: bool
    count: int
    median: float | None
    coefficient_of_variation: float | None
    mad_over_median: float | None
    max_over_min: float | None
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class WindowAssessment:
    passed: bool
    reasons: tuple[str, ...]
    summary: dict[str, float | int]


@dataclass(frozen=True)
class ControllerConfig:
    deadline_seconds: float = 5400.0
    sample_interval_seconds: float = 2.0
    calibration_windows: int = 3
    calibration_window_seconds: float = 180.0
    calibration_gap_seconds: float = 60.0
    precheck_seconds: float = 60.0
    confirm_seconds: float = 180.0
    postcheck_seconds: float = 60.0


@dataclass
class PhaseRecord:
    phase: str
    completed: bool
    assessment: WindowAssessment
    samples: list[HostSample]

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "completed": self.completed,
            "assessment": asdict(self.assessment),
            "samples": [asdict(sample) for sample in self.samples],
        }


@dataclass
class RunResult:
    status: str
    reasons: tuple[str, ...]
    child_argv: tuple[str, ...]
    measurement_kind: str = MEASUREMENT_EXACT_BASELINE
    stability_values_semantics: str = "five_raw_post_first_ms_per_token_samples"
    child_started: bool = False
    child_pid: int | None = None
    child_exit_code: int | None = None
    calibrated_limits: AdmissionLimits | None = None
    stability: StabilityResult | None = None
    phases: list[PhaseRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": self.status,
            "measurement_kind": self.measurement_kind,
            "stability_values_semantics": self.stability_values_semantics,
            "reasons": list(self.reasons),
            "child": {
                "argv": list(self.child_argv),
                "shell": False,
                "started": self.child_started,
                "pid": self.child_pid,
                "exit_code": self.child_exit_code,
            },
            "calibrated_limits": (
                asdict(self.calibrated_limits)
                if self.calibrated_limits is not None
                else None
            ),
            "stability": (
                asdict(self.stability) if self.stability is not None else None
            ),
            "phases": [phase.to_dict() for phase in self.phases],
        }


@dataclass(frozen=True)
class ProcessInfo:
    pid: int
    ppid: int
    cpu_percent: float
    rss_kib: int
    state: str
    command: str


class SystemClock:
    monotonic = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _median_absolute_deviation(values: Sequence[float]) -> float:
    median = statistics.median(values)
    return float(statistics.median(abs(value - median) for value in values))


def parse_iostat(text: str) -> tuple[float, float]:
    """Return ``(disk MiB/s, CPU idle %)`` from the final iostat data row."""

    rows: list[list[float]] = []
    for line in text.splitlines():
        numbers = [float(value) for value in _NUMBER_RE.findall(line)]
        if len(numbers) >= 6:
            rows.append(numbers)
    if not rows:
        raise ValueError("iostat output has no numeric data row")
    row = rows[-1]
    return row[2], row[5]


def parse_vm_stat(text: str) -> dict[str, int]:
    """Parse cumulative VM counters without assuming a page size."""

    counters: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        name, raw_value = line.split(":", 1)
        match = re.search(r"(\d+)", raw_value.replace(".", ""))
        if match:
            counters[name.strip().strip('"')] = int(match.group(1))
    return counters


def vm_counter_delta(
    previous: dict[str, int] | None,
    current: dict[str, int],
    *names: str,
) -> int:
    if previous is None:
        return 0
    return max(
        0,
        sum(current.get(name, 0) - previous.get(name, 0) for name in names),
    )


def parse_memory_pressure(text: str) -> float:
    match = re.search(r"System-wide memory free percentage:\s*(\d+(?:\.\d+)?)%", text)
    if not match:
        raise ValueError("memory_pressure output lacks free percentage")
    return float(match.group(1))


def parse_pmset_therm(text: str) -> tuple[bool, bool, bool]:
    lowered = text.lower()
    return (
        "no thermal warning level has been recorded" not in lowered,
        "no performance warning level has been recorded" not in lowered,
        "no cpu power status has been recorded" not in lowered,
    )


def parse_ac_power(text: str) -> bool:
    return "now drawing from 'ac power'" in text.lower()


def parse_processes(text: str) -> list[ProcessInfo]:
    processes: list[ProcessInfo] = []
    for line in text.splitlines():
        fields = line.strip().split(None, 5)
        if len(fields) != 6:
            continue
        try:
            processes.append(
                ProcessInfo(
                    pid=int(fields[0]),
                    ppid=int(fields[1]),
                    cpu_percent=float(fields[2]),
                    rss_kib=int(fields[3]),
                    state=fields[4],
                    command=fields[5],
                )
            )
        except ValueError:
            continue
    return processes


def process_is_descendant(
    process: ProcessInfo,
    by_pid: dict[int, ProcessInfo],
    roots: frozenset[int],
) -> bool:
    pid = process.pid
    visited: set[int] = set()
    while pid > 0 and pid not in visited:
        if pid in roots:
            return True
        visited.add(pid)
        parent = by_pid.get(pid)
        if parent is None:
            return False
        pid = parent.ppid
    return False


def classify_processes(
    processes: Sequence[ProcessInfo],
    *,
    allowed_roots: frozenset[int],
) -> tuple[float, tuple[str, ...], tuple[str, ...]]:
    by_pid = {process.pid: process for process in processes}
    foreign: list[str] = []
    drawio: list[str] = []
    max_foreign_cpu = 0.0
    for process in processes:
        allowed = process_is_descendant(process, by_pid, allowed_roots)
        if not allowed:
            max_foreign_cpu = max(max_foreign_cpu, process.cpu_percent)
        label = f"{process.pid}:{process.command}"
        if _DRAWIO_EXPORT_RE.search(process.command):
            drawio.append(label)
        if not allowed and _ACCELERATOR_PROCESS_RE.search(process.command):
            foreign.append(label)
    return max_foreign_cpu, tuple(sorted(foreign)), tuple(sorted(drawio))


def parse_ioreg(text: str) -> tuple[int | None, int | None, int | None]:
    try:
        payload = plistlib.loads(text.encode())
    except Exception as exc:
        raise ValueError(f"invalid IOAccelerator plist: {exc}") from exc
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
        raise ValueError("IOAccelerator plist has no accelerator dictionary")
    agc = payload[0].get("AGCInfo", {})
    if not isinstance(agc, dict):
        agc = {}

    def optional_int(name: str) -> int | None:
        value = agc.get(name)
        return int(value) if isinstance(value, int) else None

    return (
        optional_int("fBusyCount"),
        optional_int("fLastSubmissionPID"),
        optional_int("fSubmissionsSinceLastCheck"),
    )


class MetalFileLock:
    """Non-blocking advisory lock compatible with the campaign's flock."""

    def __init__(self, path: Path):
        self.path = path
        self._fd: int | None = None

    def acquire(self) -> bool:
        if self._fd is not None:
            return True
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False
        self._fd = fd
        return True

    def release(self) -> None:
        if self._fd is None:
            return
        fcntl.flock(self._fd, fcntl.LOCK_UN)
        os.close(self._fd)
        self._fd = None

    def probe(self) -> bool:
        if self._fd is not None:
            # Do not reopen/re-flock a lock already held by this process:
            # BSD flock ownership semantics differ from Linux and a probe must
            # never weaken the live accelerator lease.
            return False
        probe = MetalFileLock(self.path)
        available = probe.acquire()
        if available:
            probe.release()
        return available


class SystemSampler:
    """Low-overhead macOS sampler with cached slow probes."""

    def __init__(
        self,
        lock: MetalFileLock,
        *,
        command_runner: Callable[
            ..., subprocess.CompletedProcess[str]
        ] = subprocess.run,
    ):
        self.lock = lock
        self.command_runner = command_runner
        self.previous_vm: dict[str, int] | None = None
        self._slow_at = -math.inf
        self._gpu_at = -math.inf
        self._slow: tuple[float, bool, bool, bool, bool] | None = None
        self._gpu: tuple[int | None, int | None, int | None] = (None, None, None)

    def _run(self, argv: Sequence[str], *, timeout: float = 8.0) -> str:
        completed = self.command_runner(
            list(argv),
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return completed.stdout

    def sample(self, *, allowed_roots: frozenset[int]) -> HostSample:
        started = time.monotonic()
        iostat = self._run(["/usr/sbin/iostat", "-c", "2", "-w", "1"])
        disk_mib_s, cpu_idle = parse_iostat(iostat)
        vm = parse_vm_stat(self._run(["/usr/bin/vm_stat"]))
        processes = parse_processes(
            self._run(
                [
                    "/bin/ps",
                    "-axo",
                    "pid=,ppid=,%cpu=,rss=,state=,command=",
                ]
            )
        )
        allowed = frozenset({os.getpid(), *allowed_roots})
        max_cpu, foreign_accelerators, drawio = classify_processes(
            processes,
            allowed_roots=allowed,
        )

        now = time.monotonic()
        if self._slow is None or now - self._slow_at >= 30.0:
            memory_free = parse_memory_pressure(
                self._run(["/usr/bin/memory_pressure", "-Q"])
            )
            thermal, performance, power = parse_pmset_therm(
                self._run(["/usr/bin/pmset", "-g", "therm"])
            )
            ac_power = parse_ac_power(self._run(["/usr/bin/pmset", "-g", "batt"]))
            self._slow = (memory_free, thermal, performance, power, ac_power)
            self._slow_at = now
        if now - self._gpu_at >= 10.0:
            self._gpu = parse_ioreg(
                self._run(
                    ["/usr/sbin/ioreg", "-a", "-r", "-c", "IOAccelerator", "-d", "1"]
                )
            )
            self._gpu_at = now

        assert self._slow is not None
        memory_free, thermal, performance, power, ac_power = self._slow
        sample = HostSample(
            monotonic_seconds=now,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            cpu_idle_percent=cpu_idle,
            load1_per_logical_cpu=os.getloadavg()[0] / max(1, os.cpu_count() or 1),
            disk_mib_per_second=disk_mib_s,
            memory_free_percent=memory_free,
            swapins_delta=vm_counter_delta(
                self.previous_vm,
                vm,
                "Swapins",
            ),
            swapouts_delta=vm_counter_delta(
                self.previous_vm,
                vm,
                "Swapouts",
            ),
            pageouts_delta=vm_counter_delta(
                self.previous_vm,
                vm,
                "Pageouts",
            ),
            thermal_warning=thermal,
            performance_warning=performance,
            power_warning=power,
            ac_power=ac_power,
            lock_available=self.lock.probe(),
            max_foreign_cpu_percent=max_cpu,
            foreign_accelerator_processes=foreign_accelerators,
            drawio_export_processes=drawio,
            gpu_busy_count=self._gpu[0],
            gpu_last_submission_pid=self._gpu[1],
            gpu_submissions_since_last_check=self._gpu[2],
        )
        self.previous_vm = vm
        return replace(
            sample,
            sampler_elapsed_ms=(time.monotonic() - started) * 1000.0,
        )


def assess_window(
    samples: Sequence[HostSample],
    limits: AdmissionLimits,
    *,
    require_lock_available: bool,
    phase: str,
) -> WindowAssessment:
    reasons: list[str] = []
    if not samples:
        return WindowAssessment(False, (f"{phase}:no_samples",), {})

    if require_lock_available and any(not sample.lock_available for sample in samples):
        reasons.append(f"{phase}:metal_lock_busy")
    if any(not sample.ac_power for sample in samples):
        reasons.append(f"{phase}:not_on_ac_power")
    if any(sample.thermal_warning for sample in samples):
        reasons.append(f"{phase}:thermal_warning")
    if any(sample.performance_warning for sample in samples):
        reasons.append(f"{phase}:performance_warning")
    if any(sample.power_warning for sample in samples):
        reasons.append(f"{phase}:cpu_power_warning")
    if any(sample.swapins_delta > 0 for sample in samples):
        reasons.append(f"{phase}:swapin_activity")
    if any(sample.swapouts_delta > 0 for sample in samples):
        reasons.append(f"{phase}:swapout_activity")
    if any(sample.pageouts_delta > 0 for sample in samples):
        reasons.append(f"{phase}:pageout_activity")
    if any(sample.foreign_accelerator_processes for sample in samples):
        reasons.append(f"{phase}:foreign_accelerator_process")
    if any(sample.drawio_export_processes for sample in samples):
        reasons.append(f"{phase}:drawio_export_process")

    cpu_idle_p05 = _percentile(
        [sample.cpu_idle_percent for sample in samples],
        0.05,
    )
    load_p95 = _percentile(
        [sample.load1_per_logical_cpu for sample in samples],
        0.95,
    )
    disk_p95 = _percentile(
        [sample.disk_mib_per_second for sample in samples],
        0.95,
    )
    memory_p05 = _percentile(
        [sample.memory_free_percent for sample in samples],
        0.05,
    )
    foreign_p95 = _percentile(
        [sample.max_foreign_cpu_percent for sample in samples],
        0.95,
    )
    foreign_median = statistics.median(
        sample.max_foreign_cpu_percent for sample in samples
    )
    sampler_p95 = _percentile(
        [sample.sampler_elapsed_ms for sample in samples],
        0.95,
    )
    summary: dict[str, float | int] = {
        "sample_count": len(samples),
        "cpu_idle_p05": cpu_idle_p05,
        "load1_per_logical_cpu_p95": load_p95,
        "disk_mib_per_second_p95": disk_p95,
        "memory_free_percent_p05": memory_p05,
        "max_foreign_cpu_percent_p95": foreign_p95,
        "max_foreign_cpu_percent_median": foreign_median,
        "sampler_elapsed_ms_p95": sampler_p95,
    }
    if cpu_idle_p05 < limits.min_cpu_idle_p05:
        reasons.append(f"{phase}:cpu_idle_below_limit")
    if load_p95 > limits.max_load1_per_logical_cpu_p95:
        reasons.append(f"{phase}:load_above_limit")
    if disk_p95 > limits.max_disk_mib_per_second_p95:
        reasons.append(f"{phase}:disk_io_above_limit")
    if memory_p05 < limits.min_memory_free_percent_p05:
        reasons.append(f"{phase}:memory_pressure_below_limit")
    if foreign_p95 > limits.max_foreign_cpu_percent_p95:
        reasons.append(f"{phase}:foreign_cpu_p95_above_limit")
    if foreign_median > limits.max_foreign_cpu_percent_median:
        reasons.append(f"{phase}:foreign_cpu_median_above_limit")
    return WindowAssessment(not reasons, tuple(sorted(set(reasons))), summary)


def assess_runtime(
    samples: Sequence[HostSample],
    limits: AdmissionLimits,
) -> WindowAssessment:
    """Assess contamination while ignoring the benchmark's own CPU/GPU load."""

    broad = assess_window(
        samples,
        limits,
        require_lock_available=False,
        phase="runtime",
    )
    ignored_suffixes = (
        "cpu_idle_below_limit",
        "load_above_limit",
        "disk_io_above_limit",
        "memory_pressure_below_limit",
    )
    reasons = tuple(
        reason
        for reason in broad.reasons
        if not reason.endswith(ignored_suffixes)
    )
    return WindowAssessment(not reasons, reasons, broad.summary)


def _robust_upper(values: Sequence[float], cap: float, resolution: float) -> float:
    median = float(statistics.median(values))
    spread = 3.0 * 1.4826 * _median_absolute_deviation(values)
    return min(cap, median + max(spread, resolution))


def _robust_lower(values: Sequence[float], floor: float, resolution: float) -> float:
    median = float(statistics.median(values))
    spread = 3.0 * 1.4826 * _median_absolute_deviation(values)
    return max(floor, median - max(spread, resolution))


def derive_calibrated_limits(
    windows: Sequence[WindowAssessment],
    safety: AdmissionLimits,
) -> AdmissionLimits:
    if len(windows) < 3 or any(not window.passed for window in windows):
        raise ValueError("calibration requires at least three passing windows")

    def metric(name: str) -> list[float]:
        return [float(window.summary[name]) for window in windows]

    return AdmissionLimits(
        min_cpu_idle_p05=_robust_lower(
            metric("cpu_idle_p05"),
            safety.min_cpu_idle_p05,
            1.0,
        ),
        max_load1_per_logical_cpu_p95=_robust_upper(
            metric("load1_per_logical_cpu_p95"),
            safety.max_load1_per_logical_cpu_p95,
            0.02,
        ),
        max_disk_mib_per_second_p95=_robust_upper(
            metric("disk_mib_per_second_p95"),
            safety.max_disk_mib_per_second_p95,
            0.25,
        ),
        min_memory_free_percent_p05=_robust_lower(
            metric("memory_free_percent_p05"),
            safety.min_memory_free_percent_p05,
            1.0,
        ),
        max_foreign_cpu_percent_p95=_robust_upper(
            metric("max_foreign_cpu_percent_p95"),
            safety.max_foreign_cpu_percent_p95,
            1.0,
        ),
        max_foreign_cpu_percent_median=_robust_upper(
            metric("max_foreign_cpu_percent_median"),
            safety.max_foreign_cpu_percent_median,
            0.5,
        ),
    )


def classify_stability(
    values: Sequence[float],
    *,
    expected_count: int = 5,
) -> StabilityResult:
    reasons: list[str] = []
    finite = [float(value) for value in values if math.isfinite(value) and value > 0]
    if len(values) != expected_count or len(finite) != expected_count:
        return StabilityResult(
            False,
            len(values),
            None,
            None,
            None,
            None,
            (
                "requires_exactly_"
                f"{expected_count}_positive_finite_samples",
            ),
        )
    median = float(statistics.median(finite))
    cv = float(statistics.pstdev(finite) / statistics.mean(finite))
    mad_ratio = _median_absolute_deviation(finite) / median
    range_ratio = max(finite) / min(finite)
    if cv > 0.03:
        reasons.append("coefficient_of_variation_above_0.03")
    if mad_ratio > 0.02:
        reasons.append("mad_over_median_above_0.02")
    if range_ratio > 1.08:
        reasons.append("max_over_min_above_1.08")
    return StabilityResult(
        not reasons,
        len(finite),
        median,
        cv,
        mad_ratio,
        range_ratio,
        tuple(reasons),
    )


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} is missing or is not an object")
    return value


def _positive_finite(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return number


def _validate_sample_tokens(
    sample: Mapping[str, Any],
    *,
    expected_output_tokens: int,
    label: str,
) -> float:
    if int(sample["output_tokens"]) != expected_output_tokens:
        raise ValueError(f"{label} output_tokens do not match the request")
    if int(sample["post_first_tokens"]) != expected_output_tokens - 1:
        raise ValueError(f"{label} token denominator drifted")
    return _positive_finite(
        sample["post_first_ms_per_token"],
        f"{label} post_first_ms_per_token",
    )


def _load_exact_baseline_values(
    record: Mapping[str, Any],
    expected_output_tokens: int | None,
) -> list[float]:
    if record.get("schema") != EXPECTED_BENCHMARK_SCHEMA:
        raise ValueError("benchmark schema is not exact stock v2")
    if record.get("status") != EXPECTED_BENCHMARK_STATUS:
        raise ValueError("benchmark status is not MEASURED_STOCK_EXACT")
    synchronization = _mapping(
        _mapping(record["runtime_contract"], "runtime_contract").get(
            "synchronization"
        ),
        "runtime_contract.synchronization",
    )
    if synchronization.get("stream") != EXPECTED_GENERATION_STREAM:
        raise ValueError("benchmark did not use the exact generation stream")
    if synchronization.get("inside_token_loop") != (
        "no harness eval or synchronize"
    ):
        raise ValueError("benchmark token-loop synchronization drifted")
    result = _mapping(record["result"], "result")
    if result.get("warmup") != 2 or result.get("repeats") != 5:
        raise ValueError("benchmark must contain two warmups and five repeats")
    samples = result["raw_samples"]
    if not isinstance(samples, list) or len(samples) != 5:
        raise ValueError("benchmark must retain exactly five raw samples")
    if expected_output_tokens is None:
        target = record.get("target")
        if isinstance(target, Mapping) and "output_tokens" in target:
            expected_output_tokens = int(target["output_tokens"])
        else:
            expected_output_tokens = int(_mapping(samples[0], "sample 0")[
                "output_tokens"
            ])
    return [
        _validate_sample_tokens(
            _mapping(sample, f"benchmark sample {index}"),
            expected_output_tokens=expected_output_tokens,
            label=f"benchmark sample {index}",
        )
        for index, sample in enumerate(samples)
    ]


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_product_ab_provenance(record: Mapping[str, Any]) -> None:
    if record.get("authority") != "PERFORMANCE_ONLY":
        raise ValueError("product A/B authority is not PERFORMANCE_ONLY")
    protocol = _mapping(record.get("protocol"), "protocol")
    if (
        protocol.get("same_process") is not True
        or protocol.get("execution") != "serial"
        or protocol.get("entrypoint") != EXPECTED_GENERATION_ENTRYPOINT
    ):
        raise ValueError("product A/B execution provenance is not closed")
    synchronization = _mapping(
        protocol.get("synchronization"),
        "protocol.synchronization",
    )
    if (
        synchronization.get("stream") != EXPECTED_GENERATION_STREAM
        or synchronization.get("inside_token_loop")
        != "no harness eval or synchronize"
    ):
        raise ValueError("product A/B synchronization provenance is not closed")

    correctness = _mapping(record.get("correctness"), "correctness")
    if (
        correctness.get("authority") != "enginetailor.models.mlx.gate"
        or correctness.get("verdict") != "NOT_RUN_BY_THIS_BENCHMARK"
    ):
        raise ValueError("product A/B correctness authority drifted")

    arms = _mapping(record.get("arms"), "arms")
    accepted_arm = _mapping(arms.get("A"), "arms.A")
    candidate_arm = _mapping(arms.get("B"), "arms.B")
    candidate_variant = candidate_arm.get("variant")
    candidate_module = candidate_arm.get("module")
    if (
        accepted_arm.get("role") != "accepted"
        or accepted_arm.get("variant") != DEFAULT_MLX_VARIANT
        or candidate_arm.get("role") != "external_candidate"
        or not isinstance(candidate_variant, str)
        or not candidate_variant
        or not isinstance(candidate_module, str)
        or not candidate_module
    ):
        raise ValueError("product A/B arm provenance is not closed")

    environment = _mapping(record.get("environment"), "environment")
    public_generation = _mapping(
        environment.get("public_generation"),
        "environment.public_generation",
    )
    if (
        public_generation.get("entrypoint") != EXPECTED_GENERATION_ENTRYPOINT
        or public_generation.get("callable_same_object_between_arms") is not True
        or public_generation.get("stream_same_object_between_arms") is not True
    ):
        raise ValueError("product A/B callable/stream provenance is not closed")
    public_callable = _mapping(
        public_generation.get("callable"),
        "environment.public_generation.callable",
    )
    public_stream = _mapping(
        public_generation.get("generation_stream"),
        "environment.public_generation.generation_stream",
    )

    validation = _mapping(
        environment.get("runtime_validation"),
        "environment.runtime_validation",
    )
    required_true = (
        "distinct_runners",
        "distinct_models",
        "shared_mx_runtime",
        "external_candidate_protocol_validated",
    )
    if any(validation.get(key) is not True for key in required_true) or (
        validation.get("accepted_variant") != DEFAULT_MLX_VARIANT
        or validation.get("candidate_variant") != candidate_variant
    ):
        raise ValueError("product A/B runtime provenance is not closed")

    shared_model = _mapping(environment.get("model"), "environment.model")
    shared_packages = _mapping(environment.get("packages"), "environment.packages")
    environment_arms = _mapping(
        environment.get("arms"),
        "environment.arms",
    )
    model_identity_keys = (
        "repo",
        "requested_revision",
        "revision",
        "path",
        "manifest_sha256",
        "manifest_file_count",
        "identity_policy",
    )
    shared_identity = {key: shared_model.get(key) for key in model_identity_keys}
    if any(value is None for value in shared_identity.values()):
        raise ValueError("product A/B shared model provenance is incomplete")

    paths: dict[str, Mapping[str, Any]] = {}
    for arm in ("A", "B"):
        arm_environment = _mapping(
            environment_arms.get(arm),
            f"environment.arms.{arm}",
        )
        arm_model = _mapping(
            arm_environment.get("model"),
            f"environment.arms.{arm}.model",
        )
        observed_identity = {
            key: arm_model.get(key) for key in model_identity_keys
        }
        if observed_identity != shared_identity:
            raise ValueError(f"product A/B arm {arm} model provenance drifted")
        if _mapping(
            arm_environment.get("packages"),
            f"environment.arms.{arm}.packages",
        ) != shared_packages:
            raise ValueError(f"product A/B arm {arm} package provenance drifted")
        path = _mapping(
            arm_environment.get("mlx_lm_candidate_product_path"),
            f"environment.arms.{arm}.mlx_lm_candidate_product_path",
        )
        if (
            path.get("entrypoint") != EXPECTED_GENERATION_ENTRYPOINT
            or path.get("callable_and_stream_same_module") is not True
            or _mapping(path.get("callable"), f"arm {arm} callable")
            != public_callable
            or _mapping(path.get("generation_stream"), f"arm {arm} stream")
            != public_stream
        ):
            raise ValueError(
                f"product A/B arm {arm} callable/stream provenance drifted"
            )
        paths[arm] = path

    accepted_environment = _mapping(environment_arms["A"], "environment.arms.A")
    if (
        paths["A"].get("variant") != DEFAULT_MLX_VARIANT
        or accepted_environment.get("external_candidate") is not None
        or paths["A"].get("external_candidate_runtime") is not None
    ):
        raise ValueError("product A/B accepted provenance is not the default")

    candidate_environment = _mapping(environment_arms["B"], "environment.arms.B")
    static_external = _mapping(
        candidate_environment.get("external_candidate"),
        "environment.arms.B.external_candidate",
    )
    runtime_external = _mapping(
        paths["B"].get("external_candidate_runtime"),
        "environment.arms.B.external_candidate_runtime",
    )
    source_sha256 = runtime_external.get("source_sha256")
    if (
        paths["B"].get("variant") != candidate_variant
        or static_external.get("module") != candidate_module
        or runtime_external.get("module") != candidate_module
        or static_external.get("candidate_variant_expected") != candidate_variant
        or runtime_external.get("candidate_variant_declared") != candidate_variant
        or static_external.get("source_sha256") != source_sha256
        or not _valid_sha256(source_sha256)
        or runtime_external.get("protocol_validated") is not True
    ):
        raise ValueError("product A/B candidate provenance is not closed")


def _load_product_ab_values(
    record: Mapping[str, Any],
    expected_output_tokens: int | None,
) -> list[float]:
    if record.get("schema") != EXPECTED_PRODUCT_AB_SCHEMA:
        raise ValueError("benchmark schema is not exact product A/B v2")
    if record.get("status") != EXPECTED_PRODUCT_AB_STATUS:
        raise ValueError("benchmark status is not MEASURED_PRODUCT_AB_EXACT")
    _validate_product_ab_provenance(record)

    target = _mapping(record.get("target"), "target")
    requested_output_tokens = int(target["output_tokens"])
    if requested_output_tokens < 2:
        raise ValueError("product A/B output_tokens must be at least two")
    if (
        expected_output_tokens is not None
        and requested_output_tokens != expected_output_tokens
    ):
        raise ValueError("product A/B target output_tokens do not match the request")

    protocol = _mapping(record["protocol"], "protocol")
    result = _mapping(record.get("result"), "result")
    expected_orders = list(PRODUCT_AB_BLOCK_ORDERS)
    for label, container in (("protocol", protocol), ("result", result)):
        if (
            container.get("warmup_order") != "ABBA"
            or container.get("warmup_per_arm") != 2
            or container.get("blocks") != PRODUCT_AB_BLOCKS
            or container.get("block_orders") != expected_orders
            or container.get("samples_per_arm") != PRODUCT_AB_SAMPLES_PER_ARM
        ):
            raise ValueError(f"product A/B {label} schedule drifted")

    raw_sequence = result.get("raw_sequence")
    if (
        not isinstance(raw_sequence, list)
        or len(raw_sequence) != PRODUCT_AB_RAW_SAMPLE_COUNT
    ):
        raise ValueError(
            "product A/B must retain exactly "
            f"{PRODUCT_AB_RAW_SAMPLE_COUNT} raw_sequence samples"
        )
    grouped: dict[tuple[int, str], list[float]] = {
        (block, arm): []
        for block in range(PRODUCT_AB_BLOCKS)
        for arm in ("A", "B")
    }
    arm_sequence: dict[str, list[tuple[int, int, float]]] = {"A": [], "B": []}
    for sequence_index, raw_sample in enumerate(raw_sequence):
        sample = _mapping(raw_sample, f"raw_sequence[{sequence_index}]")
        block_index, position = divmod(sequence_index, 4)
        order = PRODUCT_AB_BLOCK_ORDERS[block_index]
        arm = order[position]
        if (
            sample.get("block_index") != block_index
            or sample.get("position") != position
            or sample.get("order") != order
            or sample.get("arm") != arm
        ):
            raise ValueError(
                f"product A/B raw_sequence[{sequence_index}] schedule drifted"
            )
        value = _validate_sample_tokens(
            sample,
            expected_output_tokens=requested_output_tokens,
            label=f"product A/B raw_sequence[{sequence_index}]",
        )
        grouped[(block_index, arm)].append(value)
        arm_sequence[arm].append(
            (
                int(sample["output_tokens"]),
                int(sample["post_first_tokens"]),
                value,
            )
        )

    result_arms = _mapping(result.get("arms"), "result.arms")
    for arm in ("A", "B"):
        arm_result = _mapping(result_arms.get(arm), f"result.arms.{arm}")
        raw_samples = arm_result.get("raw_samples")
        if (
            arm_result.get("samples") != PRODUCT_AB_SAMPLES_PER_ARM
            or not isinstance(raw_samples, list)
            or len(raw_samples) != PRODUCT_AB_SAMPLES_PER_ARM
        ):
            raise ValueError(
                f"product A/B arm {arm} must retain "
                f"{PRODUCT_AB_SAMPLES_PER_ARM} raw samples"
            )
        observed: list[tuple[int, int, float]] = []
        for index, raw_sample in enumerate(raw_samples):
            sample = _mapping(raw_sample, f"result.arms.{arm}.raw_samples[{index}]")
            value = _validate_sample_tokens(
                sample,
                expected_output_tokens=requested_output_tokens,
                label=f"product A/B arm {arm} sample {index}",
            )
            observed.append(
                (
                    int(sample["output_tokens"]),
                    int(sample["post_first_tokens"]),
                    value,
                )
            )
        if any(
            left[:2] != right[:2]
            or not math.isclose(left[2], right[2], rel_tol=1e-12, abs_tol=1e-12)
            for left, right in zip(observed, arm_sequence[arm], strict=True)
        ):
            raise ValueError(
                f"product A/B arm {arm} raw samples do not match raw_sequence"
            )

    block_results = result.get("block_results")
    if (
        not isinstance(block_results, list)
        or len(block_results) != PRODUCT_AB_BLOCKS
    ):
        raise ValueError(
            "product A/B must retain exactly "
            f"{PRODUCT_AB_BLOCKS} block results"
        )
    ratios: list[float] = []
    for block_index, block_result in enumerate(block_results):
        block = _mapping(block_result, f"block_results[{block_index}]")
        order = PRODUCT_AB_BLOCK_ORDERS[block_index]
        if block.get("block_index") != block_index or block.get("order") != order:
            raise ValueError(f"product A/B block {block_index} schedule drifted")
        accepted = float(statistics.median(grouped[(block_index, "A")]))
        candidate = float(statistics.median(grouped[(block_index, "B")]))
        ratio = candidate / accepted
        delta = candidate - accepted
        comparison = _mapping(
            block.get("comparison"),
            f"block_results[{block_index}].comparison",
        )
        declared_ratio = _positive_finite(
            comparison.get("candidate_over_accepted_ratio"),
            f"block_results[{block_index}] ratio",
        )
        declared_delta = float(comparison["candidate_minus_accepted_ms_per_token"])
        if (
            comparison.get("metric") != "post_first_ms_per_token"
            or not math.isfinite(declared_delta)
            or not math.isclose(
                declared_ratio,
                ratio,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            or not math.isclose(
                declared_delta,
                delta,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ):
            raise ValueError(
                f"product A/B block {block_index} paired comparison drifted"
            )
        ratios.append(ratio)
    return ratios


def load_benchmark_values(
    path: Path,
    measurement_kind: str = MEASUREMENT_EXACT_BASELINE,
    expected_output_tokens: int | None = None,
) -> list[float]:
    try:
        record = _mapping(json.loads(path.read_text()), "benchmark record")
        if measurement_kind == MEASUREMENT_EXACT_BASELINE:
            return _load_exact_baseline_values(record, expected_output_tokens)
        if measurement_kind == MEASUREMENT_PRODUCT_AB:
            return _load_product_ab_values(record, expected_output_tokens)
        raise ValueError(f"unsupported measurement kind {measurement_kind!r}")
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read benchmark samples from {path}: {exc}") from exc


def _requested_output_tokens(child_argv: Sequence[str]) -> int | None:
    values: list[str] = []
    for index, argument in enumerate(child_argv):
        if argument == "--steps":
            if index + 1 >= len(child_argv):
                raise ValueError("benchmark --steps requires a value")
            values.append(child_argv[index + 1])
        elif argument.startswith("--steps="):
            values.append(argument.split("=", 1)[1])
    if len(values) > 1:
        raise ValueError("benchmark argv must contain at most one --steps")
    if not values:
        return None
    output_tokens = int(values[0])
    if output_tokens < 2:
        raise ValueError("benchmark --steps must be at least two")
    return output_tokens


class QuiescenceController:
    def __init__(
        self,
        *,
        sampler: Sampler,
        lock: Lock,
        child_argv: Sequence[str],
        benchmark_output: Path,
        config: ControllerConfig,
        measurement_kind: str = MEASUREMENT_EXACT_BASELINE,
        clock: Clock | None = None,
        popen_factory: Callable[..., Any] = subprocess.Popen,
        values_loader: Callable[[Path], list[float]] | None = None,
    ):
        if not child_argv:
            raise ValueError("benchmark argv must not be empty")
        if measurement_kind not in MEASUREMENT_KINDS:
            raise ValueError(f"unsupported measurement kind {measurement_kind!r}")
        self.sampler = sampler
        self.lock = lock
        self.child_argv = tuple(child_argv)
        self.benchmark_output = benchmark_output
        self.config = config
        self.measurement_kind = measurement_kind
        self.clock = clock or SystemClock()
        self.popen_factory = popen_factory
        if values_loader is None:
            expected_output_tokens = _requested_output_tokens(self.child_argv)
            self.values_loader = lambda path: load_benchmark_values(
                path,
                measurement_kind=self.measurement_kind,
                expected_output_tokens=expected_output_tokens,
            )
        else:
            self.values_loader = values_loader
        self.phases: list[PhaseRecord] = []

    def _collect_window(
        self,
        *,
        phase: str,
        duration: float,
        deadline: float | None,
        allowed_roots: frozenset[int],
        limits: AdmissionLimits,
        require_lock_available: bool,
        runtime: bool = False,
    ) -> PhaseRecord:
        started = self.clock.monotonic()
        end = started + duration
        samples: list[HostSample] = []
        while self.clock.monotonic() < end:
            if deadline is not None and self.clock.monotonic() >= deadline:
                break
            samples.append(self.sampler.sample(allowed_roots=allowed_roots))
            remaining = end - self.clock.monotonic()
            if remaining > 0:
                self.clock.sleep(
                    min(self.config.sample_interval_seconds, remaining)
                )
        completed = self.clock.monotonic() >= end
        assessment = (
            assess_runtime(samples, limits)
            if runtime
            else assess_window(
                samples,
                limits,
                require_lock_available=require_lock_available,
                phase=phase,
            )
        )
        record = PhaseRecord(phase, completed, assessment, samples)
        self.phases.append(record)
        return record

    def _collect_runtime(
        self,
        process: Any,
        limits: AdmissionLimits,
    ) -> PhaseRecord:
        samples: list[HostSample] = []
        while True:
            try:
                samples.append(
                    self.sampler.sample(
                        allowed_roots=frozenset({int(process.pid)})
                    )
                )
            except Exception as exc:
                # Once a Metal child exists, keep the lease until it exits even
                # if observation fails. Never strand an unsupervised benchmark
                # outside the shared lock.
                process.wait()
                assessment = WindowAssessment(
                    False,
                    (f"runtime:sampler_error:{type(exc).__name__}:{exc}",),
                    {"sample_count": len(samples)},
                )
                record = PhaseRecord("runtime", False, assessment, samples)
                self.phases.append(record)
                return record
            if process.poll() is not None:
                break
            self.clock.sleep(self.config.sample_interval_seconds)
        assessment = assess_runtime(samples, limits)
        record = PhaseRecord("runtime", True, assessment, samples)
        self.phases.append(record)
        return record

    def _result(
        self,
        status: str,
        reasons: Sequence[str],
        *,
        child_started: bool = False,
        child_pid: int | None = None,
        child_exit_code: int | None = None,
        limits: AdmissionLimits | None = None,
        stability: StabilityResult | None = None,
    ) -> RunResult:
        return RunResult(
            status=status,
            reasons=tuple(reasons),
            child_argv=self.child_argv,
            measurement_kind=self.measurement_kind,
            stability_values_semantics=(
                "five_raw_post_first_ms_per_token_samples"
                if self.measurement_kind == MEASUREMENT_EXACT_BASELINE
                else PRODUCT_AB_STABILITY_SEMANTICS
            ),
            child_started=child_started,
            child_pid=child_pid,
            child_exit_code=child_exit_code,
            calibrated_limits=limits,
            stability=stability,
            phases=self.phases,
        )

    def run(self) -> RunResult:
        safety = AdmissionLimits()
        deadline = self.clock.monotonic() + self.config.deadline_seconds
        passing_calibrations: list[WindowAssessment] = []

        while (
            len(passing_calibrations) < self.config.calibration_windows
            and self.clock.monotonic() < deadline
        ):
            record = self._collect_window(
                phase=f"calibration_{len(self.phases) + 1}",
                duration=self.config.calibration_window_seconds,
                deadline=deadline,
                allowed_roots=frozenset(),
                limits=safety,
                require_lock_available=True,
            )
            if record.completed and record.assessment.passed:
                passing_calibrations.append(record.assessment)
                if len(passing_calibrations) < self.config.calibration_windows:
                    remaining = deadline - self.clock.monotonic()
                    if remaining > 0:
                        self.clock.sleep(
                            min(self.config.calibration_gap_seconds, remaining)
                        )

        if len(passing_calibrations) < self.config.calibration_windows:
            blockers = sorted(
                {
                    reason
                    for phase in self.phases
                    for reason in phase.assessment.reasons
                }
            )
            return self._result(
                NO_WINDOW,
                ("calibration_insufficient_before_deadline", *blockers),
            )

        limits = derive_calibrated_limits(passing_calibrations, safety)
        while self.clock.monotonic() < deadline:
            precheck = self._collect_window(
                phase="precheck",
                duration=self.config.precheck_seconds,
                deadline=deadline,
                allowed_roots=frozenset(),
                limits=limits,
                require_lock_available=True,
            )
            if not precheck.completed or not precheck.assessment.passed:
                continue
            if not self.lock.acquire():
                continue
            try:
                confirm = self._collect_window(
                    phase="locked_confirm",
                    duration=self.config.confirm_seconds,
                    deadline=deadline,
                    allowed_roots=frozenset(),
                    limits=limits,
                    require_lock_available=False,
                )
                if not confirm.completed or not confirm.assessment.passed:
                    continue

                try:
                    process = self.popen_factory(
                        list(self.child_argv),
                        shell=False,
                    )
                except Exception as exc:
                    return self._result(
                        BENCHMARK_FAILED,
                        (f"benchmark_start_failed:{type(exc).__name__}:{exc}",),
                        limits=limits,
                    )

                runtime = self._collect_runtime(process, limits)
                exit_code = int(process.wait())
                child_details = {
                    "child_started": True,
                    "child_pid": int(process.pid),
                    "child_exit_code": exit_code,
                    "limits": limits,
                }
                try:
                    postcheck = self._collect_window(
                        phase="postcheck",
                        duration=self.config.postcheck_seconds,
                        deadline=None,
                        allowed_roots=frozenset(),
                        limits=limits,
                        require_lock_available=False,
                    )
                except Exception as exc:
                    return self._result(
                        SIDECAR_FAILED,
                        (f"postcheck_sampler_error:{type(exc).__name__}:{exc}",),
                        **child_details,
                    )
                contamination = (
                    list(runtime.assessment.reasons)
                    + list(postcheck.assessment.reasons)
                )
                if contamination:
                    return self._result(
                        CONTAMINATED,
                        contamination,
                        **child_details,
                    )
                if exit_code != 0:
                    return self._result(
                        BENCHMARK_FAILED,
                        (f"benchmark_exit_code:{exit_code}",),
                        **child_details,
                    )
                try:
                    stability = classify_stability(
                        self.values_loader(self.benchmark_output),
                        expected_count=(
                            5
                            if self.measurement_kind
                            == MEASUREMENT_EXACT_BASELINE
                            else PRODUCT_AB_BLOCKS
                        ),
                    )
                except ValueError as exc:
                    return self._result(
                        BENCHMARK_FAILED,
                        (f"benchmark_output_invalid:{exc}",),
                        **child_details,
                    )
                if not stability.passed:
                    return self._result(
                        (
                            UNSTABLE
                            if self.measurement_kind == MEASUREMENT_EXACT_BASELINE
                            else UNSTABLE_PRODUCT_AB
                        ),
                        stability.reasons,
                        stability=stability,
                        **child_details,
                    )
                return self._result(
                    (
                        MEASURED_EXACT_BASELINE
                        if self.measurement_kind == MEASUREMENT_EXACT_BASELINE
                        else MEASURED_PRODUCT_AB
                    ),
                    (),
                    stability=stability,
                    **child_details,
                )
            finally:
                self.lock.release()

        blockers = sorted(
            {
                reason
                for phase in self.phases
                if phase.phase in {"precheck", "locked_confirm"}
                for reason in phase.assessment.reasons
            }
        )
        return self._result(
            NO_WINDOW,
            ("admission_incomplete_before_deadline", *blockers),
            limits=limits,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--sidecar-output", type=Path, required=True)
    parser.add_argument("--benchmark-output", type=Path, required=True)
    parser.add_argument(
        "--measurement-kind",
        choices=MEASUREMENT_KINDS,
        default=MEASUREMENT_EXACT_BASELINE,
    )
    parser.add_argument("--deadline-seconds", type=float, default=5400.0)
    parser.add_argument("--sample-interval-seconds", type=float, default=2.0)
    parser.add_argument("--calibration-windows", type=int, default=3)
    parser.add_argument("--calibration-window-seconds", type=float, default=180.0)
    parser.add_argument("--calibration-gap-seconds", type=float, default=60.0)
    parser.add_argument("--precheck-seconds", type=float, default=60.0)
    parser.add_argument("--confirm-seconds", type=float, default=180.0)
    parser.add_argument("--postcheck-seconds", type=float, default=60.0)
    parser.add_argument("benchmark_argv", nargs=argparse.REMAINDER)
    return parser


def _positive(value: float, name: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and >0")
    return value


def validate_output_contract(
    child_argv: Sequence[str],
    benchmark_output: Path,
) -> None:
    """Bind the child command to one fresh output artifact."""

    output_indices = [
        index for index, value in enumerate(child_argv) if value == "--output"
    ]
    if len(output_indices) != 1:
        raise ValueError("benchmark argv must contain exactly one --output")
    output_index = output_indices[0]
    if output_index + 1 >= len(child_argv):
        raise ValueError("benchmark --output requires a path")
    child_output = Path(child_argv[output_index + 1]).expanduser().resolve()
    expected_output = benchmark_output.expanduser().resolve()
    if child_output != expected_output:
        raise ValueError(
            "benchmark --output must equal --benchmark-output: "
            f"{child_output} != {expected_output}"
        )
    if expected_output.exists():
        raise ValueError(
            "benchmark output already exists; use a fresh artifact path to "
            "prevent stale-result acceptance"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    child_argv = list(args.benchmark_argv)
    if child_argv and child_argv[0] == "--":
        child_argv.pop(0)
    if not child_argv:
        parser.error("benchmark argv is required after --")
    try:
        validate_output_contract(child_argv, args.benchmark_output)
        config = ControllerConfig(
            deadline_seconds=_positive(args.deadline_seconds, "deadline-seconds"),
            sample_interval_seconds=_positive(
                args.sample_interval_seconds,
                "sample-interval-seconds",
            ),
            calibration_windows=max(3, int(args.calibration_windows)),
            calibration_window_seconds=_positive(
                args.calibration_window_seconds,
                "calibration-window-seconds",
            ),
            calibration_gap_seconds=_positive(
                args.calibration_gap_seconds,
                "calibration-gap-seconds",
            ),
            precheck_seconds=_positive(args.precheck_seconds, "precheck-seconds"),
            confirm_seconds=_positive(args.confirm_seconds, "confirm-seconds"),
            postcheck_seconds=_positive(args.postcheck_seconds, "postcheck-seconds"),
        )
    except ValueError as exc:
        parser.error(str(exc))

    lock = MetalFileLock(args.lock)
    sampler = SystemSampler(lock)
    controller = QuiescenceController(
        sampler=sampler,
        lock=lock,
        child_argv=child_argv,
        benchmark_output=args.benchmark_output,
        config=config,
        measurement_kind=args.measurement_kind,
    )
    try:
        result = controller.run()
    except Exception as exc:
        result = RunResult(
            status=SIDECAR_FAILED,
            reasons=(f"{type(exc).__name__}:{exc}",),
            child_argv=tuple(child_argv),
            measurement_kind=args.measurement_kind,
            stability_values_semantics=(
                "five_raw_post_first_ms_per_token_samples"
                if args.measurement_kind == MEASUREMENT_EXACT_BASELINE
                else PRODUCT_AB_STABILITY_SEMANTICS
            ),
            child_started=False,
        )
    args.sidecar_output.parent.mkdir(parents=True, exist_ok=True)
    args.sidecar_output.write_text(
        json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n"
    )
    print(
        "QUIESCENCE_RESULT "
        f"status={result.status} "
        f"child_started={str(result.child_started).lower()} "
        f"artifact={args.sidecar_output}"
    )
    return (
        0
        if result.status in {MEASURED_EXACT_BASELINE, MEASURED_PRODUCT_AB}
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
