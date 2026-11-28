"""Hardware feasibility contracts for quantized execution.

The allocatable value is the backend/OS probe's measured value.  Admission does
not apply a second policy reserve or percentage cap: a candidate fits when its
measured peak is no greater than what the hardware reports as allocatable.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import subprocess
from typing import Any


@dataclass(frozen=True)
class HardwareEnvelope:
    platform: str
    device: str
    total_memory_bytes: int
    allocatable_memory_bytes: int
    features: frozenset[str]
    measurement: str

    def __post_init__(self) -> None:
        if self.total_memory_bytes < 0 or self.allocatable_memory_bytes < 0:
            raise ValueError("hardware memory values must be non-negative")
        if self.allocatable_memory_bytes > self.total_memory_bytes:
            raise ValueError("allocatable memory cannot exceed total memory")


@dataclass(frozen=True)
class ResourceAdmission:
    accepted: bool
    required_peak_bytes: int
    allocatable_bytes: int
    remaining_bytes: int
    over_by_bytes: int


def admit_peak_memory(
    required_peak_bytes: int,
    envelope: HardwareEnvelope,
) -> ResourceAdmission:
    """Admit exactly against current allocatable memory, with no policy haircut."""

    if required_peak_bytes < 0:
        raise ValueError("required peak memory must be non-negative")
    remaining = envelope.allocatable_memory_bytes - required_peak_bytes
    return ResourceAdmission(
        accepted=remaining >= 0,
        required_peak_bytes=required_peak_bytes,
        allocatable_bytes=envelope.allocatable_memory_bytes,
        remaining_bytes=max(remaining, 0),
        over_by_bytes=max(-remaining, 0),
    )


def detect_cuda_envelope(
    *,
    device: int = 0,
    torch_module: Any | None = None,
) -> HardwareEnvelope:
    """Read CUDA's current free/total VRAM and architecture capability."""

    if torch_module is None:
        import torch as torch_module

    if not torch_module.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    free_bytes, total_bytes = torch_module.cuda.mem_get_info(device)
    major, minor = torch_module.cuda.get_device_capability(device)
    features = {"cuda", f"sm_{major}{minor}"}
    if major >= 7:
        features.add("int8_tensor_core")
    if major > 8 or (major == 8 and minor >= 9):
        features.add("fp8_tensor_core")
    return HardwareEnvelope(
        platform="cuda",
        device=f"cuda:{device} ({torch_module.cuda.get_device_name(device)})",
        total_memory_bytes=int(total_bytes),
        allocatable_memory_bytes=int(free_bytes),
        features=frozenset(features),
        measurement="torch.cuda.mem_get_info",
    )


def _mac_memory_probe() -> tuple[int, int]:
    total_result = subprocess.run(
        ["sysctl", "-n", "hw.memsize"],
        check=True,
        capture_output=True,
        text=True,
    )
    vm_result = subprocess.run(
        ["vm_stat"],
        check=True,
        capture_output=True,
        text=True,
    )
    page_match = re.search(r"page size of (\d+) bytes", vm_result.stdout)
    if page_match is None:
        raise RuntimeError("cannot parse vm_stat page size")
    page_size = int(page_match.group(1))
    reclaimable_pages = 0
    labels = ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")
    for label in labels:
        match = re.search(
            rf"^{re.escape(label)}:\s+(\d+)\.",
            vm_result.stdout,
            re.MULTILINE,
        )
        if match:
            reclaimable_pages += int(match.group(1))
    return int(total_result.stdout.strip()), reclaimable_pages * page_size


def detect_metal_envelope(
    *,
    total_memory_bytes: int | None = None,
    allocatable_memory_bytes: int | None = None,
    mlx_module: Any | None = None,
) -> HardwareEnvelope:
    """Read the current unified-memory envelope used by Metal.

    Explicit memory values are accepted for a target-owned probe.  Otherwise
    macOS ``sysctl``/``vm_stat`` supply total and currently reclaimable bytes.
    Neither path applies an additional reserve percentage.
    """

    externally_measured = (
        total_memory_bytes is not None and allocatable_memory_bytes is not None
    )
    if not externally_measured:
        probed_total, probed_allocatable = _mac_memory_probe()
        total_memory_bytes = (
            probed_total if total_memory_bytes is None else total_memory_bytes
        )
        allocatable_memory_bytes = (
            probed_allocatable
            if allocatable_memory_bytes is None
            else allocatable_memory_bytes
        )
    if mlx_module is None:
        try:
            import mlx.core as mlx_module
        except ImportError:
            mlx_module = None
    features = {"metal"}
    if mlx_module is not None and hasattr(mlx_module, "quantized_matmul"):
        features.add("mlx_quantized_matmul")
    measurement = "provided target probe" if externally_measured else "macOS vm_stat"
    if mlx_module is not None:
        measurement += " + MLX capability probe"
    return HardwareEnvelope(
        platform="metal",
        device="metal:0 (Apple unified memory)",
        total_memory_bytes=int(total_memory_bytes),
        allocatable_memory_bytes=int(allocatable_memory_bytes),
        features=frozenset(features),
        measurement=measurement,
    )
