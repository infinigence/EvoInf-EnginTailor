"""Small, runtime-only loader for the SGL JIT kernels used by enginetailor.

The serving framework is intentionally not imported here.  A release bundle
contains only the qualified ``csrc`` files and ``sgl_kernel`` headers under
``runtime/vendor/sgl_jit``; a development checkout falls back to the same files
from the installed ``sglang`` distribution.  Compilation still uses TVM-FFI
and the original SGL kernel sources, so this changes packaging, not kernel math.

The loader follows the Apache-2.0 SGLang JIT loader's public build convention.
The exported asset directory includes SGLang's license.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import logging
import os
import pathlib
import re
from contextlib import contextmanager
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)


def cache_once(function):
    results = {}

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        key = (args, tuple(sorted(kwargs.items())))
        if key not in results:
            results[key] = function(*args, **kwargs)
        return results[key]

    return wrapper


def _find_kernel_path() -> pathlib.Path:
    """Resolve the currently configured source tree without mutating caches."""
    override = os.environ.get("ENGINETAILOR_SGL_JIT_ROOT")
    candidates = []
    if override:
        candidates.append(pathlib.Path(override).expanduser())
    candidates.append(pathlib.Path(__file__).resolve().parents[2] / "vendor" / "sgl_jit")
    try:
        distribution = importlib.metadata.distribution("sglang")
    except importlib.metadata.PackageNotFoundError:
        distribution = None
    if distribution is not None:
        candidates.append(distribution.locate_file("sglang/jit_kernel"))
    for candidate in candidates:
        resolved = pathlib.Path(candidate).resolve()
        if (resolved / "include").is_dir() and (resolved / "csrc").is_dir():
            return resolved
    # Missing optional dependency (sglang): raise ModuleNotFoundError so the
    # smoke/gate import sweep classifies this as a skippable env-limit
    # (see enginetailor.smoke._is_env_limit) instead of a structural break.
    raise ModuleNotFoundError(
        "enginetailor SGL JIT assets are absent; install sglang for development or "
        "use a qualified engine bundle containing runtime/vendor/sgl_jit"
    )


_LEGACY_KERNEL_PATH: pathlib.Path | None = None
_PLAN_KERNEL_PATH: pathlib.Path | None = None


def _resolve_kernel_path() -> pathlib.Path:
    """Return the process-bound JIT source tree.

    Legacy execution resolves once on first use. Plan-aware execution binds a
    freshly resolved path during engine startup and never consults environment
    selectors from a request path.
    """
    global _LEGACY_KERNEL_PATH
    if _PLAN_KERNEL_PATH is not None:
        return _PLAN_KERNEL_PATH
    if _LEGACY_KERNEL_PATH is None:
        _LEGACY_KERNEL_PATH = _find_kernel_path()
    return _LEGACY_KERNEL_PATH


def bind_kernel_path_for_plan() -> pathlib.Path:
    """Bind the exact JIT source tree, rejecting a stale legacy resolution."""
    global _PLAN_KERNEL_PATH
    resolved = _find_kernel_path()
    if _LEGACY_KERNEL_PATH is not None and _LEGACY_KERNEL_PATH != resolved:
        raise RuntimeError(
            "plan-aware SGL JIT source conflicts with the path already bound "
            f"by legacy execution ({_LEGACY_KERNEL_PATH} != {resolved})"
        )
    if _PLAN_KERNEL_PATH is not None and _PLAN_KERNEL_PATH != resolved:
        raise RuntimeError(
            "this process already bound a different plan-aware SGL JIT source"
        )
    _PLAN_KERNEL_PATH = resolved
    return resolved


def prerequisites_available() -> bool:
    """Read-only probe for the source and loader closure used by SGL JIT."""
    try:
        from tvm_ffi.cpp import load_inline

        root = _find_kernel_path()
        required = (
            root / "csrc" / "elementwise" / "fused_add_rmsnorm.cuh",
            root / "csrc" / "elementwise" / "qknorm.cuh",
            root / "csrc" / "elementwise" / "rope.cuh",
            root / "csrc" / "elementwise" / "kvcache.cuh",
        )
        return callable(load_inline) and all(path.is_file() for path in required)
    except Exception:
        return False


DEFAULT_CFLAGS = ["-std=c++20", "-O3"]

_QUOTED_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
_ANGLE_INCLUDE_RE = re.compile(
    r"^\s*#\s*include\s*<(sgl_kernel/[^>]+)>", re.MULTILINE
)


def _source_hash(source_files: list[str]) -> str:
    digest = hashlib.sha256()
    seen: set[pathlib.Path] = set()
    stack = [pathlib.Path(path).resolve() for path in source_files]
    kernel_path = _resolve_kernel_path()
    include_dir = kernel_path / "include"
    while stack:
        path = stack.pop()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        data = path.read_bytes()
        try:
            identity = path.relative_to(kernel_path).as_posix()
        except ValueError:
            identity = path.name
        digest.update(identity.encode())
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
        text = data.decode(errors="ignore")
        for include in _QUOTED_INCLUDE_RE.findall(text):
            candidate = (path.parent / include).resolve()
            if candidate.is_file():
                stack.append(candidate)
        for include in _ANGLE_INCLUDE_RE.findall(text):
            candidate = (include_dir / include).resolve()
            if candidate.is_file():
                stack.append(candidate)
    return digest.hexdigest()[:16]


_CPP_DTYPE = {
    torch.float: "fp32_t",
    torch.float16: "fp16_t",
    torch.float8_e4m3fn: "fp8_e4m3_t",
    torch.bfloat16: "bf16_t",
    torch.int8: "int8_t",
    torch.int32: "int32_t",
    torch.int64: "int64_t",
}


class CPPArgList(list[str]):
    def __str__(self) -> str:
        return ", ".join(self)


def make_cpp_args(*arguments) -> CPPArgList:
    def convert(argument) -> str:
        if isinstance(argument, bool):
            return "true" if argument else "false"
        if isinstance(argument, (int, float, str)):
            return str(argument)
        if isinstance(argument, torch.dtype):
            return _CPP_DTYPE[argument]
        raise TypeError(f"unsupported C++ template argument: {type(argument)}")

    return CPPArgList(convert(argument) for argument in arguments)


@dataclass(frozen=True)
class ArchInfo:
    major: int
    minor: int

    @property
    def target_name(self) -> str:
        return f"{self.major}.{self.minor}"

    @property
    def jit_flag(self) -> str:
        return f"-DSGL_CUDA_ARCH={self.major * 100 + self.minor * 10}"


@cache_once
def get_jit_cuda_arch() -> ArchInfo:
    device = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(device)
    return ArchInfo(major, minor)


@cache_once
def is_arch_support_pdl() -> bool:
    return not torch.version.hip and get_jit_cuda_arch().major >= 9


@contextmanager
def _compile_context():
    name = "TVM_FFI_CUDA_ARCH_LIST"
    previous = os.environ.get(name)
    os.environ[name] = get_jit_cuda_arch().target_name
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def _wrapper(export_name: str, kernel_name: str) -> str:
    return f"TVM_FFI_DLL_EXPORT_TYPED_FUNC({export_name}, ({kernel_name}));"


def _tvm_ffi_version() -> str:
    try:
        return importlib.metadata.version("apache-tvm-ffi")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def load_jit(
    *arguments: str,
    cuda_files: list[str],
    cuda_wrappers: list[tuple[str, str]],
):
    """Compile/load one header-only CUDA module using the qualified assets."""
    from tvm_ffi.cpp import load_inline

    kernel_path = _resolve_kernel_path()
    sources = []
    resolved_files = []
    for source in cuda_files:
        path = pathlib.Path(source)
        if not path.is_absolute():
            path = kernel_path / "csrc" / path
        path = path.resolve()
        resolved_files.append(str(path))
        sources.append(f'#include "{path}"')
    sources.extend(_wrapper(*item) for item in cuda_wrappers)

    module_name = "sgl_kernel_jit_" + "_".join(str(item) for item in arguments)
    module_name += "_" + _source_hash(resolved_files)
    arch = get_jit_cuda_arch()
    cache_root = pathlib.Path(
        os.environ.get("TVM_FFI_CACHE_DIR", "~/.cache/tvm-ffi")
    ).expanduser()
    build_directory = cache_root / (
        f"{module_name}__arch_{arch.target_name}"
        f"__tvmffi_{_tvm_ffi_version()}"
    )
    prebuilt = build_directory / f"{module_name}.so"
    if prebuilt.is_file():
        from tvm_ffi import load_module

        try:
            return load_module(str(prebuilt))
        except Exception:
            logger.warning("cached JIT module failed to load; rebuilding %s", module_name)

    flags = [
        arch.jit_flag,
        "-std=c++20",
        "-O3",
        "--expt-relaxed-constexpr",
    ]
    with _compile_context():
        return load_inline(
            module_name,
            cuda_sources=sources,
            extra_cflags=DEFAULT_CFLAGS,
            extra_cuda_cflags=flags,
            extra_include_paths=[str(kernel_path / "include")],
            build_directory=str(build_directory),
        )
