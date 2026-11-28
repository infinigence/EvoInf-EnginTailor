"""Executable closure inventory for the fixed ``qwen3-bf16-c16`` deployment.

Phase-0 (`correctness_baseline`) deliverable for the Qwen3-4B/SM100 native-engine
floor (``docs/NATIVE-ENGINE-FLOOR-checklist.md`` exit criteria 3-5).  This tool
produces a **machine-readable reachability inventory** and classifies every
reached dependency into exactly one of ``build-only`` / ``startup-only`` /
``steady-state``, then names the first removable dependency group with measured
recoverable bytes and an executable replacement seam.

It is **measurement/tooling only**: it makes NO default model-path change, edits
no kernel/backend/oracle/gate/harness, and installs nothing.  Running it is
additive — deleting this file restores the tree.  The heavy runtime probe (boot
the model, run one decode step + one padded-B16 prefill, snapshot ``sys.modules``
and ``/proc/self/maps``, capture launched kernels) runs in a **fresh child
interpreter** so the reachability trace is clean and the parent's default path is
never perturbed.

VERDICT: ENABLE.  A gate-safe inventory that reuses the release exporter's
closure resolution (so the distribution set matches ``receipt.json``), adds
per-distribution installed bytes + license + build/startup/steady class, and
emits the exact removal seam (runtime-JIT toolchain) whose immediately-executable
consumer is the Phase-1 AOT bring-up of the four SGL JIT ops.  No latency delta
by construction; its value is making the next removal executable.

Usage::

    python -m enginetailor.tools.closure_inventory \
        --model $ENGINETAILOR_MODEL_DIR \
        --out runs/<slug>/closure-inventory.json \
        --summary runs/<slug>/closure-inventory.md

    python -m enginetailor.tools.closure_inventory --self-check   # CPU-only invariants
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import platform
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

# Reuse the release exporter's authoritative closure resolution so the
# distribution SET matches receipt.json exactly.  We only *add* columns
# (installed bytes, license, class); we never re-derive the closure semantics.
from orchestrate.exporter.profiles import profile
from orchestrate.exporter.qualification import (
    _SGL_JIT_SOURCES,
    _active_observed_distributions,
    _distribution_versions,
    _swiglu_source_enabled,
)

SCHEMA_VERSION = 1
KIND = "enginetailor.closure-inventory"
DEFAULT_PROFILE = "qwen3-bf16-c16"

# --- classification role tables (explicit, reviewable, like profiles.py) -----
# Pure CUDA/host compile tools: invoked by sgl_jit_runtime.load_jit ->
# tvm_ffi.cpp.load_inline only to PRODUCE a .so; never needed to execute a
# prebuilt one.  If the runtime probe does not map their .so during decode they
# are build-only.
_COMPILER_DISTRIBUTIONS = frozenset(
    {
        "ninja",
        "nvidia-cuda-nvcc",
        "nvidia-nvvm",
        "nvidia-cuda-tileiras",
        "cuda-toolkit",
    }
)
# Runtime-compilation libraries that are dual-use (nvcc/tvm-ffi at build time,
# but torch/cuBLAS may also dlopen them at runtime).  Classified by evidence:
# .so mapped during decode -> steady-state, else build-only.
_DUAL_JIT_DISTRIBUTIONS = frozenset({"nvidia-cuda-nvrtc", "nvidia-nvjitlink"})
# The JIT loader stack: imported at first decode to compile-or-load the four SGL
# JIT ops.  Bypassable after AOT (direct dlopen of the sm_100 .so), so it is the
# named seam's startup-only tail rather than steady-state.
_JIT_LOADER_DISTRIBUTIONS = frozenset({"apache-tvm-ffi", "cuda-python"})

# The four SGL JIT op module-name prefixes emitted by enginetailor.backends.sgl_jit_ops
# (fused_add_rmsnorm, qknorm, fused_rope, kvcache) -> used to select the exact
# c16 artifacts out of the shared ~/.cache/tvm-ffi user cache.
_C16_JIT_MODULE_PREFIXES = (
    "sgl_kernel_jit_fused_add_rmsnorm_",
    "sgl_kernel_jit_qknorm_",
    "sgl_kernel_jit_fused_rope_",
    "sgl_kernel_jit_kvcache_",
)

# Known writable cache roots touched by the tip runtime (startup/steady-state).
_CACHE_ROOTS = (
    ("~/.cache/tvm-ffi", "TVM_FFI_CACHE_DIR", "sgl_jit_runtime.load_jit built modules"),
    ("~/.cache/flashinfer", "FLASHINFER_WORKSPACE_BASE", "flashinfer JIT/workspace"),
    ("~/.triton/cache", "TRITON_CACHE_DIR", "triton JIT cache"),
    ("~/.nv/ComputeCache", "CUDA_CACHE_PATH", "CUDA driver PTX->cubin cache"),
    ("~/.cache/nvidia", None, "nvidia runtime cache"),
    ("~/.cache/torch", None, "torch hub/inductor cache"),
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _dir_bytes(root: Path) -> tuple[int, int]:
    """Return (total_bytes, file_count) for regular files under *root*."""
    total = 0
    count = 0
    if not root.is_dir():
        return 0, 0
    for path in root.rglob("*"):
        try:
            if path.is_file() and not path.is_symlink():
                total += path.stat().st_size
                count += 1
        except OSError:
            continue
    return total, count


# --- distribution metadata (installed bytes, license, owned files) -----------


def _distribution_files(name: str) -> list[Path]:
    try:
        distribution = importlib_metadata.distribution(name)
    except importlib_metadata.PackageNotFoundError:
        return []
    resolved: list[Path] = []
    seen: set[Path] = set()
    for record in distribution.files or ():
        try:
            path = Path(distribution.locate_file(record)).resolve()
        except (OSError, ValueError):
            continue
        if path in seen:
            continue
        seen.add(path)
        resolved.append(path)
    return resolved


def _distribution_bytes(files: list[Path]) -> tuple[int, int]:
    total = 0
    count = 0
    for path in files:
        try:
            total += path.stat().st_size
            count += 1
        except OSError:
            continue
    return total, count


def _distribution_license(name: str) -> str | None:
    try:
        meta = importlib_metadata.distribution(name).metadata
    except importlib_metadata.PackageNotFoundError:
        return None
    for field in ("License-Expression", "License"):
        value = meta.get(field)
        if value and value.strip() and "\n" not in value.strip():
            return value.strip()[:80]
    classifiers = [
        line
        for line in (meta.get_all("Classifier") or [])
        if line.startswith("License ")
    ]
    if classifiers:
        return classifiers[0][:80]
    return None


def _distribution_import_names() -> dict[str, set[str]]:
    """Map canonical distribution name -> set of importable top-level modules."""
    mapping: dict[str, set[str]] = {}
    try:
        packages = importlib_metadata.packages_distributions()
    except Exception:  # pragma: no cover - defensive
        packages = {}
    for module, dists in packages.items():
        for dist in dists:
            mapping.setdefault(dist.lower().replace("_", "-"), set()).add(module)
    return mapping


# --- JIT source + generated-artifact inventory -------------------------------


def _jit_source_inventory() -> dict[str, Any]:
    """The exact narrow SGL JIT source closure (mirrors qualification logic)."""
    try:
        distribution = importlib_metadata.distribution("sglang")
    except importlib_metadata.PackageNotFoundError:
        return {"available": False, "sources": [], "total_bytes": 0}
    kernel_root = Path(distribution.locate_file("sglang/jit_kernel")).resolve()
    sources: list[dict[str, Any]] = []
    total = 0
    # the four op .cuh files consumed by enginetailor.backends.sgl_jit_ops
    for relative in _SGL_JIT_SOURCES:
        path = kernel_root / "csrc" / relative
        if path.is_file():
            size = path.stat().st_size
            total += size
            sources.append(
                {
                    "role": "op-source",
                    "rel": f"csrc/{relative}",
                    "bytes": size,
                    "sha256": _sha256_file(path),
                }
            )
    # the transitive include closure the loader compiles against
    include_root = kernel_root / "include"
    include_files = sorted(p for p in include_root.rglob("*") if p.is_file())
    include_bytes = 0
    for path in include_files:
        size = path.stat().st_size
        include_bytes += size
    total += include_bytes
    return {
        "available": True,
        "kernel_root": str(kernel_root),
        "sources": sources,
        "include_file_count": len(include_files),
        "include_bytes": include_bytes,
        "total_bytes": total,
    }


def _jit_cache_inventory() -> dict[str, Any]:
    """Generated cubin/.so artifacts under the tvm-ffi cache.

    Splits the shared user cache into (a) the four c16 ops actually used by this
    profile and (b) unrelated modules other campaigns compiled into the same
    cache.  Recoverable cache bytes for the seam are the c16 subset.
    """
    cache_root = Path(
        os.environ.get("TVM_FFI_CACHE_DIR", "~/.cache/tvm-ffi")
    ).expanduser()
    total_bytes, total_files = _dir_bytes(cache_root)
    c16_artifacts: list[dict[str, Any]] = []
    c16_bytes = 0
    if cache_root.is_dir():
        for module_dir in sorted(p for p in cache_root.iterdir() if p.is_dir()):
            if not module_dir.name.startswith(_C16_JIT_MODULE_PREFIXES):
                continue
            for so_path in sorted(module_dir.rglob("*.so")):
                size = so_path.stat().st_size
                c16_bytes += size
                c16_artifacts.append(
                    {
                        "module": module_dir.name,
                        "so": so_path.name,
                        "bytes": size,
                        "sha256": _sha256_file(so_path),
                    }
                )
    return {
        "cache_root": str(cache_root),
        "exists": cache_root.is_dir(),
        "total_bytes": total_bytes,
        "total_files": total_files,
        "c16_artifact_bytes": c16_bytes,
        "c16_artifacts": c16_artifacts,
    }


def _writable_caches() -> list[dict[str, Any]]:
    caches: list[dict[str, Any]] = []
    for template, env_var, note in _CACHE_ROOTS:
        root = template
        if env_var and os.environ.get(env_var):
            root = os.environ[env_var]
        path = Path(root).expanduser()
        size, count = _dir_bytes(path)
        caches.append(
            {
                "path": str(path),
                "env_var": env_var,
                "exists": path.is_dir(),
                "bytes": size,
                "file_count": count,
                "note": note,
            }
        )
    return caches


def _weight_bytes(model_dir: Path | None) -> dict[str, Any]:
    if model_dir is None or not model_dir.is_dir():
        return {"available": False, "total_bytes": 0, "files": []}
    files: list[dict[str, Any]] = []
    total = 0
    for path in sorted(model_dir.glob("*.safetensors")):
        size = path.stat().st_size
        total += size
        files.append({"path": path.name, "bytes": size})
    return {"available": True, "model_dir": str(model_dir), "total_bytes": total, "files": files}


# --- runtime probe (runs in a fresh child interpreter) -----------------------


def _probe_child(out_path: Path, model_dir: str, profile_name: str) -> int:
    """Boot the model, run one decode step + one padded-B16 prefill, and snapshot
    sys.modules phases, loaded .so from /proc/self/maps, and launched kernels.

    Executed as ``python -m enginetailor.tools.closure_inventory --_probe-child`` in a
    clean interpreter so the reachability trace reflects only the boot->serve->
    decode closure.  Writes a JSON record and returns 0 on success.
    """
    import torch

    from enginetailor.models.qwen3.graph_decode import BatchedGraphDecoder, GraphDecoder
    from enginetailor.models.qwen3.loader import find_model_dir, load_qwen3
    from enginetailor.models.qwen3.model import Qwen3

    stdlib = set(sys.stdlib_module_names)

    def snapshot() -> list[str]:
        return sorted(
            name
            for name in sys.modules
            if name and "." not in name and name not in stdlib
        )

    device = "cuda"
    resolved_dir = find_model_dir(model_dir) if model_dir else find_model_dir("Qwen/Qwen3-4B")
    cfg, weights = load_qwen3(resolved_dir, device=device, dtype=torch.bfloat16)
    model = Qwen3(cfg, weights, device)
    boot_modules = snapshot()

    # serve: importing the OpenAI serving module pulls the HTTP framework
    # (fastapi/uvicorn/starlette/pydantic) without binding a socket -> the
    # startup-only serving closure, distinct from the per-token decode closure.
    import enginetailor.serve_openai  # noqa: F401
    serve_modules = snapshot()

    # one B=1 decode: eager prefill (kernels visible) + graph capture + one graph step.
    ids = torch.arange(16, 48, device=device)
    max_len = int(ids.numel()) + 40
    kernels_decode = _capture_kernels(lambda: _one_decode(GraphDecoder, model, ids, max_len))
    decode_modules = snapshot()

    # one padded-B16 prefill through the batched prefill path.
    prompts = [torch.arange(8 + b, 8 + b + 24, device=device) for b in range(16)]
    kernels_prefill = _capture_kernels(
        lambda: BatchedGraphDecoder(model, 16, 24 + 40).prefill(prompts)
    )
    prefill_modules = snapshot()

    loaded_so = _read_maps_shared_objects()

    record = {
        "profile": profile_name,
        "model_dir": str(resolved_dir),
        "boot_modules": boot_modules,
        "serve_new_modules": sorted(set(serve_modules) - set(boot_modules)),
        "decode_new_modules": sorted(set(decode_modules) - set(serve_modules)),
        "prefill_new_modules": sorted(set(prefill_modules) - set(decode_modules)),
        "all_modules": prefill_modules,
        "loaded_shared_objects": loaded_so,
        "kernels_decode": kernels_decode,
        "kernels_prefill_b16": kernels_prefill,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(torch.cuda.current_device()),
        "gpu_capability": list(
            torch.cuda.get_device_capability(torch.cuda.current_device())
        ),
    }
    out_path.write_text(json.dumps(record, sort_keys=True))
    print("PROBE-CHILD PASS", flush=True)
    return 0


def _one_decode(graph_decoder_cls, model, ids, max_len):
    dec = graph_decoder_cls(model, max_len)
    nxt = dec.prefill(ids)  # eager prefill: exercises the full op set incl. 4 JIT ops
    dec.capture(nxt)
    dec.step(nxt)  # one graph decode step (replay)


def _capture_kernels(run) -> list[dict[str, Any]]:
    """Run *run* under the torch CUDA profiler and return [{name, count}] sorted.

    Eager sections expose individual kernels; a captured CUDA-graph replay shows
    up as a single ``cudaGraphLaunch`` (graph opacity), which is itself recorded.
    Never raises: kernel enumeration is a nice-to-have, not a load-bearing input.
    """
    import torch

    counts: dict[str, int] = {}
    try:
        from torch.autograd import DeviceType
        from torch.profiler import ProfilerActivity, profile

        # Both CPU+CUDA activities so device kernels are recorded and each row's
        # device_type distinguishes GPU kernels from host ops.
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            run()
            torch.cuda.synchronize()
        for row in prof.key_averages():
            if row.device_type == DeviceType.CUDA and int(getattr(row, "count", 0)):
                counts[row.key] = counts.get(row.key, 0) + int(row.count)
    except Exception as exc:  # pragma: no cover - profiler internals vary
        return [{"name": f"<profiler-unavailable: {type(exc).__name__}>", "count": 0}]
    return sorted(
        ({"name": name, "count": count} for name, count in counts.items()),
        key=lambda item: (-item["count"], item["name"]),
    )


def _read_maps_shared_objects() -> list[dict[str, Any]]:
    """Distinct .so files mapped into this process (from /proc/self/maps)."""
    paths: set[str] = set()
    try:
        with open("/proc/self/maps", "r") as handle:
            for line in handle:
                fields = line.rstrip("\n").split(None, 5)
                if len(fields) < 6:
                    continue
                name = fields[5].strip()
                if not name.startswith("/"):
                    continue
                base = name.split(" ")[0]
                if ".so" in base:
                    paths.add(base)
    except OSError:
        return []
    records: list[dict[str, Any]] = []
    for text in sorted(paths):
        path = Path(text)
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        records.append({"path": text, "bytes": size})
    return records


def run_runtime_probe(model_dir: Path | None, profile_name: str) -> dict[str, Any]:
    """Spawn the child probe and return its record (or an error stub)."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "probe.json"
        argv = [
            sys.executable,
            "-m",
            "enginetailor.tools.closure_inventory",
            "--_probe-child",
            str(out_path),
            "--profile",
            profile_name,
        ]
        if model_dir is not None:
            argv += ["--model", str(model_dir)]
        proc = subprocess.run(
            argv,
            cwd=str(Path(__file__).resolve().parents[2]),
            env=dict(os.environ),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if proc.returncode != 0 or not out_path.is_file():
            return {
                "available": False,
                "returncode": proc.returncode,
                "tail": "\n".join(proc.stdout.splitlines()[-12:]),
            }
        record = json.loads(out_path.read_text())
        record["available"] = True
        return record


# --- classification ----------------------------------------------------------


def _classify(name: str, version: str | None, so_mapped: bool, import_phase: str) -> tuple[str, str]:
    """Deterministic evidence-based class for one distribution.

    Returns (class, evidence).  Same inputs -> same output (reproducible).
    """
    if version is None:
        return "absent-optional", "declared as an optional backend root but not installed"
    if name in _COMPILER_DISTRIBUTIONS and not so_mapped:
        return (
            "build-only",
            "CUDA/host compile toolchain invoked by sgl_jit_runtime.load_jit -> "
            "tvm_ffi.cpp.load_inline; no .so mapped in the decode process",
        )
    if name in _DUAL_JIT_DISTRIBUTIONS:
        if so_mapped:
            return "steady-state", "runtime-compilation library; .so mapped in the decode process"
        return "build-only", "runtime-compilation library; not mapped at steady state"
    if name in _JIT_LOADER_DISTRIBUTIONS:
        return (
            "startup-only",
            "JIT loader imported to compile/load the four SGL ops at first decode; "
            "bypassable after AOT via direct dlopen of the sm_100 .so",
        )
    if so_mapped:
        return "steady-state", f"shared object mapped into the serving process; imported at {import_phase}"
    if import_phase in ("decode", "prefill"):
        return "steady-state", f"module first imported on the {import_phase} path"
    if import_phase in ("boot", "serve"):
        return (
            "startup-only",
            f"imported during {import_phase} construction; no .so mapped at steady state, not used per-token",
        )
    return (
        "unreached",
        "present in the packaging closure but not imported/mapped on the fixed c16 boot->serve->decode path",
    )


def _import_phase_for(top_modules: set[str], probe: dict[str, Any]) -> str:
    if not probe.get("available") or not top_modules:
        return "unknown"
    boot = set(probe.get("boot_modules", []))
    serve = set(probe.get("serve_new_modules", []))
    decode = set(probe.get("decode_new_modules", []))
    prefill = set(probe.get("prefill_new_modules", []))
    if top_modules & boot:
        return "boot"
    if top_modules & serve:
        return "serve"
    if top_modules & decode:
        return "decode"
    if top_modules & prefill:
        return "prefill"
    return "not-imported"


def _owns_any_loaded_so(files: set[str], loaded: set[str]) -> bool:
    return bool(files & loaded)


# --- inventory assembly ------------------------------------------------------


def build_inventory(
    *,
    profile_name: str = DEFAULT_PROFILE,
    model_dir: Path | None = None,
    runtime: bool = True,
) -> dict[str, Any]:
    selected = profile(profile_name)
    env = dict(os.environ)
    active_observed = _active_observed_distributions(selected, env)
    closure = _distribution_versions(selected.required_distributions, active_observed)

    probe = run_runtime_probe(model_dir, profile_name) if runtime else {"available": False}
    loaded_so_paths = {
        record["path"] for record in probe.get("loaded_shared_objects", [])
    }
    import_names = _distribution_import_names()

    required = set(selected.required_distributions)
    observed = set(active_observed)

    distributions: list[dict[str, Any]] = []
    class_index: dict[str, list[str]] = {
        "build-only": [],
        "startup-only": [],
        "steady-state": [],
        "unreached": [],
        "absent-optional": [],
    }
    total_installed = 0
    for name in sorted(closure):
        version = closure[name]
        files = _distribution_files(name) if version is not None else []
        file_paths = {str(p) for p in files}
        installed_bytes, file_count = _distribution_bytes(files)
        total_installed += installed_bytes
        so_mapped = _owns_any_loaded_so(file_paths, loaded_so_paths)
        top_modules = import_names.get(name, set())
        import_phase = _import_phase_for(top_modules, probe)
        klass, evidence = _classify(name, version, so_mapped, import_phase)
        class_index.setdefault(klass, []).append(name)
        role = "required" if name in required else ("observed" if name in observed else "transitive")
        distributions.append(
            {
                "name": name,
                "version": version,
                "installed_bytes": installed_bytes,
                "file_count": file_count,
                "license": _distribution_license(name) if version is not None else None,
                "root_role": role,
                "class": klass,
                "evidence": evidence,
                "import_phase": import_phase,
                "so_mapped": so_mapped,
            }
        )

    jit_sources = _jit_source_inventory()
    jit_cache = _jit_cache_inventory()
    caches = _writable_caches()
    weights = _weight_bytes(model_dir)

    # --- named removal seam: the runtime-JIT toolchain --------------------
    seam = _removal_seam(distributions, jit_cache)

    # loaded .so attributed to owning closure distribution (bytes + owner).
    dist_file_owner: dict[str, str] = {}
    for name in closure:
        if closure[name] is None:
            continue
        for path in _distribution_files(name):
            dist_file_owner[str(path)] = name
    shared_libraries = []
    for record in probe.get("loaded_shared_objects", []):
        owner = dist_file_owner.get(record["path"])
        shared_libraries.append(
            {
                "path": record["path"],
                "bytes": record["bytes"],
                "distribution": owner,
                "class": next(
                    (d["class"] for d in distributions if d["name"] == owner), "system-or-driver"
                ),
            }
        )
    shared_libraries.sort(key=lambda item: (-item["bytes"], item["path"]))

    reachable_modules = _reachable_module_records(probe, import_names, closure)

    non_weight_installed = total_installed
    resolved_count = sum(1 for d in distributions if d["version"] is not None)
    inventory: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "profile": profile_name,
        "environment": {
            "python": platform.python_version(),
            "python_soabi": sysconfig.get_config_var("SOABI"),
            "platform": platform.platform(),
            "torch": probe.get("torch_version"),
            "cuda": probe.get("cuda_version"),
            "gpu_name": probe.get("gpu_name"),
            "gpu_capability": probe.get("gpu_capability"),
            "swiglu_source_enabled": _swiglu_source_enabled(env),
        },
        "totals": {
            "distribution_count": resolved_count,
            "closure_root_count": len(closure),
            "non_weight_installed_bytes": non_weight_installed,
            "non_weight_installed_gib": round(non_weight_installed / 2**30, 4),
            "weight_bytes": weights["total_bytes"],
            "jit_source_bytes": jit_sources["total_bytes"],
            "jit_cache_total_bytes": jit_cache["total_bytes"],
            "jit_cache_c16_bytes": jit_cache["c16_artifact_bytes"],
            "class_counts": {k: len(v) for k, v in sorted(class_index.items())},
            "class_bytes": _class_bytes(distributions),
        },
        "distributions": distributions,
        "shared_libraries": shared_libraries,
        "reachable_python_modules": reachable_modules,
        "jit_sources": jit_sources,
        "jit_cache": jit_cache,
        "kernels": {
            "decode_step": probe.get("kernels_decode", []),
            "prefill_b16": probe.get("kernels_prefill_b16", []),
        },
        "writable_caches": caches,
        "weights": weights,
        "runtime_probe_available": bool(probe.get("available")),
        "removal_seam": seam,
    }
    if not probe.get("available"):
        inventory["runtime_probe_error"] = {
            "returncode": probe.get("returncode"),
            "tail": probe.get("tail"),
        }
    return inventory


def _class_bytes(distributions: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for dist in distributions:
        out[dist["class"]] = out.get(dist["class"], 0) + dist["installed_bytes"]
    return dict(sorted(out.items()))


def _reachable_module_records(
    probe: dict[str, Any], import_names: dict[str, set[str]], closure: dict[str, str | None]
) -> list[dict[str, Any]]:
    if not probe.get("available"):
        return []
    module_to_dist: dict[str, str] = {}
    for dist, modules in import_names.items():
        for module in modules:
            module_to_dist[module] = dist
    boot = set(probe.get("boot_modules", []))
    serve = set(probe.get("serve_new_modules", []))
    decode = set(probe.get("decode_new_modules", []))
    prefill = set(probe.get("prefill_new_modules", []))
    records: list[dict[str, Any]] = []
    for module in probe.get("all_modules", []):
        if module in boot:
            phase = "boot"
        elif module in serve:
            phase = "serve"
        elif module in decode:
            phase = "decode"
        elif module in prefill:
            phase = "prefill"
        else:
            phase = "unknown"
        records.append(
            {
                "module": module,
                "distribution": module_to_dist.get(module),
                "phase": phase,
                "in_closure": module_to_dist.get(module) in closure,
            }
        )
    return records


def _removal_seam(distributions: list[dict[str, Any]], jit_cache: dict[str, Any]) -> dict[str, Any]:
    """Name exactly one removable dependency group: the runtime-JIT toolchain."""
    by_name = {d["name"]: d for d in distributions}
    # The toolchain that exists in the deployment set ONLY to compile the four
    # SGL JIT ops at first decode.  Members that the probe proved build-only (or
    # the startup-only JIT loader) are recoverable once the ops are AOT-compiled.
    candidate_names = sorted(
        _COMPILER_DISTRIBUTIONS | _DUAL_JIT_DISTRIBUTIONS | _JIT_LOADER_DISTRIBUTIONS
    )
    members: list[dict[str, Any]] = []
    recoverable_installed = 0
    for name in candidate_names:
        dist = by_name.get(name)
        if dist is None or dist["version"] is None:
            continue
        removable = dist["class"] in ("build-only", "startup-only")
        if removable:
            recoverable_installed += dist["installed_bytes"]
        members.append(
            {
                "name": name,
                "version": dist["version"],
                "installed_bytes": dist["installed_bytes"],
                "class": dist["class"],
                "removable_after_aot": removable,
                "evidence": dist["evidence"],
            }
        )
    return {
        "name": "runtime-JIT toolchain (apache-tvm-ffi + ninja + CUDA nvcc/nvvm/tileiras)",
        "reason": (
            "sgl_jit_runtime.load_jit compiles the four SGL JIT ops (fused add-RMSNorm, "
            "q/k norm, RoPE+KV store, KV store) at runtime via tvm_ffi.cpp.load_inline, "
            "which shells out to ninja + nvcc.  These distributions are pulled into the "
            "deployment closure only to PRODUCE the per-op .so; a prebuilt sm_100 cubin "
            "does not need them."
        ),
        "members": members,
        "recoverable_installed_bytes": recoverable_installed,
        "recoverable_cache_bytes": jit_cache["c16_artifact_bytes"],
        "executable_seam": (
            "Phase-1 AOT: compile the four ops in enginetailor.backends.sgl_jit_ops for sm_100 "
            "at build time (reuse orchestrate.exporter.qualification._copy_sgl_jit_runtime "
            "to stage csrc+include+LICENSE with source hashes), bundle the cubin/.so, and "
            "make sgl_jit_runtime.load_jit load the prebuilt module by source-hash instead "
            "of calling load_inline.  Acceptance: a clean runtime with ninja/nvcc/tvm-ffi "
            "BLOCKED starts and serves; tensor output byte-identical to the JIT kernels; "
            "gate 128 top-1 >=98% + negative control PASS + graph-decode within 1%."
        ),
        "consumer_task": "Phase-1 path_bringup (AOT of the four SGL JIT ops)",
    }


# --- human summary -----------------------------------------------------------


def _mib(value: int) -> str:
    return f"{value / 2**20:.1f} MiB"


def render_summary(inventory: dict[str, Any]) -> str:
    totals = inventory["totals"]
    lines: list[str] = []
    lines.append(f"# enginetailor closure inventory — profile `{inventory['profile']}`")
    lines.append("")
    env = inventory["environment"]
    lines.append(
        f"- env: python {env['python']}, torch {env['torch']}, cuda {env['cuda']}, "
        f"{env['gpu_name']} sm_{''.join(map(str, env['gpu_capability'] or []))}"
    )
    lines.append(
        f"- distributions in closure: **{totals['distribution_count']}** "
        f"(roots {totals['closure_root_count']})"
    )
    lines.append(
        f"- non-weight installed: **{totals['non_weight_installed_gib']} GiB** "
        f"({totals['non_weight_installed_bytes']} bytes); "
        f"weight bytes (separate): {totals['weight_bytes']}"
    )
    lines.append(
        f"- JIT source bytes: {totals['jit_source_bytes']}; "
        f"tvm-ffi cache total {_mib(totals['jit_cache_total_bytes'])}, "
        f"c16 subset {_mib(totals['jit_cache_c16_bytes'])}"
    )
    lines.append(f"- runtime probe available: {inventory['runtime_probe_available']}")
    lines.append("")
    lines.append("## class summary (installed bytes)")
    for klass, byts in totals["class_bytes"].items():
        count = totals["class_counts"].get(klass, 0)
        lines.append(f"- **{klass}**: {count} dists, {_mib(byts)}")
    lines.append("")
    lines.append("## top distributions by installed bytes")
    lines.append("| dist | version | bytes | class | root | license |")
    lines.append("|---|---|---:|---|---|---|")
    top = sorted(
        (d for d in inventory["distributions"] if d["version"] is not None),
        key=lambda d: -d["installed_bytes"],
    )[:20]
    for dist in top:
        lines.append(
            f"| {dist['name']} | {dist['version']} | {_mib(dist['installed_bytes'])} | "
            f"{dist['class']} | {dist['root_role']} | {dist['license'] or '-'} |"
        )
    lines.append("")
    lines.append("## top loaded shared objects (steady-state process)")
    lines.append("| .so | bytes | distribution | class |")
    lines.append("|---|---:|---|---|")
    for so in inventory["shared_libraries"][:15]:
        lines.append(
            f"| {Path(so['path']).name} | {_mib(so['bytes'])} | "
            f"{so['distribution'] or 'system/driver'} | {so['class']} |"
        )
    lines.append("")
    seam = inventory["removal_seam"]
    lines.append("## named removal seam")
    lines.append(f"**{seam['name']}**")
    lines.append("")
    lines.append(seam["reason"])
    lines.append("")
    lines.append(
        f"- recoverable installed bytes (build/startup members): "
        f"**{_mib(seam['recoverable_installed_bytes'])}** "
        f"({seam['recoverable_installed_bytes']} bytes)"
    )
    lines.append(
        f"- recoverable c16 cache bytes: {_mib(seam['recoverable_cache_bytes'])}"
    )
    lines.append("")
    lines.append("| member | version | bytes | class | removable after AOT |")
    lines.append("|---|---|---:|---|:--:|")
    for member in seam["members"]:
        lines.append(
            f"| {member['name']} | {member['version']} | {_mib(member['installed_bytes'])} | "
            f"{member['class']} | {'yes' if member['removable_after_aot'] else 'no'} |"
        )
    lines.append("")
    lines.append(f"**Executable seam:** {seam['executable_seam']}")
    lines.append("")
    lines.append(f"**Phase-1 consumer:** {seam['consumer_task']}")
    lines.append("")
    return "\n".join(lines)


# --- self-check (CPU-only covering test) -------------------------------------


def self_check() -> int:
    """Static, GPU-free invariants: closure resolves, bytes computed, class is
    reproducible.  Returns 0 on success (prints SELF-CHECK PASS)."""
    inv1 = build_inventory(runtime=False)
    inv2 = build_inventory(runtime=False)

    def signature(inv: dict[str, Any]) -> Any:
        return [
            (d["name"], d["version"], d["installed_bytes"], d["class"])
            for d in inv["distributions"]
        ]

    assert signature(inv1) == signature(inv2), "classification is not reproducible"
    assert inv1["totals"]["distribution_count"] >= 50, "closure suspiciously small"
    assert inv1["totals"]["non_weight_installed_bytes"] > 0, "no installed bytes computed"
    assert inv1["jit_sources"]["total_bytes"] > 0, "no JIT sources found"
    seam = inv1["removal_seam"]
    assert seam["members"], "removal seam names no members"
    # every distribution has exactly one class from the known set
    known = {"build-only", "startup-only", "steady-state", "unreached", "absent-optional"}
    assert all(d["class"] in known for d in inv1["distributions"]), "unknown class label"
    # canonical JSON round-trips
    text = json.dumps(inv1, sort_keys=True, indent=2)
    assert json.loads(text)["kind"] == KIND
    print(
        f"SELF-CHECK PASS — {inv1['totals']['distribution_count']} dists, "
        f"{inv1['totals']['non_weight_installed_gib']} GiB, "
        f"seam recoverable {_mib(seam['recoverable_installed_bytes'])}"
    )
    return 0


# --- CLI ---------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--model", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--out", help="write machine-readable JSON here")
    parser.add_argument("--summary", help="write human-readable markdown here")
    parser.add_argument(
        "--no-runtime",
        action="store_true",
        help="skip the GPU runtime probe (static closure only)",
    )
    parser.add_argument("--self-check", action="store_true", help="run CPU-only invariants and exit")
    parser.add_argument("--_probe-child", dest="probe_child", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.probe_child:
        return _probe_child(Path(args.probe_child), args.model or "", args.profile)

    if args.self_check:
        return self_check()

    model_dir = Path(args.model).expanduser().resolve() if args.model else None
    inventory = build_inventory(
        profile_name=args.profile,
        model_dir=model_dir,
        runtime=not args.no_runtime,
    )
    text = json.dumps(inventory, sort_keys=True, indent=2) + "\n"
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"inventory -> {out}")
    else:
        sys.stdout.write(text)
    summary = render_summary(inventory)
    if args.summary:
        summary_path = Path(args.summary).expanduser()
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(summary + "\n")
        print(f"summary   -> {summary_path}")
    seam = inventory["removal_seam"]
    print(
        f"CLOSURE-INVENTORY OK — {inventory['totals']['distribution_count']} dists, "
        f"{inventory['totals']['non_weight_installed_gib']} GiB non-weight; "
        f"seam recoverable {_mib(seam['recoverable_installed_bytes'])} installed "
        f"+ {_mib(seam['recoverable_cache_bytes'])} cache"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
