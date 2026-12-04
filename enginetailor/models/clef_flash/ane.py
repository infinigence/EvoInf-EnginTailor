"""Apple Neural Engine programs for the M1 Pro and M4 MLP frontiers, through Core ML (coremltools 9.0 MIL).

Engine copy of the ANE campaign's owner helper (clef-stack-ane-20261016 control/ane.py). It builds a
MIL program once per layer, saves it to a persistent content-addressed cache and loads it with
CPU_AND_NE; `seal()` makes any later build raise, so no program is compiled while a request runs.
Differences from the harness copy: the cache is ~/.cache/enginetailor/clef-ane (override with
ENGINETAILOR_CLEF_ANE_CACHE) and shared across processes, and a package is written to a temporary
directory and renamed into place, so concurrent loads never read a partial package.

The key passed by the caller identifies the weights and the shape; the cache digest adds the
coremltools version and this helper's format tag.
"""
import hashlib, os, shutil, tempfile, threading
from pathlib import Path

import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import mlx.core as mx

FORMAT = "clef-ane-v1"
CACHE = Path(os.environ.get("ENGINETAILOR_CLEF_ANE_CACHE", Path.home() / ".cache/enginetailor/clef-ane"))
COUNTS = {"compiles": 0, "cache_hits": 0, "weight_bytes": 0, "programs": 0, "sealed": False}


def _weight_bytes(package):
    return sum(f.stat().st_size for f in (Path(package) / "Data").rglob("*") if f.is_file() and "weights" in f.parts)


def compile_program(build, inputs, key, compute_units=ct.ComputeUnit.CPU_AND_NE):
    """build(*vars) -> output var named 'y' (or a tuple of named vars); inputs = [(name, shape)] FP16."""
    if COUNTS["sealed"]:
        raise RuntimeError("ANE programs are built at engine load, not per request")
    digest = hashlib.sha256(f"{FORMAT}|{ct.__version__}|{key}".encode()).hexdigest()[:32]
    path = CACHE / f"{digest}.mlpackage"
    COUNTS["programs"] += 1
    if path.exists():
        COUNTS["cache_hits"] += 1
    else:
        specs = [mb.TensorSpec(shape=shape, dtype=types.fp16) for _, shape in inputs]
        program = mb.program(input_specs=specs, opset_version=ct.target.iOS18)(build)
        model = ct.convert(program, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                           compute_units=compute_units, minimum_deployment_target=ct.target.iOS18)
        CACHE.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{digest}.", dir=CACHE))
        try:
            model.save(str(staging / "p.mlpackage"))
            try:
                os.rename(staging / "p.mlpackage", path)
            except OSError:   # another process published the same package first
                if not path.exists():
                    raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        COUNTS["compiles"] += 1
    COUNTS["weight_bytes"] += _weight_bytes(path)   # each distinct program holds its own weight copy
    return ct.models.MLModel(str(path), compute_units=compute_units)


def weights_key(*arrays):
    """A hash of MLX/NumPy arrays' exact bytes, dtype and shape (no dtype conversion: Q4 words are uint32)."""
    h = hashlib.sha256()
    for a in arrays:
        v = np.asarray(a) if isinstance(a, mx.array) else a
        h.update(str((v.dtype, v.shape)).encode())
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()[:24]


class Async:
    """Run model.predict(feed) on a worker thread; result() joins and returns the output dict."""

    def __init__(self, model, feed):
        self._out, self._err = None, None
        self._thread = threading.Thread(target=self._run, args=(model, feed))
        self._thread.start()

    def _run(self, model, feed):
        try:
            self._out = model.predict(feed)
        except BaseException as e:   # surfaced in result()
            self._err = e

    def result(self):
        self._thread.join()
        if self._err is not None:
            raise self._err
        return self._out


def seal():
    """Called by engine.load after installing the frontier: any later build raises."""
    COUNTS["sealed"] = True
