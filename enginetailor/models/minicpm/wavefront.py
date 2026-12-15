"""K-budget fp16 ANE wavefront prefill for MiniCPM5-2B on Apple silicon.

Supported delivery of issue #252 (owner decision 2026-11-10) with the round-35
s_down refit (issue #285), shipped at the round-36 default K=34 (issue #290):
for prompts of FLOOR (1025) tokens or more, prefill runs probe-2's K=2
wavefront schedule — two chunks walk all 42 layers, GPU attention of one
chunk retires underneath the ANE MLP predict of the other — with the MLP of
K layers executed by per-layer fp16 Core ML programs on the Neural Engine and
the rest on the GPU. K is configurable (ENGINETAILOR_MINICPM_WAVEFRONT_K,
default 34) and the whole path rolls back to the production prefill with
ENGINETAILOR_MINICPM_WAVEFRONT=0 or on any activation failure.

The down-side scale is fitted per layer at compile time (round 35, probe-8's
fix): from the calibration capture, act_true = max|SiLU(gate(z))*up(z)| in
FP32 and s_down = clamp(floor(log2(16384 / act_true)), 0, 8). The five
historically saturating layers (1, 7, 8, 40, 41 — broken at the fixed 2**8
scale because their SiLU(g)*u intermediate exceeds the ANE's effective range)
fit to 6/1/6/4/4 and rejoin the eligible pool; a few clean layers whose
intermediate approaches the ceiling (e.g. L09, L22) fit one step down. Probe-8
declines to call the five-layer set closed, so this is one rule over all 42
layers, not an allowlist.

Hard rules carried from the measurements (runs/minicpm5-wf-probe-8,
runs/minicpm5-wf-fp16-cachefit, the owner's issue #252 rounds 29-31, and
issue #285 round 35):

- **fp16 only.** The int8 per-channel programs mis-execute on the Neural
  Engine at 19 of 42 layers while computing correctly on the CPU; that path
  is withdrawn and must not be enabled.
- **The census decides, never a byte count.** A byte-size guard cannot tell
  a good program from a bad one (23 same-size int8 programs computed wrong).
  Before any program is used, every ANE layer passes a census: real captured
  activations, the runtime's own compute units, isfinite first, then two hard
  criteria — correlation with the GPU MLP >= 0.99 **and** rel-RMSE <= 0.02.
  Any failure disables the wavefront and the session falls back to the
  production prefill. **Correlation is necessary, not sufficient** (issue
  #288): at the old fixed s_down=8 scale L01 read corr 0.999408 while its
  rel-RMSE was 0.073513, 18x the clean-layer band (0.0026-0.0049), because
  Pearson cannot see saturation damage confined to outlier rows. The residual
  bound sits 4.1x above the worst measured in-budget layer (0.0049) and 3.7x
  below that fixture; on every recorded census — the K=32 activation receipt,
  the 42-layer table and the five fitted tail layers — it rejects no layer, so
  it is fail-closed hardening rather than a behaviour change at any measured
  K. Gate, control and semantic review:
  runs/minicpm-census-residual-gate-20261115/RESULT.md.
- **Program names carry the fitted scale.** s_down = 8 keeps the historical
  name (f16-L07-T1024); any other fit is suffixed (f16-L07-s1-T1024), so a
  changed fit can never be served from a stale cache artifact.
- **Residency is a measurement, not an assumption.** Programs load paced,
  one at a time (0.2 s/program), after the engine; if the machine writes
  swap during the load the wavefront aborts and the engine falls back.

Import-safe on CPU-only hosts: mlx, coremltools and numpy are imported
inside functions, never at module level.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

NLAYERS = 42
HIDDEN = 2048
INTER = 6144
KSPLIT = 3072
PAD = 1024                 # static program tile
SPLIT = 1024               # K=2 chunk boundary
FLOOR = 1025               # engage at T >= 1025 (also keeps k/v off MLX split-K)
S_IN, S_DOWN = 8, 8        # fallback feed/down scales (probe-1's fit)
# The saturation set of the fixed-2**8 era. Round 35's per-layer refit repairs
# them (fits 6/1/6/4/4); they now form the ORDERING TAIL of clean_layers() so
# every K <= 37 selects exactly the membership every prior receipt describes.
#
# LOAD-BEARING for SELECTION (issue #288). At the old fixed s_down=8 scale the
# census used to admit L01 with corr 0.999408 while its rel-RMSE was 0.073513,
# 18x the top of the clean-layer band (0.003229-0.004172), because corr is blind
# to saturation damage confined to outlier rows. The residual criterion below
# now rejects that program on its own, so this table is no longer the only
# guard between L01 and the Neural Engine; it still carries its other two jobs:
# it is the ordering tail of clean_layers(), so every K <= 37 selects exactly
# the membership every prior receipt describes, and the repaired layers stay
# out of the default set.
OVER_BUDGET = (1, 7, 8, 40, 41)
ACT_CEIL = 16384.0         # 2**14: fitted intermediate ceiling, exact in fp16
EXPECT_FP16_BYTES = 75_517_159
BYTE_TOL = 0.02
CENSUS_MIN_CORR = 0.99
# The second hard criterion (issue #288). The corr criterion passes L01 at
# s_down=8 despite rel-RMSE 0.073513; this bound sits 4.1x above the worst
# measured in-budget layer (0.0049) and 3.7x below that fixture. Every recorded
# census passes it without a flip (K=32 activation, 42-layer table, fitted
# tail), so it only fires on a corr-passing program that is demonstrably out of
# band — the failure mode it exists for. Gate, control and semantic review:
# runs/minicpm-census-residual-gate-20261115/RESULT.md.
CENSUS_REL_RMSE_MAX = 0.02
LOAD_PACE_S = 0.2
LOAD_ABORT_SWAPOUT_PAGES = 1024          # 16 MiB: the owner void rule
ENV_ENABLE = "ENGINETAILOR_MINICPM_WAVEFRONT"
ENV_K = "ENGINETAILOR_MINICPM_WAVEFRONT_K"
# Round 36 (issue #290): K=34 is the owner-ruled practical ceiling on this
# 16 GiB host. #285/#287/#289 showed K=37's numerics are repairable but the
# real engine-native path cannot hold 37 resident programs (the shipped
# swapout guard aborted a fresh-process activation at +200,260 pages), while
# K=34 is the largest budget measured to fit with guard growth 0 across 30
# samples (runs/minicpm5-wf-aney-kbudget-20261110). The two added layers over
# K=32 (35, 36) come from the clean prefix; the repaired tail stays out of
# the set at every K <= 37.
DEFAULT_K = 34


# --------------------------------------------------------------------------
# configuration

def clean_layers():
    """Layers eligible for an ANE slot: the 37 always-clean layers in layer
    order, then the five repaired saturation layers. For K <= 37 the repaired
    tail is never selected, so the K=32/K=37 receipts stay valid; K > 37
    brings the repaired layers in, in the order they were measured."""
    return [li for li in range(NLAYERS) if li not in OVER_BUDGET] + list(OVER_BUDGET)


def ane_layers_for_k(k):
    """The first k clean layers, probe convention (nested sets)."""
    layers = clean_layers()
    if not 0 <= int(k) <= len(layers):
        raise ValueError(f"K must be within 0..{len(layers)}: {k}")
    return layers[: int(k)]


def wavefront_config(environ=None):
    """(enabled, k) from the environment. Enabled by default at K=34."""
    env = os.environ if environ is None else environ
    enabled = env.get(ENV_ENABLE, "1") != "0"
    try:
        k = int(env.get(ENV_K, str(DEFAULT_K)))
    except ValueError:
        raise ValueError(f"{ENV_K} must be an integer: {env.get(ENV_K)!r}")
    return enabled, k


def cache_root(snapshot):
    snap = Path(snapshot).resolve()
    rev = snap.name
    root = Path(os.environ.get(
        "ENGINETAILOR_MINICPM_ANE_CACHE",
        Path.home() / ".cache" / "enginetailor" / "minicpm5-ane")) / rev
    return root


# --------------------------------------------------------------------------
# census verdict (issue #288)

def census_ok(finite, corr, rel_rmse):
    """The shipped census criterion: finite, corr >= 0.99, rel-RMSE <= 0.02.

    Two hard criteria, not one (issue #288). Correlation alone admits the L01
    s_down=8 program (corr 0.999408, rel-RMSE 0.073513 — 18x the clean-layer
    band), because Pearson is blind to damage on a few outlier rows. The
    residual bound rejects exactly that program while passing every layer in
    every recorded census (max in-budget rel-RMSE 0.0049, fitted tail 0.004789),
    so it only fires on a corr-passing, demonstrably out-of-band program. A
    non-finite row is rejected on the first term even with perfect corr.
    """
    return bool(finite and corr >= CENSUS_MIN_CORR
                and rel_rmse <= CENSUS_REL_RMSE_MAX)


def census_band_rejects(rows, limit=None):
    """Rows a corr-only census would admit but the residual bound rejects.

    Used for the activation log and pinned by tests. Empty on every recorded
    census; the L01 s_down=8 fixture is the row it exists to name.
    """
    limit = CENSUS_REL_RMSE_MAX if limit is None else limit
    return [row for row in rows
            if row.get("finite") and row.get("corr", 0.0) >= CENSUS_MIN_CORR
            and row.get("rel_rmse", 0.0) > limit]


# --------------------------------------------------------------------------
# weights (torch-free, exact stored BF16 values)

def _bf16_reader(snapshot):
    """read(name) -> uint16 BF16 bits, parsing the single-shard checkpoint."""
    import struct

    path = Path(snapshot) / "model-00000-of-00001.safetensors"
    with path.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(length))
    base = 8 + length

    def read(name):
        meta = header[name]
        if meta["dtype"] != "BF16":
            raise ValueError(f"{name} is {meta['dtype']}, expected BF16")
        import numpy as np
        with path.open("rb") as stream:
            stream.seek(base + meta["data_offsets"][0])
            raw = stream.read(meta["data_offsets"][1] - meta["data_offsets"][0])
        return np.frombuffer(raw, dtype=np.uint16).reshape(meta["shape"]).copy()

    return read


def _bf16_to_fp32(bits):
    import numpy as np
    return (bits.astype(np.uint32) << 16).view(np.float32)


def layer_weights_fp16(snapshot, layer):
    import numpy as np
    read = _bf16_reader(snapshot)
    return {name: _bf16_to_fp32(read(f"model.layers.{layer}.mlp.{name}.weight")).astype(np.float16)
            for name in ("gate_proj", "up_proj", "down_proj")}


# --------------------------------------------------------------------------
# program build (fp16, per-layer fitted down scale, K-split down conv)

def fit_scales(calib, snapshot):
    """Per-layer down-side scale fitted from a calibration capture.

    act_true = max|SiLU(gate_proj(z)) * up_proj(z)| in FP32 over the capture;
    s_down = clamp(floor(log2(ACT_CEIL / act_true)), 0, 8) -- probe-8's rule,
    applied to every layer (not an allowlist): the saturation set moves with
    the workload. `calib` is the {str(layer): [n, HIDDEN] float32} mapping
    Wavefront._calibration returns; weights are the exact stored BF16 values.
    """
    import numpy as np

    read = _bf16_reader(snapshot)
    scales = {}
    for key, z in calib.items():
        li = int(key)
        wg = _bf16_to_fp32(read(f"model.layers.{li}.mlp.gate_proj.weight"))
        wu = _bf16_to_fp32(read(f"model.layers.{li}.mlp.up_proj.weight"))
        g = (z @ wg.T).astype(np.float32)
        u = (z @ wu.T).astype(np.float32)
        sig = 1.0 / (1.0 + np.exp(-g))
        act_true = float(np.abs(g * sig * u).max())
        s = min(8, max(0, int(np.floor(np.log2(ACT_CEIL / max(act_true, 1e-30))))))
        scales[li] = s
    return scales


def build_program(w16, s_down=S_DOWN):
    """Fused FP16 MIL program: gate/up 1x1 convs, SiLU, 2x3072 K-split down."""
    import numpy as np
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    f16 = np.float16
    wg = np.ascontiguousarray(w16["gate_proj"].reshape(INTER, HIDDEN, 1, 1))
    wu = np.ascontiguousarray(w16["up_proj"].reshape(INTER, HIDDEN, 1, 1))
    wd = w16["down_proj"]
    wd1 = np.ascontiguousarray(wd[:, :KSPLIT].reshape(HIDDEN, KSPLIT, 1, 1))
    wd2 = np.ascontiguousarray(wd[:, KSPLIT:].reshape(HIDDEN, INTER - KSPLIT, 1, 1))
    inv_in = f16(2.0 ** -S_IN)
    up_to_down = f16(2.0 ** (int(s_down) - S_IN))
    inv_down = f16(2.0 ** -int(s_down))

    def down(act_s):
        a1, a2 = mb.split(x=act_s, split_sizes=[KSPLIT, INTER - KSPLIT], axis=1)
        y = mb.add(x=mb.conv(x=a1, weight=wd1), y=mb.conv(x=a2, weight=wd2))
        return mb.mul(x=y, y=inv_down, name="y")

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, HIDDEN, 1, PAD), dtype=types.fp16)],
                opset_version=ct.target.iOS18)
    def prog(x):
        g = mb.mul(x=mb.conv(x=x, weight=wg), y=inv_in)
        u = mb.mul(x=mb.conv(x=x, weight=wu), y=up_to_down)
        sig = mb.inverse(x=mb.add(x=mb.exp(x=mb.mul(x=g, y=f16(-1.0))), y=f16(1.0)))
        act_s = mb.mul(x=mb.mul(x=g, y=sig), y=u)
        return down(act_s)

    return ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                      compute_units=ct.ComputeUnit.CPU_AND_NE,
                      minimum_deployment_target=ct.target.iOS18, skip_model_load=True)


def _dir_bytes(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def program_path(root, layer, s_down=S_DOWN):
    # The scale is part of the name for any non-default fit, so a changed fit
    # can never be served from a stale cache artifact (round 35).
    tag = f"f16-L{layer:02d}-T{PAD}" if int(s_down) == S_DOWN else \
        f"f16-L{layer:02d}-s{int(s_down)}-T{PAD}"
    return Path(root) / f"{tag}.mlmodelc"


def ensure_programs(snapshot, layers, root, scales=None, log=print):
    """Compile any missing per-layer fp16 programs; byte-guard every one.

    `scales` maps layer -> fitted s_down (fit_scales); layers absent from it
    (or a None scales) take the S_DOWN fallback. The byte guard spans both
    measured artifact sizes: 75,517,159 B at s_down=8 and 75,517,174 B for the
    re-fitted builds (probe-8 / round-35 compiles). It catches precision
    mixups only -- the census vouches for numerics.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    scales = scales or {}
    paths = {}
    for li in layers:
        s_down = int(scales.get(li, S_DOWN))
        compiled = program_path(root, li, s_down)
        if not compiled.exists():
            import shutil
            import coremltools.models.utils as ctu
            log(f"wavefront: compiling fp16 program for layer {li} (s_down={s_down})")
            built = build_program(layer_weights_fp16(snapshot, li), s_down)
            pkg = compiled.with_suffix(".mlpackage")
            tmp = pkg.with_name("tmp-" + pkg.name)
            if tmp.exists():
                shutil.rmtree(tmp)
            built.save(str(tmp))
            os.replace(tmp, pkg)
            tmpc = compiled.with_name("tmp-" + compiled.name)
            if tmpc.exists():
                shutil.rmtree(tmpc)
            produced = Path(ctu.compile_model(str(pkg), str(tmpc)))
            if produced != tmpc and produced.exists():
                shutil.rmtree(tmpc, ignore_errors=True)
                shutil.copytree(produced, tmpc)
            os.replace(tmpc, compiled)
            shutil.rmtree(pkg, ignore_errors=True)
        # The byte guard catches precision mixups only (an int8 program is
        # half the size); it cannot vouch for the numerics -- the census does.
        size = _dir_bytes(compiled)
        if abs(size - EXPECT_FP16_BYTES) > BYTE_TOL * EXPECT_FP16_BYTES:
            raise RuntimeError(
                f"layer {li}: {size} bytes, expected ~{EXPECT_FP16_BYTES}; "
                "refusing a program that is not the fp16 build")
        paths[li] = compiled
    return paths


def _fitted_scales(snapshot, root, calib, log):
    """The per-layer fit, cached next to the capture (scales.json).

    Recomputing the fit is ~3 min of numpy matmuls over the capture; caching
    keeps activation cheap and pins the exact vector a cache was built with
    in its own directory.
    """
    root = Path(root)
    tag = root / "scales.json"
    if tag.exists():
        return {int(k): int(v) for k, v in json.loads(tag.read_text())["scales"].items()}
    scales = fit_scales(calib, snapshot)
    tag.write_text(json.dumps({"fitted_by": "fit_scales", "scales": scales}, indent=1) + "\n")
    moved = {li: s for li, s in scales.items() if s != S_DOWN}
    log(f"wavefront: fitted s_down per layer; off the 2**8 fallback: {moved}")
    return scales


# --------------------------------------------------------------------------
# machine ledger (load-time residency guard)

def _swapouts():
    import re
    import subprocess
    text = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, check=True).stdout
    return int(re.search(r"Swapouts:\s+([\d,]+)", text).group(1).replace(",", ""))


# --------------------------------------------------------------------------
# activation

class Wavefront:
    """Loaded programs plus the K=2 schedule. See module docstring for rules."""

    def __init__(self, engine, k, programs, layers, census_rows):
        self.engine = engine
        self.k = k
        self.programs = programs          # {layer: CompiledMLModel}
        self.ane_layers = set(layers)
        self.census_rows = census_rows

    # -- activation --------------------------------------------------------

    @classmethod
    def activate(cls, engine, k, log=print):
        """Load and vet K programs. Returns None (with a logged reason) on any
        failure; the caller then runs the production prefill."""
        import numpy as np
        import coremltools as ct
        from coremltools.models import CompiledMLModel

        layers = ane_layers_for_k(k)
        if not layers:
            return None
        root = cache_root(engine.snapshot_path)
        calib = cls._calibration(engine, root, log)
        try:
            scales = _fitted_scales(engine.snapshot_path, root, calib, log)
            paths = ensure_programs(engine.snapshot_path, layers, root, scales, log=log)
        except Exception as exc:
            log(f"wavefront: program provisioning failed, falling back: {exc}")
            return None

        swaps0 = _swapouts()
        programs = {}
        import numpy as _np
        feed = _np.zeros((1, HIDDEN, 1, PAD), dtype=_np.float16)
        for li in layers:
            model = CompiledMLModel(str(paths[li]), compute_units=ct.ComputeUnit.CPU_AND_NE)
            # A mapped-but-never-run program may not be resident; charge it.
            model.predict({"x": feed})
            programs[li] = model
            time.sleep(LOAD_PACE_S)
        if _swapouts() - swaps0 > LOAD_ABORT_SWAPOUT_PAGES:
            log("wavefront: swapouts moved during paced load; falling back")
            del programs
            return None

        rows = cls._census(engine, programs, calib)
        del calib
        engine.mx.clear_cache()
        bad = [r for r in rows if not r["ok"]]
        if bad:
            log("wavefront: census failed on layers "
                + ",".join(str(r["layer"]) for r in bad) + "; falling back")
            band = census_band_rejects(rows)
            if band:
                log("wavefront: residual criterion rejected "
                    + ",".join(f"L{r['layer']:02d}(rel-RMSE {r['rel_rmse']:.6f})"
                               for r in band)
                    + f" > {CENSUS_REL_RMSE_MAX} (issue #288); falling back")
            del programs
            return None
        log(f"wavefront: active with K={k} ({len(programs)} ANE fp16 layers, "
            f"census corr >= {CENSUS_MIN_CORR}, rel-RMSE <= "
            f"{CENSUS_REL_RMSE_MAX}, worst rel-RMSE "
            f"{max(r['rel_rmse'] for r in rows):.6f})")
        return cls(engine, k, programs, layers, rows)

    @staticmethod
    def _calibration(engine, root, log):
        """Real MLP inputs per layer from one calibration prefill, cached."""
        import numpy as np
        root = Path(root)
        tag = root / "calibration-activations.npz"
        if tag.exists():
            return dict(np.load(tag))
        from mlx_lm.models.base import create_attention_mask
        from mlx_lm.models.cache import make_prompt_cache
        from .contract import REFERENCE_PATH, SUITE_PATH, read_suite, fixed_inputs, validate_corpus
        mx = engine.mx
        corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, Path(engine.snapshot_path))
        case = next(c for c in corpus["cases"]
                    if len(c["prompt_token_ids"]) >= FLOOR)
        ids = case["prompt_token_ids"]
        model = engine.model
        layers = model.model.layers
        cache = make_prompt_cache(model)
        x = mx.array([ids], dtype=mx.int32)
        h = model.model.embed_tokens(x)
        mask = create_attention_mask(h, cache[0])
        taps = {}
        for li, (layer, c) in enumerate(zip(layers, cache)):
            a = layer.self_attn(layer.input_layernorm(h), mask, cache=c)
            h_attn = h + a
            z = layer.post_attention_layernorm(h_attn)
            taps[str(li)] = np.asarray(z[0].astype(mx.float32))
            h = h_attn + layer.mlp(z)
        mx.eval(h, [c.state for c in cache])
        del cache
        np.savez(tag, **taps)
        log(f"wavefront: calibration activations captured from {case['id']} "
            f"({len(ids)} tokens)")
        return taps

    @staticmethod
    def _census(engine, programs, calib):
        """Per-layer: ANE program vs GPU MLP on real activations.

        isfinite first (a NaN correlation would silently compare False), then
        Pearson correlation with the GPU reference must reach CENSUS_MIN_CORR
        **and** the rel-RMSE must stay within CENSUS_REL_RMSE_MAX (issue #288).
        """
        import numpy as np
        mx = engine.mx
        layers = engine.model.model.layers
        rows = []
        for li, prog in programs.items():
            z32 = calib[str(li)]
            n = z32.shape[0]
            feed = np.zeros((1, HIDDEN, 1, PAD), dtype=np.float16)
            got = np.zeros((n, HIDDEN), dtype=np.float32)
            for lo in range(0, n, PAD):
                hi = min(lo + PAD, n)
                feed[0, :, 0, :hi - lo] = (z32[lo:hi] * (2.0 ** S_IN)).astype(np.float16).T
                out = prog.predict({"x": feed})
                got[lo:hi] = np.asarray(out["y"], dtype=np.float32)[0, :, 0, :hi - lo].T
                feed[0, :, 0, :hi - lo] = 0.0
            zb = mx.array(z32).astype(mx.bfloat16)
            ref = layers[li].mlp(zb)
            mx.eval(ref)
            want = np.asarray(ref.astype(mx.float32))
            finite = bool(np.isfinite(got).all())
            if finite and np.isfinite(want).all():
                a = got.astype(np.float64).ravel() - got.mean()
                b = want.astype(np.float64).ravel() - want.mean()
                corr = float((a * b).sum() / (np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-30))
                rel = float(np.sqrt((((got - want).astype(np.float64)) ** 2).mean()
                                    / ((want.astype(np.float64) ** 2).mean() + 1e-30)))
            else:
                corr, rel = 0.0, float("inf")
            rows.append({"layer": li, "finite": finite, "corr": round(corr, 6),
                         "rel_rmse": round(rel, 6),
                         "ok": census_ok(finite, corr, rel)})
        return rows

    # -- the K=2 wavefront prefill -----------------------------------------

    def prefill(self, session, ids):
        """Fill `session.cache` for `ids` and return the last-position top-1.

        probe-2's schedule: GPU attention of chunk c1 at layer L retires under
        the ANE MLP predict of chunk c0 at layer L, then attention of c0 at
        L+1 under the ANE MLP of c1 at L. Layers outside the ANE set run their
        MLP on the GPU, evaluated together with the attention (nothing to
        overlap with). KV write order is exactly the sequential prefill's.
        """
        import numpy as np
        from mlx_lm.models.base import create_attention_mask
        engine = self.engine
        mx = engine.mx
        model = engine.model
        layers = model.model.layers
        cache = session.cache
        _install_kv_pins(model, mx)

        def attn(li, x, c):
            layer = layers[li]
            return x + layer.self_attn(layer.input_layernorm(x),
                                       create_attention_mask(x, c), cache=c)

        def ane_feed(li, h):
            n = h.shape[1]
            z = layers[li].post_attention_layernorm(h)[0]
            z = mx.pad(z, [(0, PAD - n), (0, 0)]) if n < PAD else z
            feed = mx.contiguous((mx.transpose(z)
                                  * mx.array(2.0 ** S_IN, dtype=mx.float16)).astype(mx.float16))
            mx.eval(feed)
            return np.asarray(feed).reshape(1, HIDDEN, 1, PAD), n

        def ane_join(h, res, n):
            got = np.asarray(res["y"], dtype=np.float32).reshape(HIDDEN, PAD)[:, :n].T
            return h + mx.array(np.ascontiguousarray(got))[None].astype(mx.bfloat16)

        def gpu_mlp(li, h):
            layer = layers[li]
            return h + layer.mlp(layer.post_attention_layernorm(h))

        def step(li_attn, x_attn, c_attn, li_mlp, h_mlp):
            if h_mlp is not None and li_mlp not in self.ane_layers:
                a = attn(li_attn, x_attn, c_attn) if x_attn is not None else None
                m = gpu_mlp(li_mlp, h_mlp)
                mx.eval([t for t in (a, m) if t is not None])
                return a, m
            feed = ane_feed(li_mlp, h_mlp) if h_mlp is not None else None
            a = attn(li_attn, x_attn, c_attn) if x_attn is not None else None
            if a is not None:
                mx.async_eval(a)
            m = None
            if feed is not None:
                res = self.programs[li_mlp].predict({"x": feed[0]})
                m = ane_join(h_mlp, res, feed[1])
            if a is not None:
                mx.eval(a)
            if m is not None:
                mx.eval(m)
            return a, m

        x0 = model.model.embed_tokens(mx.array([ids[:SPLIT]], dtype=mx.int32))
        x1 = model.model.embed_tokens(mx.array([ids[SPLIT:]], dtype=mx.int32))
        h0, _ = step(0, x0, cache[0], None, None)
        for li in range(NLAYERS):
            h1, x0 = step(li, x1, cache[li], li, h0)
            if li + 1 < NLAYERS:
                h0, x1 = step(li + 1, x0, cache[li + 1], li, h1)
            else:
                _, x1 = step(None, None, None, li, h1)
        last = model.model.norm(x1)[:, -1:, :]
        logits = model.lm_head(last)[:, -1, :].astype(mx.float32)
        top = mx.argmax(logits, axis=-1)
        mx.eval(top, [c.state for c in cache])
        session.offset = len(ids)
        for c in cache:
            c.offset = len(ids)
        return int(top.item())

    def close(self):
        self.programs = {}


_KV_PINNED = set()


def _install_kv_pins(model, mx):
    """Pad k/v projection inputs below FLOOR rows, slicing back afterwards.

    Required by the K=2 schedule: the 1024-row chunk GEMMs must take the same
    kernel as the full prefill's, which is 1025-row-pinned here (probe-2's
    split-K finding). Instance-owned subclasses, installed once per model;
    measured logit-bit-transparent on the whole corpus (owner's pinned_split
    zero arm, 433/433).
    """
    if id(model) in _KV_PINNED:
        return

    def pinned_call(self, x):
        m = x.shape[-2]
        if m >= FLOOR:
            return self._orig_call(x)
        xp = mx.pad(x, [(0, 0)] * (x.ndim - 2) + [(0, FLOOR - m), (0, 0)])
        return self._orig_call(xp)[..., :m, :]

    for layer in model.model.layers:
        for name in ("k_proj", "v_proj"):
            p = getattr(layer.self_attn, name)
            cls = p.__class__
            p.__class__ = type(f"Pinned{cls.__name__}", (cls,), {
                "_orig_call": cls.__call__, "__call__": pinned_call})
    _KV_PINNED.add(id(model))


# --------------------------------------------------------------------------
# CLI: provisioning and inspection

def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog="python -m enginetailor.models.minicpm.wavefront")
    parser.add_argument("command", choices=("build", "status"))
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    args = parser.parse_args(argv)
    if not args.snapshot:
        parser.error("--snapshot or ENGINETAILOR_MODEL_DIR is required")
    layers = ane_layers_for_k(args.k)
    root = cache_root(args.snapshot)
    if args.command == "status":
        present = {}
        for li in layers:
            hits = [p for p in root.glob(f"f16-L{li:02d}*.mlmodelc")]
            present[li] = sorted(p.name for p in hits)
        missing = [li for li in layers if not present[li]]
        print(json.dumps({"k": args.k, "ane_layers": layers, "cache_root": str(root),
                          "programs_present": len(layers) - len(missing),
                          "programs_missing": missing, "by_layer": present}))
        return 0
    # build: the fit comes from the cached calibration capture; refusing to
    # guess beats silently building the s_down=8 fallback for a layer whose
    # fit moved (a wrong-scale program is byte-close and census-uncatchable
    # until it runs). A fresh machine provisions at first activation instead,
    # which captures the calibration as part of the same activation.
    import numpy as np
    capture = Path(root) / "calibration-activations.npz"
    if not capture.exists():
        parser.error(f"no calibration capture at {capture}; run one activation "
                     "(a first long prefill) so the fit has real activations, "
                     "or provision at activation time")
    calib = dict(np.load(capture))
    scales = _fitted_scales(args.snapshot, root, calib, print)
    paths = ensure_programs(args.snapshot, layers, root, scales)
    print(json.dumps({"k": args.k, "built_or_present": len(paths),
                      "scales": {str(k): v for k, v in sorted(scales.items())},
                      "cache_root": str(root)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
