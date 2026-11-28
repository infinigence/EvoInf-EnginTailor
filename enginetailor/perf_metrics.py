"""Analytical MFU and Effective-BW estimates for progress ledger rows.

These are MODEL-LEVEL estimates for fair cross-stack comparison
(enginetailor / SGLang / vLLM), NOT Nsight / CUPTI hardware counters.

    MFU  = achieved_FLOP/s  / measured_bf16_peak_FLOP/s
    EffBW = estimated_bytes / elapsed_s

Decode bytes use the calibrated Qwen3-4B bf16 weight footprint plus KV reads.
Prefill bytes are a lower bound (weights + attention activation traffic).
"""

from __future__ import annotations

import re
from typing import Any

METRICS_VERSION = "v1-estimated"
METRICS_SOURCE = "estimated"

# Exact measured bf16 weight footprint (docs/CALIBRATION.md §2).
QWEN3_4B_WEIGHT_BYTES_BF16 = 8_822_848_512
# Language-model-only safetensors nbytes (vision/MTP excluded), measured 2026-07-16.
QWEN35_2B_WEIGHT_BYTES_BF16 = 3_763_655_360

# Qwen3-4B architecture (HuggingFace config.json).
QWEN3_4B = {
    "name": "Qwen3-4B",
    "vocab_size": 151_936,
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "weight_bytes_bf16": QWEN3_4B_WEIGHT_BYTES_BF16,
}

# Qwen3.5-2B text backbone (hybrid GDN + full attention).
QWEN35_2B = {
    "name": "Qwen3.5-2B",
    "vocab_size": 248_320,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_hidden_layers": 24,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    # Attention FLOPs/bytes only count full-attention layers; GDN is ~linear.
    "num_full_attention_layers": 6,
    "weight_bytes_bf16": QWEN35_2B_WEIGHT_BYTES_BF16,
}

# Measured peaks from runs/calibrate/{sm100,sm103,rtx5070_laptop}.json (bf16).
DEVICE_PEAKS: dict[str, dict[str, Any]] = {
    "sm100": {
        "slug": "sm100",
        "hbm_bw_bytes_s": 7_036_930_768_188.567,
        "tc_flops_s": 1_622_119_598_461_972.5,
        "source": "measured:sm100",
    },
    "sm103": {
        "slug": "sm103",
        "hbm_bw_bytes_s": 7_043_824_691_661.376,
        "tc_flops_s": 1_861_105_925_476_393.8,
        "source": "measured:sm103",
    },
    "rtx5070": {
        "slug": "rtx5070_laptop",
        "hbm_bw_bytes_s": 325_612_073_100.1307,
        "tc_flops_s": 46_139_280_183_300.55,
        "source": "measured:rtx5070_laptop",
    },
}

_DTYPE_BYTES = {
    "bfloat16": 2,
    "bf16": 2,
    "float16": 2,
    "fp16": 2,
}


def normalize_dtype(dtype: Any) -> str | None:
    if dtype is None:
        return None
    s = str(dtype).lower().replace("torch.", "").strip()
    if s in _DTYPE_BYTES:
        return "bfloat16" if s in ("bfloat16", "bf16") else "float16"
    return None


def resolve_model(model: Any) -> dict[str, Any] | None:
    if not model:
        return None
    raw = str(model).lower()
    slug = raw.rstrip("/").split("/")[-1]
    slug = re.sub(r"[^a-z0-9]+", "", slug)
    if "qwen352b" in slug or ("qwen35" in slug and "2b" in slug):
        return QWEN35_2B
    if "qwen3.5" in raw and "2b" in slug:
        return QWEN35_2B
    if "qwen34b" in slug:
        return QWEN3_4B
    if "qwen3" in slug and "4b" in slug and "qwen35" not in slug:
        return QWEN3_4B
    return None


def resolve_device(hw: Any) -> dict[str, Any] | None:
    if not hw:
        return None
    s = re.sub(r"[^a-z0-9]+", "", str(hw).lower())
    # Prefer more specific tags first (5070 before bare "rtx").
    if "5070" in s:
        return DEVICE_PEAKS["rtx5070"]
    for tag, peaks in DEVICE_PEAKS.items():
        if tag in s:
            return peaks
    # Common CUDA device_name strings from torch.
    if "geforcertx5070" in s or "rtx5070laptop" in s:
        return DEVICE_PEAKS["rtx5070"]
    return None


def _attn_layers(cfg: dict[str, Any]) -> int:
    return int(cfg.get("num_full_attention_layers", cfg["num_hidden_layers"]))


def _metric_of(row: dict[str, Any]) -> str | None:
    if row.get("metric"):
        return str(row["metric"])
    if row.get("ms") is not None:
        return "prefill_ms"
    if row.get("ms_step") is not None or row.get("ms_tok") is not None:
        return "decode_ms_step"
    return None


def _elapsed_s(row: dict[str, Any], metric: str) -> float | None:
    if metric == "prefill_ms":
        ms = row.get("ms")
    else:
        ms = row.get("ms_step", row.get("ms_tok"))
    if ms is None:
        return None
    try:
        v = float(ms)
    except (TypeError, ValueError):
        return None
    if v <= 0:
        return None
    return v / 1e3


def linear_flops(cfg: dict[str, Any], tokens: int, batch: int) -> float:
    """GEMM FLOPs for `batch * tokens` positions (embed gather ignored)."""
    H = cfg["hidden_size"]
    I = cfg["intermediate_size"]
    L = cfg["num_hidden_layers"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    d = cfg["head_dim"]
    V = cfg["vocab_size"]
    T = batch * tokens
    # per-layer: q, k, v, o, gate, up, down
    per_layer = (
        2 * T * H * (nh * d)
        + 2 * T * H * (nkv * d)
        + 2 * T * H * (nkv * d)
        + 2 * T * (nh * d) * H
        + 2 * T * H * I
        + 2 * T * H * I
        + 2 * T * I * H
    )
    lm_head = 2 * T * H * V
    return float(L * per_layer + lm_head)


def attn_flops_decode(cfg: dict[str, Any], ctx: float, batch: int) -> float:
    """Decode attention FLOPs for one step at context `ctx` (may be fractional mean)."""
    L = _attn_layers(cfg)
    nh = cfg["num_attention_heads"]
    d = cfg["head_dim"]
    # QK^T + attn·V over ctx keys, per head, per layer, per batch row
    return float(L * 4 * ctx * nh * d * batch)


def attn_flops_prefill(cfg: dict[str, Any], tokens: int, batch: int) -> float:
    """Causal prefill attention FLOPs (~T^2 pairs; matches profile_ops estimate)."""
    L = _attn_layers(cfg)
    nh = cfg["num_attention_heads"]
    d = cfg["head_dim"]
    T = tokens
    # profile_ops: L * 2 * T * T * H * d  (approx half of full T^2 pairs absorbed in constant)
    return float(L * 2 * T * T * nh * d * batch)


def attn_bytes_decode(cfg: dict[str, Any], ctx: float, batch: int, elem: int) -> float:
    L = _attn_layers(cfg)
    nkv = cfg["num_key_value_heads"]
    d = cfg["head_dim"]
    return float(L * 2 * nkv * d * elem * ctx * batch)


def attn_bytes_prefill(cfg: dict[str, Any], tokens: int, batch: int, elem: int) -> float:
    """Rough activation traffic for attention (lower bound; past ridge for long T)."""
    L = _attn_layers(cfg)
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    d = cfg["head_dim"]
    return float(L * tokens * (nh + 2 * nkv) * d * elem * batch)


def model_cost(
    *,
    metric: str,
    batch: int,
    input_len: int,
    output_len: int,
    cfg: dict[str, Any],
    elem: int,
) -> tuple[float, float]:
    """Return (model_flops, estimated_bytes) for the timed unit of `metric`."""
    weight_bytes = float(cfg["weight_bytes_bf16"] if elem == 2 else cfg["weight_bytes_bf16"] * (elem / 2))

    if metric == "prefill_ms":
        # Timed unit = one prefill of input_len tokens (batch sequences).
        flops = linear_flops(cfg, input_len, batch) + attn_flops_prefill(cfg, input_len, batch)
        bytes_ = weight_bytes + attn_bytes_prefill(cfg, input_len, batch, elem)
        return flops, bytes_

    # decode_ms_step: one decode step at mean context over the generation.
    out = max(int(output_len), 1)
    mean_ctx = float(input_len) + (out - 1) / 2.0
    flops = linear_flops(cfg, 1, batch) + attn_flops_decode(cfg, mean_ctx, batch)
    bytes_ = weight_bytes + attn_bytes_decode(cfg, mean_ctx, batch, elem)
    return flops, bytes_


def _null_estimate(reason: str) -> dict[str, Any]:
    return {
        "version": METRICS_VERSION,
        "source": METRICS_SOURCE,
        "reason": reason,
        "dtype": None,
        "model_flops": None,
        "estimated_bytes": None,
        "achieved_tflops": None,
        "mfu": None,
        "effective_bw_gbs": None,
        "bw_utilization": None,
        "peak_source": None,
        "device_slug": None,
        "model_name": None,
    }


def estimate_row(
    row: dict[str, Any],
    *,
    model: Any = None,
    hw: Any = None,
    dtype: Any = None,
) -> dict[str, Any]:
    """Compute `perf_estimate` for one ledger row.

    Missing / unsupported inputs yield null numeric fields plus `reason`.
    Existing `perf_estimate` with the same version is returned unchanged.
    """
    existing = row.get("perf_estimate")
    if isinstance(existing, dict) and existing.get("version") == METRICS_VERSION:
        if existing.get("mfu") is not None or existing.get("reason"):
            return existing

    model_s = model if model is not None else row.get("model")
    hw_s = hw if hw is not None else row.get("hw") or row.get("gpu")
    dtype_s = dtype if dtype is not None else row.get("dtype")

    # Historical matrix rows are bf16 even when dtype was omitted.
    if dtype_s is None and (
        row.get("ms_step") is not None
        or row.get("ms_tok") is not None
        or row.get("ms") is not None
    ):
        dtype_s = "bfloat16"

    cfg = resolve_model(model_s)
    if cfg is None:
        return _null_estimate("unknown_model")

    peaks = resolve_device(hw_s)
    if peaks is None:
        return _null_estimate("unknown_device")

    dt = normalize_dtype(dtype_s)
    if dt is None:
        return _null_estimate("unknown_dtype")
    if dt != "bfloat16":
        return _null_estimate("unsupported_dtype")

    metric = _metric_of(row)
    if metric is None:
        return _null_estimate("missing_metric")

    try:
        batch = int(row.get("batch", 1) or 1)
        input_len = int(row["input_len"])
        output_len = int(row.get("output_len") or (1 if metric == "prefill_ms" else 0))
    except (KeyError, TypeError, ValueError):
        return _null_estimate("incomplete_shape")

    if input_len <= 0 or batch <= 0:
        return _null_estimate("incomplete_shape")
    if metric != "prefill_ms" and output_len <= 0:
        return _null_estimate("incomplete_shape")

    elapsed = _elapsed_s(row, metric)
    if elapsed is None:
        return _null_estimate("missing_latency")

    elem = _DTYPE_BYTES[dt]
    flops, bytes_ = model_cost(
        metric=metric,
        batch=batch,
        input_len=input_len,
        output_len=output_len,
        cfg=cfg,
        elem=elem,
    )
    achieved_flops_s = flops / elapsed
    achieved_tflops = achieved_flops_s / 1e12
    mfu = achieved_flops_s / peaks["tc_flops_s"]
    effective_bw_gbs = (bytes_ / elapsed) / 1e9
    bw_utilization = (bytes_ / elapsed) / peaks["hbm_bw_bytes_s"]

    return {
        "version": METRICS_VERSION,
        "source": METRICS_SOURCE,
        "dtype": dt,
        "model_name": cfg["name"],
        "model_flops": flops,
        "estimated_bytes": bytes_,
        "achieved_tflops": achieved_tflops,
        "mfu": mfu,
        "effective_bw_gbs": effective_bw_gbs,
        "bw_utilization": bw_utilization,
        "peak_source": peaks["source"],
        "device_slug": peaks["slug"],
        "assumptions": {
            "decode_ctx": "input_len + (output_len-1)/2",
            "bytes": "bf16_weights + kv_or_attn_activation_lower_bound",
            "not": "nsight_dram_counters",
        },
    }


def attach_perf_estimate(
    row: dict[str, Any],
    *,
    model: Any = None,
    hw: Any = None,
    dtype: Any = None,
) -> dict[str, Any]:
    """Return a shallow-copied row with `perf_estimate` attached."""
    out = dict(row)
    out["perf_estimate"] = estimate_row(out, model=model, hw=hw, dtype=dtype)
    return out


def enrich_run(run: dict[str, Any]) -> dict[str, Any]:
    """Attach perf_estimate to every row in a progress run object."""
    out = dict(run)
    model = out.get("model")
    hw = out.get("hw")
    rows = []
    for row in out.get("rows") or []:
        rows.append(attach_perf_estimate(row, model=model, hw=hw))
    out["rows"] = rows
    return out
