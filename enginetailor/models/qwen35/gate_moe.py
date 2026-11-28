"""Faithful acceptance gate for native Qwen3.5-122B-A10B block-FP8.

The external Transformers fixtures are generated and released before the
checkpoint is loaded.  The complete model is loaded exactly once.  The final
stdout line is the sole acceptance marker.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from enginetailor.backends import qwen35_moe as be
from enginetailor.models.qwen35.graph_decode_moe import (
    Qwen35GraphDecoder,
    Qwen35StateSnapshot,
    deterministic_prompt,
    eager_greedy_rollout,
    state_sha256,
)
from enginetailor.models.qwen35.loader_moe import build_manifest, estimate_memory, load_qwen35_weights
from enginetailor.models.qwen35.model_moe import Qwen35Moe, Qwen35State


SLUG = "qwen35-122b-a10b-fp8-sm100-native-bringup"
EXPECTED_ATTR = "checkpoint_native_block_fp8"
AGREEMENT_BAR = 0.98
_ADMISSION_SENTINEL = None


def _hash_tensor(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def _memory_row() -> dict[str, int]:
    return {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "max_allocated_bytes": torch.cuda.max_memory_allocated(),
        "max_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def _diag(candidate: torch.Tensor, reference: torch.Tensor) -> dict:
    c = candidate.float()
    r = reference.float()
    delta = (c - r).abs()
    denom = r.abs().mean().clamp_min(1e-8)
    cosine = F.cosine_similarity(c.flatten(), r.flatten(), dim=0).item()
    return {
        "shape": list(candidate.shape),
        "max_abs": delta.max().item(),
        "mean_abs": delta.mean().item(),
        "mean_relative": (delta.mean() / denom).item(),
        "cosine": cosine,
        "candidate_sha256": _hash_tensor(candidate),
        "reference_sha256": _hash_tensor(reference),
    }


def _require_diag(name: str, row: dict, *, max_relative: float, min_cosine: float):
    if not row["mean_relative"] <= max_relative or not row["cosine"] >= min_cosine:
        raise AssertionError(
            f"{name} drift: relative={row['mean_relative']:.6g}, cosine={row['cosine']:.8f}"
        )


def _tokenizer():
    """Load only the pinned tokenizer artifact, never an external model runner."""
    from tokenizers import Tokenizer

    model_dir = Path(os.environ["ENGINETAILOR_MODEL_DIR"])
    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def _natural_prompt(batch: int, device: torch.device) -> torch.Tensor:
    """Return distinct, equal-length natural prompts for the faithfulness gate."""
    tokenizer = _tokenizer()
    prompts = [
        tokenizer.encode(
            f"Question {row:02d}: What is the capital of France? Answer:"
        ).ids
        for row in range(batch)
    ]
    lengths = {len(ids) for ids in prompts}
    if len(lengths) != 1:
        raise AssertionError(f"natural gate prompts are ragged: {sorted(lengths)}")
    return torch.tensor(prompts, dtype=torch.long, device=device)


def _gpu_admission(wait_seconds: int = 1200) -> dict:
    global _ADMISSION_SENTINEL
    lease = Path(".gpu-lease").read_text().strip()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if lease != "2" or visible != lease:
        raise RuntimeError(f"GPU lease mismatch: file={lease!r}, visible={visible!r}")
    deadline = time.monotonic() + wait_seconds
    while True:
        gpu = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                lease,
                "--query-gpu=index,uuid,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        apps = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                lease,
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        used = int(gpu.split(",")[2].strip())
        if not apps and used < 1024:
            # Close the Python-startup race: claim one byte only after a clean
            # physical-GPU sample, then verify that no foreign process joined.
            _ADMISSION_SENTINEL = torch.empty(1, dtype=torch.uint8, device="cuda")
            torch.cuda.synchronize()
            joined = subprocess.run(
                [
                    "nvidia-smi",
                    "-i",
                    lease,
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            foreign = [
                row
                for row in joined.splitlines()
                if row.strip() and int(row.split(",", 1)[0].strip()) != os.getpid()
            ]
            if foreign:
                _ADMISSION_SENTINEL = None
                torch.cuda.empty_cache()
                raise RuntimeError(f"foreign process joined during GPU admission: {foreign}")
            return {
                "lease": lease,
                "visible": visible,
                "gpu_query_before_allocation": gpu,
                "compute_apps_before_allocation": [],
                "holder_pid": os.getpid(),
                "post_allocation_compute_apps": joined.splitlines(),
            }
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"no clean GPU admission within {wait_seconds}s; last_gpu={gpu}; last_apps={apps}"
            )
        time.sleep(2)


def _fp8_weight(generator, experts: int, n: int, k: int):
    scale = torch.rand(
        (experts, (n + 127) // 128, (k + 127) // 128),
        generator=generator,
        device="cuda",
        dtype=torch.float32,
    ) * 0.03 + 0.01
    expanded = scale.repeat_interleave(128, 1).repeat_interleave(128, 2)[:, :n, :k]
    source = torch.randn(
        (experts, n, k), generator=generator, device="cuda", dtype=torch.float32
    ) * 0.5
    data = (source / expanded).clamp(-448, 448).to(torch.float8_e4m3fn)
    return data, scale


@torch.inference_mode()
def _independent_fixtures() -> dict:
    """Generate Transformers-derived fixtures, with no checkpoint model load."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (  # noqa: PLC0415
        Qwen3_5MoeTopKRouter,
        apply_rotary_pos_emb,
        eager_attention_forward,
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

    generator = torch.Generator(device="cuda").manual_seed(350122)
    report: dict[str, object] = {"provenance": "transformers.models.qwen3_5_moe torch oracle"}

    # Exact checkpoint inverse-scale direction plus dynamic activation FP8.
    w_data, w_scale = _fp8_weight(generator, 1, 256, 256)
    dense = be.DenseFP8Weight.from_checkpoint(w_data[0], w_scale[0])
    x = torch.randn((17, 256), generator=generator, device="cuda", dtype=torch.bfloat16)
    dense_candidate = be.dense_fp8_linear(x, dense)
    dense_reference = F.linear(x, be.dequantize_weight(dense, x.dtype))
    row = _diag(dense_candidate, dense_reference)
    inverse_control = F.linear(
        x,
        (w_data[0].float() / w_scale[0].repeat_interleave(128, 0).repeat_interleave(128, 1)).to(x.dtype),
    )
    row["wrong_reciprocal_mean_abs"] = (dense_candidate.float() - inverse_control.float()).abs().mean().item()
    if row["wrong_reciprocal_mean_abs"] <= row["mean_abs"] * 10:
        raise AssertionError("inverse-scale direction negative control did not convict")
    _require_diag("block_fp8_linear", row, max_relative=0.04, min_cosine=0.995)
    report["block_fp8_linear"] = row

    # Router output is compared directly with the Transformers module.
    hidden = torch.randn((2, 4, 256), generator=generator, device="cuda", dtype=torch.bfloat16)
    gate_weight = torch.randn((16, 256), generator=generator, device="cuda", dtype=torch.bfloat16)
    cfg = SimpleNamespace(num_experts_per_tok=8, num_experts=16, hidden_size=256)
    router = Qwen3_5MoeTopKRouter(cfg).to(device="cuda", dtype=torch.bfloat16)
    router.weight.copy_(gate_weight)
    hf_logits, hf_scores, hf_indices = router(hidden)
    logits, indices, scores = be.route_top8(hidden, gate_weight)
    routing = {
        "logits": _diag(logits, hf_logits),
        "weights": _diag(scores, hf_scores),
        "indices_equal": bool(torch.equal(indices, hf_indices)),
        "normalization_max_error": (scores.float().sum(-1) - 1).abs().max().item(),
        "histogram": torch.bincount(indices.flatten(), minlength=16).cpu().tolist(),
    }
    if not routing["indices_equal"] or routing["normalization_max_error"] > 2e-3:
        raise AssertionError("router fixture mismatch")
    report["router_top8"] = routing

    # Routed expert + shared expert, independently expanded from the algebra
    # used by Transformers. FlashInfer expects [up,gate], unlike HF's module
    # storage [gate,up], so the fixture also locks that layout conversion.
    w13, w13s = _fp8_weight(generator, 16, 256, 256)
    w2, w2s = _fp8_weight(generator, 16, 256, 128)
    experts = be.ExpertFP8Weight(w13, w13s, w2, w2s)
    routed_candidate = be.fused_moe_fp8(hidden, logits, experts)
    routed_reference = torch.zeros_like(hidden.reshape(-1, 256))
    flat = hidden.reshape(-1, 256)
    for expert in range(16):
        hits = (hf_indices == expert).nonzero(as_tuple=False)
        if not hits.numel():
            continue
        tokens, slots = hits[:, 0], hits[:, 1]
        local = flat.index_select(0, tokens)
        expanded13 = w13s[expert].repeat_interleave(128, 0).repeat_interleave(128, 1)
        expanded2 = w2s[expert].repeat_interleave(128, 0).repeat_interleave(128, 1)
        up, gate = F.linear(local, (w13[expert].float() * expanded13).to(local.dtype)).chunk(2, -1)
        y = F.linear(F.silu(gate) * up, (w2[expert].float() * expanded2).to(local.dtype))
        routed_reference.index_add_(0, tokens, y * hf_scores[tokens, slots, None])
    routed_reference = routed_reference.reshape_as(hidden)
    shared_gate_data, shared_gate_scale = _fp8_weight(generator, 1, 128, 256)
    shared_up_data, shared_up_scale = _fp8_weight(generator, 1, 128, 256)
    shared_down_data, shared_down_scale = _fp8_weight(generator, 1, 256, 128)
    shared_gate_w = be.DenseFP8Weight.from_checkpoint(shared_gate_data[0], shared_gate_scale[0])
    shared_up_w = be.DenseFP8Weight.from_checkpoint(shared_up_data[0], shared_up_scale[0])
    shared_down_w = be.DenseFP8Weight.from_checkpoint(shared_down_data[0], shared_down_scale[0])
    shared_selector = torch.randn((1, 256), generator=generator, device="cuda", dtype=torch.bfloat16)
    shared_candidate = be.dense_fp8_linear(
        F.silu(be.dense_fp8_linear(hidden, shared_gate_w)) * be.dense_fp8_linear(hidden, shared_up_w),
        shared_down_w,
    ) * torch.sigmoid(F.linear(hidden, shared_selector))
    shared_reference = F.linear(
        F.silu(F.linear(hidden, be.dequantize_weight(shared_gate_w, hidden.dtype)))
        * F.linear(hidden, be.dequantize_weight(shared_up_w, hidden.dtype)),
        be.dequantize_weight(shared_down_w, hidden.dtype),
    ) * torch.sigmoid(F.linear(hidden, shared_selector))
    expert_row = _diag(routed_candidate + shared_candidate, routed_reference + shared_reference)
    _require_diag("routed_plus_shared", expert_row, max_relative=0.12, min_cosine=0.98)
    report["routed_expert_plus_shared"] = expert_row

    # GDN: independent Transformers torch recurrence with its required 16->64
    # Q/K head replication, versus the native GVA kernel and V/K state layout.
    B, T = 2, 64
    q = torch.randn((B, T, 16, 128), generator=generator, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn((B, T, 64, 128), generator=generator, device="cuda", dtype=torch.bfloat16)
    g_log = -torch.rand((B, T, 64), generator=generator, device="cuda") * 0.2 - 0.01
    beta = torch.rand((B, T, 64), generator=generator, device="cuda")
    q_ref = q.repeat_interleave(4, 2)
    k_ref = k.repeat_interleave(4, 2)
    ref_core, ref_state = torch_chunk_gated_delta_rule(
        q_ref, k_ref, v, g_log, beta, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    cand_state = torch.zeros((B, 64, 128, 128), device="cuda", dtype=torch.bfloat16)
    cand_core = be.gdn_prefill(q, k, v, g_log, beta, cand_state)
    gdn_prefill_row = _diag(cand_core, ref_core)
    _require_diag("gdn_prefill", gdn_prefill_row, max_relative=0.12, min_cosine=0.98)
    q1 = torch.randn((B, 1, 16, 128), generator=generator, device="cuda", dtype=torch.bfloat16)
    k1 = torch.randn_like(q1)
    v1 = torch.randn((B, 1, 64, 128), generator=generator, device="cuda", dtype=torch.bfloat16)
    a1 = torch.randn((B, 1, 64), generator=generator, device="cuda", dtype=torch.bfloat16)
    b1 = torch.randn_like(a1)
    A_log = torch.randn((64,), generator=generator, device="cuda", dtype=torch.float32)
    dt_bias = torch.randn((64,), generator=generator, device="cuda", dtype=torch.bfloat16)
    g1 = -A_log.exp() * F.softplus(a1.float() + dt_bias)
    ref_decode, ref_state2 = torch_recurrent_gated_delta_rule(
        q1.repeat_interleave(4, 2),
        k1.repeat_interleave(4, 2),
        v1,
        g1,
        b1.sigmoid(),
        initial_state=ref_state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    cand_decode = be.gdn_decode(q1, k1, v1, cand_state, A_log, a1, dt_bias, b1)
    gdn_decode_row = _diag(cand_decode, ref_decode)
    _require_diag("gdn_decode", gdn_decode_row, max_relative=0.15, min_cosine=0.97)
    report["gdn"] = {
        "prefill": gdn_prefill_row,
        "decode": gdn_decode_row,
        "state": _diag(cand_state.transpose(-1, -2), ref_state2.to(torch.bfloat16)),
    }

    # Full attention is independently checked through Transformers eager GQA,
    # at a short sequence and after applying text RoPE at position 32767.
    dummy = SimpleNamespace(num_key_value_groups=16, training=False)
    q = torch.randn((1, 32, 16, 256), generator=generator, device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 2, 16, 256), generator=generator, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    causal = torch.ones((16, 16), dtype=torch.bool, device="cuda").tril()
    additive = torch.zeros((1, 1, 16, 16), device="cuda", dtype=q.dtype).masked_fill(
        ~causal, torch.finfo(q.dtype).min
    )
    hf_attention, _ = eager_attention_forward(dummy, q, k, v, additive, 256**-0.5)
    cand_attention = be.full_attention(q, k, v, causal).transpose(1, 2)
    short_row = _diag(cand_attention, hf_attention)
    _require_diag("full_attention_short", short_row, max_relative=0.01, min_cosine=0.999)
    rotary_dim = 64
    inv = 1.0 / (10_000_000 ** (torch.arange(0, rotary_dim, 2, device="cuda").float() / rotary_dim))
    positions = torch.arange(32752, 32768, device="cuda", dtype=torch.float32)
    freq = positions[:, None] * inv[None, :]
    cos = torch.cat((freq, freq), dim=-1).cos().to(q.dtype)[None, :, :]
    sin = torch.cat((freq, freq), dim=-1).sin().to(q.dtype)[None, :, :]
    qr, kr = Qwen35Moe.apply_text_rope(q, k, cos, sin)
    hf_qr, hf_kr = apply_rotary_pos_emb(q, k, cos, sin)
    hf_long, _ = eager_attention_forward(dummy, hf_qr, hf_kr, v, additive, 256**-0.5)
    cand_long = be.full_attention(qr, kr, v, causal).transpose(1, 2)
    long_row = _diag(cand_long, hf_long)
    _require_diag("full_attention_long_position", long_row, max_relative=0.01, min_cosine=0.999)
    report["full_attention"] = {
        "short": short_row,
        "long_position_output": long_row,
        "long_position_q_rope": _diag(qr, hf_qr),
        "long_position_k_rope": _diag(kr, hf_kr),
    }
    if not torch.equal(qr, hf_qr) or not torch.equal(kr, hf_kr):
        raise AssertionError("long-position partial text RoPE mismatch")

    del router
    return report


@torch.inference_mode()
def _teacher_forced(model: Qwen35Moe, batch: int, steps: int) -> dict:
    prompt = _natural_prompt(batch, model.device)
    max_length = prompt.shape[1] + steps
    ref_state = Qwen35State(batch, max_length, model.device)
    ref_logits, ref_layer_logits = model.forward(
        prompt, ref_state, reference=True, capture_layer_logits=True
    )
    refs = [ref_logits.cpu()]
    tokens = [ref_logits[:, -1].argmax(-1)]
    for _ in range(1, steps):
        ref_logits = model.forward(tokens[-1][:, None], ref_state, reference=True)
        refs.append(ref_logits.cpu())
        tokens.append(ref_logits[:, -1].argmax(-1))
    del ref_state, ref_logits
    torch.cuda.empty_cache()

    candidate_state = Qwen35State(batch, max_length, model.device)
    candidate_logits, candidate_layer_logits = model.forward(
        prompt, candidate_state, capture_layer_logits=True
    )
    layer_row = _diag(candidate_layer_logits, ref_layer_logits)
    layer_agree = (
        candidate_layer_logits[:, -1].argmax(-1)
        == ref_layer_logits[:, -1].argmax(-1)
    ).sum().item()
    agree = 0
    diagnostics = []
    for step in range(steps):
        if step:
            candidate_logits = model.forward(tokens[step - 1][:, None], candidate_state)
        ref = refs[step].to(model.device)
        agree += (candidate_logits[:, -1].argmax(-1) == tokens[step]).sum().item()
        diagnostics.append(_diag(candidate_logits, ref))
    total = batch * steps
    del candidate_state, candidate_logits, candidate_layer_logits, ref_layer_logits, refs
    torch.cuda.empty_cache()
    return {
        "batch": batch,
        "prompt_tokens": prompt.shape[1],
        "steps": steps,
        "agree": agree,
        "total": total,
        "agreement": agree / total,
        "max_abs": max(row["max_abs"] for row in diagnostics),
        "mean_abs": sum(row["mean_abs"] for row in diagnostics) / len(diagnostics),
        "layer0_logits": layer_row,
        "layer0_top1_agree": layer_agree,
        "layer0_top1_total": batch,
        "reference_tokens_sha256": _hash_tensor(torch.stack(tokens)),
    }


@torch.inference_mode()
def _paris_probe(model: Qwen35Moe) -> dict:
    tokenizer = _tokenizer()
    prompt_text = "What is the capital of France? Answer:"
    prompt_ids = tokenizer.encode(prompt_text).ids
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    state = Qwen35State(1, len(prompt_ids) + 8, model.device)
    logits = model.forward(prompt, state)
    generated = []
    for _ in range(8):
        token = logits[:, -1].argmax(-1)
        generated.append(int(token.item()))
        logits = model.forward(token[:, None], state)
    answer = tokenizer.decode(generated)
    del state, logits
    torch.cuda.empty_cache()
    if "paris" not in answer.lower():
        raise AssertionError(f"Paris probe failed: {answer!r}")
    return {
        "prompt": prompt_text,
        "generated_token_ids": generated,
        "answer": answer,
        "contains_paris": True,
    }


@torch.inference_mode()
def _negative_control(model: Qwen35Moe) -> dict:
    batch, steps = 1, 8
    prompt = _natural_prompt(batch, model.device)
    max_length = prompt.shape[1] + steps
    reference = Qwen35State(batch, max_length, model.device)
    logits = model.forward(prompt, reference, reference=True)
    ref_tokens = [logits[:, -1].argmax(-1)]
    for _ in range(1, steps):
        logits = model.forward(ref_tokens[-1][:, None], reference, reference=True)
        ref_tokens.append(logits[:, -1].argmax(-1))
    broken = Qwen35State(batch, max_length, model.device)
    logits = model.forward(prompt, broken, negative_control=True)
    agree = int(torch.equal(logits[:, -1].argmax(-1), ref_tokens[0]))
    for step in range(1, steps):
        logits = model.forward(ref_tokens[step - 1][:, None], broken, negative_control=True)
        agree += int(torch.equal(logits[:, -1].argmax(-1), ref_tokens[step]))
    convicted = agree / steps < AGREEMENT_BAR
    if not convicted:
        raise AssertionError(f"negative control escaped: {agree}/{steps}")
    row = {"agree": agree, "total": steps, "agreement": agree / steps, "convicted": True}
    del reference, broken, logits, ref_tokens
    gc.collect()
    torch.cuda.empty_cache()
    return row


@torch.inference_mode()
def _long_graph_check(model: Qwen35Moe, batch: int) -> dict:
    prompt = deterministic_prompt(batch, 32768, model.vocab, model.device)
    state = Qwen35State(batch, 32768 + 128, model.device)
    start = time.perf_counter()
    logits = model.prefill(prompt, state)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - start
    if state.length != 32768:
        raise AssertionError(f"prefill state length {state.length} != 32768")
    first = logits[:, -1].argmax(-1, keepdim=True)
    snapshot = Qwen35StateSnapshot.capture(state)
    snapshot_hash = snapshot.sha256()
    eager_ids = eager_greedy_rollout(model, state, first, 128).clone()
    torch.cuda.synchronize()
    eager_state_hash = state_sha256(state)
    snapshot.restore(state)
    decoder = Qwen35GraphDecoder(model, state, snapshot)
    decoder.capture(first)
    decoder.restore()
    graph_ids = decoder.replay(first)
    torch.cuda.synchronize()
    graph_state_hash = state_sha256(state)
    tokens_equal = bool(torch.equal(graph_ids, eager_ids))
    state_equal = graph_state_hash == eager_state_hash
    decoder.restore()
    torch.cuda.synchronize()
    restored_hash = state_sha256(state)
    reset_equal = restored_hash == snapshot_hash
    if not (tokens_equal and state_equal and reset_equal):
        raise AssertionError(
            f"B{batch} graph mismatch tokens={tokens_equal} state={state_equal} reset={reset_equal}"
        )
    row = {
        "batch": batch,
        "context": 32768,
        "steps": 128,
        "distinct_rows": bool(torch.unique(prompt[:, :32], dim=0).shape[0] == batch),
        "prefill_s": prefill_s,
        "snapshot_sha256": snapshot_hash,
        "eager_state_sha256": eager_state_hash,
        "graph_state_sha256": graph_state_hash,
        "restored_sha256": restored_hash,
        "tokens_sha256": _hash_tensor(graph_ids),
        "tokens_equal": tokens_equal,
        "state_equal": state_equal,
        "reset_equal": reset_equal,
        "memory_before_cleanup": _memory_row(),
    }
    del decoder, snapshot, state, logits, first, eager_ids, graph_ids, prompt
    gc.collect()
    torch.cuda.empty_cache()
    row["memory_after_cleanup"] = _memory_row()
    return row


def _write_artifact(report: dict) -> Path:
    path = Path("runs") / SLUG / "gate.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return path


def _write_fixture_artifact(fixtures: dict) -> Path:
    path = Path("runs") / SLUG / "independent-fixtures.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fixtures, indent=2, sort_keys=True) + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp8-baseline-attr", required=True)
    args = parser.parse_args(argv)
    report: dict[str, object] = {
        "schema": "enginetailor.qwen35_moe.gate.v1",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "fp8_baseline_attr": args.fp8_baseline_attr,
        "enginetailor_prefill_gemm": os.environ.get("ENGINETAILOR_PREFILL_GEMM"),
    }
    passed = False
    failure = None
    try:
        if args.fp8_baseline_attr != EXPECTED_ATTR:
            raise ValueError(f"required --fp8-baseline-attr={EXPECTED_ATTR}")
        if os.environ.get("ENGINETAILOR_PREFILL_GEMM") != "fp8":
            raise RuntimeError("faithful FP8 gate requires ENGINETAILOR_PREFILL_GEMM=fp8")
        report["gpu_admission"] = _gpu_admission()
        props = torch.cuda.get_device_properties(0)
        if (props.major, props.minor) != (10, 0):
            raise RuntimeError(f"expected sm_100, got sm_{props.major}{props.minor}")
        report["gpu"] = {"name": props.name, "sm": "sm_100", "total_memory": props.total_memory}
        fixtures = _independent_fixtures()
        report["independent_fixtures"] = fixtures
        fixture_artifact = _write_fixture_artifact(fixtures)
        report["independent_fixture_artifact"] = str(fixture_artifact)
        del fixtures
        gc.collect()
        torch.cuda.empty_cache()
        report["post_fixture_cleanup_allocated_bytes"] = torch.cuda.memory_allocated()

        manifest = build_manifest()
        capacity = {f"b{b}": estimate_memory(manifest, batch_size=b) for b in (16, 32)}
        if not all(row["fits"] and row["safety_margin"] > 0 for row in capacity.values()):
            raise RuntimeError(f"capacity estimator failed: {capacity}")
        report["capacity"] = capacity
        config, weights = load_qwen35_weights(device="cuda")
        model = Qwen35Moe(config, weights, "cuda")
        if not bool(getattr(model, args.fp8_baseline_attr, False)):
            raise RuntimeError(f"model does not declare {args.fp8_baseline_attr}=True")
        report["memory_after_load"] = _memory_row()
        # Exercise the capacity-critical production shape before the reference
        # oracle.  Reference dequantization and vendor autotuning can expand the
        # allocator cache, but are gate-only work and must not falsify the
        # production residency proof.  Each graph lane is destroyed and the
        # cache released before the next lane.
        report["long_graph"] = [_long_graph_check(model, batch) for batch in (16, 32)]
        teacher = [_teacher_forced(model, batch, steps) for batch, steps in ((1, 16), (16, 8), (32, 8))]
        agree = sum(row["agree"] for row in teacher)
        total = sum(row["total"] for row in teacher)
        report["teacher_forced"] = teacher
        report["global_teacher_forced_agreement"] = agree / total
        if agree / total < AGREEMENT_BAR:
            raise AssertionError(f"teacher-forced agreement {agree}/{total} below {AGREEMENT_BAR}")
        report["paris_probe"] = _paris_probe(model)
        report["negative_control"] = _negative_control(model)
        report["memory_after_gate_checks"] = _memory_row()
        passed = True
    except Exception as error:  # one terminal marker even for backend failures
        failure = f"{type(error).__name__}: {error}"
        report["failure"] = failure
    finally:
        try:
            artifact = _write_artifact(report)
            print(f"gate artifact: {artifact}")
        except Exception as artifact_error:
            passed = False
            failure = f"{failure or ''}; artifact error: {artifact_error}".strip("; ")
    if passed:
        print("GATE PASS")
        return 0
    print(f"GATE FAIL — {failure}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
