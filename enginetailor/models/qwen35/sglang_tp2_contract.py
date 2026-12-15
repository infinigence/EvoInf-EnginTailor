"""Frozen target contract and native semantic oracle for SGLang Qwen3.5 TP2.

The serving candidate remains SGLang.  This module only exposes the protected
EngineTailor-native slow oracle in a short-lived subprocess so its one-GPU CUDA state
is fully destroyed before the TP2 provider starts.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DECODE_BATCHES = (1, 8, 32, 108)
DECODE_INPUT_LEN = 1024
DECODE_OUTPUT_LEN = 64
PREFILL_LENGTHS = (1024, 8192, 32767)
PREFILL_OUTPUT_LEN = 1
# SGLang exposes max_req_input_len = context_len - 6 and rejects inputs whose
# length is equal to that value.  Keep the model-token workload at 32767 and
# add only the provider's seven-token admission headroom; auto-truncation is
# forbidden because it would silently change the frozen cell.
SGLANG_INPUT_ADMISSION_HEADROOM = 7
BENCHMARK_SERVER_CONTEXT_LENGTH = (
    max(PREFILL_LENGTHS) + SGLANG_INPUT_ADMISSION_HEADROOM
)
BENCHMARK_ROUNDS = 3
PROCESS_AUDIT_SECONDS = 1.0
BENCHMARK_RANDOM_SEED = 350122
TEACHER_BATCH_SIZE = 32
TEACHER_PROMPT_TOKENS = 14
TEACHER_GENERATION_STEPS = 8

# Owner-reviewed provider facts are embedded because target/run records are
# intentionally stripped from the minimal ``base`` projection.  The gate
# revalidates every mutable fact (source HEAD/cleanliness, interpreter,
# packages, checkpoint bytes, and physical devices) at execution time; this is
# configuration, not a substitute for live admission.
EMBEDDED_PROVIDER_CONFIG: dict[str, Any] = {
    "schema_version": 1,
    "kind": "enginetailor.provider-environment-gate",
    "provider": "sglang",
    "python": os.environ.get(
        "ENGINETAILOR_QWEN35_TP2_PYTHON",
        str(Path.home() / ".venvs/sglang-qwen35-122b/bin/python"),
    ),
    "source_root": os.environ.get(
        "ENGINETAILOR_QWEN35_TP2_SGLANG_ROOT", str(Path.home() / "sglang")
    ),
    "source_commit": "2a51dee179cb3ebde8cf54185017eba65217203a",
    "model_root": (
        os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))
        + "/hub/"
        "models--Qwen--Qwen3.5-122B-A10B-FP8/snapshots/"
        "a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9"
    ),
    "model_files": {
        "config.json": (
            "008eaf274520a2bacb88cecce50988685f4887643c8bc760514dac2c54f4cca9"
        ),
        "model.safetensors.index.json": (
            "bd24760f446be23cbae265215375ce0f08cec6c2be00149931631b3981f59d23"
        ),
    },
    "distributions": {
        "flashinfer-python": "0.6.14",
        "nvidia-nccl-cu13": "2.28.9",
        "sgl-deep-gemm": "0.1.4.post1",
        "sglang-kernel": "0.4.4",
        "torch": "2.11.0",
        "transformers": "5.12.1",
        "triton": "3.6.0",
    },
    "torch_cuda": "13.0",
    "physical_gpu_ids": [0, 1],
    # Board class by compute capability. The driver's product name is machine-local
    # and never appears in this public contract.
    "accelerator_class": "sm100",
    "minimum_memory_mib": 180000,
    "nvidia_smi": "/usr/bin/nvidia-smi",
}


class NativeOracleError(RuntimeError):
    """The protected native semantic oracle could not produce a fixture."""


def validate_workload(
    *,
    decode_batches: tuple[int, ...],
    decode_input_len: int,
    decode_output_len: int,
    prefill_lengths: tuple[int, ...],
    prefill_output_len: int,
    rounds: int,
    process_audit_seconds: float,
) -> None:
    observed = (
        decode_batches,
        decode_input_len,
        decode_output_len,
        prefill_lengths,
        prefill_output_len,
        rounds,
        process_audit_seconds,
    )
    expected = (
        DECODE_BATCHES,
        DECODE_INPUT_LEN,
        DECODE_OUTPUT_LEN,
        PREFILL_LENGTHS,
        PREFILL_OUTPUT_LEN,
        BENCHMARK_ROUNDS,
        PROCESS_AUDIT_SECONDS,
    )
    if observed != expected:
        raise NativeOracleError(
            f"benchmark workload differs from owner-frozen contract: {observed!r}"
        )


def deterministic_token_inputs(
    *, batch_size: int, input_length: int, vocab_size: int, seed: int
) -> list[list[int]]:
    """Build the frozen synthetic-token workload shared by gate and benchmark."""

    if batch_size <= 0 or input_length <= 0:
        raise NativeOracleError("synthetic workload dimensions must be positive")
    if vocab_size <= 256:
        raise NativeOracleError(f"unexpected model vocabulary size: {vocab_size}")
    generator = random.Random(seed)
    # Avoid the low special-token range without consulting mutable tokenizer
    # policy. Every id remains a valid model-vocabulary id.
    return [
        [generator.randrange(256, vocab_size) for _ in range(input_length)]
        for _ in range(batch_size)
    ]


def validate_inputs(inputs: Mapping[str, Any]) -> None:
    teacher = inputs.get("teacher_forced_ids")
    paris = inputs.get("paris_ids")
    prefix = inputs.get("prefix_batch_ids")
    if not isinstance(teacher, list) or len(teacher) != TEACHER_BATCH_SIZE:
        raise NativeOracleError(
            f"native oracle teacher batch must contain {TEACHER_BATCH_SIZE} rows"
        )
    if any(
        not isinstance(row, list)
        or len(row) != TEACHER_PROMPT_TOKENS
        or any(isinstance(token, bool) or not isinstance(token, int) for token in row)
        for row in teacher
    ):
        raise NativeOracleError(
            "native oracle teacher rows must be integer lists with exactly "
            f"{TEACHER_PROMPT_TOKENS} tokens"
        )
    if not isinstance(paris, list) or not paris:
        raise NativeOracleError("native oracle Paris input is missing")
    if not isinstance(prefix, list) or len(prefix) < 2:
        raise NativeOracleError("native oracle prefix batch is missing")
    if any(not isinstance(row, list) or not row for row in prefix):
        raise NativeOracleError("native oracle prefix rows must be non-empty lists")
    lengths = {len(row) for row in prefix}
    if len(lengths) != 1:
        raise NativeOracleError(
            "native oracle prefix inputs must be equal-length lists"
        )


def _greedy_reference(
    model: Any,
    input_ids: list[list[int]],
    steps: int,
    *,
    reference: bool,
) -> tuple[list[list[int]], list[str]]:
    import torch

    from enginetailor.models.qwen35.model_moe import Qwen35State

    prompt = torch.tensor(input_ids, dtype=torch.long, device=model.device)
    state = Qwen35State(prompt.shape[0], prompt.shape[1] + steps, model.device)
    if reference:
        logits = model.forward(prompt, state, reference=True)
    else:
        logits = None
        for position in range(prompt.shape[1]):
            logits = model.forward(
                prompt[:, position : position + 1],
                state,
                reference=False,
            )
        if logits is None:
            raise NativeOracleError("native candidate prompt is empty")
    rows: list[list[int]] = [[] for _ in input_ids]
    for _ in range(steps):
        token = logits[:, -1].argmax(-1)
        for row, value in zip(rows, token.tolist()):
            row.append(int(value))
        logits = model.forward(token[:, None], state, reference=reference)
    tokenizer = _tokenizer()
    texts = [tokenizer.decode(row) for row in rows]
    del state, logits, prompt, token
    return rows, texts


def _tokenizer() -> Any:
    from tokenizers import Tokenizer

    return Tokenizer.from_file(
        str(Path(os.environ["ENGINETAILOR_MODEL_DIR"]) / "tokenizer.json")
    )


def native_observation(
    inputs: Mapping[str, Any], *, reference: bool = True
) -> dict[str, Any]:
    """Load the protected native model once and produce semantic observations."""
    import torch

    from enginetailor.models.qwen35.loader_moe import load_qwen35_weights
    from enginetailor.models.qwen35.model_moe import Qwen35Moe, Qwen35State

    validate_inputs(inputs)
    config, weights = load_qwen35_weights(device="cuda")
    model = Qwen35Moe(config, weights, "cuda")
    teacher_ids = [list(row) for row in inputs["teacher_forced_ids"]]
    teacher = torch.tensor(teacher_ids, dtype=torch.long, device="cuda")
    state = Qwen35State(
        len(teacher_ids),
        len(teacher_ids[0]) + TEACHER_GENERATION_STEPS,
        "cuda",
    )
    with torch.inference_mode():
        if reference:
            logits = model.forward(
                teacher,
                state,
                reference=True,
            )
        else:
            logits = model.forward(teacher, state, reference=False)
        generated_ids = []
        generated_logprobs = []
        for _ in range(TEACHER_GENERATION_STEPS):
            values, token_ids = torch.log_softmax(logits[:, -1].float(), dim=-1).max(-1)
            generated_ids.append(token_ids)
            generated_logprobs.append(values)
            logits = model.forward(
                token_ids[:, None],
                state,
                reference=reference,
            )
        token_ids = torch.stack(generated_ids, dim=1)
        values = torch.stack(generated_logprobs, dim=1)
        teacher_observation = {
            "batch_size": len(teacher_ids),
            "prompt_tokens": len(teacher_ids[0]),
            "teacher_steps": TEACHER_GENERATION_STEPS,
            "top1_ids": [int(value) for value in token_ids.flatten().tolist()],
            "top1_logprobs": [float(value) for value in values.flatten().tolist()],
        }
        paris_rows, paris_texts = _greedy_reference(
            model,
            [list(inputs["paris_ids"])],
            int(inputs["paris_max_new_tokens"]),
            reference=reference,
        )
        prefix_inputs = [list(row) for row in inputs["prefix_batch_ids"]]
        # The native path is the independent semantic oracle, not the serving
        # scheduler authority.  Its grouped-MoE batch path can legitimately
        # choose a different token at a near-tied logit than B=1.  Freeze the
        # canonical per-request semantics here; the protected SGLang parity
        # arm and candidate each prove their own batch/prefix invariance.
        native_batch_rows, _ = _greedy_reference(
            model,
            prefix_inputs,
            int(inputs["prefix_max_new_tokens"]),
            reference=reference,
        )
        sequential_rows = [
            _greedy_reference(
                model,
                [row],
                int(inputs["prefix_max_new_tokens"]),
                reference=reference,
            )[0][0]
            for row in prefix_inputs
        ]
    if "paris" not in paris_texts[0].lower():
        raise NativeOracleError(
            f"native semantic oracle did not answer Paris: {paris_texts[0]!r}"
        )
    observation = {
        "teacher_forced": teacher_observation,
        "paris": {"output_ids": paris_rows[0], "text": paris_texts[0]},
        "prefix_batch": {
            "batch_output_ids": [list(row) for row in sequential_rows],
            "sequential_output_ids": sequential_rows,
            "oracle_mode": "canonical_sequential_requests",
            "native_batch_diagnostic_output_ids": native_batch_rows,
            "native_batch_matches_sequential": native_batch_rows == sequential_rows,
        },
    }
    del state, logits, values, token_ids, teacher, model, weights
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return observation


def _worker(input_path: Path, output_path: Path, *, reference: bool) -> int:
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise NativeOracleError("native worker input must be an object")
    observation = native_observation(raw, reference=reference)
    output_path.write_text(
        json.dumps(observation, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-reference-worker", action="store_true")
    parser.add_argument("--native-candidate-worker", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if (
        args.native_reference_worker == args.native_candidate_worker
        or args.input is None
        or args.output is None
    ):
        parser.error("select exactly one internal native worker mode")
    return _worker(
        args.input,
        args.output,
        reference=args.native_reference_worker,
    )


if __name__ == "__main__":
    raise SystemExit(main())
