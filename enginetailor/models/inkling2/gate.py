"""Trusted acceptance gate for the pinned Inkling-2-Mini / oMLX lane.

What this gate is, and what it is not
-------------------------------------

This is a **correctness gate for an external runtime**: the model runs in oMLX
and this module judges what the server produces.  It prints exactly one line
matching ``^(GATE|CONTROL) (PASS|FAIL)(?::|\\s|$)`` and nothing else that could
be mistaken for a verdict.

The gate refuses to validate itself.  The reference it compares against lives
in ``testdata/inkling2-oracle.json``, produced by an implementation of this
architecture that is independent of oMLX, and its content address is a constant
in :mod:`enginetailor.models.inkling2.contracts`.  While that constant is empty
the gate fails closed: a lane that has not been cross-checked has no business
reporting a pass.

Every prerequisite is checked in the order that makes a failure cheap:
checkpoint identity, then architecture assertions, then the prompt suite, then
the live server, then the comparison itself.

The verdict is teacher-forced (owner recalibration 2026-11-22, see
docs/CALIBRATION.md): each generated token is judged against the reference
argmax *given the candidate's own prefix*, computed by
``reference_scorer.py`` -- transformers' publisher implementation on the pinned
BF16 reference checkpoint, in a separate interpreter that imports nothing from
oMLX.  Free-running agreement with the frozen oracle is still reported, as
evidence only: one near-tie flip early in a 128-token decode moves every later
position, so it measures trajectory divergence, not per-step correctness.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

from enginetailor.models.inkling2 import contracts
from enginetailor.models.inkling2.contracts import (
    ANCHOR_DRAFT_ENABLED,
    ANCHOR_DRAFT_KEYS,
    ARMS,
    MAX_TOKENS,
    SEED,
    SYSTEM_MESSAGE,
    TEMPERATURE,
    TOP_P,
    USER_INSTRUCTION,
)
from enginetailor.models.inkling2.runner import (
    ChatResult,
    Message,
    Server,
    ServerError,
    ServerUnavailable,
    agreement,
)

TESTDATA = Path(__file__).resolve().with_name("testdata")
ORACLE_PATH = TESTDATA / contracts.ORACLE_FILENAME
ORACLE_SCHEMA = "enginetailor.inkling2-oracle.v1"

# Teacher-forced reference: the pinned checkpoint, scorer source and the
# interpreter that runs it.  The manifest's content address is the pin; the
# manifest in turn pins every checkpoint file and the scorer.
REFERENCE_PATH = TESTDATA / "inkling2-reference.json"
REFERENCE_SHA256 = "6eda1bbf0e8894bb646fc268c921d624f105a47f2b0f0d01a586fea6e13432dc"
REFERENCE_SCHEMA = "enginetailor.inkling2-reference.v1"
SCORE_SCHEMA = "enginetailor.inkling2-tf-score.v1"
REFERENCE_CHECKPOINT_ENV = "ENGINETAILOR_INKLING2_REFERENCE_CHECKPOINT"
REFERENCE_PYTHON_ENV = "ENGINETAILOR_INKLING2_REFERENCE_PYTHON"
DEFAULT_REFERENCE_CHECKPOINT = "~/ApxInf-Model/Inkling-2-Mini-bf16-oracle"
DEFAULT_REFERENCE_PYTHON = "~/Research/oracle-env/bin/python"
REFERENCE_TIMEOUT_SECONDS = 3600.0

# The one arm whose outputs the oracle judges.  The other arms are measured
# against it by the bench, never by this gate.
ANCHOR_ARM = "original"


def _dump(payload: object) -> None:
    """Emit evidence as exactly one line.

    One line, not pretty-printed: the acceptance runner counts lines that look
    like a verdict, and a multi-line dump of generated tokens is one more place
    for a token to be mistaken for one.
    """
    print(json.dumps(payload, sort_keys=True, default=str))


def _host_facts() -> dict[str, object]:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("the Inkling-2-Mini / oMLX lane requires Darwin arm64")
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


def load_oracle() -> dict:
    """Load and verify the frozen independent oracle."""
    pin = contracts.ORACLE_SHA256
    if not pin:
        raise RuntimeError(
            "the independent-oracle pin is unset in "
            "enginetailor/models/inkling2/contracts.py (ORACLE_SHA256); the gate "
            "must not pass before an implementation independent of oMLX has been "
            "cross-checked and its content address reviewed"
        )
    if not ORACLE_PATH.is_file():
        raise RuntimeError(f"frozen oracle is missing: {ORACLE_PATH}")
    actual = contracts.sha256_file(ORACLE_PATH)
    if actual != pin:
        raise RuntimeError(f"frozen oracle SHA-256 mismatch: {actual} != {pin}")
    try:
        payload = json.loads(ORACLE_PATH.read_text())
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"frozen oracle is not valid JSON: {ORACLE_PATH}") from exc
    if payload.get("schema") != ORACLE_SCHEMA:
        raise RuntimeError(
            f"frozen oracle schema {payload.get('schema')!r} != {ORACLE_SCHEMA!r}"
        )
    target = payload.get("target") or {}
    checkpoint = contracts.CHECKPOINTS[ANCHOR_ARM]
    if target.get("revision") != checkpoint.revision:
        raise RuntimeError(
            "frozen oracle was produced from revision "
            f"{target.get('revision')!r}, not the pinned {checkpoint.revision!r}"
        )
    if target.get("arm") != ANCHOR_ARM:
        raise RuntimeError(
            f"frozen oracle arm {target.get('arm')!r} != {ANCHOR_ARM!r}"
        )
    prompts = payload.get("prompts")
    expected_ids = {str(p["id"]) for p in contracts.build_prompts()}
    if not isinstance(prompts, dict) or set(prompts) != expected_ids:
        raise RuntimeError(
            "frozen oracle must contain exactly "
            f"{sorted(expected_ids)}, got "
            f"{sorted(prompts) if isinstance(prompts, dict) else prompts!r}"
        )
    for prompt_id, entry in prompts.items():
        tokens = entry.get("tokens") if isinstance(entry, dict) else None
        if not isinstance(tokens, list) or len(tokens) != MAX_TOKENS:
            raise RuntimeError(
                f"frozen oracle prompt {prompt_id} must hold exactly "
                f"{MAX_TOKENS} tokens"
            )
        if not all(isinstance(token, str) for token in tokens):
            raise RuntimeError(f"frozen oracle prompt {prompt_id} has non-string tokens")
    return payload


def load_reference() -> dict[str, object]:
    """Verify the teacher-forced reference: manifest, scorer and every checkpoint file."""
    if not REFERENCE_PATH.is_file():
        raise RuntimeError(f"reference manifest is missing: {REFERENCE_PATH}")
    actual = contracts.sha256_file(REFERENCE_PATH)
    if actual != REFERENCE_SHA256:
        raise RuntimeError(f"reference manifest SHA-256 mismatch: {actual} != {REFERENCE_SHA256}")
    manifest = json.loads(REFERENCE_PATH.read_text())
    if manifest.get("schema") != REFERENCE_SCHEMA:
        raise RuntimeError(f"reference manifest schema {manifest.get('schema')!r} != {REFERENCE_SCHEMA!r}")
    target = manifest.get("target") or {}
    if (target.get("revision") != contracts.CHECKPOINTS[ANCHOR_ARM].revision
            or target.get("arm") != ANCHOR_ARM):
        raise RuntimeError("reference manifest does not describe the pinned anchor arm")
    scorer = Path(__file__).resolve().with_name("reference_scorer.py")
    if contracts.sha256_file(scorer) != manifest["scorer"]["sha256"]:
        raise RuntimeError(f"reference scorer differs from its pinned source: {scorer}")
    checkpoint = Path(os.path.expanduser(
        os.environ.get(REFERENCE_CHECKPOINT_ENV, DEFAULT_REFERENCE_CHECKPOINT))).resolve()
    files = manifest["checkpoint"]["files"]
    present = {path.relative_to(checkpoint).as_posix() for path in checkpoint.rglob("*")
               if path.is_file() and not path.name.startswith(".")}
    if present != set(files):
        raise RuntimeError(
            f"reference checkpoint {checkpoint} holds {sorted(present ^ set(files))} "
            "outside the pinned file set")
    with ThreadPoolExecutor(max_workers=8) as pool:
        digests = dict(zip(files, pool.map(
            lambda name: contracts.sha256_file(checkpoint / name), files)))
    changed = sorted(name for name, digest in digests.items() if digest != files[name])
    if changed:
        raise RuntimeError(f"reference checkpoint files differ from the pin: {changed}")
    python = Path(os.path.expanduser(
        os.environ.get(REFERENCE_PYTHON_ENV, DEFAULT_REFERENCE_PYTHON)))
    if not python.is_file():
        raise RuntimeError(
            f"reference interpreter {python} is missing; set {REFERENCE_PYTHON_ENV}")
    return {"manifest": str(REFERENCE_PATH), "sha256": REFERENCE_SHA256,
            "checkpoint": str(checkpoint), "python": str(python), "scorer": str(scorer)}


def teacher_forced(reference: dict[str, object], items: Sequence[dict[str, object]]) -> dict:
    """Score candidate trajectories in the reference interpreter; one model load."""
    with tempfile.TemporaryDirectory(prefix="inkling2-tf-") as directory:
        request = Path(directory) / "request.json"
        result = Path(directory) / "result.json"
        request.write_text(json.dumps({"checkpoint": reference["checkpoint"],
                                       "prompts": list(items)}))
        proc = subprocess.run(
            [str(reference["python"]), "-I", "-B", str(reference["scorer"]),
             str(request), str(result)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=REFERENCE_TIMEOUT_SECONDS, check=False)
        if proc.returncode != 0 or not result.is_file():
            tail = proc.stdout.strip().splitlines()[-1:] if proc.stdout else []
            raise RuntimeError(f"reference scorer failed with exit {proc.returncode}: {tail}")
        payload = json.loads(result.read_text())
    if payload.get("schema") != SCORE_SCHEMA:
        raise RuntimeError(f"reference scorer schema {payload.get('schema')!r} != {SCORE_SCHEMA!r}")
    return payload


def _summarize(scores: dict, keys: Sequence[str]) -> dict[str, object]:
    per_prompt = []
    total = matches = 0
    for key in keys:
        entry = scores["prompts"][key]
        if entry["positions"] != MAX_TOKENS:
            raise RuntimeError(f"reference scored {entry['positions']} positions for {key}")
        per_prompt.append({"id": key, **entry})
        total += int(entry["positions"])
        matches += int(entry["matches"])
    return {"positions": total, "matches": matches,
            "top1_percent": 100.0 * matches / total, "per_prompt": per_prompt}


def build_messages(prompt_text: str) -> list[Message]:
    return [
        Message(role="system", content=SYSTEM_MESSAGE),
        Message(role="user", content=USER_INSTRUCTION + prompt_text),
    ]


def run_suite(
    server: Server, model_id: str, prompt_ids: dict[str, list[int]] | None = None
) -> list[dict[str, object]]:
    """Generate the frozen suite once and return the per-prompt records.

    ``prompt_ids`` receives the server's chat token ids per prompt, for the
    reference scorer to check its own tokenization against.
    """
    records = []
    for prompt in contracts.build_prompts():
        messages = build_messages(str(prompt["text"]))
        prompt_tokens = server.tokenize_chat(model_id, messages)
        if len(prompt_tokens) != int(prompt["tokens"]):
            raise RuntimeError(
                f"prompt {prompt['id']} tokenized to {len(prompt_tokens)}, but the "
                f"frozen workload declares {prompt['tokens']}; the served "
                "tokenizer does not match the reviewed suite"
            )
        result = server.chat(
            model_id,
            messages,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            seed=SEED,
            ignore_eos=contracts.IGNORE_EOS,
            thinking_budget=contracts.THINKING_BUDGET,
            logprobs=contracts.LOGPROBS,
        )
        records.append(_record(prompt, result))
        if prompt_ids is not None:
            prompt_ids[str(prompt["id"])] = list(prompt_tokens)
    return records


def _record(prompt: dict[str, object], result: ChatResult) -> dict[str, object]:
    if result.completion_tokens != MAX_TOKENS:
        raise RuntimeError(
            f"prompt {prompt['id']} generated {result.completion_tokens} tokens, "
            f"not the frozen {MAX_TOKENS}; EOS stopped an arm that must not stop"
        )
    if len(result.tokens) != MAX_TOKENS:
        raise RuntimeError(
            f"prompt {prompt['id']} returned {len(result.tokens)} log-probability "
            f"entries for {MAX_TOKENS} generated tokens; the per-position "
            "comparison needs one entry per token"
        )
    if result.cached_tokens:
        raise RuntimeError(
            f"prompt {prompt['id']} reused {result.cached_tokens} cached prompt "
            "tokens; the workload requires a fresh cache per request"
        )
    if contracts.THINKING_BUDGET == 0 and result.reasoning_tokens:
        raise RuntimeError(
            f"prompt {prompt['id']} produced {result.reasoning_tokens} reasoning "
            "tokens under a zero thinking budget; the request control that closes "
            "the thinking channel has changed, and a decode measurement whose "
            "channel split can move between arms is not comparable"
        )
    if not result.reasoning_text and not result.text and not result.tokens:
        raise RuntimeError(
            f"prompt {prompt['id']} produced no output in any channel"
        )
    return {
        "id": prompt["id"],
        "declared_tokens": prompt["tokens"],
        "source": prompt["source"],
        "start_character": prompt["start_character"],
        "end_character": prompt["end_character"],
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "reasoning_tokens": result.reasoning_tokens,
        "cached_tokens": result.cached_tokens,
        "finish_reason": result.finish_reason,
        "tokens": list(result.tokens),
        "logprobs": list(result.logprobs),
        "content_prefix": result.text[:200],
        "wall_seconds": result.wall_seconds,
        "server_ttft_seconds": result.server_ttft_seconds,
        "server_generation_seconds": result.server_generation_seconds,
    }


def _agreement_over_suite(
    oracle: dict, records: Sequence[dict[str, object]]
) -> dict[str, object]:
    total = 0
    matches = 0
    per_prompt = []
    for record in records:
        reference = oracle["prompts"][str(record["id"])]["tokens"]
        measured = agreement(reference, list(record["tokens"]))
        per_prompt.append({"id": record["id"], **measured})
        total += int(measured["positions"])
        matches += int(measured["matches"])
    if not total:
        raise RuntimeError("the suite produced no comparable positions")
    return {
        "positions": total,
        "matches": matches,
        "top1_percent": 100.0 * matches / total,
        "per_prompt": per_prompt,
    }


def _corrupt(tokens: Sequence[str], fraction: float) -> list[str]:
    """Replace every other token with a value no real tokenizer emits."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("corruption fraction must be strictly between 0 and 1")
    period = max(2, round(1.0 / fraction))
    return [
        "<CORRUPTED>" if index % period == 0 else token
        for index, token in enumerate(tokens)
    ]


def draft_state(server: Server, model_id: str) -> dict[str, object]:
    """Read the server's own draft/speculation settings for one model."""
    settings = server.model_settings(model_id)
    reported = {
        key: settings[key] for key in ANCHOR_DRAFT_KEYS if key in settings
    }
    if not reported:
        raise RuntimeError(
            f"the server reports none of {sorted(ANCHOR_DRAFT_KEYS)} for model "
            f"{model_id!r}; the anchor arm's draft state cannot be verified. "
            "Determine which setting governs the DSpark draft for this "
            "architecture and record it in ANCHOR_DRAFT_KEYS."
        )
    enabled = [key for key, value in reported.items() if value]
    if bool(enabled) != ANCHOR_DRAFT_ENABLED:
        raise RuntimeError(
            f"model {model_id!r} reports draft settings {reported}, which does "
            f"not match ANCHOR_DRAFT_ENABLED={ANCHOR_DRAFT_ENABLED}"
        )
    return {"reported": reported, "enabled": bool(enabled)}


def execute(negative_control: bool = False) -> int:
    started = time.monotonic()
    runtime = contracts.runtime_from_env()
    server = Server(runtime, api_key=_api_key())

    # Cheap probes first: a missing server should fail in a second, not after
    # hashing thirty-six gigabytes of weights.
    host = _host_facts()
    model_id = contracts.CHECKPOINTS[ANCHOR_ARM].model_id
    served = server.served_model_ids()
    if model_id not in served:
        raise RuntimeError(
            f"the server does not serve {model_id!r}; it serves {sorted(served)}. "
            "Start it with --model-dir pointing at the directory that holds the "
            "pinned checkpoints."
        )
    draft = draft_state(server, model_id)

    provenance = []
    for arm in sorted({a for a in ARMS if a in contracts.CHECKPOINTS}):
        provenance.append(contracts.verify_checkpoint(arm, runtime, content=True))
    suite = contracts.load_prompts()

    # The oracle pin is checked after the weights because producing the oracle
    # is the expensive, owner-reviewed step; a lane that has not done it should
    # still report everything else it verified.
    oracle = load_oracle()
    reference = load_reference()
    prompt_ids: dict[str, list[int]] = {}
    records = run_suite(server, model_id, prompt_ids)
    free_running = _agreement_over_suite(oracle, records)
    texts = {str(p["id"]): str(p["text"]) for p in contracts.build_prompts()}

    def item(record: dict[str, object], key: str, pieces: list[str]) -> dict[str, object]:
        messages = [m.to_dict() for m in build_messages(texts[str(record["id"])])]
        return {"id": key, "messages": messages,
                "server_prompt_ids": prompt_ids[str(record["id"])], "pieces": pieces}

    items = [item(r, str(r["id"]), list(r["tokens"])) for r in records]
    corrupted_keys = []
    if negative_control:
        for r in records:
            key = f"{r['id']}:corrupted"
            corrupted_keys.append(key)
            items.append(item(r, key, _corrupt(
                list(r["tokens"]), contracts.CONTROL_CORRUPTION_FRACTION)))
    scores = teacher_forced(reference, items)
    faithful = _summarize(scores, [str(r["id"]) for r in records])
    shared = {
        "anchor_arm": ANCHOR_ARM,
        "model_id": model_id,
        "base_url": runtime.base_url,
        "host": host,
        "provenance": provenance,
        "prompts": {
            "path": str(contracts.prompts_path()),
            "sha256": contracts.PROMPTS_SHA256,
            "source": suite["source"],
            "ids": [prompt["id"] for prompt in suite["prompts"]],
            "declared_tokens": {
                prompt["id"]: prompt["tokens"] for prompt in suite["prompts"]
            },
        },
        "draft": draft,
        "oracle": {"path": str(ORACLE_PATH), "sha256": contracts.ORACLE_SHA256},
        "reference": {**reference, "elapsed_seconds": scores.get("elapsed_seconds"),
                      "device": scores.get("device")},
        "scoring": "teacher-forced on the candidate trajectory",
        "free_running_vs_frozen_oracle": free_running,
    }

    if negative_control:
        control = _summarize(scores, corrupted_keys)
        _dump(
            {
                **shared,
                "mode": "negative-control",
                "faithful": faithful,
                "corrupted": control,
                "control_ceiling_percent": contracts.CONTROL_CEILING,
            }
        )
        if faithful["top1_percent"] < contracts.TOP1_FLOOR:
            print(
                "CONTROL FAIL: the faithful run already agreed only "
                f"{faithful['top1_percent']:.3f}%, so the comparison has no power "
                "to convict anything"
            )
            return 1
        if control["top1_percent"] > contracts.CONTROL_CEILING:
            print(
                f"CONTROL FAIL: corrupted outputs retained "
                f"{control['top1_percent']:.3f}% top-1 agreement, above the "
                f"{contracts.CONTROL_CEILING}% ceiling"
            )
            return 1
        print(
            f"CONTROL PASS: corrupted outputs convicted at "
            f"{control['top1_percent']:.3f}% top-1 (ceiling "
            f"{contracts.CONTROL_CEILING}%), faithful run at "
            f"{faithful['top1_percent']:.3f}%"
        )
        return 0

    _dump(
        {
            **shared,
            "mode": "faithful",
            "agreement": faithful,
            "floor_percent": contracts.TOP1_FLOOR,
            "records": records,
            "elapsed_seconds": time.monotonic() - started,
        }
    )
    if faithful["top1_percent"] < contracts.TOP1_FLOOR:
        print(
            f"GATE FAIL: teacher-forced top1={faithful['top1_percent']:.3f}% over "
            f"{faithful['positions']} positions, floor {contracts.TOP1_FLOOR}%"
        )
        return 1
    print(
        f"GATE PASS: teacher-forced top1={faithful['top1_percent']:.3f}% over "
        f"{faithful['positions']} positions, floor {contracts.TOP1_FLOOR}%, "
        f"checkpoints=VERIFIED prompts=VERIFIED draft=VERIFIED"
    )
    return 0


def _api_key() -> str:
    return contracts.read_omlx_api_key()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args(argv)
    try:
        return execute(args.negative_control)
    except (OSError, RuntimeError, ValueError, ServerError, ServerUnavailable) as exc:
        marker = "CONTROL FAIL" if args.negative_control else "GATE FAIL"
        print(f"{marker}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
