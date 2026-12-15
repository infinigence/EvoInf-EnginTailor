"""Pinned contract for Inkling-2-Mini on the external oMLX runtime.

This lane is an **external runtime integration**: the model executes inside
oMLX 0.8.2 and EngineTailor never reimplements its kernels.  The lane therefore
ships no ``model*.py`` and no ``MODEL_SPECS`` entry, exactly like the ``mlx``
and ``llamacpp`` lanes.

Every number in this module is a measured or published identity, not a tuning
knob.  Changing one is an owner decision, because the diff is the review.

Sources for the constants:

* checkpoint identities -- ``sha256`` of the Hugging Face LFS object for every
  multi-gigabyte file, cross-checked against a local full-file hash;
* architecture assertions -- ``config.json`` of the pinned revisions, read
  through ``text_config`` (the published config nests the text stack);
* prompt suite -- ``testdata/inkling2-prompts.json``, prose cut from this
  repository's own documentation and pinned by content hash, with the
  prompt-token count the served tokenizer reported for each window.

The lane needs nothing but the standard library: it speaks HTTP to the server.
There is no import of ``mlx``, ``mlx_lm`` or ``mlx_vlm`` anywhere in the lane,
so importing the package can never load a multi-gigabyte runtime.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------

DEFAULT_MODEL_DIR = "~/ApxInf-Model"
DEFAULT_PORT = 8123
DEFAULT_HOST = "127.0.0.1"
REQUEST_TIMEOUT_SECONDS = 1800.0

# The serving command is part of the contract, not an operator's convenience.
# ``--no-cache`` is load-bearing: the suite is run five times over the same three
# prompts, and with prefix reuse enabled the second run onward would prefila a
# cached prefix and report a different window than the first.  Every request must
# start cold, which is what the ``cached_tokens == 0`` check in the gate and the
# bench enforces.
SERVER_BINARY = "/Applications/oMLX.app/Contents/MacOS/omlx-cli"
SERVER_DISABLE_CACHE = True


def server_argv(
    runtime: "Runtime",
    *,
    binary: str = SERVER_BINARY,
    headless: bool = True,
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """The pinned launch command for the oMLX server this lane measures.

    Callers that start the server themselves should pass ``SERVER_HEADLESS`` and
    ``SERVER_DISABLE_CACHE`` straight through: the cache flag is what keeps the
    five repeat blocks comparable.
    """
    argv = [
        binary,
        "serve",
        "--model-dir",
        str(runtime.model_dir),
        "--host",
        runtime.host,
        "--port",
        str(runtime.port),
    ]
    if headless:
        argv.append("--headless")
    if SERVER_DISABLE_CACHE:
        argv.append("--no-cache")
    key = (os.environ if environ is None else environ).get(API_KEY_ENV, "")
    if key:
        argv.extend(["--api-key", key])
    return argv


SERVER_HEADLESS = True


# --------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------

# The three measured arms.  They are deliberately not "one checkpoint at three
# bit widths": see REVIEW in the campaign intake.
ARMS = ("original", "oq4e", "oq4e-mtp-off")


@dataclass(frozen=True)
class Checkpoint:
    """One pinned serving directory, identified by content, not by path."""

    arm: str
    directory: str
    repository: str
    revision: str
    config_sha256: str
    index_sha256: str
    chat_template_sha256: str
    tokenizer_sha256: str
    shards: tuple[tuple[str, int, str], ...]
    draft_name: str
    draft_size: int
    draft_sha256: str

    @property
    def model_id(self) -> str:
        """oMLX discovers models by subdirectory name; that name is the id."""
        return self.directory


_ORIGINAL = Checkpoint(
    arm="original",
    directory="Inkling-2-Mini",
    repository="thinkingmachines/Inkling-2-Mini",
    revision="b85c3cfa615fc413cc9af3379f491b963f3b586a",
    config_sha256="a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
    index_sha256="c1631065b7b00787993522dddc66a68b3abee869192977fb3dcb796e63bc5838",
    chat_template_sha256="53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    tokenizer_sha256="7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    shards=(
        (
            "model-00001-of-00001.safetensors",
            19526019168,
            "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1",
        ),
    ),
    draft_name="mtp.safetensors",
    draft_size=635801416,
    draft_sha256="7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2",
)

_OQ4E = Checkpoint(
    arm="oq4e",
    directory="Inkling-2-Mini-oQ4e-mtp",
    repository="mlx-community/Inkling-2-Mini-oQ4e-mtp",
    revision="3eea042751cd296b7266628a8342c1749242e1fe",
    config_sha256="748bb4b83536f53a6088efa7c227a0ff33a0177214b306d46e6659d0ffa058a4",
    index_sha256="b4004624596ed521094a7b2c054e12687d91a85082d5cb73e8b4935b96488e7d",
    chat_template_sha256="53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    tokenizer_sha256="7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    shards=(
        (
            "model-00001-of-00004.safetensors",
            5077690550,
            "373cb3fc7ac7062b26c5e0b7076ababf0a1e30e645559a5459bb02bc04a9c52d",
        ),
        (
            "model-00002-of-00004.safetensors",
            5063799732,
            "707f7027e43c4c8fd44acc14a8809acbacea8096c13599461ab2df95367ed9fb",
        ),
        (
            "model-00003-of-00004.safetensors",
            5256611079,
            "913fd1e825cc296957c77ae05e0fac846ce8359dd343a36cd4bd069f87c748dc",
        ),
        (
            "model-00004-of-00004.safetensors",
            813590578,
            "fefe61b2e58b41aabc44e1113c8d903aac0fb2472322eaba0bba78fc75de1ada",
        ),
    ),
    draft_name="mtp.safetensors",
    draft_size=635801416,
    draft_sha256="7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2",
)

CHECKPOINTS = {"original": _ORIGINAL, "oq4e": _OQ4E}

# The third arm shares the oQ4e weights and disables the draft.  It is a run
# configuration, not a different checkpoint, so it has no separate pins.
MTP_OFF_ARM = "oq4e-mtp-off"

# The oQ build's draft is the publisher's draft byte for byte -- an asserted
# equality, not an assumption about the packaging.
assert _ORIGINAL.draft_sha256 == _OQ4E.draft_sha256
assert _ORIGINAL.tokenizer_sha256 == _OQ4E.tokenizer_sha256
assert _ORIGINAL.chat_template_sha256 == _OQ4E.chat_template_sha256


# --------------------------------------------------------------------------
# Architecture assertions
# --------------------------------------------------------------------------

# Dotted paths into ``config.json``.  Both pinned revisions must satisfy every
# one of them, so a wrong revision cannot be served under this contract.
ARCHITECTURE_ASSERTIONS: tuple[tuple[str, object], ...] = (
    ("architectures", ["Inkling2LoopForConditionalGeneration"]),
    ("model_type", "inkling2_loop"),
    ("eos_token_id", 200006),
    ("text_config.model_type", "inkling2_loop_text"),
    ("text_config.num_hidden_layers", 24),
    ("text_config.hidden_size", 2304),
    ("text_config.num_attention_heads", 24),
    ("text_config.num_key_value_heads", 8),
    ("text_config.head_dim", 128),
    ("text_config.n_routed_experts", 128),
    ("text_config.num_experts_per_tok", 8),
    ("text_config.n_shared_experts", 0),
    ("text_config.model_max_length", 1048576),
    ("text_config.vocab_size", 201024),
    ("text_config.sliding_window_size", 1024),
    ("text_config.sconv_kernel_size", 4),
    ("text_config.n_layers_per_attn_res_block", 6),
    ("text_config.loop_config.core_start", 6),
    ("text_config.loop_config.core_end", 18),
    ("text_config.loop_config.num_passes", 3),
    ("text_config.loop_config.gate_rank", 64),
    ("text_config.loop_config.is_varloop", False),
    ("text_config.final_logit_softcapping", 30.0),
    ("text_config.route_scale", 8.0),
    ("mtp_config.num_hidden_layers", 3),
    ("mtp_config.hidden_size", 2304),
    ("mtp_config.intermediate_size", 9216),
    ("mtp_config.block_size", 8),
    ("mtp_config.markov_rank", 256),
    ("mtp_config.markov_head_type", "rnn_hidden"),
    ("vision_config.model_type", "inkling2_vision"),
    ("vision_config.num_hidden_layers", 23),
)

# Layers the loop config marks as sliding-window ("local") in both revisions.
LOCAL_LAYER_IDS = (
    0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
)

# Where the DSpark draft reads target features from.  The engine numbers these
# capture slots by *layer visit*, not by layer: slot ``i`` is the hidden state
# entering visit ``i``, and slot ``num_visits`` -- one past the last visit -- is
# the final-norm output (omlx, ``patches/inkling2/model.py``,
# ``Inkling2TextModel.__call__``).  So the deepest slot is the visit count
# itself, which is the fact that ties these ids to ``loop_config``.
MTP_TARGET_LAYER_IDS = (5, 23, 41, 48)


def layer_applications(num_hidden_layers: int, loop: Mapping[str, object]) -> int:
    """Return how many times a layer body runs per token.

    A looped core of ``core_end - core_start`` layers is applied ``num_passes``
    times instead of once, so the applications are the plain layer count plus
    the extra passes of the core.
    """
    core = int(loop["core_end"]) - int(loop["core_start"])
    passes = int(loop["num_passes"])
    return int(num_hidden_layers) + core * (passes - 1)


# --------------------------------------------------------------------------
# Frozen workload
# --------------------------------------------------------------------------

# The prompt suite is a content-pinned artifact of its own, exactly as the
# oracle is.  ``testdata/inkling2-prompts.json`` holds three disjoint windows of
# this repository's own prose, each with the character span it was cut from and
# the prompt-token count the served tokenizer reported for it.  The windows are
# disjoint so no prompt is a prefix of another and a server-side prefix cache
# cannot make one of them cheaper than it looks.
#
# It is frozen rather than sliced out of EXPERIENCE.md at run time for two
# reasons.  A live slice has no end: ``text[offset:]`` is the rest of the file,
# 141 728 tokens where the workload declares 1 024, so the declared count could
# never hold.  And EXPERIENCE.md is the orchestrator's log, rewritten after
# every verified win, so pinning it would make this gate fail on commits that
# have nothing to do with this lane.
PROMPTS_FILENAME = "inkling2-prompts.json"
PROMPTS_SCHEMA = "enginetailor.inkling2-prompts.v1"
# Filled in by the authoring run.  While it is empty the lane fails closed: an
# unpinned suite is one nobody reviewed.
PROMPTS_SHA256 = "8755eae157ca6db3b2e8281f7679c497ef6fd490f8207790a26dec9bfac8a3e2"

MAX_TOKENS = 128
TEMPERATURE = 0.0
TOP_P = 1.0
SEED = 1234
# The model's own stop token does not end generation: every arm must produce
# exactly MAX_TOKENS tokens or the decode comparison is measuring less work in
# one arm than in another.
IGNORE_EOS = True

# The thinking channel is closed by a zero budget and by nothing else.  Measured
# on this host 2026-11-22 with a 16-token cap: `enable_thinking: false`,
# `chat_template_kwargs: {"enable_thinking": false}` and `reasoning_effort: 0.1`
# each still produced 14 reasoning tokens and an empty `content`; only
# `thinking_budget: 0` produced none.  The workload has to fix the channel,
# because otherwise the split between reasoning and content tokens can move
# between arms and the decode measurement stops comparing like with like.
THINKING_BUDGET = 0

# The oracle comparison is positional, so it needs one log-probability entry per
# generated token.  oMLX returns them, and they cover every position including
# the channel markers, which is what makes the comparison sensitive to the
# reasoning/content split as well as to the token choice.
LOGPROBS = True

# Fixed envelope.  The server applies the checkpoint's own chat template, which
# is pinned by hash above; the lane only fixes the messages.
SYSTEM_MESSAGE = (
    "You are a careful technical writer. Continue the user's material in the "
    "same register and do not summarise it."
)
USER_INSTRUCTION = "Continue the following passage. Do not add commentary.\n\n"


# --------------------------------------------------------------------------
# Oracle
# --------------------------------------------------------------------------

# The oracle must not validate itself: ``testdata/inkling2-oracle.json`` is
# produced by an implementation of this architecture that is independent of
# oMLX (the published ``Inkling2LoopForConditionalGeneration`` reference), and
# its content address lives here as a code constant so that filling it in is an
# owner-reviewed diff.  While it is empty the gate fails closed.
ORACLE_FILENAME = "inkling2-oracle.json"
ORACLE_SHA256 = "ccf24dd57682f4b35ca458cfaa4918bb621c96081b221c3dc5b23d691bf58a16"

# The anchor arm is *defined* as the draft-enabled build, so the gate verifies
# the server's own report of the draft state instead of trusting an arm label.
# oMLX exposes several speculative settings; at least one of these must be
# reported for the anchor model.  If none is, the draft for this architecture
# is governed by something else and this tuple is where that is recorded.
ANCHOR_DRAFT_KEYS = ("mtp_enabled", "dflash_enabled", "vlm_mtp_enabled")
ANCHOR_DRAFT_ENABLED = True

# Acceptance thresholds.  Top-1 agreement is measured per generated position.
TOP1_FLOOR = 98.0
CONTROL_CEILING = 50.0
# A control that corrupts this fraction of positions must be convicted.
CONTROL_CORRUPTION_FRACTION = 0.5


# --------------------------------------------------------------------------
# Environment resolution
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Runtime:
    model_dir: Path
    host: str
    port: int
    timeout: float

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def checkpoint_dir(self, arm: str) -> Path:
        return self.model_dir / checkpoint_for(arm).directory


def checkpoint_for(arm: str) -> Checkpoint:
    """Resolve an arm name to its serving directory identity."""
    if arm == MTP_OFF_ARM:
        return _OQ4E
    try:
        return CHECKPOINTS[arm]
    except KeyError as exc:
        raise ValueError(f"unknown arm {arm!r}; expected one of {list(ARMS)}") from exc


# oMLX stores an API key in "~/.omlx/settings.json" only when one was set through
# the admin UI; a key passed on the command line is deliberately *not* persisted
# there (measured 2026-11-22: `serve --api-key X` leaves `auth.api_key` null).
# The lane therefore takes its credential from the environment and requires the
# server to have been started with the same value.  The admin surface accepts the
# main key as a Bearer token and nothing else, and the lane needs exactly one
# admin read to verify an arm's draft state.  The key is read, sent, and never
# logged, printed, or written into evidence.
OMLX_SETTINGS_FILE = "~/.omlx/settings.json"
API_KEY_ENV = "ENGINETAILOR_INKLING2_API_KEY"


def read_omlx_api_key(environ: Mapping[str, str] | None = None) -> str:
    """Resolve the credential for the local oMLX server.

    The environment is the only source, because it is the only one that is
    guaranteed to match how the server was started.
    """
    env = os.environ if environ is None else environ
    key = env.get(API_KEY_ENV, "")
    if key:
        return key
    raise RuntimeError(
        f"{API_KEY_ENV} is unset. Start the server with the same value:\n"
        f"  {SERVER_BINARY} serve --model-dir <dir> --host {DEFAULT_HOST} "
        f"--port {DEFAULT_PORT} --headless --no-cache --api-key \"${API_KEY_ENV}\"\n"
        "The lane reads the server's own per-model settings through the admin "
        "surface, which requires that key; without it an arm's draft state cannot "
        "be verified and the gate must not pass."
    )


def runtime_from_env(environ: Mapping[str, str] | None = None) -> Runtime:
    env = os.environ if environ is None else environ
    raw_dir = env.get("ENGINETAILOR_INKLING2_MODEL_DIR", DEFAULT_MODEL_DIR)
    if not raw_dir:
        raise ValueError("ENGINETAILOR_INKLING2_MODEL_DIR must not be empty")
    model_dir = Path(raw_dir).expanduser()
    if not model_dir.is_absolute():
        raise ValueError("ENGINETAILOR_INKLING2_MODEL_DIR must be an absolute path")
    model_dir = model_dir.resolve()
    raw_port = env.get("ENGINETAILOR_INKLING2_PORT", str(DEFAULT_PORT))
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise ValueError("ENGINETAILOR_INKLING2_PORT must be an integer") from exc
    if not 1 <= port <= 65535:
        raise ValueError("ENGINETAILOR_INKLING2_PORT must be in [1, 65535]")
    return Runtime(
        model_dir=model_dir,
        host=env.get("ENGINETAILOR_INKLING2_HOST", DEFAULT_HOST),
        port=port,
        timeout=float(
            env.get("ENGINETAILOR_INKLING2_TIMEOUT", str(REQUEST_TIMEOUT_SECONDS))
        ),
    )


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------


def sha256_file(path: Path, *, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _large_file(
    path: Path, size: int, digest: str, label: str, *, content: bool
) -> str | None:
    """Verify a multi-gigabyte tensor file; return the digest actually measured.

    ``content=False`` degrades to a size check and returns ``None``, which is
    how the evidence says so.  That mode is explicitly weaker: an interrupted
    parallel download leaves a fully allocated file of exactly the right
    length, so only the content address rules a partial file out.
    """
    if not path.is_file():
        raise RuntimeError(f"missing pinned {label}: {path}")
    actual_size = path.stat().st_size
    if actual_size != size:
        raise RuntimeError(f"{label} size mismatch: {actual_size} != {size}")
    control = path.with_name(path.name + ".aria2")
    if control.exists():
        raise RuntimeError(f"{label} still has an aria2 control file: {control}")
    if not content:
        return None
    actual = sha256_file(path)
    if actual != digest:
        raise RuntimeError(
            f"{label} SHA-256 mismatch: {actual} != {digest} "
            "(a truncated parallel download has the right length and the wrong content)"
        )
    return actual


def config_of(directory: Path) -> dict:
    path = directory / "config.json"
    if not path.is_file():
        raise RuntimeError(f"missing config.json: {path}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"config.json is not valid JSON: {path}") from exc


def _dotted(config: Mapping[str, object], path: str) -> object:
    node: object = config
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return _MISSING
        node = node[part]
    return node


class _Missing:
    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<missing>"


_MISSING = _Missing()


def assert_architecture(config: Mapping[str, object]) -> dict[str, object]:
    """Check the frozen architecture assertions and return measured facts."""
    failures = []
    for path, expected in ARCHITECTURE_ASSERTIONS:
        actual = _dotted(config, path)
        if actual is _MISSING:
            failures.append(f"{path} is absent")
        elif actual != expected:
            failures.append(f"{path} = {actual!r}, expected {expected!r}")
    text = config.get("text_config")
    if not isinstance(text, Mapping):
        raise RuntimeError("config.json has no text_config object")
    local = tuple(text.get("local_layer_ids", ()))
    if local != LOCAL_LAYER_IDS:
        failures.append(
            f"text_config.local_layer_ids = {local!r}, expected {LOCAL_LAYER_IDS!r}"
        )
    mtp = config.get("mtp_config")
    if not isinstance(mtp, Mapping):
        raise RuntimeError("config.json has no mtp_config object")
    targets = tuple(mtp.get("target_layer_ids", ()))
    if targets != MTP_TARGET_LAYER_IDS:
        failures.append(
            f"mtp_config.target_layer_ids = {targets!r}, expected {MTP_TARGET_LAYER_IDS!r}"
        )
    loop = text.get("loop_config")
    if not isinstance(loop, Mapping):
        raise RuntimeError("text_config has no loop_config object")
    applications = layer_applications(int(text["num_hidden_layers"]), loop)
    if targets:
        deepest = max(targets)
        # The deepest slot is the final-norm output, so it equals the visit
        # count.  This is the assertion that binds the draft to loop_config:
        # change the passes and the draft's own tap points stop lining up.
        if deepest != applications:
            failures.append(
                f"the draft's deepest capture slot is {deepest}, but loop_config "
                f"gives {applications} layer visits, so the final-norm slot is "
                f"{applications}"
            )
        elif list(targets) != sorted(set(targets)) or deepest < 0:
            failures.append(
                f"the draft's capture slots {targets!r} must be unique, "
                "increasing and non-negative"
            )
    if failures:
        raise RuntimeError("architecture assertions failed: " + "; ".join(failures))
    return {
        "layer_applications": applications,
        "draft_capture_slots": list(targets),
        "local_layers": len(local),
        "full_attention_layers": int(text["num_hidden_layers"]) - len(local),
    }


def verify_checkpoint(
    arm: str,
    runtime: Runtime,
    *,
    content: bool = True,
) -> dict[str, object]:
    """Verify one arm's serving directory byte for byte.

    Returns the digest it measured for every pinned file, so the claim in the
    evidence can be checked against the checkpoint's published content address
    instead of being taken on the strength of a boolean.
    """
    checkpoint = checkpoint_for(arm)
    directory = runtime.checkpoint_dir(arm)
    if not directory.is_dir():
        raise RuntimeError(f"arm {arm!r} has no serving directory: {directory}")
    files: list[dict[str, object]] = []
    for name, digest in (
        ("config.json", checkpoint.config_sha256),
        ("model.safetensors.index.json", checkpoint.index_sha256),
        ("chat_template.jinja", checkpoint.chat_template_sha256),
        ("tokenizer.json", checkpoint.tokenizer_sha256),
    ):
        files.append(
            {
                "name": name,
                "sha256": _small_file_at_least(
                    directory / name, digest, f"{arm} {name}"
                ),
            }
        )
    for name, size, digest in checkpoint.shards:
        files.append(
            {
                "name": name,
                "bytes": size,
                "sha256": _large_file(
                    directory / name, size, digest, f"{arm} {name}", content=content
                ),
            }
        )
    files.append(
        {
            "name": checkpoint.draft_name,
            "bytes": checkpoint.draft_size,
            "sha256": _large_file(
                directory / checkpoint.draft_name,
                checkpoint.draft_size,
                checkpoint.draft_sha256,
                f"{arm} {checkpoint.draft_name}",
                content=content,
            ),
        }
    )
    config = config_of(directory)
    facts = assert_architecture(config)
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    declared = index.get("metadata", {}).get("total_size")
    tensors = sorted(set(index["weight_map"].values()))
    expected_shards = sorted(name for name, _, _ in checkpoint.shards)
    if tensors != expected_shards:
        raise RuntimeError(
            f"{arm} index names {tensors}, contract pins {expected_shards}"
        )
    return {
        "arm": arm,
        "model_id": checkpoint.model_id,
        "repository": checkpoint.repository,
        "revision": checkpoint.revision,
        "directory": str(directory),
        "content_verified": content,
        "files": files,
        "shards": len(checkpoint.shards),
        "tensor_bytes": sum(size for _, size, _ in checkpoint.shards),
        "index_total_size": declared,
        "draft_bytes": checkpoint.draft_size,
        **facts,
    }


def _small_file_at_least(path: Path, digest: str, label: str) -> str:
    """Verify a small file by content address alone; return the digest."""
    if not path.is_file():
        raise RuntimeError(f"missing pinned {label}: {path}")
    actual = sha256_file(path)
    if actual != digest:
        raise RuntimeError(f"{label} SHA-256 mismatch: {actual} != {digest}")
    return actual


# --------------------------------------------------------------------------
# Prompt suite
# --------------------------------------------------------------------------


def prompts_path() -> Path:
    return Path(__file__).resolve().with_name("testdata") / PROMPTS_FILENAME


def load_prompts() -> dict:
    """Load and verify the frozen prompt suite."""
    if not PROMPTS_SHA256:
        raise RuntimeError(
            "the frozen prompt suite is unpinned (PROMPTS_SHA256 in "
            f"enginetailor/models/inkling2/contracts.py); author "
            f"testdata/{PROMPTS_FILENAME} and record its content address"
        )
    path = prompts_path()
    if not path.is_file():
        raise RuntimeError(f"frozen prompt suite is missing: {path}")
    actual = sha256_file(path)
    if actual != PROMPTS_SHA256:
        raise RuntimeError(
            f"frozen prompt suite SHA-256 mismatch: {actual} != {PROMPTS_SHA256}"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"frozen prompt suite is not valid JSON: {path}") from exc
    if payload.get("schema") != PROMPTS_SCHEMA:
        raise RuntimeError(
            f"frozen prompt suite schema {payload.get('schema')!r} != "
            f"{PROMPTS_SCHEMA!r}"
        )
    prompts = payload.get("prompts")
    if not isinstance(prompts, list) or len(prompts) < 2:
        raise RuntimeError("frozen prompt suite must hold at least two prompts")
    for prompt in prompts:
        if not isinstance(prompt, dict):
            raise RuntimeError("frozen prompt suite has a non-object prompt")
        tokens = prompt.get("tokens")
        text = prompt.get("text")
        if not isinstance(tokens, int) or tokens < 1 or not isinstance(text, str):
            raise RuntimeError(
                f"frozen prompt {prompt.get('id')!r} needs a positive token "
                "count and its text"
            )
    return payload


def build_prompts() -> list[dict[str, object]]:
    """Return the frozen prompts as raw text windows.

    The token count is enforced by the caller against the served tokenizer, so
    a tokenizer or chat-template change cannot silently resize the workload.
    """
    payload = load_prompts()
    return [
        {
            "id": prompt["id"],
            "source": payload["source"]["file"],
            "start_character": prompt["start_character"],
            "end_character": prompt["end_character"],
            "tokens": int(prompt["tokens"]),
            "text": prompt["text"],
        }
        for prompt in payload["prompts"]
    ]
