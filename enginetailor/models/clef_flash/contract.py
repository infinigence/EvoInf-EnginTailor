"""Fixed request and raw probability contract for the Clef experiment."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

MODEL = "mlx-community/clef-flash-4bit"
REVISION = "b5adbe2c3a95200d4bf04a0727c8ec457157d5e1"
PRECISION = "mlx_affine_q4_g64"
MAX_INPUT = 4096
MAX_IMAGES = 4   # Decision Index Vision rows carry one to four images
REFERENCE_SHA256 = "852223c944819a32fad5cf798d9d1dff30419820eaf5ad1f10cb9698afec97d5"
DEFAULT_SNAPSHOT = os.environ.get("ENGINETAILOR_MODEL_DIR")


def snapshot_path(snapshot=None):
    selected = snapshot or os.environ.get("ENGINETAILOR_MODEL_DIR")
    if not selected:
        raise ValueError("an explicit local snapshot is required (--snapshot or ENGINETAILOR_MODEL_DIR)")
    return Path(selected).expanduser().resolve(strict=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(text):
    return json.loads(text, object_pairs_hook=unique_object,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"invalid JSON constant: {value}")))


def validate_images(images):
    """`images`: 1..MAX_IMAGES entries, each an absolute local file path, a `data:image/...;base64,` URL,
    or (in-process callers) a PIL image. Relative paths are refused: they would depend on the working
    directory. Pixels are not resized here; image tokens count against MAX_INPUT and an over-limit
    request is refused, never truncated."""
    if not isinstance(images, list) or not 1 <= len(images) <= MAX_IMAGES:
        raise ValueError(f"images must be a list of 1 to {MAX_IMAGES} images")
    for image in images:
        if type(image).__module__.split(".")[0] == "PIL":
            continue
        if not isinstance(image, str) or not image:
            raise ValueError("an image must be an absolute file path, a data:image URL or a PIL image")
        if image.startswith("data:"):
            if not image.startswith("data:image/") or ";base64," not in image:
                raise ValueError("image data URLs must be data:image/<type>;base64,<data>")
        elif not os.path.isabs(image):
            raise ValueError("image file paths must be absolute")


def validate_record(record):
    if not isinstance(record, dict) or set(record) - {"state", "questions", "model", "images"}:
        raise ValueError("requests accept only state, questions, optional model and optional images")
    if "state" not in record or not isinstance(record.get("questions"), dict) or not record["questions"]:
        raise ValueError("state and at least one question are required")
    if "model" in record and not isinstance(record["model"], str):
        raise ValueError("model must be a string")
    if "images" in record:
        validate_images(record["images"])
    for qid, question in record["questions"].items():
        if not isinstance(qid, str) or not qid or not isinstance(question, dict):
            raise ValueError("question IDs must be nonempty strings and questions must be objects")
        if set(question) - {"type", "instructions", "criteria"}:
            raise ValueError(f"unsupported question fields: {qid}")
        kind = question.get("type")
        criteria = question.get("criteria")
        if kind == "noul":
            if criteria is not None and (not isinstance(criteria, dict) or set(criteria) - {"true", "false"}):
                raise ValueError(f"invalid noul criteria: {qid}")
        elif kind == "choice":
            if not isinstance(criteria, dict) or not criteria or any(not isinstance(k, str) or not k for k in criteria):
                raise ValueError(f"choice requires nonempty string option IDs: {qid}")
        elif kind == "score":
            if not isinstance(criteria, list) or not criteria:
                raise ValueError(f"score requires a nonempty criteria list: {qid}")
        else:
            raise ValueError(f"unsupported question type: {qid}")
    return record


def option_ids(question):
    if question["type"] == "noul":
        return ["true", "false"]
    if question["type"] == "choice":
        return sorted(question["criteria"])
    return [str(i) for i in range(len(question["criteria"]))]


def validate_probabilities(record, probabilities):
    validate_record(record)
    if not isinstance(probabilities, dict) or set(probabilities) != set(record["questions"]):
        raise ValueError("probability question IDs differ from the request")
    for qid, question in record["questions"].items():
        values = probabilities[qid]
        if not isinstance(values, dict) or set(values) != set(option_ids(question)):
            raise ValueError(f"probability option IDs differ: {qid}")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
            raise ValueError(f"invalid probability: {qid}")
        if abs(sum(values.values()) - 1) > 1e-5:
            raise ValueError(f"probabilities do not sum to one: {qid}")
    return probabilities
