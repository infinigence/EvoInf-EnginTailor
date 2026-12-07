"""Pure Clef request prediction; request authority belongs to the caller."""
from __future__ import annotations

from dataclasses import asdict, replace
from .contract import MAX_INPUT, MODEL, validate_record, validate_probabilities


def open_images(images):
    """Validated `images` entries -> PIL images, decoded fully (file paths and data URLs)."""
    import base64
    import io
    from PIL import Image

    opened = []
    for image in images:
        if isinstance(image, str):
            data = base64.b64decode(image.split(";base64,", 1)[1], validate=True) if image.startswith("data:") else None
            image = Image.open(io.BytesIO(data) if data is not None else image)
            image.load()
        opened.append(image)
    return opened


def predict(model, record):
    import mlx.core as mx
    import numpy as np
    from .reference import systemone_answer

    validate_record(record)
    images = record.get("images")
    model_record = dict(record, images=open_images(images)) if images else record
    enc, logits = model.logits(model_record, max_length=MAX_INPUT, truncate=False)
    probabilities = {q.question_id: dict(zip(q.option_ids, mx.softmax(lg.astype(mx.float32)).tolist()))
                     for q, lg in zip(enc.questions, logits)}
    validate_probabilities(record, probabilities)
    result = {"status": "ok", "encoded": asdict(replace(enc, media=None)), "logits": [lg.tolist() for lg in logits],
              "probabilities": probabilities,
              "systemone": {"model": record.get("model", MODEL),
                            "answers": {qid: systemone_answer(record["questions"][qid], values) for qid, values in probabilities.items()},
                            "usage": {"input_tokens": len(enc.input_ids), "output_tokens": 0}}}
    if enc.media:   # image requests only, so text outputs stay byte-identical; the pixel arrays are not serialized
        grids = np.asarray(enc.media["image_grid_thw"]).tolist()
        result["media"] = {"images": len(images), "image_grid_thw": grids,
                           "image_tokens": sum(t * h * w for t, h, w in grids) // 4}
    return result
