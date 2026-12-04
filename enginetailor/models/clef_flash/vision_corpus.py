"""Clef image qualification corpus: a pinned subset of the community Decision Index Vision 0.3 suite.

`vision_manifest.json` (in Git) pins every row: its id, set, licence, expected letter, image token
count, the kit's payload hash and each image's SHA-256, plus the SHA-256 of the local requests file and,
once frozen, of the stock outputs. The images, the request texts and every model output stay in the local
data root (licences forbid redistribution; EngineTailor keeps no records in Git):

    <VISION_ROOT>/requests.jsonl             one Decision Index row per line, image paths relative to VISION_ROOT
    <VISION_ROOT>/img/...                    the row images (the kit's bytes, capped at 1.6 MP)
    <VISION_ROOT>/original/outputs.jsonl     frozen stock outputs (`freeze`, then pin their SHA-256 here)

VISION_ROOT defaults to <DATA_ROOT>/targets/clef-flash9b-4bit-<chip>-vision-b1-4k
(ENGINETAILOR_CLEF_VISION_ROOT overrides it).

    python -m enginetailor.models.clef_flash.vision_corpus build --kit KIT --built BUILT   # select rows (CPU only)
    python -m enginetailor.models.clef_flash.vision_corpus check        # hashes only, no model
    python -m enginetailor.models.clef_flash.vision_corpus freeze       # stock outputs (Metal; run under orchestrate.lock_run)

`build` takes a decision-index checkout (KIT) and the root its `vision build` wrote the sets to (BUILT), refuses
any set whose rebuilt items or images differ from the kit's pins, and picks ROWS_PER_SET rows per set: rows
ordered by sha256(SEED:id) within each subtask, subtasks taken round-robin, a row kept only if Clef encodes it
(images capped to the kit's 1.6 MP) within MAX_INPUT tokens.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

from .contract import MAX_INPUT, read_json, sha256
from .protocol_contract import CHIP, DATA_ROOT

MANIFEST = Path(__file__).with_name("vision_manifest.json")
VISION_ROOT = Path(os.environ.get("ENGINETAILOR_CLEF_VISION_ROOT",
                                  DATA_ROOT / "targets" / f"clef-flash9b-4bit-{CHIP}-vision-b1-4k")).resolve()


ROWS_PER_SET, SEED = 8, "clef-vision-v1"
SETS = {   # included Decision Index Vision 0.3 sets -> the licence the kit documents (local use; nothing redistributed)
    "full_cvbench": "Apache-2.0 card; images ADE20K/COCO/Omni3D",
    "full_blink": "Apache-2.0 card",
    "full_charxiv": "CC BY-SA 4.0 questions; figures under their authors' licences",
    "full_infovqa": "original RRC terms; mirror card Apache-2.0",
    "full_cord": "CC BY 4.0",
    "full_rbench_m": "Apache-2.0 card",
}
EXCLUDED = {
    "full_realworldqa": "CC BY-ND 4.0 (no derivatives)",
    "full_winoground": "gated research-only licence agreement; Getty Images",
    "full_hateful_memes": "research-only licence that forbids redistributing derivatives; hateful content",
    "full_funsd": "non-commercial research and education only; this work is aimed at a paper and patent",
    "full_mind2web": "1.1 GB of shards for 8 rows on a 0.1-0.5 MB/s link (screenshots are third-party content)",
    "full_mmmu_pro_vision": "1.2 GB of shards for 8 rows on a 0.1-0.5 MB/s link",
}

# Images the kit resizes and re-encodes (over 4096 px) whose bytes depend on the local Pillow/zlib build, so the
# set's images digest cannot match; the set's other images are the pinned shards' bytes (checked by the owner,
# 2026-10-17: 198 of 200 CORD images) and rows using these are not selected.
REENCODED = {"full_cord": {"full/full_cord/img/validation-16.png", "full/full_cord/img/validation-38.png"}}


def manifest():
    return read_json(MANIFEST.read_text())


def stock_output_pin(pins):
    """Select only this chip's frozen original; a directory override cannot change it."""
    outputs = pins.get("stock_outputs_sha256")
    return outputs.get(CHIP) if isinstance(outputs, dict) else None


def requests(root=VISION_ROOT):
    """The pinned rows as Clef cases and labels; raises if any local byte differs from the manifest."""
    pins = manifest()
    path = Path(root) / "requests.jsonl"
    if sha256(path) != pins["requests_sha256"]:
        raise ValueError("vision corpus requests changed")
    rows = [read_json(line) for line in path.read_text().splitlines() if line.strip()]
    pinned = {row["id"]: row for row in pins["rows"]}
    if [row["id"] for row in rows] != [row["id"] for row in pins["rows"]]:
        raise ValueError("vision corpus row inventory or order differs from the manifest")
    cases, labels = [], {}
    for row in rows:
        pin = pinned[row["id"]]
        images = [str((Path(root) / rel).resolve()) for rel in row["images"]]
        if [sha256(p) for p in images] != pin["image_sha256"] or row["_evaluation"]["payload_sha256"] != pin["payload_sha256"]:
            raise ValueError(f"vision corpus image or payload changed: {row['id']}")
        if row["expected"]["answer"] != pin["expected"]:
            raise ValueError(f"vision corpus label changed: {row['id']}")
        cases.append({"id": row["id"], "suite": "vision/" + row["benchmark"],
                      "record": {"state": row["state"], "questions": row["questions"], "images": images}})
        labels[row["id"]] = {"language": "en", "category": row["benchmark"], "gold": {"answer": pin["expected"]}}
    return cases, labels


def load_vision_experiment(root=VISION_ROOT):
    """(cases, labels, original) like protocol_contract.load_experiment, for the image corpus."""
    from .review import read_rows

    cases, labels = requests(root)
    pins = manifest()
    outputs = Path(root) / "original" / "outputs.jsonl"
    expected = stock_output_pin(pins)
    if not expected:
        raise ValueError("vision corpus stock outputs are not frozen yet (run `vision_corpus freeze`, then pin them)")
    if sha256(outputs) != expected:
        raise ValueError("vision corpus stock outputs changed")
    original = read_rows(outputs)
    if [row["id"] for row in original] != [case["id"] for case in cases] or any(row.get("status") != "ok" for row in original):
        raise ValueError("vision corpus stock outputs are incomplete or errored")
    return cases, labels, original


def freeze(root=VISION_ROOT):
    """Stock outputs for every row (one process, stock loader); prints the SHA-256 to pin."""
    import mlx.core as mx
    from .contract import DEFAULT_SNAPSHOT
    from .loader import load_stock
    from .prediction import predict

    cases, _ = requests(root)
    tokens = {row["id"]: row["input_tokens"] for row in manifest()["rows"]}
    out = Path(root) / "original" / "outputs.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    model, identity = load_stock(DEFAULT_SNAPSHOT)
    with out.open("x") as stream:
        for case in cases:
            row = predict(model, case["record"])
            mx.synchronize()
            if len(row["encoded"]["input_ids"]) != tokens[case["id"]]:   # the CPU-only `build` count must be the model's
                raise ValueError(f"{case['id']}: {len(row['encoded']['input_ids'])} input tokens, manifest {tokens[case['id']]}")
            row["id"] = case["id"]
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    (out.parent / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(json.dumps({"rows": len(cases), "chip": CHIP, "stock_outputs_sha256": sha256(out)}))


def build(kit, built, root=VISION_ROOT):
    """Select the rows from verified kit sets, write <root>/requests.jsonl + img/, and pin them in the manifest."""
    import mlx.core as mx
    import PIL
    from mlx_vlm.utils import get_model_and_args, load_config, load_processor
    from PIL import Image
    from .contract import DEFAULT_SNAPSHOT
    from .reference import ContextTooLong, encode_record

    sys.path.insert(0, str(Path(kit).resolve()))
    from decision_index.vision import images as kit_images, rows as kit_rows, spec

    mx.set_default_device(mx.cpu)   # pixel preprocessing only; no Metal work
    built, root = Path(built).resolve(), Path(root).resolve()
    verified = kit_rows.verify(built)["sets"]
    if bad := [name for name in SETS if not (verified[name].get("n") and verified[name].get("items_sha256")
                                             and (verified[name].get("images_sha256") or name in REENCODED))]:
        raise ValueError(f"kit sets missing or not matching their pins: {bad}")
    if (root / "requests.jsonl").exists():
        raise ValueError(f"{root} already holds a corpus")
    snapshot = Path(DEFAULT_SNAPSHOT)
    get_model_and_args(load_config(snapshot))   # the model module installs mlx-vlm's torch-free processor
    processor = load_processor(snapshot, True)
    out, pins, sets = [], [], {}
    for name in [s for s in spec.SETS if s in SETS]:
        groups = {}
        for item in kit_rows.select(name, kit_rows.load_items(built, name)):
            if not REENCODED.get(name, set()) & set(item["images"]):
                groups.setdefault(item["subtask"], []).append(item)
        queues = [sorted(group, key=lambda it: hashlib.sha256(f"{SEED}:{it['id']}".encode()).hexdigest())
                  for _, group in sorted(groups.items())]
        picked, over = [], 0
        while len(picked) < ROWS_PER_SET and any(queues):
            for queue in queues:
                if not queue or len(picked) == ROWS_PER_SET:
                    continue
                row = kit_rows.to_row(built, queue.pop(0))
                data = [kit_images.capped(rel, built) for rel in row["images"]]
                record = {"state": row["state"], "questions": row["questions"],
                          "images": [Image.open(io.BytesIO(raw)) for raw in data]}
                try:
                    enc = encode_record(processor.tokenizer, record, max_length=MAX_INPUT, processor=processor, truncate=False)
                except ContextTooLong:
                    over += 1
                    continue
                grids = [[int(v) for v in grid] for grid in enc.media["image_grid_thw"].tolist()]
                picked.append((row, data, len(enc.input_ids), sum(t * h * w for t, h, w in grids) // 4))
        for row, data, input_tokens, image_tokens in picked:
            paths = []
            for rel, raw in zip(row["images"], data):
                with Image.open(io.BytesIO(raw)) as im:
                    ext = {"PNG": "png", "JPEG": "jpg"}.get(im.format, Path(rel).suffix[1:])
                path = root / "img" / name / f"{Path(rel).stem}.{ext}"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
                paths.append(path)
            out.append(dict(row, images=[str(p.relative_to(root)) for p in paths]))
            pins.append({"id": row["id"], "set": name, "benchmark": row["benchmark"], "subtask": row["subtask"],
                         "expected": row["expected"]["answer"], "payload_sha256": row["_evaluation"]["payload_sha256"],
                         "image_sha256": [sha256(p) for p in paths], "input_tokens": input_tokens, "image_tokens": image_tokens})
        sets[name] = {"benchmark": spec.benchmark_of(name)["name"], "licence": SETS[name], "kit_pins_matched": verified[name],
                      **({"reencoded_images_not_selected": sorted(REENCODED[name])} if name in REENCODED else {}),
                      "rows": len(picked), "over_limit_skipped": over, "subtasks": dict(Counter(row["subtask"] for row, *_ in picked))}
    requests_path = root / "requests.jsonl"
    with requests_path.open("x") as stream:
        for row in out:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tokens = [pin["input_tokens"] for pin in pins]
    commit = subprocess.run(["git", "-C", str(kit), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    MANIFEST.write_text(json.dumps({
        "schema": "enginetailor.clef_vision_corpus.v2",
        "source": {"kit": "apolinario/decision-index", "commit": commit, "edition": spec.EDITION,
                   "pins_sha256": sha256(spec.PINS)},
        "selection": {"rows_per_set": ROWS_PER_SET, "seed": SEED, "max_input": MAX_INPUT, "max_pixels": kit_images.MAX_PIXELS,
                      "pillow": PIL.__version__,
                      "rule": "kit row selection (rows.select); per subtask, order by sha256(seed:id); subtasks round-robin; "
                              "keep a row only if Clef encodes it within max_input (images capped to max_pixels)"},
        "sets": sets, "excluded": EXCLUDED,
        "input_tokens": {"min": min(tokens), "median": statistics.median(tokens), "max": max(tokens)},
        "requests_sha256": sha256(requests_path), "stock_outputs_sha256": {}, "rows": pins,
    }, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(pins), "root": str(root), "input_tokens": [min(tokens), max(tokens)]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "check", "freeze"])
    parser.add_argument("--kit", help="decision-index checkout (build)")
    parser.add_argument("--built", help="root the kit built the Vision sets into (build)")
    args = parser.parse_args()
    if args.command == "build":
        build(args.kit, args.built)
        return
    if args.command == "freeze":
        freeze()
        return
    cases, _ = requests()
    print(json.dumps({"rows": len(cases), "chip": CHIP, "root": str(VISION_ROOT),
                      "frozen": bool(stock_output_pin(manifest()))}))


if __name__ == "__main__":
    main()
