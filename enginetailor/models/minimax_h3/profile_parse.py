"""Parse h3.c ``--profile`` lines into stage records. Pure text processing, CPU only."""

from __future__ import annotations

import re

_LINE = re.compile(r"^h3 profile: (?P<label>.+?)\s{2,}(?P<phase>.+?)\s+wall=\s*(?P<wall>[\d.]+)s(?P<rest>.*)$")
_FIELD = re.compile(r"(?P<key>[a-z-]+)=\s*(?P<value>[\d.]+)(?P<unit>GiB|s)?")

# Stable stage names for the bench and the campaign. Keyed by (label, phase).
STAGES = {
    ("Qwen text encoder", "total"): "text_encoder",
    ("H3 DiT", "load"): "dit_load",
    ("H3 DiT", "GPU Euler denoise"): "denoise",
    ("H3 DiT", "total"): "dit_total",
    ("audio VAE decoder", "total"): "audio_vae",
    ("video VAE decoder", "total"): "video_vae",
    ("Qwen vision encoder", "total"): "vision_encoder",
    ("video VAE encoder", "total"): "video_vae_encoder",
}


def parse_line(line: str) -> dict | None:
    match = _LINE.match(line.strip())
    if not match:
        return None
    record: dict = {"label": match["label"].strip(), "phase": match["phase"].strip(),
                    "wall_s": float(match["wall"])}
    for field in _FIELD.finditer(match["rest"]):
        key = field["key"].replace("-", "_")
        value = float(field["value"])
        if field["unit"] == "s":
            key += "_s"
        elif field["unit"] == "GiB":
            key += "_gib"
        record[key] = value
    record["stage"] = STAGES.get((record["label"], record["phase"]),
                                 f"{record['label']}/{record['phase']}")
    return record


def parse(text: str) -> list[dict]:
    """Every profile record in a run's combined output, in order."""
    out = []
    for line in text.replace("\r", "\n").splitlines():
        if line.startswith("h3 profile:"):
            record = parse_line(line)
            if record is None:
                raise ValueError(f"unparsed profile line: {line!r}")
            out.append(record)
    return out


def by_stage(records: list[dict]) -> dict[str, dict]:
    stages: dict[str, dict] = {}
    for record in records:
        if record["stage"] in stages:
            raise ValueError(f"stage {record['stage']!r} reported twice")
        stages[record["stage"]] = record
    return stages
