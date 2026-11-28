"""Structural smoke for the MiniMax-H3 lane. CPU only: no weights, no Metal, no build.

Checks the frozen contract against the checkout it runs in, so a drifted pin, an edited
cell, a changed anchor or an undeclared vendored deviation fails in a second.
"""

from __future__ import annotations

import hashlib
import json
import re

from enginetailor.models.minimax_h3 import build, contracts, profile_parse

_SAMPLE_PROFILE = (
    "h3 profile: H3 DiT                   GPU Euler denoise wall=   9.117s encode=  0.028s "
    "wait=   9.087s root-gpu=  9.082s peak= 18.885GiB alloc=  0.000GiB submissions=20 "
    "direct=8200 linear=0 conv=0 attention=1000"
)


FROZEN_CELLS = ("s1-establish", "s2-conflict", "s3-intervene", "s4-water", "s5-realize", "s6-night")
_FROZEN_VENDOR_FILES = {"Makefile", "LICENSE", "THIRD_PARTY_NOTICES.md", ".gitignore"}


def _vendor_table() -> dict[str, tuple[str, str]]:
    text = (contracts.VENDOR_DIR.parent / "VENDOR.md").read_text(encoding="utf-8")
    rows = {}
    for match in re.finditer(r"^\| `([^`]+)` \| `([0-9a-f]{64})`(?: → `([0-9a-f]{64})`)? \| (.+?) \|$", text, re.M):
        path, upstream, vendored, deviation = match.groups()
        rows[path] = (vendored or upstream, deviation.strip())
    return rows


def main() -> int:
    try:
        for value, name in ((contracts.UPSTREAM_COMMIT, "upstream"), (contracts.MODEL_REVISION, "model")):
            if not re.fullmatch(r"[0-9a-f]{40}", value):
                raise RuntimeError(f"{name} pin is not a 40-hex commit")
        cases = contracts.load_cases()
        ids = contracts.cell_ids()
        if ids != list(FROZEN_CELLS):
            raise RuntimeError(f"frozen cell list changed: {ids}")
        common = cases["common"]
        if (common["seed"], common["steps"], common["layers"], common["reuse"], common["core_reuse"]) != (42, 20, 50, 1, 1):
            raise RuntimeError("cell settings drifted from h3.c exact defaults")
        for cell_id in ids:
            argv = contracts.cell_argv("h3", cell_id, "/tmp/f", "/tmp/o.mp4")
            for flag in contracts.FORBIDDEN_CELL_FLAGS:
                if flag in argv:
                    raise RuntimeError(f"{cell_id} argv carries forbidden flag {flag}")
            entry = contracts.cell(cell_id)
            if entry["mode"] == "fl2va":
                if not entry.get("first_frame"):
                    raise RuntimeError(f"{cell_id} is fl2va without a first frame")
                for key in ("first_frame", "last_frame"):
                    if entry.get(key) and entry[key] not in cases["anchors"]:
                        raise RuntimeError(f"{cell_id} anchor {entry[key]} is not declared in cases.anchors")
        recipes = {r["id"] for r in cases.get("anchor_recipes", [])}
        order = {c: i for i, c in enumerate(ids)}
        for name, source in cases["anchors"].items():
            if "recipe" in source and source["recipe"] not in recipes:
                raise RuntimeError(f"anchor {name} names unknown recipe {source['recipe']}")
            if "cell" in source:
                users = [c for c in ids if name in (contracts.cell(c).get("first_frame"), contracts.cell(c).get("last_frame"))]
                if source["cell"] not in order or any(order[u] <= order[source["cell"]] for u in users):
                    raise RuntimeError(f"anchor {name} must come from an earlier frozen cell")
        env = contracts.pinned_env()
        if sorted(k for k in env if k.startswith("H3_")) != ["H3_FFMPEG", "H3_FFPROBE"]:
            raise RuntimeError("pinned environment leaks H3_* knobs")

        rows = _vendor_table()
        files = {p.relative_to(contracts.VENDOR_DIR).as_posix(): p for p in build.source_files(contracts.VENDOR_DIR)}
        if set(rows) != set(files):
            raise RuntimeError(f"VENDOR.md lists {len(rows)} files, the tree has {len(files)}")
        # VENDOR.md records the baseline import. The C/ObjC/Metal sources are the optimization
        # surface and may differ in a candidate; the build recipe, license files and upstream
        # tests may not. Adding or removing files would need a Makefile change, which is protected.
        deviations = sum(1 for _, deviation in rows.values() if deviation != "none")
        if deviations != 1:
            raise RuntimeError(f"VENDOR.md must declare exactly 1 baseline deviation, found {deviations}")
        frozen = [p for p in rows if p in _FROZEN_VENDOR_FILES or p.startswith("tests/")]
        for path in frozen:
            if hashlib.sha256(files[path].read_bytes()).hexdigest() != rows[path][0]:
                raise RuntimeError(f"vendored {path} is frozen and differs from VENDOR.md")

        if contracts.CAPTURE_PATH.exists():
            capture = json.loads(contracts.CAPTURE_PATH.read_text())
            if sorted(capture["cells"]) != sorted(ids + contracts.milestone_cell_ids()):
                raise RuntimeError("capture does not cover the frozen cells")
            for cell_id in ids:
                entry = contracts.cell(cell_id)
                if entry["mode"] == "fl2va":
                    for key in [k for k in ("first_frame", "last_frame") if entry.get(k)]:
                        got = hashlib.sha256(contracts.anchor_path(entry[key]).read_bytes()).hexdigest()
                        if got != capture["anchors"][entry[key]]:
                            raise RuntimeError(f"anchor {entry[key]} differs from the capture pin")
            capture_state = "frozen"
        else:
            capture_state = "absent"

        record = profile_parse.parse_line(_SAMPLE_PROFILE)
        if not record or record["stage"] != "denoise" or record["root_gpu_s"] != 9.082 or record["peak_gib"] != 18.885:
            raise RuntimeError("profile parser arithmetic changed")

        print(f"SMOKE PASS: minimax_h3 lane cells={','.join(ids)} vendored={len(files)} "
              f"deviations={deviations} capture={capture_state} source_digest={build.source_digest()[:12]}")
        return 0
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f"SMOKE FAIL: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
