#!/usr/bin/env python3
"""Phase-0 static audit for cross-engine mechanism transfer (docs/CROSS-ENGINE-TRANSFER.md §4).

Triage the recipe corpus against one pinned target engine BEFORE any GPU hour:
which mechanisms are transfer candidates at all, which need a provenance
review, and what editability class each is likely to land in.

    python scripts/audit_cross_engine_transfer.py --engine apxinf --recipe certified-quantized-screen-for-exact-argmax
    python scripts/audit_cross_engine_transfer.py --engine sglang
    python scripts/audit_cross_engine_transfer.py --engine sglang --engine-root /path/to/sglang
    python scripts/audit_cross_engine_transfer.py --engine vllm --json out.json

Recipe parsing, the recipe/non-recipe boundary, and structural issues come from
``enginetailor.recipe_browser.build_catalog`` -- this tool adds transfer triage on top
and deliberately does not re-implement the corpus reader.

This tool does NOT decide the class. It collects evidence, proposes a class,
and marks what a reviewer must check. Use --recipe for a single handoff.

Classes
-------
  S  engine source     mechanism lives in the engine's own host code (scheduler,
                       graph capture, batching). No third-party library boundary
                       is crossed, so editability is not the constraint. Usually
                       the cheapest transfer.
  A  header-JIT        adjacent kernels come from a header-JIT library
                       (DeepGEMM, sglang.jit_kernel); source is editable at
                       runtime compile.
  B  extractable       pointwise/elementwise loop can be pulled into a
                       standalone kernel and re-fused on an owned boundary.
  C  wall              mechanism sits inside a compiled extension, a
                       cuDNN/cuBLAS heuristic, or a cross-library residual
                       stack.
  M  method            a measurement/harness/preflight lesson, not an
                       optimization mechanism. Not a transfer candidate.

Class S is not in the original three-way taxonomy of
``recipes/header-jit-source-fusion.md``. That taxonomy was derived from a
kernel-fusion campaign and therefore has no place for host-side mechanisms;
running this audit is what surfaced the gap. See --notes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from enginetailor.recipe_browser import build_catalog  # noqa: E402

# ---------------------------------------------------------------- signals

LIBRARIES: dict[str, str] = {
    "apxinf": r"(?i:\bapxinf(?:\b|_))",
    "sglang": r"sgl_kernel|sglang|\bSGL\b|sgl\.jit|jit_kernel",
    "vllm": r"\bvllm\b|\bvLLM\b",
    "flashinfer": r"flashinfer|FlashInfer|\bFI\b",
    "deepgemm": r"deep_gemm|DeepGEMM",
    "cudnn": r"cuDNN|cudnn",
    "cublas": r"cuBLAS|cublas|cublasLt|CUBLAS",
    "cutlass": r"CUTLASS|cutlass|CuTe",
    "triton": r"\bTriton\b|\btriton\b",
    "mlx": r"\bMLX\b|\bmlx\b",
    "torch": r"torch\.|PyTorch|aten::",
}

TARGET_CHECKS = {
    "apxinf": (
        "Trace the model call into the native backend. Replay cold and prefix-cached requests "
        "and compare each slot in a mixed-length batch. See `skills/enginetailor2apxinf/SKILL.md`."
    ),
    "sglang": (
        "Pin the server checkout and verify its imported kernels. Run the correctness gate, "
        "negative control and paired server benchmark in `docs/SGLANG-E2E-OPTIMIZATION.md`."
    ),
    "vllm": (
        "Trace the active model runner and backend. Use `scripts/measure_vllm.py` for "
        "timing and check outputs separately; timing does not establish correctness."
    ),
}

# Host-side techniques: the mechanism edits the engine's own source, so the
# library-editability question does not arise. Driven by the controlled
# ``technique:`` vocabulary (recipes/SCHEMA.md), not by prose.
TECHNIQUE_S = {
    "scheduling",
    "graph-capture",
    "graph-boundary-ladder",
    "graph-compile-fusion",
    "host-sync-elimination",
    "gil-decontention",
    "orchestration-cache",
    "context-cache",
    "runtime-configuration",
    "aot-precompile",
    "torch-compile-inductor-fusion",
    "precompute-hoist",
    "layout-allocation",
}

# Methodology lessons. Real recipes, but not mechanisms to port into an engine.
TECHNIQUE_M = {
    "measurement-discipline",
    "measurement-pack",
    "isolation-harness",
    "toolchain-preflight",
    "dependency-closure-inventory",
    "search-planning",
    "storage-alias-validation",
}

CLASS_A = (
    r"header-JIT|editable header|JIT-compile|NVRTC|NVCC|\.cuh\b|load_jit"
    r"|vendor(?:ed|ize[ds]?)? (?:a )?(?:private )?(?:package )?cop|epilogue patch"
)
CLASS_B = (
    r"standalone|extract(?:ed|ing)? the|own boundary|re-?form|hand-?written kernel"
    r"|Triton kernel|enginetailor kernel"
)
CLASS_C = (
    r"_C\.so|black.?box|opaque|not editable|closed[- ]source"
    r"|cuDNN|cuBLAS heuristic|cublas heuristic"
)

COPY_LANG = (
    r"verbatim|copy of|copied from|adapted from|near-verbatim|lifted from"
    r"|vendor(?:ed|ize[ds]?)?|port(?:ed)? from"
)

PATH_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_./-]*\.(?:cuh|cu|h|hpp|py|cpp|cc|rs|metal|mm|so|a|dylib|dll)\b")
WALL_EXT = {".so", ".a", ".dylib", ".dll"}

PROXIMITY = 140
CLASS_ORDER = {"S": 0, "A": 1, "B": 2, "AMBIGUOUS": 3, "C": 4, "UNKNOWN": 5, "M": 6}


# ---------------------------------------------------------------- analysis


def matched(pattern: str, text: str, limit: int = 4) -> list[str]:
    seen: list[str] = []
    lowered: set[str] = set()
    for m in re.finditer(pattern, text, re.IGNORECASE):
        tok = " ".join(m.group(0).split())
        if tok.lower() not in lowered:
            lowered.add(tok.lower())
            seen.append(tok)
        if len(seen) >= limit:
            break
    return seen


def libraries_used(text: str) -> list[str]:
    return sorted(n for n, pat in LIBRARIES.items() if re.search(pat, text))


def provenance_review(text: str, meta: dict, engine: str) -> tuple[str, str]:
    """Flag mechanisms that may have been lifted FROM the target engine (§6.1).

    This is a REVIEW FLAG, not an exclusion. Measured on the current corpus,
    prose-proximity produces false positives at a rate that makes automatic
    exclusion unsafe: it fires on "vendored block-scaled" (pointing at
    DeepGEMM, not the target) and on "reproducing this indexing verbatim"
    (describing NeoX RoPE math, not copied source). Silently dropping eligible
    mechanisms is worse than asking a human.

    The one authoritative signal is an explicit ``derived-from:`` frontmatter
    field. It does not exist in the schema yet; see --notes.
    """
    declared = meta.get("derived-from", "")
    if declared and re.search(LIBRARIES.get(engine, r"(?!)"), declared):
        return "DECLARED", f"derived-from: {declared}"

    engine_pat = LIBRARIES.get(engine)
    if not engine_pat or not re.search(engine_pat, text):
        return "NONE", ""

    for m in re.finditer(COPY_LANG, text, re.IGNORECASE):
        window = text[max(0, m.start() - PROXIMITY) : m.end() + PROXIMITY]
        if re.search(engine_pat, window):
            snippet = " ".join(window.split())
            return "REVIEW", (snippet[:177] + "...") if len(snippet) > 180 else snippet
    if re.search(COPY_LANG, text, re.IGNORECASE):
        return "WEAK", "copy-language present; engine named elsewhere in recipe"
    return "NONE", ""


def classify(meta: dict, text: str) -> tuple[str, dict[str, list[str]]]:
    technique = (meta.get("technique") or "").strip().lower()
    ev = {"A": matched(CLASS_A, text), "B": matched(CLASS_B, text), "C": matched(CLASS_C, text)}
    if technique in TECHNIQUE_M:
        return "M", {"M": [f"technique: {technique}"]}
    if technique in TECHNIQUE_S:
        return "S", {"S": [f"technique: {technique}"]}
    hits = [k for k in ("A", "B", "C") if ev[k]]
    if not hits:
        return "UNKNOWN", ev
    if len(hits) == 1:
        return hits[0], ev
    if "A" in hits and "C" in hits:
        return "AMBIGUOUS", ev
    return ("A" if "A" in hits else "C"), ev


def engine_files(root: Path) -> dict[str, list[str]]:
    if (root / ".git").exists():
        listing = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
        )
        paths = (root / os.fsdecode(name) for name in listing.split(b"\0") if name)
    else:
        paths = root.rglob("*")
    filenames: dict[str, list[str]] = {}
    for path in paths:
        if PATH_TOKEN.fullmatch(path.name) and path.is_file():
            filenames.setdefault(path.name, []).append(path.relative_to(root).as_posix())
    return filenames


def resolve_paths(text: str, filenames: dict[str, list[str]]) -> tuple[str, list[str]]:
    editable: list[str] = []
    walls: list[str] = []
    for tok in dict.fromkeys(PATH_TOKEN.findall(text)):
        matches = walls if Path(tok).suffix in WALL_EXT else editable
        matches.extend(filenames.get(Path(tok).name, []))
    editable = sorted(set(editable))
    walls = sorted(set(walls))
    if editable and not walls:
        return "editable", editable[:4]
    if walls and not editable:
        return "wall", walls[:4]
    if editable and walls:
        return "mixed", editable[:2] + walls[:2]
    return "", []


# ---------------------------------------------------------------- report

NOTES = """\
## Audit findings — corpus changes this run recommends

**1. The editability taxonomy is missing a class.** `recipes/header-jit-source-fusion.md`
defines A (header-JIT) / B (extractable) / C (wall). It was derived from a kernel-fusion
campaign, so it has no place for mechanisms that live in the *engine's own host code* —
scheduling, graph capture, batching, host-sync elimination. Those never cross a
third-party library boundary, so editability is not their constraint. They are almost
certainly the **cheapest** class to transfer into SGLang/vLLM, whose schedulers and
graph-capture paths are plain Python. This audit adds class **S** and drives it off the
controlled `technique:` vocabulary rather than prose.

**2. §6.1's provenance exclusion cannot be automated from current metadata.** `source:`
records the enginetailor task that discovered a mechanism, never the upstream library it may have
been copied from. Inferring origin from copy-language near an engine reference was
measured on this corpus and produced false positives at an unacceptable rate. Provenance
is therefore reported as a REVIEW QUEUE, not an exclusion.

  *Fix:* add one optional frontmatter key to `recipes/SCHEMA.md`:

      derived-from: <upstream library/file the mechanism was copied or adapted from, or omitted>

  Backfill is cheap for the handful of known cases (the clearest on record is
  `FusedQKNormRopeStoreKernel`, EXPERIENCE 2026-07-20, a near-verbatim copy of SGL's
  `fused_rope_store_kernel`). Once present, exclusion becomes exact and this tool
  enforces it automatically.

**3. Methodology recipes are not transfer candidates.** Several recipes teach a
measurement or harness discipline rather than an optimization mechanism. They are
classed **M** and held out of the candidate pool.
"""


def render_handoff(row: dict, engine: str, root: Path | None) -> str:
    lines = [
        f"# {row['id']} → {engine}",
        "",
        "Static review only. No target code was changed or benchmarked.",
        "",
        f"## Source: `{row['path']}`",
        "",
        f"- Source verdict: {row['verdict']}",
        f"- Bottleneck: {row['bottleneck']} ({row['op']})",
        f"- Hardware: {row['hardware']}",
        f"- Workload: {row['regime']}",
        f"- Measured effect: {row['effect']}",
        f"- Evidence: {row['evidence']}",
        "",
        f"## Before porting to {engine}",
        "",
        f"- Preconditions: {row['preconditions'] or 'Not recorded. Review the recipe before porting.'}",
        f"- Failure modes: {row['failure-modes'] or 'Not recorded. Check the limits of the source result.'}",
    ]
    if row["provenance"] != "NONE":
        lines.append(f"- Check upstream provenance ({row['provenance']}): {row['provenance_evidence']}")
    if root is not None:
        paths = ", ".join(f"`{path}`" for path in row["in_tree_paths"])
        lines.append(f"- Filename matches only: {paths or 'none'}. Trace the actual call site.")
    if row["class"] == "M":
        lines.append("- This recipe describes a measurement method, not a change to port.")
    else:
        if "ANTI" in row["verdict"].upper():
            lines.append("- The source recorded a negative result. Check why it failed before retrying.")
        if engine in TARGET_CHECKS:
            lines.append(f"- {TARGET_CHECKS[engine]}")
        lines.extend([
            "",
            "## Target checks",
            "",
            "1. Profile the same request on the target and confirm the bottleneck is present.",
            "2. Replay the reference outputs, including edge cases and the fallback path.",
            "3. Compare the target with the change off and on. Check first-token latency, decode time and peak memory.",
        ])
    return "\n".join(lines) + "\n"


def render(rows: list[dict], engine: str, root: Path | None, issues: int) -> str:
    def of(cls: str) -> list[dict]:
        return [r for r in rows if r["class"] == cls]

    cand = [r for r in rows if r["class"] != "M"]
    review = [r for r in rows if r["provenance"] in ("DECLARED", "REVIEW")]

    o: list[str] = []
    o.append(f"# Phase-0 cross-engine transfer audit — target: `{engine}`\n")
    o.append(
        "Generated by `scripts/audit_cross_engine_transfer.py`. Classes are "
        "evidence-backed **proposals**, not verdicts: an owner adjudicates every "
        "row before it enters an arm (docs/CROSS-ENGINE-TRANSFER.md §4).\n"
    )
    counts = " · ".join(f"{c} {len(of(c))}" for c in ("S", "A", "B", "AMBIGUOUS", "C", "UNKNOWN"))
    o.append(
        f"- corpus: **{len(rows)}** recipes ({issues} with structural issues)\n"
        f"- transfer candidates: **{len(cand)}**  ({counts})\n"
        f"- held out as method-only (class M): **{len(of('M'))}**\n"
        f"- provenance review queue (§6.1): **{len(review)}**\n"
        f"- engine checkout: {'`' + str(root) + '`' if root else '_not supplied — classes unconfirmed_'}\n"
    )

    o.append("\n## Transfer candidates\n")
    o.append("| recipe | verdict | class | in-tree | libraries | evidence |")
    o.append("|---|---|---|---|---|---|")
    for r in sorted(cand, key=lambda r: (CLASS_ORDER.get(r["class"], 9), r["id"])):
        ev = r["class_evidence"]
        shown = ev.get(r["class"]) or [x for k in ("A", "C", "B") for x in ev.get(k, [])]
        o.append(
            f"| `{r['id']}` | {r['verdict']} | **{r['class']}** | {r['in_tree'] or '—'} | "
            f"{', '.join(r['libraries']) or '—'} | {'; '.join(shown[:3]) or '—'} |"
        )

    if review:
        o.append("\n## Provenance review queue (§6.1)\n")
        o.append(
            "Not excluded automatically — see finding 2 below. Adjudicate each: a "
            "mechanism copied *from* the target engine cannot be transferred back to it.\n"
        )
        o.append("| recipe | signal | evidence |")
        o.append("|---|---|---|")
        for r in sorted(review, key=lambda r: r["id"]):
            o.append(f"| `{r['id']}` | {r['provenance']} | {r['provenance_evidence'] or '—'} |")

    anti = [r for r in cand if "ANTI" in r["verdict"].upper()]
    if anti:
        o.append(f"\n## ANTI mechanisms among candidates ({len(anti)}) — §10\n")
        o.append(
            "A mechanism that is ANTI on the enginetailor substrate but WIN inside the target "
            "engine (or the reverse) shows the verdict is a property of engine "
            "structure, not of the mechanism. Pre-register the expected direction for "
            "at least two per round.\n"
        )
        for r in sorted(anti, key=lambda r: (CLASS_ORDER.get(r["class"], 9), r["id"])):
            o.append(f"- `{r['id']}` — class **{r['class']}**, {r['bottleneck']}")

    o.append("\n" + NOTES)
    o.append(
        "\n---\n\n**Next**: adjudicate the queue, freeze this table with its hash, then "
        "select the round's candidates — at least one predicted class-C and at least two "
        "ANTI (§3, §10).\n"
    )
    return "\n".join(o) + "\n"


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Phase-0 static audit of recipe transferability to a pinned engine."
    )
    ap.add_argument("--engine", required=True, choices=sorted(LIBRARIES))
    ap.add_argument("--recipe", metavar="ID", help="show one recipe's evidence and target checks")
    ap.add_argument("--engine-root", type=Path, help="look for filenames in a local engine checkout")
    ap.add_argument("--root", type=Path, default=REPO)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--notes", action="store_true", help="print the corpus findings and exit")
    args = ap.parse_args(argv)

    if args.notes and args.recipe is not None:
        ap.error("--notes describes the full catalog; omit --recipe")
    if args.notes:
        print(NOTES)
        return 0
    if args.engine_root and not args.engine_root.is_dir():
        print(f"audit: --engine-root {args.engine_root} is not a directory", file=sys.stderr)
        return 2

    catalog = build_catalog(args.root)
    entries = catalog.get("recipes") or []
    if not entries:
        print(f"audit: no recipes found under {args.root}", file=sys.stderr)
        return 2

    if args.recipe is not None:
        entries = [entry for entry in entries if entry["id"] == args.recipe]
        if not entries:
            ap.error(f"unknown recipe {args.recipe!r}; see recipes/INDEX.md")
        if len(entries) > 1:
            ap.error(f"duplicate recipe ID: {args.recipe!r}")

    filenames = engine_files(args.engine_root) if args.engine_root else {}

    rows: list[dict] = []
    issues = 0
    for entry in entries:
        meta = entry.get("metadata") or {}
        path = args.root / entry["path"]
        text = path.read_text(encoding="utf-8", errors="replace")
        if entry.get("issues"):
            issues += 1
        risk, risk_ev = provenance_review(text, meta, args.engine)
        cls, ev = classify(meta, text)
        in_tree, in_tree_paths = ("", [])
        if args.engine_root:
            in_tree, in_tree_paths = resolve_paths(text, filenames)
            if args.recipe is None and cls in {"UNKNOWN", "AMBIGUOUS"} and in_tree in {"editable", "wall"}:
                cls = "B" if in_tree == "editable" else "C"
        rows.append({
            "id": entry["id"],
            "path": entry["path"],
            "verdict": meta.get("verdict", "?"),
            "op": meta.get("op", ""),
            "technique": meta.get("technique", ""),
            "bottleneck": meta.get("bottleneck", ""),
            "hardware": meta.get("hardware", ""),
            "source": meta.get("source", ""),
            "libraries": libraries_used(text),
            "provenance": risk,
            "provenance_evidence": risk_ev,
            "class": cls,
            "class_evidence": ev,
            "in_tree": in_tree,
            "in_tree_paths": in_tree_paths,
        })

    if args.recipe is not None:
        fields = ("regime", "effect", "evidence", "preconditions", "failure-modes")
        rows[0].update({key: entries[0]["metadata"].get(key, "") for key in fields})
        report = render_handoff(rows[0], args.engine, args.engine_root)
    else:
        report = render(rows, args.engine, args.engine_root, issues)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(f"audit: wrote {args.out}", file=sys.stderr)
    else:
        print(report)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"audit: wrote {args.json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
