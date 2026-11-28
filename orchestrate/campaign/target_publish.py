"""Publish a strict, orphan-root target source branch from a promoted commit.

The projection is manifest-driven. It copies only the exact runtime closure and
target overlays named by ``target-spec.json``; global task history, campaign
events, and unrelated model families are unreachable from the resulting root
commit. Generated target adapters may be carried from the previous strict
projection, while README/TARGET/spec/manifest are regenerated and rebound to
the promoted source commit.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import json
import os
import re
import shlex
import subprocess
import symtable
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from . import lifecycle
from . import state as _state


class PublishError(RuntimeError):
    """A strict target projection could not be constructed or verified."""


def _git(
    repo: Path,
    *args: str,
    text: bool = True,
    input_data: bytes | str | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        input=input_data,
        capture_output=True,
        text=text,
        check=False,
        env=env,
    )


def _canonical_json(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def _safe_path(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise PublishError("target projection contains an empty path")
    parsed = PurePosixPath(value)
    if parsed.is_absolute() or ".." in parsed.parts or value != parsed.as_posix():
        raise PublishError(f"unsafe target projection path {value!r}")
    if value in {"runs", "tasks", "EXPERIENCE.md"} or value.startswith(
        ("runs/", "tasks/")
    ):
        raise PublishError(f"control/evidence path is forbidden in strict target: {value}")
    return value


def _read_json_blob(repo: Path, ref: str, path: str) -> dict[str, Any]:
    result = _git(repo, "show", f"{ref}:{path}")
    if result.returncode != 0:
        raise PublishError(f"cannot read {ref}:{path}")
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise PublishError(f"invalid JSON at {ref}:{path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PublishError(f"{ref}:{path} must contain a JSON object")
    return value


def _load_spec(
    state: Any,
    *,
    repo: Path,
    source_commit: str,
    spec_path: str | Path | None,
) -> tuple[dict[str, Any], str | None]:
    previous: str | None = None
    ref = f"refs/heads/{state.target_branch}"
    probe = _git(repo, "show-ref", "--verify", "--quiet", ref)
    if probe.returncode == 0:
        previous = lifecycle.resolve_commit(repo, ref)
    if spec_path is None:
        if previous is None:
            raise PublishError(
                "new strict targets require --spec; no previous target-spec.json exists"
            )
        spec = _read_json_blob(repo, previous, "target-spec.json")
    else:
        path = Path(spec_path)
        if not path.is_absolute():
            path = repo / path
        try:
            spec = json.loads(path.read_text(errors="strict"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise PublishError(f"cannot load target projection spec: {exc}") from exc
        if not isinstance(spec, dict):
            raise PublishError("target projection spec must be a JSON object")

    if previous is not None:
        prior_spec = _read_json_blob(repo, previous, "target-spec.json")
        target = state.target_identity
        for key in ("model", "hardware", "workload"):
            prior_value = prior_spec.get(key)
            if prior_value != target[key]:
                raise PublishError(
                    f"existing {state.target_branch} binds {key}={prior_value!r}, "
                    f"not {target[key]!r}"
                )

    if int(spec.get("schema_version", 0)) != 3:
        raise PublishError("new publications require target-spec schema_version 3 and the delivery contract; see docs/TARGET-DELIVERY.md")
    if spec.get("branch") != state.target_branch:
        raise PublishError(
            f"target spec branch {spec.get('branch')!r} != {state.target_branch!r}"
        )
    for key in ("common_runtime_files", "overlay_files", "generated_source_overrides"):
        values = spec.get(key, [])
        if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
            raise PublishError(f"target spec {key} must be a string list")
        spec[key] = [_safe_path(item) for item in values]
    if not spec["common_runtime_files"]:
        raise PublishError("target spec has no common runtime closure")
    if set(spec["generated_source_overrides"]) - {"README.md", "TARGET.md", "AGENTS.md", "target-spec.json", "target-manifest.json", "run.py"}:
        raise PublishError("delivery publication cannot carry runtime source overrides from an older target")
    _validate_delivery(spec)
    # Runtime bytes remain pinned to the promoted source. Delivery tooling has
    # its own reviewed main pin; adding a launcher never rewrites the oracle.
    if state.promotion.get("status") == "existing_source_requalified":
        from .existing_source import revalidate
        proof = revalidate(state, repo=repo, spec_path=spec_path)
        spec["delivery_source_commit"] = proof["reviewed_main_commit"]
    else:
        spec["delivery_source_commit"] = lifecycle.resolve_commit(repo, "main")
    target = state.target_identity
    spec.update(
        {
            "branch": state.target_branch,
            "family": spec.get("family") or target["id"],
            "model": target["model"],
            "hardware": target["hardware"],
            "workload": target["workload"],
            "history_mode": "orphan_root",
            "source_commit": source_commit,
            # Never publish a machine-local checkout path into a portable
            # target source tree. The commit id supplies exact provenance.
            "source_repository": repo.name,
            "base_commit": state.promotion.get("base_commit", ""),
            "previous_projection_commit": previous,
            "qualification": "source qualified; exact-target hardware status is recorded in qualification notes",
        }
    )
    spec.setdefault("tree_policy", {})
    spec["tree_policy"].update(
        {
            "one_model_family": True,
            "hardware_assets_scoped": True,
            "task_history_excluded": True,
            "campaign_events_excluded": True,
            "knowledge_plane_external": True,
        }
    )
    if spec["delivery"].get("qualification_review", {}).get("schema") == "enginetailor.public_text_agent_review.v1":
        from .target_text_qualify import require_audit
        from .target_text_corpus import native_corpus
        require_audit(repo, spec)
        native_corpus(repo, spec)
    return spec, previous


def _validate_delivery(spec: dict[str, Any]) -> None:
    delivery = spec.get("delivery")
    required = {"schema_version", "python", "requirements", "tools", "commands", "resource",
                "hardware", "checkpoint", "generation", "semantic_reference", "semantic_receipt_sha256", "validators", "example_prompt"}
    version = delivery.get("schema_version") if isinstance(delivery, dict) else None
    if isinstance(delivery, dict) and "qualification_review" in delivery:
        required.add("qualification_review")
        review = delivery["qualification_review"]
        if (type(version) is not int or version != 1 or not isinstance(review, dict)
                or set(review) != {"schema", "selected_api", "suite_sha256", "inputs_sha256", "protocol_sha256"}
                or review.get("schema") not in {"enginetailor.public_realqa_review.v1", "enginetailor.public_text_agent_review.v1"}
                or not isinstance(review.get("selected_api"), str)
                or review["selected_api"] not in {"Session.prefill_top1/decode_top1", "MlxRunner.stream_tokens"}
                or any(not isinstance(review.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", review[key])
                       for key in ("suite_sha256", "inputs_sha256", "protocol_sha256"))):
            raise PublishError("qualification_review requires the exact single-mode public realQA review contract")
        if review["schema"] == "enginetailor.public_text_agent_review.v1":
            from orchestrate.target_agent_text import validate_spec
            try:
                validate_spec(spec)
            except (KeyError, TypeError, ValueError) as exc:
                raise PublishError("invalid fixed text-agent delivery contract") from exc
    if version == 2:
        required |= {"modes", "auxiliary_checkpoint"}
    if not isinstance(delivery, dict) or set(delivery) != required or version not in {1, 2}:
        raise PublishError("delivery must provide the exact documented version1 or version2 contract")
    if version == 2:
        modes = delivery["modes"]
        if not isinstance(modes, dict) or set(modes) != {"default", "supported", "benchmark_scope"}:
            raise PublishError("delivery modes require default, supported and benchmark_scope")
        if modes["benchmark_scope"] != "joint":
            raise PublishError("version2 requires joint comparison of every supported mode")
        names = modes["supported"]
        if (not isinstance(names, list) or len(names) < 2
                or any(not isinstance(x, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", x) for x in names)
                or len(set(names)) != len(names) or modes["default"] not in names):
            raise PublishError("delivery modes must be unique supported names including the default")
        if not isinstance(delivery["auxiliary_checkpoint"], dict) or not delivery["auxiliary_checkpoint"]:
            raise PublishError("delivery version2 requires a pinned auxiliary checkpoint")
    if not spec.get("selected_variant") or not spec.get("selection_argument"):
        raise PublishError("target must pin selected_variant and selection_argument")
    if not isinstance(delivery["python"], str) or not re.fullmatch(r"3\.\d+", delivery["python"]):
        raise PublishError("delivery.python must pin Python major.minor")
    if not isinstance(delivery["example_prompt"], str) or not delivery["example_prompt"].strip():
        raise PublishError("delivery requires a meaningful example prompt")
    closure = set(spec["common_runtime_files"] + spec["overlay_files"])
    if "LICENSE" not in closure:
        raise PublishError("target delivery must retain the repository LICENSE")
    if _safe_path(delivery["requirements"]) not in closure:
        raise PublishError("dependency lock must be included in the target closure")
    if not isinstance(delivery["tools"], list) or not delivery["tools"]:
        raise PublishError("delivery requires reviewed adapter tools")
    for item in delivery["tools"]:
        if not _safe_path(item).startswith("orchestrate/") or item in closure:
            raise PublishError("delivery tools must be distinct orchestrate files, never runtime overrides")
    if set(delivery["commands"]) not in ({"check", "infer"}, {"prepare", "check", "infer"}):
        raise PublishError("delivery requires check/infer argv commands and may declare CPU prepare")
    for argv in delivery["commands"].values():
        if not isinstance(argv, list) or not argv or argv[0] != "{python}" or not all(isinstance(x, str) and x for x in argv):
            raise PublishError("delivery commands must be nonempty argv arrays starting with {python}")
    for key in ("gate_command", "control_command", "benchmark_command"):
        argv = shlex.split(spec.get(key, ""))
        selector = spec["selection_argument"]
        values = [x.split("=", 1)[1] for x in argv if x.startswith(selector + "=")]
        values += [argv[i + 1] for i, x in enumerate(argv[:-1]) if x == selector]
        if not argv or argv[0] not in {"python", "python3", "{python}"} or values != [spec["selected_variant"]]:
            raise PublishError(f"{key} must explicitly select the single qualified implementation")
    resource = delivery["resource"]
    if resource.get("kind") == "lock":
        if not resource.get("lock") or not Path(resource["lock"]).expanduser().is_absolute():
            raise PublishError("lock resource requires an absolute or home-relative lock path")
        if "orchestrate/lock_run.py" not in closure:
            raise PublishError("lock resource helper missing from closure")
    elif resource.get("kind") == "broker":
        if "orchestrate/campaign/broker.py" not in delivery["tools"] or any(type(resource.get(k)) is not int or resource[k] <= 0 for k in ("queue_timeout", "run_timeout")):
            raise PublishError("broker resource requires its helper and bounded timeouts")
    else:
        raise PublishError("unmanaged target accelerator use is forbidden")
    if set(delivery["validators"]) != {"gate", "control", "bench", "check"}:
        raise PublishError("declare validators for every hardware qualification command")
    if any(not isinstance(v, str) or not v.strip() for v in delivery["validators"].values()):
        raise PublishError("success validators cannot be empty")
    _safe_path(delivery["semantic_reference"])
    if not isinstance(delivery["semantic_receipt_sha256"], str) or len(delivery["semantic_receipt_sha256"]) != 64:
        raise PublishError("pin the experiment-owned original-output receipt SHA256")


def _tree_blob(repo: Path, ref: str, path: str) -> tuple[str, str]:
    result = _git(repo, "ls-tree", ref, "--", path)
    if result.returncode != 0 or not result.stdout.strip():
        raise PublishError(f"projection source lacks {ref[:12]}:{path}")
    first = result.stdout.splitlines()[0]
    try:
        metadata, listed = first.split("\t", 1)
        mode, kind, blob = metadata.split()
    except ValueError as exc:
        raise PublishError(f"malformed Git tree entry for {path}") from exc
    if listed != path or kind != "blob" or mode not in {"100644", "100755"}:
        raise PublishError(f"target projection path is not a regular source blob: {path}")
    return mode, blob


def _hash_blob(repo: Path, data: bytes) -> str:
    result = _git(repo, "hash-object", "-w", "--stdin", text=False, input_data=data)
    if result.returncode != 0:
        raise PublishError("cannot store generated target blob")
    return result.stdout.decode().strip()


def _update_index(
    repo: Path,
    index_env: dict[str, str],
    *,
    mode: str,
    blob: str,
    path: str,
) -> None:
    result = _git(
        repo,
        "update-index",
        "--add",
        "--cacheinfo",
        mode,
        blob,
        path,
        env=index_env,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[:240]
        raise PublishError(f"cannot add {path} to target tree: {detail}")


def _generated_docs(state: Any, spec: dict[str, Any]) -> dict[str, bytes]:
    target = state.target_identity
    qualification = spec["qualification"]
    selection_note = spec.get("selection_note", "")
    if not isinstance(selection_note, str):
        raise PublishError("selection_note must be literal text")
    preparation = ""
    if "prepare" in spec["delivery"]["commands"]:
        preparation = """Run `.venv/bin/python run.py prepare` before device work. It builds the
source-bound accelerator in your cache without acquiring the device. Install
the target's required native toolchain first. Device checks reject a missing
required accelerator rather than claim performance from a fallback.

"""
    reference_note = ""
    if spec.get("reference_relocations"):
        reference_note = """Reference-helper extraction blobs use the delivery tooling source, with
unchanged helper and consumer ASTs checked against the runtime source.
`target-spec.json` records the exact relocation; the manifest binds every blob.
"""
    guide_note = "".join(
        f"Before validation, follow [DELIVERY.md]({path}) for target setup and required external data.\n\n"
        for path in spec["overlay_files"] if path.rsplit("/", 1)[-1] == "DELIVERY.md"
    )
    mode_note = ""
    if spec["delivery"]["schema_version"] == 2:
        modes = spec["delivery"]["modes"]
        mode_note = (f"Public default mode: **{modes['default']}**. Supported modes: "
                     + ", ".join(f"`{mode}`" for mode in modes["supported"])
                     + ". Select with `--mode`; supply the pinned auxiliary weights with "
                     "`--auxiliary-snapshot /path/to/weights` (`--draft-snapshot` is an alias). "
                     "The target adapter rejects unsupported modes and checkpoint contents. "
                     "Hardware qualification covers every advertised mode.\n\n")
    readme = f"""# {state.target_branch}

Strict target-source tree for one inference target.

- Model: {target['model']}
- Hardware: {target['hardware']}
- Workload: {target['workload']}
- Qualification: {qualification}

This orphan-root checkout contains only the manifest-bound runtime closure and
target overlays. Global task history, campaign events, and unrelated model or
hardware paths remain on main. Re-run the declared gate and workload benchmark
on the exact hardware before deployment.

## Prepare

Use Python {spec['delivery']['python']} and install the pinned dependencies in an
isolated environment:

```bash
python{spec['delivery']['python']} -m venv .venv
.venv/bin/python -m pip install -r {spec['delivery']['requirements']}
export ENGINETAILOR_MODEL_DIR=/absolute/path/to/the/pinned/local/snapshot
```

Weights are supplied separately and stay offline. Model revision, checkpoint
hashes, hardware, generation settings and implementation are pinned in
`target-spec.json`. The selected implementation is **{spec['selected_variant']}**;
the entry supplies it automatically and accepts no variant override.

## Use

{selection_note}

{guide_note}\
```bash
.venv/bin/python run.py check
.venv/bin/python run.py infer --prompt {shlex.quote(spec['delivery']['example_prompt'])}
.venv/bin/python run.py gate
.venv/bin/python run.py control
.venv/bin/python run.py bench
.venv/bin/python run.py status
```

{preparation}{mode_note}`--snapshot /path/to/weights` can replace the environment variable. Inference
also accepts `--questions suite.json --output /path/outside/source/answers.json`.
Outputs are complete answers under the fixed generation policy; benchmark
numbers describe the declared workload and do not qualify arbitrary prompts.
Hardware work uses the declared lock or GPU broker. Keep the lock shared with
other experiments on that device. No agent, tmux service, or HTTP server is
needed to use this target.

`run.py` is the supported delivery interface. The target spec declares its
supported implementation. Source files are checked against the manifest before use.

## Qualification and provenance

Runtime source: `{spec['source_commit']}`.
Delivery tooling source: `{spec['delivery_source_commit']}`.
{reference_note}
Hardware qualification binds the exact target commit in a Git note rather than
changing the commit that was tested. After fetching the target, fetch its notes:

```bash
git fetch origin refs/notes/enginetailor-target-qualification:refs/notes/enginetailor-target-qualification
python run.py status
```

Absent notes mean **unverified here**, not a PASS. Raw tests, original answers,
semantic review and the hashed qualification receipt stay in the main repository.
A changed runtime, launcher, dependency lock or target spec requires publication
and qualification of a new target commit. Start new optimization campaigns from
the reviewed substrate or trusted main lifecycle; do not develop on this branch.
"""
    if spec["delivery"].get("qualification_review", {}).get("schema") == "enginetailor.public_text_agent_review.v1":
        setup = """This fixed experiment consumes all212 materialized requests, preserving each
request's output allowance. Export the manifest-bound input bundle and select a
new external evidence directory. Gate, control and benchmark share this directory;
control validates the trajectory produced by gate without another model run.

```bash
export ENGINETAILOR_TARGET_EVIDENCE_DIR=/absolute/path/to/new-text-evidence/benchmark
mkdir -p "$ENGINETAILOR_TARGET_EVIDENCE_DIR"
.venv/bin/python -c 'import json, os; from pathlib import Path; p = Path(os.environ["ENGINETAILOR_TARGET_EVIDENCE_DIR"]).parent / "questions.json"; p.write_text(json.dumps(json.loads(Path("target-spec.json").read_text())["text_agent_inputs"], ensure_ascii=False), encoding="utf-8")'
```

"""
        readme = readme.replace("```bash\n.venv/bin/python run.py check\n",
                                setup + "```bash\n.venv/bin/python run.py check\n", 1)
        example = ".venv/bin/python run.py infer --prompt " + shlex.quote(spec["delivery"]["example_prompt"])
        readme = readme.replace(example,
            '.venv/bin/python run.py infer --questions "$ENGINETAILOR_TARGET_EVIDENCE_DIR/../questions.json" --output "$ENGINETAILOR_TARGET_EVIDENCE_DIR/../answers.json"', 1)
        readme = readme.replace('Inference\nalso accepts `--questions suite.json --output /path/outside/source/answers.json`.',
            'Inference requires the exact exported input bundle and an external output file; single-prompt inference is outside this fixed delivery interface.')
    target_md = f"""# Canonical strict target: {state.target_branch}

- Model: {target['model']}
- Hardware: {target['hardware']}
- Workload: {target['workload']}
- Qualification: {qualification}
- Source commit: `{spec['source_commit']}`
- Previous projection: `{spec.get('previous_projection_commit') or 'none'}`

{selection_note}

This is an orphan-root strict target-source snapshot. Its reachable Git history
excludes the global control, evidence, and knowledge planes. Exact provenance
is bound by `target-spec.json` and `target-manifest.json`.
"""
    return {
        "README.md": readme.encode(),
        "TARGET.md": target_md.encode(),
        "target-spec.json": _canonical_json(spec),
        "AGENTS.md": b"# Published EngineTailor target\n\nThis is an immutable, manifest-bound delivery snapshot. Do not optimize or\nedit source on this target branch. Start/resume work through the main\nrepository's AGENTS.md and docs/TARGET-DELIVERY.md lifecycle.\n\nUse run.py as the supported interface; it binds the qualified implementation.\nInternal registry names do not extend support. Never alter an oracle, fixture,\nmanifest or qualification record to make a check pass. Changed bytes require\na new publication and exact-target qualification from trusted main tooling.\n\nRun python run.py --help for inference, checks and benchmark usage. Hardware\nqualification is attached to the exact Git commit in qualification notes;\nmissing notes mean unverified here. Raw evidence and original answers stay\nin the main repository.\n",
    }


def _reference_relocations(repo: Path, spec: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Copy reviewed helper extractions only when their oracle AST is unchanged.

    Candidate runtime remains pinned to the promoted source. This narrow bridge
    lets a gate stop importing research tools without blessing arbitrary changes
    from newer main. Both helper and consumers are copied as complete Git blobs;
    no target file is rewritten during export. Hardware requalification is still
    mandatory for the resulting commit.
    """
    from orchestrate.change_policy import is_whole_file_protected

    declarations = spec.get("reference_relocations", [])
    if not isinstance(declarations, list):
        raise PublishError("reference_relocations must be a list")
    selected = set(spec["common_runtime_files"])
    result: dict[str, tuple[str, str]] = {}

    def read(ref, path):
        content = _git(repo, "show", f"{ref}:{path}")
        if content.returncode:
            raise PublishError(f"reference relocation cannot read {ref}:{path}")
        try:
            return ast.parse(content.stdout), content.stdout
        except SyntaxError as exc:
            raise PublishError(f"invalid reference module: {path}") from exc

    def dump(node):
        return ast.dump(node, include_attributes=False)

    for row in declarations:
        if not isinstance(row, dict) or set(row) != {"from", "to", "symbol", "consumers"}:
            raise PublishError("reference relocation requires from/to/symbol/consumers")
        old, new = _safe_path(row["from"]), _safe_path(row["to"])
        symbol, consumers = row["symbol"], row["consumers"]
        if not isinstance(symbol, str) or not symbol.isidentifier() or not isinstance(consumers, list) or not consumers:
            raise PublishError("invalid reference relocation symbol or consumers")
        consumers = [_safe_path(p) for p in consumers]
        paths = [old, new, *consumers]
        if old in selected or new not in selected or any(p not in selected for p in consumers):
            raise PublishError("reference relocation must remove the old module and include its closure")
        if len(set(paths)) != len(paths) or any(p in result for p in paths):
            raise PublishError("overlapping reference relocations are not supported")
        if not all(is_whole_file_protected(p) for p in paths):
            raise PublishError("reference relocation cannot replace candidate runtime")
        before, before_text = read(spec["source_commit"], old)
        after, _ = read(spec["delivery_source_commit"], new)
        functions = [n for n in before.body if isinstance(n, ast.FunctionDef) and n.name == symbol]
        if len(functions) != 1:
            raise PublishError("reference relocation requires one original function")
        function = functions[0]
        # Only a module docstring, matching future imports and the exact helper
        # may be introduced. No import-time code or replacement globals.
        body = list(after.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            body.pop(0)
        futures = [n for n in before.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
        expected = [*futures, function]
        if dump(ast.Module(body=body, type_ignores=[])) != dump(ast.Module(body=expected, type_ignores=[])):
            raise PublishError("reference relocation changed helper semantics")
        if function.decorator_list or function.returns or function.args.defaults or any(function.args.kw_defaults):
            raise PublishError("reference relocation requires a self-contained helper")
        if any(a.annotation for a in [*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs,
                                      *([function.args.vararg] if function.args.vararg else []),
                                      *([function.args.kwarg] if function.args.kwarg else [])]):
            raise PublishError("reference relocation does not move evaluated annotations")
        table = symtable.symtable(before_text, old, "exec")
        scope = next(c for c in table.get_children() if c.get_name() == symbol)
        scopes = [scope]
        while scopes:
            current = scopes.pop()
            scopes.extend(current.get_children())
            for item in current.get_symbols():
                if item.is_global() and (item.get_name() not in vars(builtins) or item.get_name() in table.get_identifiers()):
                    raise PublishError("reference relocation depends on module globals")
        old_module = old.removesuffix(".py").replace("/", ".")
        new_module = new.removesuffix(".py").replace("/", ".")
        for path in consumers:
            prior, _ = read(spec["source_commit"], path)
            updated, _ = read(spec["delivery_source_commit"], path)
            count = 0
            for node in ast.walk(updated):
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == new_module:
                    if len(node.names) != 1 or node.names[0].name != symbol:
                        raise PublishError("reference relocation consumer imports another symbol")
                    node.module = old_module
                    count += 1
            if not count or dump(prior) != dump(updated):
                raise PublishError("reference relocation changed consumer semantics")
            result[path] = _tree_blob(repo, spec["delivery_source_commit"], path)
        result[new] = _tree_blob(repo, spec["delivery_source_commit"], new)
    return result


def _build_commit(
    state: Any,
    spec: dict[str, Any],
    previous: str | None,
    *,
    repo: Path,
) -> tuple[str, list[dict[str, str]]]:
    source = spec["source_commit"]
    relocated = _reference_relocations(repo, spec)
    entries: dict[str, tuple[str, str, str]] = {}
    for role, key in (
        ("shared-runtime-closure", "common_runtime_files"),
        ("target-overlay", "overlay_files"),
    ):
        for path in spec[key]:
            if path in entries:
                raise PublishError(f"duplicate target projection path {path}")
            if path in relocated:
                mode, blob = relocated[path]
                entries[path] = (mode, blob, "relocated-reference")
            else:
                mode, blob = _tree_blob(repo, source, path)
                entries[path] = (mode, blob, role)

    standard_generated = {"README.md", "TARGET.md", "AGENTS.md", "target-spec.json", "target-manifest.json", "run.py"}
    for path in spec["generated_source_overrides"]:
        if path in standard_generated:
            continue
        if path in entries:
            raise PublishError(f"generated override duplicates source path {path}")
        if previous is None:
            raise PublishError(
                f"new target cannot carry generated override {path!r} without a previous projection"
            )
        mode, blob = _tree_blob(repo, previous, path)
        entries[path] = (mode, blob, "generated-target-file")

    tools_source = spec["delivery_source_commit"]
    if "CONTRIBUTING.md" in entries:
        raise PublishError("CONTRIBUTING.md is owned by the reviewed repository policy")
    entries["CONTRIBUTING.md"] = (
        *_tree_blob(repo, tools_source, "CONTRIBUTING.md"), "repository-policy"
    )
    for path in spec["delivery"]["tools"]:
        if path in entries or path in standard_generated:
            raise PublishError(f"delivery tool collides with target source: {path}")
        mode, blob = _tree_blob(repo, tools_source, path)
        entries[path] = (mode, blob, "delivery-tool")
    if "run.py" in entries:
        raise PublishError("run.py is owned by the reviewed delivery generator")
    entries["run.py"] = (*_tree_blob(repo, tools_source, "orchestrate/target_entry.py"), "delivery-entry")

    for path, data in _generated_docs(state, spec).items():
        entries[path] = ("100644", _hash_blob(repo, data), "generated-target-file")

    manifest_entries = [
        {"path": path, "mode": mode, "git_blob": blob, "role": role}
        for path, (mode, blob, role) in sorted(entries.items())
    ]
    manifest = {
        "schema_version": 1,
        "branch": state.target_branch,
        "source_commit": source,
        "delivery_source_commit": tools_source,
        "files": manifest_entries,
        "file_count": len(manifest_entries),
        "inventory_sha256": hashlib.sha256(
            _canonical_json(manifest_entries)
        ).hexdigest(),
    }
    entries["target-manifest.json"] = (
        "100644",
        _hash_blob(repo, _canonical_json(manifest)),
        "generated-target-file",
    )

    with tempfile.TemporaryDirectory(prefix="enginetailor-target-index-") as td:
        index_env = dict(os.environ)
        index_env["GIT_INDEX_FILE"] = str(Path(td) / "index")
        empty = _git(repo, "read-tree", "--empty", env=index_env)
        if empty.returncode != 0:
            raise PublishError("cannot initialize target projection index")
        for path, (mode, blob, _role) in sorted(entries.items()):
            _update_index(repo, index_env, mode=mode, blob=blob, path=path)
        tree = _git(repo, "write-tree", env=index_env)
        if tree.returncode != 0:
            raise PublishError("cannot write strict target tree")
    message = (
        f"target({state.target_identity['id']}): strict isolated source root\n\n"
        f"Model: {state.target_identity['model']}\n"
        f"Hardware: {state.target_identity['hardware']}\n"
        f"Workload: {state.target_identity['workload']}\n"
        f"Source: {source}\n"
    )
    commit = _git(repo, "commit-tree", tree.stdout.strip(), input_data=message)
    if commit.returncode != 0:
        detail = (commit.stderr or commit.stdout).strip()[:240]
        raise PublishError(f"cannot create orphan target commit: {detail}")
    return commit.stdout.strip(), manifest_entries


def _structural_validate(repo: Path, commit: str) -> None:
    with tempfile.TemporaryDirectory(prefix="enginetailor-target-validate-") as td:
        checkout = Path(td) / "tree"
        added = _git(repo, "worktree", "add", "--detach", str(checkout), commit)
        if added.returncode != 0:
            raise PublishError("cannot materialize strict target for validation")
        try:
            compile_result = subprocess.run(
                [sys.executable, "-m", "compileall", "-q", "."],
                cwd=str(checkout),
                capture_output=True,
                text=True,
                check=False,
            )
            if compile_result.returncode != 0:
                raise PublishError(
                    "strict target compileall failed: "
                    + (compile_result.stderr or compile_result.stdout)[-400:]
                )
            for action in ("--help", "verify-source"):
                result = subprocess.run([sys.executable, "run.py", action], cwd=checkout, capture_output=True, text=True)
                if result.returncode:
                    raise PublishError(f"target entry {action} failed: {(result.stderr or result.stdout)[-400:]}")
            if (checkout / "enginetailor" / "smoke.py").is_file():
                smoke = subprocess.run(
                    [sys.executable, "-m", "enginetailor.smoke", "--runtime-only"],
                    cwd=str(checkout),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if smoke.returncode != 0:
                    raise PublishError(
                        "strict target smoke failed: "
                        + (smoke.stderr or smoke.stdout)[-500:]
                    )
        finally:
            _git(repo, "worktree", "remove", "--force", str(checkout))


def publish(
    name: str,
    *,
    repo: Path,
    spec_path: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build, structurally validate, and atomically update the strict target ref."""

    with _state.campaign_lock(name):
        state = _state.load(name)
        if state.lifecycle_policy_version < 1:
            raise PublishError("legacy campaigns do not have a strict target lifecycle")
        promotion = state.promotion
        if promotion.get("status") == "existing_source_requalified" or "reuse_proof" in promotion:
            from .existing_source import revalidate
            proof = revalidate(state, repo=repo, spec_path=spec_path)
            import datetime
            if datetime.datetime.now(datetime.timezone.utc) >= state.wall_window()[1]:
                raise PublishError("unchanged-source publication cannot extend the owner hard deadline")
            source = proof["source_commit"]
            spec_path = proof["spec_path"]
        elif promotion.get("status") != "promoted":
            raise PublishError("campaign source must be promoted before target publication")
        else:
            source = str(promotion.get("main_commit", ""))
        if lifecycle.resolve_commit(repo, source) != source:
            raise PublishError("promotion main commit is unavailable")
        ancestor = _git(repo, "merge-base", "--is-ancestor", source, "main")
        if ancestor.returncode != 0:
            raise PublishError("promotion source is not reachable from main")
        spec, previous = _load_spec(
            state,
            repo=repo,
            source_commit=source,
            spec_path=spec_path,
        )
        commit, manifest_entries = _build_commit(state, spec, previous, repo=repo)
        _structural_validate(repo, commit)
        if dry_run:
            return {
                "branch": state.target_branch,
                "candidate_commit": commit,
                "source_commit": source,
                "previous_commit": previous,
                "file_count": len(manifest_entries) + 1,
                "dry_run": True,
            }
        ref = f"refs/heads/{state.target_branch}"
        expected = previous or ("0" * 40)
        updated = _git(repo, "update-ref", ref, commit, expected)
        if updated.returncode != 0:
            detail = (updated.stderr or updated.stdout).strip()[:240]
            raise PublishError(f"target branch moved during publication: {detail}")
        state.promotion.update(
            {
                "publication_status": "published_pending_hardware_requalification",
                "target_commit": commit,
                "target_published_utc": _state.utcnow(),
                "target_file_count": len(manifest_entries) + 1,
            }
        )
        state.promotion.pop("hardware_qualification", None)
        _state.save(state)
        return {
            "branch": state.target_branch,
            "target_commit": commit,
            "source_commit": source,
            "previous_commit": previous,
            "file_count": len(manifest_entries) + 1,
            "qualification": spec["qualification"],
            "dry_run": False,
        }
