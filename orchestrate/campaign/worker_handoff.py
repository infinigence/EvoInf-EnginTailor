"""Worker-side final handoff check.

Run from the task worktree immediately before printing ``TASK-DONE``:

    python -m orchestrate.campaign.worker_handoff --slug <slug>
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from . import collect, direction_outcome, handoff

_RECIPE_OUTCOMES = {"HELD", "DID_NOT_HOLD", "NOT_APPLICABLE"}


def validate_recipe_outcomes(
    worktree: Path,
    result_text: str,
) -> tuple[bool, str]:
    """Bind every task-declared recipe to a structured RESULT outcome."""
    contract_path = worktree / ".task-contract.json"
    if not contract_path.exists():
        return True, "legacy task has no compiled recipe contract"
    try:
        contract = json.loads(contract_path.read_text(errors="strict"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return False, f"cannot read recipe contract: {type(exc).__name__}: {exc}"
    recipe_ids = contract.get("policy", {}).get("recipe_ids", [])
    if not recipe_ids:
        return True, "task declares no recipe consultation contract"
    if not isinstance(recipe_ids, list) or not all(
        isinstance(recipe_id, str) for recipe_id in recipe_ids
    ):
        return False, "compiled policy.recipe_ids must be a string list"

    raw = collect.parse_front_matter(result_text).get("recipe_outcomes", "")
    if not raw:
        if handoff.inconclusive_humanize_stop(worktree, result_text):
            return True, 'recipes remain unassessed in an unchanged archive-only STOP'
        return False, (
            "RESULT front matter must declare recipe_outcomes for: "
            + ", ".join(recipe_ids)
        )
    outcomes: dict[str, str] = {}
    for item in raw.split(";"):
        item = item.strip()
        if not item:
            continue
        match = re.fullmatch(
            r"([a-z0-9][a-z0-9-]*)=(HELD|DID_NOT_HOLD|NOT_APPLICABLE)",
            item,
        )
        if not match:
            return False, (
                "recipe_outcomes entries must use "
                "id=HELD|DID_NOT_HOLD|NOT_APPLICABLE separated by ';'"
            )
        recipe_id, outcome = match.groups()
        if recipe_id in outcomes:
            return False, f"duplicate recipe outcome for {recipe_id}"
        if outcome not in _RECIPE_OUTCOMES:  # defensive; regex is authoritative
            return False, f"invalid recipe outcome {outcome}"
        outcomes[recipe_id] = outcome

    expected = set(recipe_ids)
    actual = set(outcomes)
    if expected != actual:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        details = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if extra:
            details.append("undeclared " + ", ".join(extra))
        return (
            False,
            "recipe_outcomes does not match TASK recipe_ids: "
            + "; ".join(details),
        )
    return True, "all task-declared recipes have structured outcomes"


def validate_direction_outcome(
    worktree: Path,
    result_text: str,
) -> tuple[bool, str]:
    """Bind a v1 RESULT conclusion to its dispatched direction contract."""
    contract_path = worktree / ".task-contract.json"
    if not contract_path.exists():
        return True, "legacy task has no compiled direction contract"
    try:
        contract = json.loads(contract_path.read_text(errors="strict"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return False, f"cannot read direction contract: {type(exc).__name__}: {exc}"
    policy = contract.get("policy", {})
    return direction_outcome.validate_result(
        worktree,
        result_text,
        direction_id=str(policy.get("direction_id") or ""),
        policy_version=int(policy.get("direction_policy_version", 0)),
    )


def validate(worktree: Path, slug: str) -> tuple[bool, str]:
    base_path = worktree / ".task-base"
    try:
        base = base_path.read_text(errors="strict").strip()
    except (OSError, UnicodeError) as exc:
        return False, f"cannot read .task-base: {exc}"
    if not base or any(char.isspace() for char in base):
        return False, ".task-base is empty or malformed"

    head = subprocess.run(
        ["git", "-C", str(worktree), "rev-parse", "--verify", "HEAD^{commit}"],
        capture_output=True,
        text=True,
    )
    if head.returncode != 0:
        return False, f"cannot resolve worker HEAD: {head.stderr.strip()[:160]}"
    candidate = head.stdout.strip()

    change_class, source_change_paths, intent_error = handoff.compiled_change_intent(
        worktree
    )
    if intent_error:
        return False, intent_error

    ahead = subprocess.run(
        ["git", "-C", str(worktree), "rev-list", "--count", f"{base}..{candidate}"],
        capture_output=True,
        text=True,
    )
    if ahead.returncode != 0:
        return False, f"cannot compare HEAD with .task-base: {ahead.stderr.strip()[:160]}"
    try:
        if (
            int(ahead.stdout.strip()) < 1
            and change_class != "measurement"
            and not handoff.unchanged_candidate_stop(
                worktree, slug, base, candidate, change_class
            )
        ):
            return False, "worker branch has no commit after .task-base"
    except ValueError:
        return False, f"invalid rev-list count: {ahead.stdout.strip()!r}"

    boundary_ok, boundary_reason = handoff.artifact_boundary_clean(
        worktree, base, candidate
    )
    if not boundary_ok:
        return False, boundary_reason
    scope_ok, scope_reason = handoff.change_scope_clean(
        worktree,
        base,
        candidate,
        change_class=change_class,
        source_change_paths=source_change_paths,
    )
    if not scope_ok:
        return False, scope_reason

    result = worktree / "RESULT.md"
    if not result.is_file():
        return False, "RESULT.md is missing"
    try:
        result_text = result.read_text(errors="strict")
        nonempty = [
            line.strip()
            for line in result_text.splitlines()
            if line.strip()
        ]
    except (OSError, UnicodeError) as exc:
        return False, f"cannot read RESULT.md: {exc}"
    marker = f"TASK-DONE {slug}"
    if not nonempty or nonempty[-1] != marker:
        return False, f"RESULT.md must end with exact final line: {marker}"
    if (collect.parse_front_matter(result_text).get('execution_inconclusive', '').lower() == 'true'
            and not handoff.inconclusive_humanize_stop(worktree, result_text)):
        return False, 'inconclusive Humanize handoff requires unchanged, clean source and completed cleanup'
    recipes_ok, recipes_reason = validate_recipe_outcomes(worktree, result_text)
    if not recipes_ok:
        return False, recipes_reason
    direction_ok, direction_reason = validate_direction_outcome(
        worktree, result_text
    )
    if not direction_ok:
        return False, direction_reason

    clean, clean_reason = handoff.worktree_inputs_clean(worktree)
    if not clean:
        return False, clean_reason
    lease_ok, lease_reason = handoff.gpu_lease_matches(worktree)
    if not lease_ok:
        return False, lease_reason
    return (
        True,
        (
            f"candidate={candidate[:12]}; report is uncommitted; "
            f"source inputs are clean; {scope_reason}; {recipes_reason}; "
            f"{direction_reason}; "
            f"{lease_reason}"
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="orchestrate.campaign.worker_handoff")
    parser.add_argument("--slug", required=True)
    parser.add_argument("--worktree", default=".")
    args = parser.parse_args(argv)
    ready, reason = validate(Path(args.worktree).resolve(), args.slug)
    if not ready:
        print(f"HANDOFF BLOCKED: {reason}", file=sys.stderr)
        return 1
    print(f"HANDOFF READY: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
