#!/usr/bin/env bash
# Project `main` onto the `base` branch: the minimal substrate a brand-new
# target starts from. ``base-manifest.exclude`` classifies what is stripped;
# ``base-manifest.paths`` locks the exact reviewed post-projection inventory.
#
#   bash scripts/make_base.sh                         # publish from main
#   bash scripts/make_base.sh --check --source-ref HEAD # isolated review
#
# The work happens in a throwaway worktree, so your checkout is never touched
# and a dirty tree does not matter — the projection reads the `main` ref, not
# your working files.
#
# `base` moves FORWARD (one "sync to main@sha" commit per run) and is never
# rebuilt from scratch. Each target campaign pins one exact base commit and
# integrates experiments on campaign/<name>. Promotion applies only the
# qualified delta after that pinned commit; it never replays base deletions.
#
# Nobody develops on `base`.  To change its contents, edit the manifest and
# re-run.  `base` is never merged into `main` — it is a projection of it, and
# merging it back would replay its deletions onto main.
set -euo pipefail

START_DIR=$PWD
cd "$(git rev-parse --show-toplevel)"
SOURCE_REF=main
PROFILE=generic
BRANCH=base
PREFIX=EngineTailor-core
CHECK=0
TESTS=0
ARCHIVE=
THIN_H3=
THIN_OMLX=
while [ "$#" -gt 0 ]; do
  case "$1" in
    --check) CHECK=1; shift ;;
    --profile) PROFILE="${2:?--profile requires generic or metal}"; shift 2 ;;
    --thin)
      THIN_H3="${2:?--thin requires local h3.c and oMLX repositories}"
      THIN_OMLX="${3:?--thin requires local h3.c and oMLX repositories}"
      [[ $THIN_H3 = /* ]] || THIN_H3="$START_DIR/$THIN_H3"
      [[ $THIN_OMLX = /* ]] || THIN_OMLX="$START_DIR/$THIN_OMLX"
      shift 3 ;;
    --archive)
      ARCHIVE="${2:?--archive requires a .tar.gz path}"
      [[ $ARCHIVE = /* ]] || ARCHIVE="$START_DIR/$ARCHIVE"
      CHECK=1
      shift 2 ;;
    --tests) TESTS=1; shift ;;
    --source-ref) SOURCE_REF="${2:?--source-ref requires a ref}"; shift 2 ;;
    *) echo "usage: make_base.sh [--profile generic|metal] [--check] [--archive <file.tar.gz>] [--thin <h3-repo> <omlx-repo>] [--tests] [--source-ref <ref>]" >&2; exit 2 ;;
  esac
done
case "$PROFILE" in
  generic) ;;
  metal) BRANCH=base-metal; PREFIX=EngineTailor-metal ;;
  *) echo "make_base: unsupported profile: $PROFILE" >&2; exit 2 ;;
esac
if [[ -n $THIN_H3 && ( $PROFILE != metal || -z $ARCHIVE ) ]]; then
  echo 'make_base: --thin requires --profile metal and --archive' >&2
  exit 2
fi
if [[ -n $ARCHIVE && ( $ARCHIVE != *.tar.gz || -e $ARCHIVE || -L $ARCHIVE ) ]]; then
  echo "make_base: choose a new .tar.gz file: $ARCHIVE" >&2
  exit 2
fi
if [ "$CHECK" -eq 0 ] && [ "$SOURCE_REF" != main ]; then
  echo "make_base: publication reads reviewed main only; use --check for another ref" >&2
  exit 2
fi
EXCLUDE_MANIFEST=base-manifest.exclude
PATH_MANIFEST=base-manifest.paths
git cat-file -e "$SOURCE_REF:$EXCLUDE_MANIFEST" 2>/dev/null || {
  echo "make_base: source lacks $EXCLUDE_MANIFEST" >&2
  exit 1
}
git cat-file -e "$SOURCE_REF:$PATH_MANIFEST" 2>/dev/null || {
  echo "make_base: source lacks $PATH_MANIFEST" >&2
  exit 1
}

MAIN_COMMIT=$(git rev-parse --verify "$SOURCE_REF^{commit}")
MAIN_SHA=$(git rev-parse --short "$MAIN_COMMIT")
MAIN_TREE=$(git rev-parse "$MAIN_COMMIT^{tree}")
EXCLUDE_MANIFEST_SHA=$(git rev-parse "$MAIN_COMMIT:$EXCLUDE_MANIFEST")
PATH_MANIFEST_SHA=$(git rev-parse "$MAIN_COMMIT:$PATH_MANIFEST")

PROFILE_FIELDS=
if [ "$PROFILE" = metal ]; then
  METAL_MANIFEST=base-manifest.metal
  METAL_BLOB=$(git rev-parse --verify "$MAIN_COMMIT:$METAL_MANIFEST")
  PROFILE_FIELDS="  \"profile\": \"metal\", \"metal_manifest_blob\": \"$METAL_BLOB\","
fi

# A fresh clone has only a remote-tracking base. Keep its history and
# verify the profile before using it as the parent of a new projection.
START_POINT=main
if [ "$CHECK" = 0 ]; then
  for ref in "refs/heads/$BRANCH" "refs/remotes/origin/$BRANCH"; do
    git show-ref --verify --quiet "$ref" || continue
    if [[ $ref == refs/remotes/* ]]; then
      START_POINT=$ref
    elif [[ $PROFILE == generic ]]; then
      break
    fi
    "${ENGINETAILOR_PYTHON:-python3}" - "$ref" "$PROFILE" <<'PYVERIFY'
from pathlib import Path
import sys
from orchestrate.campaign.lifecycle import LifecycleError, verify_substrate

ref, profile = sys.argv[1:]
try:
    if verify_substrate(Path.cwd(), ref).get("profile", "generic") != profile:
        raise LifecycleError(f"not a {profile} projection")
except LifecycleError as exc:
    raise SystemExit(f"make_base: preserving {ref} ({exc}); use --check or --archive")
PYVERIFY
  done
fi

WT=$(mktemp -d -t enginetailor-base-XXXXXX)
trap 'git worktree remove --force "$WT" >/dev/null 2>&1 || true' EXIT
if [ "$CHECK" -eq 1 ]; then
  git worktree add -q --detach "$WT" "$MAIN_COMMIT"
else
  if ! git show-ref -q --verify "refs/heads/$BRANCH"; then
    git branch -q "$BRANCH" "$START_POINT"
  fi
  git worktree add -q "$WT" "$BRANCH"
fi

(
  cd "$WT"
  # Take main's tree wholesale, then strip. The only base-owned path is the
  # generated source receipt below; it makes freshness machine-checkable even
  # when a main commit changes only excluded campaign/run evidence.
  git rm -rqf --ignore-unmatch -- .
  git checkout -q "$MAIN_COMMIT" -- .
  while read -r pat; do
    [[ -z $pat || $pat == \#* ]] && continue
    # -f because `git checkout main -- .` above stages these paths as additions
    # relative to base's HEAD, and plain `git rm` refuses to touch them.
    # shellcheck disable=SC2086 -- globs and pathspec magic are intentional
    git rm -rqf --ignore-unmatch -- $pat
  done < <(sed 's/[[:space:]]*$//' "$EXCLUDE_MANIFEST")
  if [ "$PROFILE" = metal ]; then
    git --literal-pathspecs checkout -q "$MAIN_COMMIT" -- "$METAL_MANIFEST"
    additions=()
    while IFS= read -r path || [[ -n $path ]]; do
      [[ -z $path || $path == \#* ]] && continue
      additions+=("$path")
    done < "$METAL_MANIFEST"
    git --literal-pathspecs checkout -q "$MAIN_COMMIT" -- "${additions[@]}"
  fi
  # Two reviewed presentation overlays. Runtime, oracle and judge bytes are
  # never generated. The receipt binds each source blob and destination path.
  GENERATED='{}'
  if [ -f docs/SUBSTRATE.md ] && [ -f environments/requirements-substrate.txt ]; then
    cp docs/SUBSTRATE.md README.md
    cp environments/requirements-substrate.txt requirements.txt
    GUIDE_BLOB=$(git rev-parse "$MAIN_COMMIT:docs/SUBSTRATE.md")
    REQUIREMENTS_BLOB=$(git rev-parse "$MAIN_COMMIT:environments/requirements-substrate.txt")
    GENERATED="{\"README.md\":{\"source_path\":\"docs/SUBSTRATE.md\",\"blob\":\"$GUIDE_BLOB\"},\"requirements.txt\":{\"source_path\":\"environments/requirements-substrate.txt\",\"blob\":\"$REQUIREMENTS_BLOB\"}}"
  fi
  printf '%s\n' \
    '{' \
    '  "schema_version": 2,' \
    "  \"source_commit\": \"$MAIN_COMMIT\"," \
    "  \"source_tree\": \"$MAIN_TREE\"," \
    "  \"exclude_manifest_blob\": \"$EXCLUDE_MANIFEST_SHA\"," \
    "  \"path_manifest_blob\": \"$PATH_MANIFEST_SHA\"," \
    "$PROFILE_FIELDS" \
    "  \"generated_files\": $GENERATED" \
    '}' > .base-source.json
  git add -A

  # A negative manifest alone can silently admit a new target-specific file
  # when its name misses every exclusion glob. Lock the complete projected
  # inventory so each added/removed base path is an explicit owner decision.
  EXPECTED_PATHS=$(mktemp -t enginetailor-base-expected-XXXXXX)
  ACTUAL_PATHS=$(mktemp -t enginetailor-base-actual-XXXXXX)
  trap 'rm -f -- "$EXPECTED_PATHS" "$ACTUAL_PATHS"' EXIT
  sed -e 's/[[:space:]]*$//' -e '/^[[:space:]]*#/d' -e '/^[[:space:]]*$/d' \
    "$PATH_MANIFEST" > "$EXPECTED_PATHS"
  if ! LC_ALL=C sort -c "$EXPECTED_PATHS" 2>/dev/null; then
    echo "make_base: base-manifest.paths must be bytewise sorted" >&2
    exit 1
  fi
  if [ "$PROFILE" = metal ]; then
    printf '%s\n' "${additions[@]}" > "$ACTUAL_PATHS"
    LC_ALL=C sort -c "$ACTUAL_PATHS" || exit 1
    cat "$ACTUAL_PATHS" >> "$EXPECTED_PATHS"
    LC_ALL=C sort -o "$EXPECTED_PATHS" "$EXPECTED_PATHS"
  fi
  DUPLICATES=$(LC_ALL=C uniq -d "$EXPECTED_PATHS")
  if [ -n "$DUPLICATES" ]; then
    echo "make_base: duplicate path inventory entries:" >&2
    echo "$DUPLICATES" >&2
    exit 1
  fi
  git ls-files | LC_ALL=C sort > "$ACTUAL_PATHS"
  if ! diff -u "$EXPECTED_PATHS" "$ACTUAL_PATHS"; then
    echo "make_base: projection inventory changed" >&2
    echo "classify target files in base-manifest.exclude or review base-manifest.paths" >&2
    exit 1
  fi
  PROJECTED_TREE=$(git write-tree)
  # Verify the actual projected checkout, not the multi-model source tree.
  # Minimal Git fixtures in lifecycle tests have no enginetailor package.
  if [ -f enginetailor/smoke.py ]; then
    "${ENGINETAILOR_PYTHON:-python3}" scripts/check_markdown_links.py
    "${ENGINETAILOR_PYTHON:-python3}" -m enginetailor.smoke
    "${ENGINETAILOR_PYTHON:-python3}" -m enginetailor.substrate
    if [ "$TESTS" -eq 1 ]; then
      "${ENGINETAILOR_PYTHON:-python3}" -m pytest -q tests
    fi
  fi
  if [[ -n $ARCHIVE ]]; then
    mkdir -p "$(dirname "$ARCHIVE")"
    git archive --format=tar.gz --prefix="$PREFIX/" --output="$WT/core.tar.gz" "$PROJECTED_TREE"
    if [[ -n $THIN_H3 ]]; then
      git show "$MAIN_COMMIT:scripts/metal_sources.py" > "$WT/metal_sources.py"
      "${ENGINETAILOR_PYTHON:-python3}" "$WT/metal_sources.py" --pack-from "$WT/core.tar.gz" \
        --h3 "$THIN_H3" --omlx "$THIN_OMLX" "$ARCHIVE"
    else
      mv -n "$WT/core.tar.gz" "$ARCHIVE"
      test ! -e "$WT/core.tar.gz"
    fi
    echo "make_base: wrote $ARCHIVE"
  fi
  if [ "$CHECK" -eq 1 ]; then
    echo "make_base: CHECK PASS from $SOURCE_REF@$MAIN_SHA; $BRANCH was not changed"
    exit 0
  fi
  if git diff --cached --quiet HEAD; then
    echo "make_base: $BRANCH already matches main@${MAIN_SHA}"
    exit 0
  fi
  git commit -qm "$BRANCH: sync to main@${MAIN_SHA}"
  echo "make_base: $BRANCH -> $(git rev-parse --short HEAD) (from main@${MAIN_SHA})"
)

if [ "$CHECK" -eq 1 ]; then
  exit 0
fi

cat <<EOF

next:
  git worktree add --detach ../enginetailor-check $BRANCH && (cd ../enginetailor-check && python -m enginetailor.smoke)
  python -m orchestrate.campaign.cli init --substrate-ref $BRANCH --name <name> --target-id <target-id> \
    --objective <objective.md>
EOF
