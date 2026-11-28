#!/usr/bin/env bash
# Refresh local copies of Claude/Codex EngineTailor worker traces into runs/worker-traces/
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$REPO/runs/worker-traces"
mkdir -p "$DEST/claude" "$DEST/codex" "$DEST/tmux-panes"

# Claude project dirs are named after the worktree path with '/' -> '-'.
HOME_SLUG="${HOME//\//-}"
REPO_SLUG="${REPO//\//-}"
for src in "$HOME"/.claude/projects/"$HOME_SLUG"-enginetailor-* \
           "$HOME"/.claude/projects/"$REPO_SLUG"; do
  [ -d "$src" ] || continue
  name=$(basename "$src")
  pretty=${name#"$HOME_SLUG"-}
  rsync -a "$src/" "$DEST/claude/$pretty/"
done

python3 - "$DEST/codex" <<'PY'
import sys, shutil
from pathlib import Path
dest = Path(sys.argv[1]); dest.mkdir(parents=True, exist_ok=True)
src_root = Path.home()/'.codex'/'sessions'
keys = ('enginetailor-qwen', 'EngineTailor', 'enginetailor-qwen3', str(Path.home()/'enginetailor-'))
copied=[]
for f in sorted(src_root.rglob('*.jsonl')):
    raw = f.read_bytes()
    blob = raw[:65536].decode('utf-8','ignore') + (raw[-32768:].decode('utf-8','ignore') if len(raw)>65536 else '')
    if any(k in blob for k in keys):
        out = dest / f.relative_to(src_root)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, out)
        copied.append(f'{f.stat().st_size}\t{f.relative_to(src_root)}')
(dest/'COPIED.txt').write_text('\n'.join(copied)+'\n')
print(f'codex: {len(copied)} files')
PY

# live panes
tmux ls 2>/dev/null | awk -F: '/^enginetailor-/{print $1}' | while read -r sess; do
  tmux capture-pane -t "$sess" -p -S -5000 > "$DEST/tmux-panes/${sess}.txt" || true
done

echo "synced -> $DEST ($(du -sh "$DEST" | awk '{print $1}'))"
