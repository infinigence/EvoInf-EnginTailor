"""Notify the manager — one short line via ``tmux send-keys``.

The manager runs in tmux session ``enginetailor-mgr-<name>`` (Codex or Claude TUI).
The supervisor injects a compact, human-readable event summary (never a
transcript).  We type the line into the manager's TUI prompt and press Enter
so the manager treats it as an incoming message and re-plans.

Best-effort: if the manager session isn't up (e.g. CLI-only smoke run), we
print the line and return False rather than raising.
"""

from __future__ import annotations

import subprocess
import time

from . import events


def manager_session(name: str) -> str:
    # tmux normalizes dots in created session names and otherwise interprets
    # them as target delimiters in later send-keys calls.
    return f"enginetailor-mgr-{name.replace('.', '_')}"


def _session_exists(session: str) -> bool:
    r = subprocess.run(
        ["tmux", "has-session", "-t", session], capture_output=True, text=True
    )
    return r.returncode == 0


def notify(name: str, message: str, enter: bool = True) -> bool:
    """Send ``message`` to the manager tmux. Returns True if delivered."""
    session = manager_session(name)
    if not _session_exists(session):
        print(f"[notify] manager session {session} not running; message:\n  {message}")
        return False
    # -l = literal, so slashes / spaces are not interpreted as tmux keys.
    subprocess.run(["tmux", "send-keys", "-t", session, "-l", message], check=False)
    if enter:
        # Let the TUI's paste-burst buffer settle. An immediate Enter after a
        # long literal payload can be consumed as a pasted newline, leaving
        # the notification in the composer instead of waking the manager.
        time.sleep(0.5)
        subprocess.run(["tmux", "send-keys", "-t", session, "Enter"], check=False)
    return True


def notify_event(name: str, event: dict) -> bool:
    """Render a compact event and send it to the manager."""
    # The manager has just classified this recipe itself. The durable ledger
    # retains it; echoing a whole inventory back floods the live prompt and
    # delays actionable worker/verification events.
    if event.get("type") == "memory_classified":
        return False
    return notify(name, "EVENT " + events.one_line(event))
