"""One durable request allowance shared by an exploration worker and verifier."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile

CASE_IDS = ("eligibility-01-en", "incidents-06-zh", "inventory-008-en",
            "inventory-064-zh", "inventory-128-en", "inventory-024-zh",
            "routing-06-en", "tools-05-zh")
ANCHOR_ID = "inventory-064-zh"
LIMITS = {"total": 20, "worker": 16, "verifier": 4}
_issued = {}
_active = ContextVar("clef_request_claim", default=None)


class RequestBudgetError(ValueError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def schedule(scope):
    events = []
    def add(role, arm, purpose, case_id):
        events.append({"role": role, "arm": arm, "purpose": purpose,
                       "case_id": case_id,
                       "source_commit": scope["baseline_commit" if arm == "A" else "candidate_commit"]})
    add("worker", "A", "warmup", ANCHOR_ID)
    for case_id in CASE_IDS[:6]:
        add("worker", "A", "timed", case_id)
    add("worker", "B", "warmup", ANCHOR_ID)
    for case_id in CASE_IDS[:6]:
        add("worker", "B", "timed", case_id)
    for case_id in CASE_IDS[6:]:
        add("worker", "B", "correctness", case_id)
    for arm in ("B", "A"):
        add("verifier", arm, "warmup", ANCHOR_ID)
        add("verifier", arm, "timed", ANCHOR_ID)
    return events


def validate_scope(scope):
    required = {"round_id", "contract_sha256", "baseline_commit", "candidate_commit",
                "amendment_path", "amendment_sha256", "original_manifest_sha256",
                "environment_sha256", "protocol_sha256", "cases", "limits", "schedule"}
    if set(scope) != required or scope["limits"] != LIMITS:
        raise RequestBudgetError("request scope fields or 20/16/4 allocation differ")
    if not isinstance(scope["round_id"], str) or not scope["round_id"] or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in scope["round_id"]):
        raise RequestBudgetError("invalid round identity")
    for key in required - {"round_id", "amendment_path", "cases", "limits", "schedule"}:
        value = scope[key]
        size = 40 if key.endswith("commit") else 64
        if not isinstance(value, str) or len(value) != size or any(c not in "0123456789abcdef" for c in value):
            raise RequestBudgetError("invalid source or evidence hash: " + key)
    cases = scope["cases"]
    if not isinstance(cases, list) or [c.get("id") for c in cases] != list(CASE_IDS):
        raise RequestBudgetError("the exact eight prospective cases are required")
    for case in cases:
        if set(case) != {"id", "request_sha256", "record_sha256", "encoded_sha256"}:
            raise RequestBudgetError("case identity fields differ")
        for key in ("request_sha256", "record_sha256", "encoded_sha256"):
            value = case[key]
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise RequestBudgetError("invalid case hash")
    if scope["schedule"] != schedule(scope):
        raise RequestBudgetError("request schedule changed")


def _path(path):
    path = Path(path)
    if not path.is_absolute() or path != path.resolve() or path.is_symlink():
        raise RequestBudgetError("request ledger must have one canonical absolute path")
    return path


def _read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise RequestBudgetError("request ledger artifact is missing or aliased")
    return path.read_bytes()


@contextmanager
def _lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RequestBudgetError("request lock is not a regular file")
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _head(path, value):
    fd, name = tempfile.mkstemp(prefix=".request-head-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path.with_name(path.name + ".head.json"))
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _verify(path, scope):
    raw = _read(path)
    if not raw.endswith(b"\n"):
        raise RequestBudgetError("request ledger has an incomplete append")
    try:
        lines = [json.loads(line) for line in raw.splitlines()]
        head = json.loads(_read(path.with_name(path.name + ".head.json")))
    except (ValueError, UnicodeError) as error:
        raise RequestBudgetError("request ledger is malformed") from error
    header = {"schema": "enginetailor.clef-request-budget.v2", "scope": scope}
    if not lines or lines[0] != header or raw.splitlines()[0] != canonical(header):
        raise RequestBudgetError("request ledger source, scope or identity changed")
    previous = digest(header)
    events = lines[1:]
    if len(events) > 20:
        raise RequestBudgetError("request ledger exceeds twenty claims")
    for index, event in enumerate(events):
        content = {k: v for k, v in event.items() if k != "sha256"}
        if (event.get("sequence") != index + 1 or event.get("previous_sha256") != previous
                or event.get("request") != scope["schedule"][index]
                or event.get("sha256") != digest(content)
                or raw.splitlines()[index + 1] != canonical(event)):
            raise RequestBudgetError("request ledger was altered or reordered")
        previous = event["sha256"]
    if head != {"scope_sha256": digest(scope), "claims": len(events), "last_sha256": previous}:
        raise RequestBudgetError("request ledger was truncated, reset or incompletely committed")
    return events


def initialize(path, scope):
    """Create one round exactly once, or validate its existing intact ledger."""
    validate_scope(scope)
    path = _path(path)
    with _lock(path):
        cursor = path.with_name(path.name + ".head.json")
        if path.exists() or cursor.exists():
            return _verify(path, scope)
        header = {"schema": "enginetailor.clef-request-budget.v2", "scope": scope}
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(header) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        _head(path, {"scope_sha256": digest(scope), "claims": 0, "last_sha256": digest(header)})
        return []


def verify(path, scope):
    validate_scope(scope)
    path = _path(path)
    with _lock(path):
        return _verify(path, scope)


@contextmanager
def authorized_call(event):
    """Redeem one local durable claim for exactly one protected predict call."""
    ticket = _issued.pop(event.get("sha256"), None)
    if ticket is None or ticket["event"] != event or _active.get() is not None:
        raise RequestBudgetError("request authorization is missing, reused or nested")
    token = _active.set(ticket)
    try:
        yield
        if not ticket["used"]:
            raise RequestBudgetError("the protected predict boundary did not consume its claim")
    finally:
        _active.reset(token)


def require_authorized_call(record):
    """Protected run.predict hook. Direct exploratory run/bench calls fail here."""
    if not os.environ.get("ENGINETAILOR_REQUEST_BUDGET"):
        return
    ticket = _active.get()
    if (ticket is None or ticket["used"] or ticket["ledger"] != os.environ["ENGINETAILOR_REQUEST_BUDGET"]
            or ticket["event"]["request"]["role"] != os.environ.get("ENGINETAILOR_REQUEST_ROLE", "worker")
            or digest(record) != ticket["record_sha256"]):
        raise RequestBudgetError("actual model request has no unused matching round claim")
    ticket["used"] = True


def claim(path, scope, *, role, arm, case_id, purpose, source_commit):
    """Durably spend the next allowed call before inference; failures are spent."""
    validate_scope(scope)
    path = _path(path)
    request = dict(role=role, arm=arm, case_id=case_id, purpose=purpose, source_commit=source_commit)
    with _lock(path):
        events = _verify(path, scope)
        if len(events) >= 20:
            raise RequestBudgetError("round exhausted: twenty actual-request claims already spent")
        if request != scope["schedule"][len(events)]:
            raise RequestBudgetError("request role, case, source, purpose or order differs from the fixed round")
        if sum(e["request"]["role"] == role for e in events) >= LIMITS[role]:
            raise RequestBudgetError("role request allowance exhausted")
        previous = events[-1]["sha256"] if events else digest({"schema": "enginetailor.clef-request-budget.v2", "scope": scope})
        content = {"sequence": len(events) + 1, "previous_sha256": previous,
                   "request": request, "claimed_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid()}
        event = dict(content, sha256=digest(content))
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(event) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        _head(path, {"scope_sha256": digest(scope), "claims": len(events) + 1, "last_sha256": event["sha256"]})
        case = next(c for c in scope["cases"] if c["id"] == case_id)
        _issued[event["sha256"]] = {"event": event, "ledger": str(path),
                                   "record_sha256": case["record_sha256"], "used": False}
        return event
