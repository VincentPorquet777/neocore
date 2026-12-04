"""Durable authority and erasure generations for the cards outbox. No timers or model calls."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from neocore.assistant import copies
from neocore.shared import client

STATE = "cards-authority.json"
_GUARD = threading.Lock()
_LOCKS: dict[str, Any] = {}
_LOCAL = threading.local()


@contextmanager
def locked(home: Path, wait: float | None = None) -> Iterator[None]:
    """One reentrant thread/OS lock for cleanup, connection changes and queue mutations."""
    end = time.monotonic() + (client.SEND_SECONDS if wait is None else max(wait, 0.0))
    key = os.path.abspath(home)
    deadlines = _LOCAL.__dict__.setdefault("deadlines", {})
    end = min(end, deadlines.get(key, end))
    if not _GUARD.acquire(timeout=max(0.0, end - time.monotonic())):
        raise TimeoutError("cards queue busy")
    try:
        lock = _LOCKS.setdefault(key, threading.RLock())
    finally:
        _GUARD.release()
    if not lock.acquire(timeout=max(0.0, end - time.monotonic())):
        raise TimeoutError("cards queue busy")
    try:
        owned = _LOCAL.__dict__.setdefault("owned", set())
        if key in owned:
            yield
            return
        with copies.file_lock(home / "cards-outbox.lock", max(0.0, end - time.monotonic())):
            owned.add(key)
            deadlines[key] = end
            try:
                yield
            finally:
                owned.remove(key)
                deadlines.pop(key, None)
    finally:
        lock.release()


def write(home: Path, state: dict[str, Any]) -> None:
    # Caller holds locked(). No card content, credentials or key paths are recorded here.
    temporary = (home / STATE).with_suffix(".tmp")
    temporary.write_text(json.dumps(state), encoding="utf-8")
    temporary.replace(home / STATE)


def refresh(home: Path) -> tuple[dict[str, Any], client.Remote | None, int]:
    """Under locked(): observe the actual connection, invalidating stale/legacy queue entries."""
    # All outbox writers hold this lock. A temporary file found here belongs to an
    # interrupted writer, including a partial or unreadable card: never try to recover it.
    dropped = 0
    for temporary in (home / "cards-outbox").glob("*.tmp"):
        temporary.unlink(missing_ok=True)
        dropped += 1
    remote = client.load(home)
    try:
        authority = client.authority(remote)
    except client.RemoteError:
        authority = ""  # unusable configuration is never an upload authority
    path = home / STATE
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(state, dict) or not isinstance(state.get("generation"), str)
                or not isinstance(state.get("erased"), list)
                or not isinstance(state.get("pending"), dict)):
            raise ValueError("invalid card authority state")
    else:
        state = {"generation": uuid.uuid4().hex, "authority": None, "erased": [], "pending": {}}
    if state.get("authority") != authority:
        state.update(authority=authority, generation=uuid.uuid4().hex)
        for queued in (home / "cards-outbox").glob("*.json"):
            queued.unlink(missing_ok=True)
            dropped += 1
        write(home, state)
    return state, remote, dropped


def ticket(state: dict[str, Any]) -> tuple[str, str]:
    return str(state["generation"]), str(state["authority"])


def matches(selector: str, chat: str) -> bool:
    return chat.startswith(selector[:-1]) if selector.endswith("*") else chat == selector


def erased(state: dict[str, Any], chat: str) -> bool:
    return any(matches(str(selector), chat) for selector in state["erased"])


def valid(home: Path, state: dict[str, Any], expected: tuple[str, str], chat: str, *,
          card: bool = True, seconds: float = client.SEND_SECONDS) -> bool:
    if not expected[1] or ticket(state) != expected or erased(state, chat):
        return False
    # A local inspector forget predating server mode still governs later summaries.
    path = home / "neocore.db"
    if path.exists():
        from neocore.assistant.cards import _forgets, permitted_sql
        from neocore.assistant.render import WITHDRAWN
        try:
            db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True,
                                 timeout=max(0.0, seconds))
        except sqlite3.Error:
            return False
        db.row_factory = sqlite3.Row
        from neocore._time import register

        register(db)
        try:
            def rows(sql: str, args: Any = ()) -> Any:
                return db.execute(sql, args).fetchall()

            if _forgets(rows, chat):
                return False
            if card and rows("SELECT 1 FROM evidence WHERE thread_id=? AND evidence_id IN ("
                             + WITHDRAWN + ") LIMIT 1", (chat,)):
                return False
            if card and not rows("SELECT 1 WHERE " + permitted_sql("?"), (chat,) * 4):
                return False
        except sqlite3.Error:
            return False  # unknown/locked legacy state authorizes no upload
        finally:
            db.close()
    return True
