"""One-time passes over copies that earlier versions wrote, run when a memory first starts.

``redact_old_copies``: before 0.3.15 some local copies were written raw, so they may hold a
token or password that memory itself never kept (it keeps every message redacted): the prompts
and texts of pending outcome checks (``pending.jsonl``), learnt-rule quotes
(``preferences.json``, its undo copies and ``preferences.log.jsonl``) and the opt-in NeoSift
share queue (``share/queue.jsonl`` and an interrupted send's ``share/queue.sending``). The pass
runs those fields through the same ``redact`` capture uses, once: ``COPIES_REDACTED`` beside
them says it is done, and running it again changes nothing. Nothing else in those files
changes: a line or file with nothing to redact stays byte for byte, and so does a byte that is
not UTF-8. A file it cannot read never stops a start. No model call.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

COPIES_REDACTED = ".copies-redacted"  # written once the pass went through every file
TRIES = 5  # a file that keeps changing under the pass is left to the next start

Row = dict[str, Any]


def redact_old_copies(home: Path) -> bool:
    """Redact the copies older versions wrote raw, once. True when it ran now. A file it could
    not rewrite (another program holding it) leaves the marker unwritten, so the next start
    tries again; it never stops a start, whatever a file holds."""
    marker = home / COPIES_REDACTED
    if marker.exists():
        return False
    try:
        done = _redact_all(home)
    except Exception:  # noqa: BLE001 - a copy it cannot read must never keep memory from starting
        return False
    if done:
        try:
            marker.write_text("0.3.15\n", encoding="utf-8")
        except OSError:
            return False
    return done


def _redact_all(home: Path) -> bool:
    from neocore.assistant import prefs, share
    from neocore.assistant.memory import redact

    def fields(row: Row, names: tuple[str, ...]) -> Row:
        return {**row, **{n: redact(row[n]) for n in names if isinstance(row.get(n), str)}}

    def pending(row: Row) -> Row:
        row = fields(row, ("prompt",))
        if isinstance(row.get("texts"), list):
            row["texts"] = [redact(t) if isinstance(t, str) else t for t in row["texts"]]
        return row

    def queued(row: Row) -> Row:
        row = fields(row, ("prompt", "user_before", "reply_before_end"))
        if isinstance(row.get("items"), list):
            row["items"] = [fields(i, ("text",)) if isinstance(i, dict) else i
                            for i in row["items"]]
        return row

    return all([
        _lines(home / "pending.jsonl", pending, ascii_only=True),
        _lines(home / prefs.LOG, lambda row: fields(row, ("quote",)), ascii_only=False),
        *(_lines(share.folder(home) / name, queued, ascii_only=True)
          for name in ("queue.jsonl", "queue.sending")),
        _quotes(home / prefs.FILE, redact),
        *(_quotes(copy, redact) for copy in sorted((home / "undo").glob("*/" + prefs.FILE))),
    ])


def _lines(path: Path, redacted: Callable[[Row], Row], *, ascii_only: bool) -> bool:
    """A JSON-lines file, each row through ``redacted``. A changed row is written the way its
    writer writes it (``ascii_only``); every other byte stays as it was, a byte that is not
    UTF-8 (a write cut off, a hand edit) included. Its writers append without a lock, so just
    before the file is replaced it is read again: a line appended meanwhile is kept (and
    redacted too). False when the file could not be read or rewritten, or kept changing."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    temporary = path.with_name(path.name + ".redact-tmp")
    for _ in range(TRIES):
        new = _redacted_lines(data, redacted, ascii_only)
        if new == data:
            return True
        try:
            temporary.write_bytes(new)
            now = path.read_bytes()
            if now == data:
                os.replace(temporary, path)  # written anew: undo copies may be hard links
                return True
        except OSError:
            temporary.unlink(missing_ok=True)
            return False
        data = now  # appended to (or rewritten) meanwhile: again, from what it holds now
    temporary.unlink(missing_ok=True)
    return False


def _redacted_lines(data: bytes, redacted: Callable[[Row], Row], ascii_only: bool) -> bytes:
    lines = data.split(b"\n")  # only "\n": a quote may hold another line break (U+2028)
    for k, line in enumerate(lines):
        body = line.rstrip(b"\r")
        # A byte that is not UTF-8 reads as a stand-in that writes back as the same byte.
        text = body.decode("utf-8", "surrogateescape")
        try:
            row = json.loads(text)
        except ValueError:
            continue  # the empty end, or half-written by a process that was stopped
        if not isinstance(row, dict) or (new := redacted(row)) == row:
            continue
        # Stand-ins must stay raw (not \u escapes) to write back as the bytes they were.
        raw = any("\udc80" <= c <= "\udcff" for c in text)
        try:
            lines[k] = json.dumps(new, ensure_ascii=ascii_only and not raw).encode(
                "utf-8", "surrogateescape") + line[len(body):]
        except UnicodeEncodeError:
            continue  # cannot be written back byte for byte: left as it is
    return b"\n".join(lines)


def _quotes(path: Path, redact: Callable[[str], str]) -> bool:
    """Learnt rules' data (``preferences.json`` or an undo copy of it): each signal's quote and
    the copy a rule keeps of its latest one. Written the way ``prefs`` writes it."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return True
    except ValueError:
        return True  # unreadable as rules (or not UTF-8): left as it is
    except OSError:
        return False
    if not isinstance(data, dict):
        return True
    rules = data.get("prefs")
    changed = False
    for row in [*(data.get("signals") or []), *(rules.values() if isinstance(rules, dict) else [])]:
        if isinstance(row, dict) and isinstance(row.get("quote"), str):
            quote = redact(row["quote"])
            changed |= quote != row["quote"]
            row["quote"] = quote
    return not changed or _replace(path, json.dumps(data, indent=1, ensure_ascii=False))


def _replace(path: Path, text: str) -> bool:
    """Written anew, never in place: an undo copy may be a hard link to the live file or to
    another run's copy."""
    temporary = path.with_name(path.name + ".redact-tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)
        return False
    return True
