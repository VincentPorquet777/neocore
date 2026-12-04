"""Opt-in sharing: help train NeoSift on real prompts.

Off unless the user says yes (``neocore share on``; setup asks once). When on, each recall that
had memories to choose from adds one row to ``share/queue.jsonl``: the prompt, the end of the
turn before it (what NeoSift reads: the user's previous message and the end of the assistant's
previous reply), the memories recall offered and their scores. Obvious secrets are redacted
first, as everywhere in NeoCore. The reply to the prompt itself, tool output and whole
conversations are never shared. A background sync sends the queue at most once every few hours,
compressed, over HTTPS, in small batches. Each queued row also notes, for this computer only,
its conversation and the ids of what it quotes, so ``neocore forget`` can remove it before it
is sent, and a send drops a row quoting what was forgotten or withdrawn since it was queued;
that note is stripped from every row sent. The turn before may not be stored yet when its row is
queued: its ids are noted all the same (``turn``), and a send lets them through only while each
is live or still not stored at all.

On our side the rows are stored encrypted, graded by an AI model, and used only to train
NeoSift. NeoSift outputs one number per memory and cannot reproduce text. Rows are kept so
later versions can learn from them too, until their sender deletes them: ``neocore share
delete`` removes everything this install sent. Its install id is a random secret kept in
``share/id``; only its hash is stored on our side, and a delete starts a new id.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import secrets
import sqlite3
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Collection
from pathlib import Path
from typing import Any

ENDPOINT = "https://neosift.aiforge.uk"
NOTICE = (
    "Help improve NeoSift? If you say yes, NeoCore sends the prompts it recalls memory for, "
    "the end of the turn before each, the memories it offered and their scores, encrypted, to "
    "the NeoCore team. An AI model "
    "grades them and they are used only to train NeoSift, which outputs scores and cannot "
    "reproduce text. Your content is never used as knowledge, shared or sold. It is stored "
    "encrypted so future versions keep learning from it. Off by default. Stop any time with "
    "`neocore share off`, or remove everything you sent with `neocore share delete`."
)
SEND_EVERY = 6 * 3600  # seconds between uploads (and between retries after a failure)
BATCH_ROWS = 100  # rows per request: small enough for the receiver to take in one go
BATCH_BYTES = 1_500_000
MAX_ITEMS = 64  # memories per row; recall offers about 48
QUEUE_BYTES = 50_000_000  # past this, new rows wait until the queue is sent
ROWS_PER_DAY = 300
MIN_TERMS = 3  # "ok", "continue": nothing to learn from


def folder(home: Path) -> Path:
    return home / "share"


def enabled(config: dict[str, Any]) -> bool:
    return config.get("share") is True


def install_id(home: Path) -> str:
    path = folder(home) / "id"
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        path.parent.mkdir(parents=True, exist_ok=True)
        token = secrets.token_hex(32)
        path.write_text(token, encoding="utf-8")
        return token


def _state(home: Path) -> dict[str, Any]:
    try:
        return json.loads((folder(home) / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_state(home: Path, state: dict[str, Any]) -> None:
    path = folder(home) / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state), encoding="utf-8")


def add(home: Path, *, prompt: str, context: list[dict[str, str]],
        items: list[dict[str, Any]], scores: list[float] | None, model: str,
        conversation: str = "", context_ids: list[str] | tuple[str, ...] = (),
        turn_ids: list[str] | tuple[str, ...] = ()) -> bool:
    """Queue one recall (already redacted text). False when it was skipped. ``local`` (the
    conversation and the ids of the messages and facts the row quotes) stays on this
    computer: ``forget`` finds the row by it, and ``send`` strips it. ``turn_ids``: the turn
    before's message ids, which may not be stored yet."""
    from neocore.assistant.memory import redact
    from neocore.recall import prompt_words

    if not items or prompt_words(prompt) < MIN_TERMS:
        return False
    queue = folder(home) / "queue.jsonl"
    day = time.strftime("%Y-%m-%d", time.gmtime())
    state = _state(home)
    if state.get("day") != day:
        state.update(day=day, rows=0)
    if state["rows"] >= ROWS_PER_DAY or (queue.exists() and queue.stat().st_size > QUEUE_BYTES):
        return False
    users = [c["text"] for c in context if c.get("speaker") == "User"]
    replies = [c["text"] for c in context if c.get("speaker") != "User"]
    # Redact the whole text before cutting it: a cut can split a secret past recognition.
    row = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prompt": redact(prompt)[:3000],
        "user_before": redact(users[-1])[:600] if users else "",
        "reply_before_end": redact(replies[-1])[-800:] if replies else "",
        "scorer": model,
        "items": [{"kind": i["kind"], "text": redact(str(i["text"]))[:900],
                   **({"score": round(scores[k], 4)} if scores else {})}
                  for k, i in enumerate(items[:MAX_ITEMS])],
        "local": {"conversation": conversation,
                  "ids": [str(i["id"]) for i in items[:MAX_ITEMS] if i.get("id")]
                  + [str(i) for i in context_ids] + [str(i) for i in turn_ids],
                  **({"turn": [str(i) for i in turn_ids]} if turn_ids else {})},
    }
    queue.parent.mkdir(parents=True, exist_ok=True)
    with queue.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    state["rows"] += 1
    _save_state(home, state)
    return True


def _post(path: str, body: bytes, headers: dict[str, str], opener: Any) -> dict[str, Any]:
    from neocore import __version__

    # Our own name: the receiver's network blocks the default Python user agent.
    request = urllib.request.Request(ENDPOINT + path, data=body, headers={
        **headers, "User-Agent": f"neocore/{__version__}"})
    with (opener or urllib.request.urlopen)(request, timeout=60) as response:
        return json.load(response)


Line = tuple[bytes, bytes]  # a queued row as kept on this computer, and as sent


def _readable(home: Path, ids: set[str], unstored: Collection[str] = ()) -> set[str]:
    """Of ``ids`` (what queued rows quote: messages and facts), those recall can still read: a
    message whose latest access decision is active, or a fact none of whose sources is withdrawn
    or gone. A forgotten message is deleted, and so are the facts formed from it. ``unstored``:
    message ids that also count while memory has never held them (no row and no decision: the
    turn before a recall, not stored yet)."""
    from neocore.assistant.render import WITHDRAWN

    path = home / "neocore.db"
    if not ids or not path.exists():
        return set()
    wanted = json.dumps(sorted(ids))
    db = sqlite3.connect(str(path), timeout=30)
    from neocore._time import register

    register(db)
    try:
        db.execute("PRAGMA query_only=ON")
        tables = {str(r[0]) for r in db.execute("SELECT name FROM sqlite_master")}
        found = {str(r[0]) for r in db.execute(
            "SELECT evidence_id FROM evidence WHERE evidence_id IN (SELECT value FROM "
            f"json_each(?)) AND evidence_id NOT IN ({WITHDRAWN})", (wanted,))}
        if {"recall_facts", "recall_fact_sources"} <= tables:
            found |= {str(r[0]) for r in db.execute(
                "SELECT fact_id FROM recall_facts f WHERE fact_id IN (SELECT value FROM "
                "json_each(?)) AND NOT EXISTS (SELECT 1 FROM recall_fact_sources s LEFT JOIN "
                "evidence e ON e.evidence_id=s.evidence_id WHERE s.fact_id=f.fact_id AND "
                f"(e.evidence_id IS NULL OR e.evidence_id IN ({WITHDRAWN})))", (wanted,))}
        if unstored:
            found |= {str(r[0]) for r in db.execute(
                "SELECT value FROM json_each(?) WHERE value NOT IN (SELECT evidence_id FROM "
                "evidence) AND value NOT IN (SELECT evidence_id FROM evidence_access)",
                (json.dumps(sorted(unstored)),))}
        return found
    except sqlite3.Error as error:  # tried again at the next sync
        raise OSError(f"memory could not be read ({error})") from error
    finally:
        db.close()


def _quoted(row: Any, key: str = "ids") -> set[str]:
    """The ids of the messages and facts a queued row quotes (none for a row queued before rows
    carried them: forget finds those by their wording). ``key="turn"``: those of the turn
    before, which may not be stored yet."""
    local = row.get("local") if isinstance(row, dict) else None
    return {str(i) for i in local.get(key) or []} if isinstance(local, dict) else set()


def _next_batch(home: Path, sending: Path) -> list[Line]:
    """The next batch, from ``sending`` as it is now: a forget may have taken rows out since the
    last one. Each row as kept and as sent: ``local`` (what forget finds a row by) is stripped
    from the copy that is sent only, so it never leaves this computer and a row that waits for
    the next try is still found by it. A row quoting what recall can no longer read (forgotten,
    withdrawn, gone: a recall that read it before a forget may have queued it after the forget's
    scrub) leaves the file here and is never sent, and so does a line half-written by a process
    that was stopped. Called holding the copies lock."""
    try:
        lines = sending.read_bytes().splitlines()
    except OSError:
        return []
    batch: list[Line] = []
    dropped: set[int] = set()
    size, start = 0, 0
    while start < len(lines) and not batch:
        rows: dict[int, Any] = {}  # the next rows, as many as a batch holds
        end, read = start, 0
        while end < len(lines) and len(rows) < BATCH_ROWS and read <= BATCH_BYTES:
            try:
                rows[end] = json.loads(lines[end])
                read += len(lines[end])
            except ValueError:
                dropped.add(end)
            end += 1
        start = end
        live = _readable(home, set().union(*map(_quoted, rows.values())),
                         set().union(*(_quoted(row, "turn") for row in rows.values())))
        for k, row in rows.items():
            if not _quoted(row) <= live:
                dropped.add(k)
                continue
            sent = lines[k]
            if isinstance(row, dict) and "local" in row:
                row.pop("local")
                sent = json.dumps(row).encode()
            if batch and size + len(sent) > BATCH_BYTES:
                break  # the next batch starts here
            batch.append((lines[k] + b"\n", sent + b"\n"))
            size += len(sent)
    if dropped:
        _write(sending, [line + b"\n" for k, line in enumerate(lines) if k not in dropped])
    elif not batch:
        sending.unlink(missing_ok=True)  # all sent: the next send takes the queue
    return batch


def _take_out(sending: Path, batch: list[Line]) -> None:
    """Rows sent (or refused) leave ``sending``; what a forget took out meanwhile stays out.
    Called holding the copies lock."""
    done = Counter(kept for kept, _ in batch)
    left = []
    for line in sending.read_bytes().splitlines():
        if done[line + b"\n"] > 0:
            done[line + b"\n"] -= 1
            continue
        left.append(line + b"\n")
    _write(sending, left)


def _write(sending: Path, lines: list[bytes]) -> None:
    if not lines:
        sending.unlink(missing_ok=True)
        return
    temporary = sending.with_suffix(".tmp")
    temporary.write_bytes(b"".join(lines))
    temporary.replace(sending)


def send(home: Path, *, force: bool = False, opener: Any = None) -> dict[str, Any]:
    """Send the queue in small batches (at most every ``SEND_EVERY`` seconds unless ``force``).
    A batch the receiver refuses is dropped; a network failure keeps the rest for the next try.
    Each batch is read just before it goes, holding the copies lock a forget's scrub holds too,
    and only what recall can still read goes. Raises OSError when the receiver cannot be
    reached."""
    from neocore.assistant import copies

    queue = folder(home) / "queue.jsonl"
    sending = queue.with_suffix(".sending")  # rows from an interrupted send go first
    state = _state(home)
    if not sending.exists() and (not queue.exists() or queue.stat().st_size == 0):
        return {"sent": 0}
    if not force and time.time() - float(state.get("tried_at") or 0) < SEND_EVERY:
        return {"sent": 0, "waiting": True}
    state["tried_at"] = time.time()
    _save_state(home, state)
    with copies.held(home):
        if not sending.exists():
            queue.replace(sending)  # new rows go to a fresh queue meanwhile
    sent = refused = 0
    headers = {"Content-Type": "application/x-ndjson", "Content-Encoding": "gzip",
               "Authorization": f"Bearer {install_id(home)}"}
    while True:
        with copies.held(home):
            batch = _next_batch(home, sending)
        if not batch:
            break
        try:
            # The receiver names a batch after its content, so a resend never duplicates it.
            body = gzip.compress(b"".join(line for _, line in batch), mtime=0)
            answer = _post("/v1/rows", body, headers, opener)
            if answer.get("stored") is not True:
                raise OSError(f"receiver answered {answer}")
            sent += len(batch)
        except urllib.error.HTTPError as error:
            if error.code in (408, 429) or error.code >= 500:
                raise OSError(f"receiver busy (HTTP {error.code})") from error
            refused += len(batch)  # it will never take this batch: don't retry it for ever
        # A failure above leaves the batch in ``sending`` for the next try.
        with copies.held(home):
            _take_out(sending, batch)
    state = _state(home)
    state["sent_total"] = int(state.get("sent_total") or 0) + sent
    state["refused_total"] = int(state.get("refused_total") or 0) + refused
    _save_state(home, state)
    return {"sent": sent, **({"refused": refused} if refused else {})}


def drop_queue(home: Path) -> None:
    """Forget rows that were never sent."""
    for name in ("queue.jsonl", "queue.sending"):
        (folder(home) / name).unlink(missing_ok=True)


def delete(home: Path, *, opener: Any = None) -> dict[str, Any]:
    """Ask the server to delete every row this install sent, drop the local queue, and start a
    new install id. Raises OSError when the server cannot be reached; the id is kept, so running
    it again finishes the job."""
    drop_queue(home)
    path = folder(home) / "id"
    if not path.exists():
        return {"deleted": 0}
    answer = _post("/v1/delete", b"{}", {"Content-Type": "application/json",
                                         "Authorization": f"Bearer {install_id(home)}"}, opener)
    path.unlink()
    return {"deleted": int(answer.get("deleted") or 0)}


def status(home: Path, config: dict[str, Any]) -> dict[str, Any]:
    queue = folder(home) / "queue.jsonl"
    state = _state(home)
    return {
        "sharing": enabled(config),
        "waiting_rows": queue.read_bytes().count(b"\n") if queue.exists() else 0,
        "sent_total": int(state.get("sent_total") or 0),
        "refused_total": int(state.get("refused_total") or 0),
        # the start of the hash the receiver files this install's rows under
        "install": hashlib.sha256(install_id(home).encode()).hexdigest()[:12]
        if (folder(home) / "id").exists() else None,
    }
