"""A device on a memory server: what the hooks and the MCP server use once ``neocore connect``
wrote ``remote.json`` in the memory folder.

``remote.json``::

    {"url": "https://memory.example.com", "key_file": "~/.neocore/memory.key"}
    {"url": "http://127.0.0.1:18890", "key_file": "...", "ssh_host": "myvps",
     "socket": "/home/alex/.neocore/memserver/http.sock"}      # no open port: an SSH forward
    {"url": "...", "key_file": "...", "upload": false}           # tools only, sends no turns

Recall fails open: any error means no memory for that prompt, never a blocked prompt. Capture
reads the same Claude Code and Codex transcripts as local mode, with its own offsets, redacts each
turn on this machine, and moves an offset only after the server confirmed the batch: while the
server is away the transcript itself is the queue. Removing ``remote.json`` returns to local mode.

This module stays light: it runs inside every prompt hook and loads no embedder. Upload bans
are checked through a read-only connection, without opening or migrating a writable store.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from neocore.shared.keys import read_key_file

REMOTE = "remote.json"
UPLOAD_OFFSETS = "upload_offsets.json"
BATCH_TURNS = 200
BATCH_BYTES = 3_000_000  # the server accepts 4 MB per request
RETURN_RESERVE = 0.3  # seconds kept for the answer to travel back
TUNNEL_WAIT = 3.0  # at most this long for a freshly started SSH forward
MAX_REPLY = 4_000_000
SEND_SECONDS = 10.0  # cleanup waits at most one bounded in-flight upload


class RemoteError(Exception):
    """A failed call to the memory server; the message is a short reason without memory text."""


@dataclass(frozen=True)
class Remote:
    url: str
    key_file: str
    ssh_host: str = ""
    socket: str = ""
    valid: bool = True
    upload: bool = True  # False: tools only, this machine's transcripts are never sent

    @property
    def port(self) -> int:
        return urlsplit(self.url).port or 0


def load(home: Path) -> Remote | None:
    """The server this device uses, or None in local mode (no ``remote.json``). A file that is
    there but unusable gives an invalid ``Remote``: recall then fails open rather than quietly
    falling back to a local store the server replaced."""
    path = home / REMOTE
    if not path.is_file():
        return None
    config = _read_json(path)
    url = str(config.get("url") or "")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return Remote("", "", valid=False)
    return Remote(url=url.rstrip("/"), key_file=str(config.get("key_file") or ""),
                  ssh_host=str(config.get("ssh_host") or ""),
                  socket=str(config.get("socket") or ""),
                  upload=config.get("upload", True) is not False)


# -- transport ----------------------------------------------------------------------------------


def ensure_tunnel(home: Path, remote: Remote, wait: float = 0.0) -> bool:
    """Only an owned forward verified for this destination authorizes a request."""
    from neocore.shared import tunnel

    return tunnel.ensure(home, remote, wait)


def _call(remote: Remote, method: str, path: str, body: Any, key: str,
          seconds: float) -> Any:
    """One JSON request that cannot outlive ``seconds``. Raises ``RemoteError`` (a short reason)
    or ``TimeoutError``."""
    from neocore.shared import tunnel
    from neocore.shared.transport import request

    try:
        status, data = request(remote.url, method, path, body, key, seconds, MAX_REPLY,
                               tunnel.verifier(remote))
        if status != 200:
            raise RemoteError(f"http{status}")
        return data
    except RemoteError:
        raise
    except Exception as error:
        if isinstance(error, TimeoutError):
            raise TimeoutError("deadline") from error
        raise RemoteError(type(error).__name__) from error


def _key(remote: Remote) -> str:
    if not remote.valid:
        raise RemoteError("config")
    key = read_key_file(remote.key_file)
    if not key:
        raise RemoteError("no-key")
    return key


def authority(remote: Remote | None, key: str | None = None) -> str:
    """One-way identity of a server, SSH destination and key; never the credential itself."""
    if remote is None:
        return ""
    secret = _key(remote) if key is None else key
    identity = [remote.url.rstrip("/"), remote.ssh_host, remote.socket,
                hashlib.sha256(secret.encode()).hexdigest()]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


# -- recall -------------------------------------------------------------------------------------


def _session_state(home: Path, transcript: str, host: str) -> tuple[str, dict[str, Any] | None]:
    """When the asking chat was last compacted, and its latest finished turn: both read from its
    own transcript here, since the server cannot see it."""
    from neocore.assistant.memory import _Compactions, last_turn

    path = home / "compactions.json"
    compactions = _Compactions()
    for name, value in _read_json(path).items():
        if isinstance(value, list) and len(value) == 2:
            compactions._seen[name] = (int(value[0]), str(value[1]))
    since = compactions.last(transcript)
    with contextlib.suppress(OSError):  # scanned from where the last prompt stopped
        _write_json(path, dict(list(compactions._seen.items())[-100:]))
    turn = last_turn(transcript, host)
    return since, (None if turn is None else _shown(turn))


def _shown(turn: Any) -> dict[str, Any]:
    """A finished turn as the server reads it, secrets redacted here."""
    from neocore.assistant.memory import ACTION_CHARACTERS, redact

    shown = asdict(turn)
    shown["user"], shown["assistant"] = redact(turn.user)[:20_000], redact(turn.assistant)[:20_000]
    shown["actions"] = [redact(a)[:ACTION_CHARACTERS] for a in turn.actions]
    return shown


def ask(remote: Remote, home: Path, query: str, session: str, host: str, transcript: str = "",
        *, seconds: float = 6.0, since: str | None = None, last: Any = None,
        request_id: str = "", ack: bool = False, unicode_replacements: int = 0,
        timing: dict[str, int] | None = None) -> dict[str, Any]:
    """``{"text", "notice", "state", "error"}`` from the server, within ``seconds``. Never
    raises: ``error`` says why there is no memory. A host without a transcript file (Hermes)
    passes its own ``since`` (its last compaction) and ``last`` finished turn instead.

    ``ack``: the caller confirms delivery with ``acknowledge(answer, home)`` once it printed the
    text; only then does its chat hold what was shown. Without it the server counts what it
    sent in time as delivered."""
    from neocore.assistant.memory import redact
    from neocore.assistant.render import normalize_request

    started = time.monotonic()
    end = started + seconds
    request_id = request_id or uuid.uuid4().hex
    try:
        query, replaced = (normalize_request(query) if _read_json(home / "config.json").get(
            "normalize_request_text", True) is not False else (query, 0))
        if since is None:
            since, last = _session_state(home, transcript, host)
        elif last is not None:
            last = _shown(last)
        left = end - time.monotonic()
        reply = _post(remote, home, "/v1/recall", {
            "query": redact(query), "host": host, "exclude_session": session, "since": since,
            "last_turn": last, "sent_epoch": time.time(),
            "deadline_epoch": time.time() + left - RETURN_RESERVE,
            "request_id": request_id, "protocol": 2 if ack else 1,
            "unicode_replacements": replaced + unicode_replacements,
            "timing": {**(timing or {}),
                       "hook_prepare": round((time.monotonic() - started) * 1000)},
        }, left)
        if not isinstance(reply, dict):
            raise RemoteError("bad-reply")
        if time.monotonic() >= end:
            raise TimeoutError("deadline")
        text = str(reply.get("text") or "")
        receipt = reply.get("receipt") if isinstance(reply.get("receipt"), dict) else {}
        return {"text": text, "notice": "", "state": str(reply.get("state") or "ok"),
                "error": reply.get("error"), "receipt": receipt, "request_id": request_id,
                "_deadline": end, "_remote": remote}
    except TimeoutError:
        return {"text": "", "notice": "", "state": "deadline", "error": "late"}
    except RemoteError as error:
        return {"text": "", "notice": "", "state": "error", "error": str(error)}
    except Exception as error:  # fail open, whatever it was
        return {"text": "", "notice": "", "state": "error", "error": type(error).__name__}


ACK_SECONDS = 0.5


def acknowledge(answer: dict[str, Any], home: Path) -> bool:
    """Tell the server the answer of ``ask(..., ack=True)`` was printed (``POST /v1/ack``), within
    one short allowance that never outlasts the hook. Never raises."""
    remote, receipt = answer.get("_remote"), answer.get("receipt") or {}
    if not isinstance(remote, Remote) or not receipt.get("request_id"):
        return False
    end = min(float(answer.get("_deadline") or 0) + float(receipt.get("ack_grace_seconds", 3.0)),
              time.monotonic() + ACK_SECONDS,
              float(answer.get("_hook_deadline") or float("inf")))
    try:
        reply = _post(remote, home, "/v1/ack",
                      {"request_id": receipt["request_id"],
                       "text_sha256": str(receipt.get("text_sha256") or "")},
                      end - time.monotonic())
    except (RemoteError, TimeoutError):
        return False
    return isinstance(reply, dict) and reply.get("acked") is True


def _post(remote: Remote, home: Path, path: str, body: Any, seconds: float,
          expected_authority: str = "", expected_generation: str = "", *,
          method: str = "POST") -> Any:
    """POST ``body`` within ``seconds`` in all, the wait for a freshly started SSH forward
    included (a hook's own deadline holds). Raises like ``_call``."""
    from neocore.assistant import card_queue as queue

    upload = path in ("/v1/capture", "/v1/forget") or (
        path == "/v1/cards" and not body.get("check"))
    seconds = min(seconds, SEND_SECONDS)
    end = time.monotonic() + seconds
    if seconds <= 0:
        raise TimeoutError("deadline")

    def send(payload: Any) -> Any:
        from neocore.shared import tunnel

        if time.monotonic() >= end:
            raise TimeoutError("deadline")
        with tunnel.authorized(home, remote):
            return _call(remote, method, path, payload, key, end - time.monotonic())
    # Tunnel preparation may wait; its result authorizes nothing. The final check, credential
    # read and request all share cleanup's lock. A retained Remote/key cannot outlive disconnect.
    with queue.locked(home, max(0.0, end - time.monotonic())):
        key = _key(remote)
        state, current, _ = queue.refresh(home)
        expected = (expected_generation or state["generation"],
                    expected_authority or authority(remote, key))
        if current != remote or queue.ticket(state) != expected:
            raise RemoteError("connection changed")
        if not ensure_tunnel(home, remote, min(TUNNEL_WAIT, end - time.monotonic())):
            raise RemoteError("tunnel")
        state, current, _ = queue.refresh(home)
        if current != remote or queue.ticket(state) != expected:
            raise RemoteError("connection changed")
        if time.monotonic() >= end:
            raise TimeoutError("deadline")
        if upload and path != "/v1/forget" and not current.upload:
            raise RemoteError("tools-only")
        if path == "/v1/capture":
            original = body["turns"]
            permitted = [queue.valid(home, state, expected,
                                     f"{turn['host']}:{turn['session_id']}", card=False,
                                     seconds=max(0.0, end - time.monotonic()))
                         for turn in original]
            batch = [turn for turn, ok in zip(original, permitted) if ok]
            reply = send({"turns": batch}) if batch else {"results": []}
            if not isinstance(reply, dict):
                raise RemoteError("bad-reply")
            results = reply.get("results")
            if results is None and all(permitted):
                return reply  # compatibility with older servers' aggregate-only replies
            if not isinstance(results, list) or len(results) != len(batch):
                raise RemoteError("bad-reply")
            sent = iter(results)
            results = [next(sent) if ok else {"status": "rejected"} for ok in permitted]
            return {"results": results, **{status: sum(
                isinstance(result, dict) and result.get("status") == status for result in results)
                for status in ("captured", "duplicate", "rejected")}}
        if upload and path == "/v1/cards" and not queue.valid(
                home, state, expected, f"{body['host']}:{body['session_id']}",
                seconds=max(0.0, end - time.monotonic())):
            return {"status": "forgotten"}
        return send(body)


def mcp(remote: Remote, home: Path, message: dict[str, Any], *, seconds: float = 20.0) -> Any:
    """One MCP JSON-RPC message forwarded to the server, all within ``seconds``; a JSON-RPC
    error when it cannot be reached, so the AI hears why instead of waiting."""
    try:
        return _post(remote, home, "/mcp", message, seconds)
    except (RemoteError, TimeoutError) as error:
        reason = "the server took too long" if isinstance(error, TimeoutError) else str(error)
        return {"jsonrpc": "2.0", "id": message.get("id"),
                "error": {"code": -32000, "message": f"memory unavailable: {reason}"}}


# -- capture ------------------------------------------------------------------------------------


def prepare(turn: Any) -> dict[str, Any] | None:
    """What leaves this machine for one turn, secrets redacted here. None for a turn the store
    would refuse anyway (no ids, or a throwaway temp folder)."""
    from neocore.assistant.memory import (
        ACTION_CHARACTERS,
        ASSISTANT_CHARACTERS,
        USER_CHARACTERS,
        is_scratch_project,
        redact,
    )

    if not (turn.session_id and turn.turn_id) or is_scratch_project(turn.project):
        return None
    sent = asdict(turn)
    sent["user"] = redact(turn.user)[:USER_CHARACTERS]
    sent["assistant"] = redact(turn.assistant)[:ASSISTANT_CHARACTERS]
    sent["actions"] = [redact(a)[:ACTION_CHARACTERS] for a in turn.actions]
    return sent


def send_card(remote: Remote, home: Path, card: dict[str, Any], *,
              seconds: float = 10.0, expected_authority: str = "",
              expected_generation: str = "") -> str:
    """Send one chat card (``neocore.assistant.cards``), secrets redacted here; the server files
    it under the key's write scope. ``captured``, ``duplicate``, ``forgotten``, ``rejected`` or
    ``error``; never raises. ``cards.keep`` holds a card that could not be sent in its outbox
    and tries it again on a later hook run."""
    from neocore.assistant.memory import redact

    sent = {k: redact(str(card.get(k) or "")) if k in ("text", "title") else str(card.get(k) or "")
            for k in ("host", "session_id", "title", "as_of", "source", "text", "started_at")}
    if card.get("historical") is True:
        status, _ = card_status(remote, home, host=sent["host"], session_id=sent["session_id"],
                                started_at=sent["started_at"], historical=True, seconds=seconds)
        if status != "ok":
            return "error" if status == "unchecked" else status
        sent["historical"] = True
    try:
        reply = _post(remote, home, "/v1/cards", sent, seconds, expected_authority,
                       expected_generation)
    except (RemoteError, TimeoutError, ValueError):
        return "error"
    return str(reply.get("status") or "error") if isinstance(reply, dict) else "error"


def forget_chat(remote: Remote, home: Path, *, conversation: str, request_id: str,
                reason: str = "", dry_run: bool = False, expected_authority: str = "",
                messages: list[str] | None = None,
                expected_generation: str = "",
                seconds: float = 10.0) -> dict[str, Any]:
    """Idempotent, write-scope erasure on the authoritative server. No local success on error."""
    try:
        reply = _post(remote, home, "/v1/forget", {
            "conversation": conversation, "request_id": request_id, "reason": reason,
            "dry_run": dry_run, **({"messages": messages} if messages is not None else {})},
            seconds, expected_authority, expected_generation)
    except (RemoteError, TimeoutError):
        return {"status": "pending"}
    return reply if isinstance(reply, dict) else {"status": "pending"}


def card_status(remote: Remote, home: Path, *, host: str, session_id: str,
                seconds: float = 10.0, started_at: str = "",
                historical: bool = False) -> tuple[str, str]:
    """Before a card is written from a chat's messages: what the server holds for the chat
    (``cards.status_of``): ``ok`` with its current card the key may read, ``forgotten`` or
    ``withdrawn``; ``unchecked`` when the server cannot say (away, or too old to know the
    question). Never raises."""
    try:
        reply = _post(remote, home, "/v1/cards",
                      {"check": True, "host": host, "session_id": session_id,
                       "started_at": started_at, **({"historical": True} if historical else {})},
                      seconds)
    except (RemoteError, TimeoutError):
        return "unchecked", ""
    if historical and (not isinstance(reply, dict) or reply.get("historical") is not True):
        return "unchecked", ""  # older servers cannot attest historical-summary authority
    status = reply.get("status") if isinstance(reply, dict) else None
    if status not in ("ok", "forgotten", "withdrawn") and not (historical and status == "rejected"):
        return "unchecked", ""
    previous = reply.get("previous") if status == "ok" else ""
    return str(status), previous if isinstance(previous, str) else ""


def send_turns(remote: Remote, home: Path, turns: list[Any], *,
               seconds: float = 30.0) -> dict[str, Any]:
    """Send finished turns a host holds in memory (Hermes has no transcript file to upload
    from). ``{"captured", "duplicate", "rejected", "error"}``; never raises."""
    counts: dict[str, Any] = {"captured": 0, "duplicate": 0, "rejected": 0, "error": None}
    from neocore.assistant import card_queue as queue
    from neocore.assistant import cards

    end = time.monotonic() + min(seconds, SEND_SECONDS)
    try:
        cards.send_pending(home, remote, seconds=max(0.0, end - time.monotonic()))
        with queue.locked(home, max(0.0, end - time.monotonic())):
            state, current, _ = queue.refresh(home)
            if current != remote:
                raise RemoteError("connection changed")
            expected = queue.ticket(state)
    except (RemoteError, TimeoutError, ValueError, OSError) as error:
        counts["error"] = type(error).__name__
        return counts
    if not remote.upload:
        counts["error"] = "tools-only"
        return counts
    batch = [sent for sent in (prepare(turn) for turn in turns) if sent is not None]
    counts["rejected"] = len(turns) - len(batch)
    if not batch:
        return counts
    try:
        reply = _post(remote, home, "/v1/capture", {"turns": batch},
                       end - time.monotonic(), expected[1], expected[0])
    except (RemoteError, TimeoutError, ValueError, OSError) as error:
        counts["error"] = str(error) or "timeout"
        return counts
    for status in ("captured", "duplicate", "rejected"):
        counts[status] += int(reply.get(status) or 0) if isinstance(reply, dict) else 0
    return counts


def upload_new(remote: Remote, home: Path, *, keep: Callable[[], None] | None = None,
               seconds: float = 600.0) -> dict[str, Any]:
    """Send the turns added to each transcript since ``upload_offsets.json``. An offset moves
    only after the server answered for the batch ending there; a failure stops the run with the
    offsets where they were, and the next run picks up from the transcripts."""
    from neocore.assistant import card_queue as queue
    from neocore.assistant import cards
    from neocore.assistant.memory import ReadGuard, transcript_sources

    counts: dict[str, Any] = {"captured": 0, "duplicate": 0, "rejected": 0, "skipped": 0,
                              "error": None}
    end = time.monotonic() + seconds
    try:
        cards.send_pending(home, remote, seconds=min(seconds, SEND_SECONDS))
        with queue.locked(home, max(0.0, min(SEND_SECONDS, end - time.monotonic()))):
            state, current, _ = queue.refresh(home)
            if current != remote:
                raise RemoteError("connection changed")
            expected = queue.ticket(state)
    except (RemoteError, TimeoutError, ValueError, OSError) as error:
        counts["error"] = type(error).__name__
        return counts
    if not remote.upload:
        counts["error"] = "tools-only"
        return counts
    state_path = home / UPLOAD_OFFSETS
    state = _read_json(state_path)

    def send(batch: list[dict[str, Any]]) -> bool:
        try:
            reply = _post(remote, home, "/v1/capture", {"turns": batch},
                          min(SEND_SECONDS, end - time.monotonic()), expected[1], expected[0])
        except (RemoteError, TimeoutError, ValueError, OSError) as error:
            counts["error"] = str(error) or "timeout"
            return False
        results = reply.get("results") if isinstance(reply, dict) else None
        if not isinstance(results, list) or len(results) != len(batch):
            counts["error"] = "bad-reply"
            return False
        for result in results:
            status = str(result.get("status")) if isinstance(result, dict) else ""
            if status not in ("captured", "duplicate", "rejected"):
                counts["error"] = "bad-reply"
                return False
            counts[status] += 1
        return True

    guard = ReadGuard(home)
    for _host, root, reader in transcript_sources():
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.jsonl")):
            name = str(path)
            try:
                size = path.stat().st_size
            except OSError:
                continue
            start = int(state.get(name, 0))
            if start > size:
                # The app rewrote this transcript shorter (Claude Code does on long chats): the
                # old offset points past its end and would skip the chat for good. Read it again
                # from the start; the server answers "duplicate" for turns it already holds.
                start = 0
            if start >= size or guard.skip(name, start, size):
                continue
            batch: list[dict[str, Any]] = []
            weight, reached = 0, start

            def settle(batch: list[dict[str, Any]], reached: int, name: str = name) -> bool:
                if batch and not send(batch):
                    return False
                state[name] = reached  # the server confirmed everything up to here
                _write_json(state_path, state)
                return True

            for turn, after in reader(path, start):
                reached = after
                if turn is None:
                    continue  # nothing there forms a turn: only the offset moves
                sent = prepare(turn)
                if sent is None:
                    counts["skipped"] += 1
                else:
                    batch.append(sent)
                    weight += len(json.dumps(sent))
                if len(batch) >= BATCH_TURNS or weight >= BATCH_BYTES:
                    if not settle(batch, reached):
                        return counts
                    batch, weight = [], 0
                    if keep:
                        keep()
                    if time.monotonic() > end:
                        counts["error"] = "time-budget"
                        return counts
            if reached > start and not settle(batch, reached):
                return counts
            guard.done(name, start, reached)
            if keep:
                keep()
    guard.save()
    return counts


def status(remote: Remote, home: Path) -> dict[str, Any]:
    """The server's health as this device sees it, and how many transcripts still have turns to
    send."""
    from neocore.assistant.memory import transcript_sources

    out: dict[str, Any] = {"mode": "remote", "url": remote.url, "upload": remote.upload}
    try:
        out["server"] = _post(remote, home, "/v1/health", None, SEND_SECONDS, method="GET")
    except (RemoteError, TimeoutError) as error:
        out["error"] = str(error) or "timeout"
    state = _read_json(home / UPLOAD_OFFSETS)
    waiting = 0
    if remote.upload:
        for _, root, _ in transcript_sources():
            if root.is_dir():
                for path in root.rglob("*.jsonl"):
                    with contextlib.suppress(OSError):
                        waiting += int(path.stat().st_size > int(state.get(str(path), 0)))
    out["transcripts_with_new_turns"] = waiting
    return out


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    temporary.replace(path)
