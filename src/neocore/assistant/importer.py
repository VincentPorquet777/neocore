"""``neocore import``: bring past conversations into memory, so any assistant can recall them.

Sources:

- ``chatgpt``: a ChatGPT data export (the ZIP, the folder it unpacks to, or its
  ``conversations.json``). Each conversation is a tree of messages; only the branch the chat
  showed (``current_node`` back to the root) is imported. Voice-mode transcripts are text.
- ``claude-ai``: a Claude.ai data export (ZIP, folder or ``conversations.json``; ``projects.json``
  names projects).
- ``claude-mem``: the SQLite store of the claude-mem plugin for Claude Code
  (``~/.claude-mem/claude-mem.db``), opened read-only. User prompts come in as the user's words;
  its observations and session summaries come in as notes written by claude-mem, labelled so.

Every message keeps its speaker and its original time. Attachments, images, tool calls and
their output, and hidden reasoning are skipped and counted; a prompt that was only an image, a
file or a recording still opens its own turn, so its reply is never joined to the turn before,
but nothing is stored for the prompt itself. Each conversation is stored as
``import:<source>:<conversation id>``, so it is recalled, scoped, revoked and forgotten like any
other conversation (``neocore forget 'import:chatgpt:*'`` removes a whole source). Message ids
come from the source and a turn is always imported whole (``--since``/``--until`` included), so
importing the same export twice adds nothing, and a message you forgot stays forgotten (one you
withdrew stays withdrawn) whatever is imported later. A reply regenerated since the last import
becomes the newer revision of its turn: recall serves it in place of the old one. Switched
back, the reply shown again becomes the newest revision once more, and its older row goes (one
row per message, its facts kept). A turn the
chat no longer shows (its prompt was edited, so it is on another branch now) is set aside:
recall stops serving it, and an export that shows it again brings it back.

Import makes no model calls and no network calls. Large exports are read one conversation at a
time and attachments are never opened. Nothing is written without ``--yes``. A device connected
to a memory server (``remote.json``) recalls only from the server, so import refuses there and
says to run it on the server.
"""

from __future__ import annotations

import io
import json
import os
import re
import sqlite3
import zipfile
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, TextIO

from neocore._time import register
from neocore.store import evidence_id_for

SOURCES = {"chatgpt": "ChatGPT", "claude-ai": "Claude.ai", "claude-mem": "claude-mem"}
ALIASES = {"chatgpt": "chatgpt", "openai": "chatgpt", "claude": "claude-ai",
           "claude-ai": "claude-ai", "claude.ai": "claude-ai", "claude-mem": "claude-mem"}
# What the assistant side is called when recalled (``render.ASSISTANTS`` says the same).
SPEAKERS = {"chatgpt": "ChatGPT", "claude-ai": "Claude", "claude-mem": "claude-mem"}
BRANCH = "main"
SAMPLES = 5
# Who made the access decisions the import makes itself (``authorized_by``): setting aside a
# turn the chat no longer shows, and bringing it back when an export shows it again.
IMPORT = "import"
_ASIDE = "no longer shown in the chat (set aside)"
_BACK = "shown in the chat again (back in recall)"
# ChatGPT's inline citation markers: private-use characters around a reference.
_CITATION = re.compile("[^]*")
_CLAUDE_ROOT = "00000000-0000-4000-8000-000000000000"


@dataclass
class Message:
    id: str
    role: str  # "user" or "assistant"
    text: str
    at: str  # ISO time, UTC


@dataclass
class Conversation:
    source: str
    id: str
    title: str
    project: str = ""
    messages: list[Message] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)
    # A chat pairs each prompt with the replies after it; claude-mem's notes stand alone.
    paired: bool = True
    # Ids of the export's messages on branches the chat no longer shows (edited or regenerated).
    elsewhere: set[str] = field(default_factory=set)

    @property
    def thread_id(self) -> str:
        return f"import:{self.source}:{self.id}"

    @property
    def first(self) -> str:
        return min((m.at for m in self.messages), default="")

    @property
    def last(self) -> str:
        return max((m.at for m in self.messages), default="")


@dataclass
class Turn:
    id: str
    user: Message | None
    replies: list[Message]


# -- reading -------------------------------------------------------------------------------


def iter_json_array(stream: TextIO, chunk: int = 1 << 20) -> Iterator[Any]:
    """The items of a JSON list, one at a time: a 500 MB export never sits in memory whole,
    only the item being read. (Items are objects; a bare number at a chunk edge could be cut.)"""
    decoder = json.JSONDecoder()
    buffer, pos, eof = "", 0, False

    def more(size: int) -> None:
        nonlocal buffer, pos, eof
        data = stream.read(size)
        if not data:
            eof = True
        buffer, pos = buffer[pos:] + data, 0

    def skip(chars: str) -> str:
        nonlocal pos
        while True:
            while pos < len(buffer) and (buffer[pos].isspace() or buffer[pos] in chars):
                pos += 1
            if pos < len(buffer):
                return buffer[pos]
            if eof:
                return ""
            more(chunk)

    if skip("﻿") != "[":
        raise ValueError("expected a JSON list of conversations")
    pos += 1
    while True:
        head = skip(",")
        if head == "]":
            return
        if not head:
            raise ValueError("the list of conversations ends early (is the file complete?)")
        size = chunk
        while True:
            try:
                value, end = decoder.raw_decode(buffer, pos)
                break
            except json.JSONDecodeError:
                if eof:
                    raise
                more(size)  # the item continues past what was read: read more, then more
                size *= 2
        pos = end
        yield value


def _find(folder: Path, name: str) -> Path | None:
    for candidate in (folder / name, *sorted(folder.glob(f"*/{name}"))):
        if candidate.is_file():
            return candidate
    return None


@contextmanager
def open_member(path: Path, name: str) -> Iterator[TextIO | None]:
    """``name`` inside an export: a ZIP (read straight from the archive, nothing unpacked), a
    folder (or one folder down), or the file itself. None when it is not there."""
    if path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            members = [n for n in archive.namelist() if PurePosixPath(n).name == name]
            if not members:
                yield None
                return
            with archive.open(min(members, key=lambda n: n.count("/"))) as raw:
                yield io.TextIOWrapper(raw, encoding="utf-8-sig")
        return
    found = _find(path, name) if path.is_dir() else (path if path.name == name else None)
    if found is None and path.is_file() and name == "conversations.json":
        found = path  # a conversations file saved under another name
    if found is None:
        yield None
        return
    with found.open(encoding="utf-8-sig") as handle:
        yield handle


def _iso(value: Any) -> str:
    """An export's time (epoch seconds or milliseconds, or ISO text) as ISO UTC, or ""."""
    if value is None or value == "":
        return ""
    try:
        if isinstance(value, (int, float)) or re.fullmatch(r"\d+(\.\d+)?", str(value)):
            number = float(value)
            moment = datetime.fromtimestamp(number / 1000 if number > 1e11 else number,
                                            timezone.utc)
        else:
            moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=timezone.utc)
    except (ValueError, OverflowError, OSError):
        return ""
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _fallback_id(item: dict[str, Any]) -> str:
    """A stable id for a conversation exported without one (title and start time)."""
    import hashlib

    key = json.dumps([item.get("title") or item.get("name"),
                      item.get("create_time") or item.get("created_at")], default=str)
    return "noid-" + hashlib.sha256(key.encode()).hexdigest()[:16]


# ChatGPT content types that are not conversation text.
_CHATGPT_SKIPS = {"thoughts": "reasoning", "reasoning_recap": "reasoning",
                  "user_editable_context": "custom instructions"}
# ChatGPT parts that hold a voice recording; its words come as an ``audio_transcription`` part.
_VOICE = {"audio_asset_pointer", "real_time_user_audio_video_asset_pointer"}


def _chatgpt_text(parts: list[Any], skipped: Counter[str]) -> str:
    """A message's words, voice transcripts included; what else it held is counted."""
    texts: list[str] = []
    for part in parts:
        kind = str(part.get("content_type") or "") if isinstance(part, dict) else ""
        if isinstance(part, str):
            texts.append(part)
        elif kind == "audio_transcription":
            texts.append(str(part.get("text") or ""))
        elif kind in _VOICE:
            skipped["voice recordings"] += 1
        else:
            skipped["images and files"] += 1
    return _CITATION.sub("", "\n".join(texts)).strip()


def _chatgpt_message(entry: dict[str, Any], conversation: Conversation,
                     created: str) -> Message | None:
    """One node of the shown branch as a message, or None when it is not conversation text."""
    message = entry.get("message") or {}
    if not message:
        return None
    role = str((message.get("author") or {}).get("role") or "")
    meta = message.get("metadata") or {}
    content = message.get("content") or {}
    kind = str(content.get("content_type") or "text")
    attachments = list(meta.get("attachments") or [])
    conversation.skipped["attachments"] += len(attachments)
    if role == "tool" or (role == "assistant" and message.get("recipient") not in (None, "all")):
        conversation.skipped["tool calls and output"] += 1
        return None
    if role not in ("user", "assistant") or meta.get("is_visually_hidden_from_conversation") \
            or meta.get("is_user_system_message"):
        return None  # system prompts and hidden context: not part of the conversation
    if kind in _CHATGPT_SKIPS:
        conversation.skipped[_CHATGPT_SKIPS[kind]] += 1
        return None
    if kind not in ("text", "multimodal_text"):
        conversation.skipped["tool calls and output"] += 1  # code, browsing, execution
        return None
    text = _chatgpt_text(list(content.get("parts") or []), conversation.skipped)
    if not text and role != "user":
        return None
    # A prompt always opens its turn, even with no words (only an image, a file or a
    # recording): its reply is never joined to the turn before. Wordless, it is not stored.
    return Message(_chatgpt_id(entry), role, text, _iso(message.get("create_time")) or created)


def _chatgpt_id(entry: dict[str, Any]) -> str:
    message = entry.get("message")
    return str((message.get("id") if isinstance(message, dict) else None) or entry.get("id"))


def chatgpt_conversation(item: dict[str, Any]) -> Conversation:
    mapping = item.get("mapping") or {}
    created = _iso(item.get("create_time"))
    conversation = Conversation(
        "chatgpt", str(item.get("conversation_id") or item.get("id") or _fallback_id(item)),
        str(item.get("title") or "").strip() or "Untitled")
    template = str(item.get("conversation_template_id") or item.get("gizmo_id") or "")
    if template.startswith("g-p-"):
        conversation.project = template  # the export names projects by id only
    node = item.get("current_node")
    if node not in mapping:  # no shown branch recorded: follow the newest leaf
        leaves = [k for k, v in mapping.items() if not (v or {}).get("children")]
        node = max(leaves, key=lambda k: float(((mapping[k] or {}).get("message") or {})
                                               .get("create_time") or 0), default=None)
    chain: list[dict[str, Any]] = []
    seen: set[str] = set()
    while node in mapping and node not in seen:
        seen.add(node)
        chain.append(mapping[node] or {})
        node = (mapping[node] or {}).get("parent")
    chain.reverse()
    others = [value for key, value in mapping.items()
              if key not in seen and isinstance(value, dict) and value.get("message")]
    conversation.skipped["messages on other branches"] = len(others)
    conversation.elsewhere = {_chatgpt_id(entry) for entry in others}
    for entry in chain:
        _add(conversation, _chatgpt_message, entry, conversation, created)
    return conversation


def _add(conversation: Conversation, read: Callable[..., Message | None], *args: Any) -> None:
    """Read one message into ``conversation``. A message whose shape cannot be read is skipped
    and counted: one bad message never stops an import."""
    try:
        message = read(*args)
    except (AttributeError, TypeError, ValueError):
        conversation.skipped["unreadable messages"] += 1
        return
    if message is not None:
        conversation.messages.append(message)


def _claude_chain(messages: list[dict[str, Any]],
                  leaf: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The branch Claude.ai showed, when the export records branches (parent ids), and the
    messages on other branches."""
    by_id = {str(m.get("uuid")): m for m in messages if m.get("uuid")}
    parents = [m.get("parent_message_uuid") for m in messages]
    if not by_id or not any(p and p != _CLAUDE_ROOT for p in parents):
        return messages, []  # one line of messages, in order
    if leaf not in by_id:
        leaf = str(max(messages, key=lambda m: (str(m.get("created_at") or ""),
                                                int(m.get("index") or 0))).get("uuid"))
    chain, seen = [], set()
    while leaf in by_id and leaf not in seen:
        seen.add(leaf)
        chain.append(by_id[leaf])
        leaf = str(by_id[leaf].get("parent_message_uuid") or "")
    chain.reverse()
    shown = {id(m) for m in chain}
    return chain, [m for m in messages if id(m) not in shown]


def claude_conversation(item: dict[str, Any], projects: dict[str, str]) -> Conversation:
    project = item.get("project") if isinstance(item.get("project"), dict) else {}
    project_id = str(item.get("project_uuid") or project.get("uuid") or "")
    conversation = Conversation(
        "claude-ai", str(item.get("uuid") or item.get("id") or _fallback_id(item)),
        str(item.get("name") or item.get("title") or "").strip() or "Untitled",
        project=str(project.get("name") or projects.get(project_id) or ""))
    created = _iso(item.get("created_at"))
    messages, others = _claude_chain(list(item.get("chat_messages") or []),
                                     str(item.get("current_leaf_message_uuid") or ""))
    conversation.skipped["messages on other branches"] = len(others)
    conversation.elsewhere = {str(m.get("uuid") or m.get("id")) for m in others}
    for message in messages:
        _add(conversation, _claude_message, message, conversation, created)
    return conversation


def _claude_message(message: dict[str, Any], conversation: Conversation,
                    created: str) -> Message | None:
    """One Claude.ai message, or None when it is not conversation text."""
    sender = str(message.get("sender") or "")
    role = {"human": "user", "user": "user", "assistant": "assistant"}.get(sender)
    files = list(message.get("attachments") or []) + list(message.get("files") or [])
    conversation.skipped["attachments"] += len(files)
    if role is None:
        return None
    blocks = message.get("content")
    texts: list[str] = []
    if isinstance(blocks, list) and blocks:
        for block in blocks:
            kind = str((block or {}).get("type") or "")
            if kind == "text":
                texts.append(str(block.get("text") or ""))
            elif kind in ("tool_use", "tool_result", "server_tool_use",
                          "web_search_tool_result"):
                conversation.skipped["tool calls and output"] += 1
            elif kind in ("thinking", "redacted_thinking"):
                conversation.skipped["reasoning"] += 1
            else:
                conversation.skipped["images and files"] += 1
    else:
        texts.append(str(message.get("text") or ""))
    text = "\n\n".join(t.strip() for t in texts if t.strip())
    if not text and role != "user":
        return None
    # A prompt always opens its turn, even with no words (only an image or a file): its reply
    # is never joined to the turn before. Wordless, it is not stored.
    return Message(str(message.get("uuid") or message.get("id")), role, text,
                   _iso(message.get("created_at")) or created)


def claude_projects(path: Path) -> list[dict[str, Any]]:
    """Claude.ai projects: id, name, dates and how many knowledge documents (not imported)."""
    found: list[dict[str, Any]] = []
    with open_member(path, "projects.json") as stream:
        if stream is None:
            return found
        for item in iter_json_array(stream):
            found.append({"id": str(item.get("uuid") or ""),
                          "name": _repair(str(item.get("name") or "")),
                          "created": _iso(item.get("created_at")),
                          "documents": len(item.get("docs") or [])})
    return found


def _export_conversations(path: Path, source: str) -> Iterator[Conversation]:
    projects = {p["id"]: p["name"] for p in claude_projects(path)} if source == "claude-ai" else {}
    with open_member(path, "conversations.json") as stream:
        if stream is None:
            raise FileNotFoundError(f"no conversations.json in {path}")
        for item in iter_json_array(stream):
            if not isinstance(item, dict):
                continue
            yield (chatgpt_conversation(item) if source == "chatgpt"
                   else claude_conversation(item, projects))


# -- claude-mem ----------------------------------------------------------------------------


def claude_mem_path(path: Path | None) -> Path:
    if path is None:
        home = os.environ.get("CLAUDE_MEM_DATA_DIR") or str(Path.home() / ".claude-mem")
        path = Path(home).expanduser()
    return path / "claude-mem.db" if path.is_dir() else path


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in db.execute(f'PRAGMA table_info("{table}")')}


def _pick(columns: set[str], *names: str) -> str:
    return next((n for n in names if n in columns), "")


def _claude_mem_observation(row: dict[str, Any]) -> str:
    head = f"[claude-mem observation{' · ' + row['type'] if row.get('type') else ''}]"
    lines = [f"{head} {row.get('title') or ''}".rstrip()]
    for key in ("subtitle", "narrative"):
        if row.get(key):
            lines.append(str(row[key]))
    try:
        facts = json.loads(row.get("facts") or "[]")
    except ValueError:
        facts = [row["facts"]]
    if isinstance(facts, list) and facts:
        lines += ["Facts:", *(f"- {f}" for f in facts if str(f).strip())]
    if len(lines) == 1 and row.get("text"):
        lines.append(str(row["text"]))
    return "\n".join(lines) if len(lines) > 1 or row.get("title") else ""


_SUMMARY_PARTS = (("request", "Request"), ("investigated", "Investigated"),
                  ("learned", "Learned"), ("completed", "Completed"),
                  ("next_steps", "Next steps"), ("notes", "Notes"))


def claude_mem_conversations(path: Path) -> Iterator[Conversation]:
    """claude-mem's sessions, read-only. Tables and columns are looked up, not assumed: this
    reads the layout of claude-mem's ``SessionStore`` (``sdk_sessions``, ``user_prompts``,
    ``observations``, ``session_summaries``; older stores name the session columns
    ``claude_session_id`` and ``sdk_session_id``) and leaves out what it cannot find."""
    if not path.is_file():
        raise FileNotFoundError(f"no claude-mem store at {path}")
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    # Text that is not valid UTF-8 is read with the broken bytes replaced, never refused.
    db.text_factory = lambda raw: raw.decode("utf-8", "replace")
    try:
        tables = {str(r[0]) for r in
                  db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        known = {"sdk_sessions", "user_prompts", "observations", "session_summaries"} & tables
        if not known:
            raise ValueError(f"{path} does not look like a claude-mem store (no sessions, "
                             "prompts, observations or summaries tables)")
        sessions: dict[str, dict[str, str]] = {}  # chat session id -> project, title
        alias: dict[str, str] = {}  # claude-mem's own session id -> chat session id
        if "sdk_sessions" in tables:
            cols = _columns(db, "sdk_sessions")
            chat = _pick(cols, "content_session_id", "claude_session_id")
            own = _pick(cols, "memory_session_id", "sdk_session_id")
            title = _pick(cols, "custom_title")
            first = _pick(cols, "user_prompt")
            for row in db.execute("SELECT * FROM sdk_sessions"):
                row = dict(row)
                key = str(row.get(chat) or row.get(own) or row.get("id") or "")
                if own and row.get(own):
                    alias[str(row[own])] = key
                sessions.setdefault(key, {
                    "project": str(row.get("project") or ""),
                    "title": str(row.get(title) or row.get(first) or "")})
        found: dict[str, Conversation] = {}

        def conversation(key: str, project: str) -> Conversation:
            key = alias.get(key, key) or "unknown"
            if key not in found:
                info = sessions.get(key, {})
                name = " ".join((info.get("title") or "").split())[:80]
                found[key] = Conversation(
                    "claude-mem", key, name or f"claude-mem session {key[:8]}",
                    project=info.get("project") or project, paired=False)
            return found[key]

        def rows(table: str) -> Iterator[tuple[dict[str, Any], str, str]]:
            if table not in tables:
                return
            cols = _columns(db, table)
            session = _pick(cols, "content_session_id", "claude_session_id",
                            "memory_session_id", "sdk_session_id")
            when = _pick(cols, "created_at_epoch", "created_at")
            for row in db.execute(f'SELECT * FROM "{table}" ORDER BY id'):
                row = dict(row)
                yield row, str(row.get(session) or ""), _iso(row.get(when))

        for row, session, at in rows("user_prompts"):
            text = str(row.get("prompt_text") or row.get("prompt") or "").strip()
            if text:
                conversation(session, "").messages.append(
                    Message(f"prompt:{row['id']}", "user", text, at))
        for row, session, at in rows("observations"):
            text = _claude_mem_observation(row)
            if text:
                conversation(session, str(row.get("project") or "")).messages.append(
                    Message(f"observation:{row['id']}", "assistant", text, at))
        for row, session, at in rows("session_summaries"):
            parts = [f"{label}: {row[key]}" for key, label in _SUMMARY_PARTS if row.get(key)]
            if parts:
                conversation(session, str(row.get("project") or "")).messages.append(
                    Message(f"summary:{row['id']}", "assistant",
                            "\n".join(["[claude-mem session summary]", *parts]), at))
    finally:
        db.close()
    for item in found.values():
        item.messages.sort(key=lambda m: (m.at, m.id))
        yield item


def conversations(source: str, path: Path | None) -> Iterator[Conversation]:
    if source == "claude-mem":
        found = claude_mem_conversations(claude_mem_path(path))
    elif path is None:
        raise FileNotFoundError(f"give the path of your {SOURCES[source]} export")
    else:
        found = _export_conversations(path, source)
    for conversation in found:
        yield _repaired(conversation)


def _repair(text: str) -> str:
    """``text`` with half of an emoji (a lone UTF-16 surrogate, which JSON allows but nothing
    can store or print) replaced by U+FFFD, and split pairs joined."""
    from neocore.assistant.render import normalize_request

    return normalize_request(text)[0]


def _repaired(conversation: Conversation) -> Conversation:
    """Broken characters repaired one message at a time: one never stops an import or a list."""
    conversation.id = _repair(conversation.id)
    conversation.title = _repair(conversation.title)
    conversation.project = _repair(conversation.project)
    for message in conversation.messages:
        message.id, message.text = _repair(message.id), _repair(message.text)
    conversation.elsewhere = ({_repair(i) for i in conversation.elsewhere}
                              - {m.id for m in conversation.messages})
    return conversation


# -- choosing ------------------------------------------------------------------------------


def chosen(conversation: Conversation, only: Sequence[str]) -> bool:
    """``--only``: an id (or its start), or words in the title or project name."""
    if not only:
        return True
    title, project = conversation.title.lower(), conversation.project.lower()
    for want in only:
        want = want.strip()
        lowered = want.lower()
        if want and (conversation.id == want or (len(want) >= 6 and conversation.id.startswith(want))
                     or lowered in title or (project and lowered == project)):
            return True
    return False


def within(conversation: Conversation, since: str, until: str) -> set[str]:
    """Only the turns with a message said from ``since`` to ``until`` (dates, both included).
    A turn is kept whole, its prompt with all its replies, so its ids and text are those of a
    full import whatever the dates: a reply just after midnight is never stored twice, and a
    forgotten one never comes back under another id. Returns the ids of the turns it left out:
    the chat still shows them, so they are never set aside."""
    left: set[str] = set()
    if since or until:
        def inside(message: Message) -> bool:
            return ((not since or message.at[:10] >= since)
                    and (not until or message.at[:10] <= until))

        kept: list[Message] = []
        for turn in turns(conversation):
            said = ([turn.user] if turn.user else []) + turn.replies
            if any(inside(m) for m in said):
                kept += said
            else:
                left.add(turn.id)
        conversation.messages = kept
    return left


def turns(conversation: Conversation) -> list[Turn]:
    """A chat's prompt with the replies after it; claude-mem's notes one at a time."""
    found: list[Turn] = []
    for message in conversation.messages:
        if not conversation.paired:
            found.append(Turn(message.id, message if message.role == "user" else None,
                              [] if message.role == "user" else [message]))
        elif message.role == "user" or not found:
            found.append(Turn(message.id, message if message.role == "user" else None,
                              [] if message.role == "user" else [message]))
        else:
            found[-1].replies.append(message)
    return found


@dataclass
class Record:
    """One message as it will be stored."""
    thread: str
    role: str
    text: str
    at: str
    turn: str
    source_ids: list[str]
    revision: int = 1  # a later one when the turn's stored message was regenerated since
    # Older stored revisions of the turn made from the same export messages: this one replaces
    # them (``Store.move``), so one row holds each message.
    replaces: list[str] = field(default_factory=list)

    def id_at(self, revision: int) -> str:
        return _evidence_id(self.thread, self.turn, self.role, revision)

    @property
    def evidence_id(self) -> str:
        return self.id_at(self.revision)


def _evidence_id(thread: str, turn: str, role: str, revision: int) -> str:
    return evidence_id_for(thread, branch_id=f"{thread}:{BRANCH}", turn_id=turn,
                           revision=str(revision), role=role)


def records(conversation: Conversation) -> list[Record]:
    from neocore.assistant.memory import ASSISTANT_CHARACTERS, USER_CHARACTERS, redact

    thread = conversation.thread_id
    out: list[Record] = []
    for turn in turns(conversation):
        sides: list[tuple[str, list[Message], int]] = []
        if turn.user is not None:
            sides.append(("user", [turn.user], USER_CHARACTERS))
        if turn.replies:
            sides.append(("assistant", turn.replies, ASSISTANT_CHARACTERS))
        for role, messages, limit in sides:
            # The same secret scrubbing and size limits as messages captured live.
            text = redact("\n\n".join(m.text for m in messages))[:limit]
            if not text.strip():
                continue
            out.append(Record(thread, role, text, messages[0].at, turn.id,
                              [m.id for m in messages]))
    return out


# -- the memory side -----------------------------------------------------------------------


class _Existing:
    """Which message ids the memory already holds (or forgot). Read-only: a preview must not
    create the memory file."""

    def __init__(self, db_path: Path) -> None:
        self.db: sqlite3.Connection | None = None
        if db_path.exists():
            self.db = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
            register(self.db)

    def split(self, ids: list[str]) -> tuple[dict[str, list[str] | None], dict[str, str],
                                             dict[str, tuple[str, str]]]:
        """Of ``ids``: those the memory holds, each with the export message ids it was made
        from (None when unknown); those it forgot, each with the hash of the words it held;
        and the latest access decision on each that has one, as (state, by whom)."""
        present: dict[str, list[str] | None] = {}
        forgotten: dict[str, str] = {}
        decided: dict[str, tuple[str, str]] = {}
        if self.db is None or not ids:
            return present, forgotten, decided
        for start in range(0, len(ids), 500):
            batch = ids[start:start + 500]
            marks = ",".join("?" * len(batch))
            try:
                for evidence_id, meta in self.db.execute(
                        "SELECT evidence_id,metadata_json FROM evidence "
                        f"WHERE evidence_id IN ({marks})", batch):
                    present[str(evidence_id)] = _source_ids(meta)
                for evidence_id, state, by, words in self.db.execute(
                        "SELECT evidence_id,CASE WHEN state='active' AND "
                        "neocore_instant(created_at) IS NULL THEN 'revoked' ELSE state END,"
                        "authorized_by,tombstone_hash FROM "
                        f"evidence_access WHERE evidence_id IN ({marks}) "
                        "ORDER BY neocore_instant(created_at) IS NULL,"
                        "neocore_instant(created_at),rowid", batch):
                    if state == "forgotten":
                        forgotten[str(evidence_id)] = str(words or "")
                    decided[str(evidence_id)] = (str(state), str(by))
            except sqlite3.Error:
                return {}, {}, {}  # a memory not set up yet holds nothing
        return present, forgotten, decided

    def place(self, stored: list[Record]) -> list[str]:
        """Each record's state: "new", "present" (already in memory), "aside" (in memory, set
        aside by an earlier import while the chat showed another branch: it comes back),
        "withdrawn" (someone withdrew it: it stays withdrawn) or "forgotten". The turn's latest
        stored revision decides. Made from other export messages (the reply was regenerated, so
        the chat now shows another), the record becomes the next revision and recall serves it
        in place of the old one. A forgotten latest revision stays forgotten, and so does
        anything said in its place. Words forgotten in any earlier revision of the turn stay
        forgotten too, and the messages of a withdrawn earlier revision stay withdrawn,
        whichever branch shows them again. A reply switched back to after a regenerate is
        stored as the next revision too (recall serves a turn's newest), and ``replaces`` names
        its older rows: the import moves them into it, so one row holds each message."""
        latest: dict[int, tuple[str, list[str] | None, int]] = {}
        gone: dict[int, set[str]] = {}  # each record's forgotten revisions, by their words
        withdrawn: dict[int, list[list[str]]] = {}  # its withdrawn ones, by their messages
        same: dict[int, list[str]] = {}  # its present or set-aside ones, from its own messages
        waiting, revision = list(range(len(stored))), 1
        while waiting:  # revision 1, then 2, ... until each record's turn has no more
            ids = {i: stored[i].id_at(revision) for i in waiting}
            present, forgotten, decided = self.split(list(ids.values()))
            moved = {ident for ident, (state, _) in decided.items() if state == "moved"}
            waiting = [i for i, ident in ids.items()
                       if ident in present or ident in forgotten or ident in moved]
            for i in waiting:
                ident = ids[i]
                if ident in forgotten:
                    latest[i] = ("forgotten", None, revision)
                    gone.setdefault(i, set()).add(forgotten[ident])
                    continue
                if ident not in present:
                    continue  # moved into a later revision: the walk goes on past it
                held, sources = _held(decided.get(ident)), present[ident]
                if held == "withdrawn" and sources is not None:
                    withdrawn.setdefault(i, []).append(sources)
                if held != "withdrawn" and sources == stored[i].source_ids:
                    same.setdefault(i, []).append(ident)
                latest[i] = (held, sources, revision)
            revision += 1
        states = []
        for i, record in enumerate(stored):
            state, sources, at = latest.get(i, ("new", None, 0))
            if state != "forgotten" and sources is not None and sources != record.source_ids:
                state = "new"  # regenerated since: the next revision, served in its place
            if state == "new" and _sha(record.text) in gone.get(i, ()):
                state = "forgotten"  # an older revision, forgotten: it never comes back
            if state == "new" and record.source_ids in withdrawn.get(i, ()):
                state = "withdrawn"  # an older revision, withdrawn: no import brings it back
            record.revision = at + 1 if state == "new" else at
            if state in ("new", "present", "aside"):
                record.replaces = [e for e in same.get(i, []) if e != record.evidence_id]
            states.append(state)
        return states

    def sides(self, thread: str) -> dict[tuple[str, str], tuple[int, str, list[str] | None]]:
        """Each side of a turn stored for ``thread``, as (turn id, role): its latest stored
        revision, that revision's id and the export message ids it was made from."""
        found: dict[tuple[str, str], tuple[int, str, list[str] | None]] = {}
        if self.db is None:
            return found
        try:
            rows = self.db.execute("SELECT evidence_id,metadata_json FROM evidence "
                                   "WHERE thread_id=?", (thread,)).fetchall()
        except sqlite3.Error:
            return found
        for evidence_id, meta in rows:
            data = _meta(meta)
            label = str(data.get("turn_revision_id") or "")
            if not (label.isascii() and label.isdecimal()):
                continue
            side = (str(data.get("turn_id") or ""), str(data.get("experience_role") or ""))
            if side not in found or int(label) > found[side][0]:
                found[side] = (int(label), str(evidence_id), _source_ids(meta))
        return found

    def no_longer_shown(self, conversation: Conversation, stored: list[Record],
                        states: list[str], left_out: set[str]) -> list[str]:
        """The stored messages to set aside: each side of a turn whose latest revision was made
        only from messages this export holds on a branch the chat no longer shows (its prompt
        was edited, or its reply regenerated with nothing in its place), and that nothing
        stored now replaces. A turn the chat shows but ``--since``/``--until`` left out is not
        one of them, and a message someone withdrew or forgot stays as they left it."""
        if self.db is None or not conversation.elsewhere:
            return []
        thread = conversation.thread_id
        # A side the chat shows, but forgotten or withdrawn, is replaced by nothing.
        replaced = {(r.turn, r.role) for r, s in zip(stored, states)
                    if s not in ("forgotten", "withdrawn")}
        newer: dict[str, str] = {}  # candidate id -> the id its next revision would have
        for (turn, role), (revision, ident, sources) in self.sides(thread).items():
            if (turn, role) in replaced or turn in left_out or not sources:
                continue
            if all(source in conversation.elsewhere for source in sources):
                newer[ident] = _evidence_id(thread, turn, role, revision + 1)
        _, forgotten, decided = self.split([*newer, *newer.values()])
        # A forgotten newer revision keeps the side out already.
        return [ident for ident, after in newer.items()
                if after not in forgotten and decided.get(ident, ("active", ""))[0] == "active"]

    def live_prompts(self) -> set[str]:
        """Hashes of the prompts NeoCore already captured from Claude Code itself."""
        if self.db is None:
            return set()
        try:
            return {str(r[0]) for r in self.db.execute(
                "SELECT source_hash FROM evidence WHERE thread_id LIKE 'claude-code:%' "
                "AND speaker='User'")}
        except sqlite3.Error:
            return set()

    def unformed(self, ids: list[str]) -> list[str]:
        """Of ``ids``, those background syncs would form facts from: none formed from them yet,
        and not kept out of fact formation (``--no-facts``)."""
        if self.db is None:
            return list(ids)
        settled: set[str] = set()
        try:
            for start in range(0, len(ids), 500):
                batch = ids[start:start + 500]
                settled |= {str(r[0]) for r in self.db.execute(
                    "SELECT evidence_id FROM recall_fact_formed WHERE status IN "
                    f"('formed','skipped') AND evidence_id IN ({','.join('?' * len(batch))})",
                    batch)}
        except sqlite3.Error:
            pass  # no facts formed yet
        return [i for i in ids if i not in settled]

    def carried(self, ids: list[str]) -> str:
        """The fact formation mark ``Store.move`` carries from the rows ``ids`` into the row that
        replaces them: "formed" (their facts move with it), "skipped" (``--no-facts``), another
        status, or "" when none of them has one."""
        if self.db is None or not ids:
            return ""
        try:
            found = {str(e): str(s) for e, s in self.db.execute(
                "SELECT evidence_id,status FROM recall_fact_formed WHERE evidence_id IN "
                f"({','.join('?' * len(ids))})", ids)}
        except sqlite3.Error:
            return ""  # no facts formed yet
        return next((found[i] for i in dict.fromkeys(ids) if i in found), "")

    def close(self) -> None:
        if self.db is not None:
            self.db.close()


def _held(decision: tuple[str, str] | None) -> str:
    """A stored message's state from its latest access decision: set aside by an import
    ("aside"), withdrawn by anyone else ("withdrawn"), or recalled ("present")."""
    if decision is None or decision[0] != "revoked":
        return "present"
    return "aside" if decision[1] == IMPORT else "withdrawn"


def _meta(meta: Any) -> dict[str, Any]:
    try:
        found = json.loads(str(meta or "{}"))
    except ValueError:
        return {}
    return found if isinstance(found, dict) else {}


def _source_ids(meta: Any) -> list[str] | None:
    found = _meta(meta).get("source_message_ids")
    return [str(i) for i in found] if isinstance(found, list) else None


def _sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def _day(at: str) -> str:
    return at[:10] if at else "?"


def _counts(found: Counter[str]) -> str:
    return ", ".join(f"{n:,} {what}" for what, n in found.most_common() if n) or "nothing"


def _fact_model(home: Path) -> str:
    """The model background syncs would form facts with, or "" when they would not. Only looks
    for a configured backend; calls nothing."""
    from neocore import llm
    from neocore.assistant.memory import _read_json

    config = _read_json(home / "config.json")
    if not config.get("facts_enabled", True):
        return ""
    backend = llm.backend(config)
    return "" if backend == "none" else backend


def listing(source: str, path: Path | None, out: Callable[[str], None] = print) -> dict[str, int]:
    """``--list``: every conversation with its dates and message count."""
    total = Counter[str]()
    if source == "claude-ai" and path is not None:
        projects = claude_projects(path)
        if projects:
            out(f"Projects ({len(projects)}; their knowledge documents are not imported):")
            for project in projects:
                out(f"  {project['id']}  {_day(project['created'])}  {project['name']}  "
                    f"({project['documents']} documents)")
            out("")
    out(f"{'id':<38} {'first':<10} {'last':<10} {'msgs':>5}  title")
    for conversation in conversations(source, path):
        total["conversations"] += 1
        total["messages"] += len(conversation.messages)
        label = conversation.title + (f"  [{conversation.project}]" if conversation.project
                                      else "")
        out(f"{conversation.id:<38} {_day(conversation.first):<10} {_day(conversation.last):<10} "
            f"{len(conversation.messages):>5}  {label[:90]}")
    out(f"\n{total['conversations']:,} conversations, {total['messages']:,} messages. "
        "Import some with --only ID-OR-TITLE (repeat it), or a range with --since/--until.")
    return dict(total)


def _not_connected(home: Path) -> None:
    """A device on a memory server (``remote.json``) recalls only from the server, which never
    reads this machine's store: an import here would never be recalled, and a preview would
    count against the wrong memory. Both are refused, pointing to the server."""
    from neocore.shared import client

    if client.load(home) is not None:
        raise ValueError(
            "this device uses a NeoCore memory server (remote.json), and recall reads only the "
            "server's memory: messages imported here would never be recalled. Run the import "
            "on the server, with NEOCORE_HOME set to the server's memory folder (by default "
            "~/.neocore/server) and --scope set to a scope its keys read. --list works here.")


def _replace_older(dev: Any, record: Record, to: str) -> None:
    """One row per message: older revisions of the turn stored from the same export messages
    (a reply switched back to after a regenerate) go into ``to``, which holds the same words,
    with their facts (``Store.move``)."""
    if record.replaces:
        from neocore.assistant import inspector

        inspector.move_messages(dev, record.replaces, to, by=IMPORT,
            why="stored again as the turn's newest revision (the chat shows this reply again "
                "after a regenerate)")


def _follow_branch(existing: _Existing, dev: Any, conversation: Conversation,
                   stored: list[Record], states: list[str], left_out: set[str],
                   moved: dict[str, list[str]]) -> None:
    """Recall follows the branch the chat shows now, as it does for a regenerated reply: what
    the chat no longer shows is set aside (kept, but no longer recalled; facts formed from it
    go), and what an export shows again comes back (background syncs form its facts again,
    unless it came in with ``--no-facts``). Only an import's own decisions are undone: a
    message someone withdrew stays withdrawn. ``moved`` collects the ids."""
    aside = existing.no_longer_shown(conversation, stored, states, left_out)
    back = [r.evidence_id for r, state in zip(stored, states) if state == "aside"]
    moved["aside"] += aside
    moved["back"] += back
    moved["unformed"] += existing.unformed(back)
    if dev is None:
        return
    if aside:
        from neocore.assistant import inspector

        inspector.withdraw_messages(dev, aside, by=IMPORT,
            why=f"{SOURCES[conversation.source]} no longer shows it (the prompt was edited or "
                "the reply regenerated); an import that shows it again brings it back")
    for evidence_id in back:
        dev.store.restore(evidence_id, by=IMPORT,
                          reason=f"{SOURCES[conversation.source]} shows it again")


def run(source: str, path: Path | None, home: Path, *, only: Sequence[str] = (),
        since: str = "", until: str = "", apply: bool = False, scope: str = "internal",
        facts: bool = True, out: Callable[[str], None] = print) -> dict[str, Any]:
    """Preview (default) or import (``apply``). Returns the counts it printed."""
    _not_connected(home)
    dev = None
    if apply:
        from neocore.assistant.memory import DevMemory

        dev = DevMemory(home)
    try:
        return _run(source, path, home, dev, only=only, since=since, until=until, scope=scope,
                    facts=facts, out=out)
    finally:
        if dev is not None:
            dev.store.close()


def _run(source: str, path: Path | None, home: Path, dev: Any, *, only: Sequence[str],
         since: str, until: str, scope: str, facts: bool,
         out: Callable[[str], None]) -> dict[str, Any]:
    apply = dev is not None
    existing = _Existing(home / "neocore.db")
    live = existing.live_prompts() if source == "claude-mem" else set()
    totals: Counter[str] = Counter({"conversations seen": 0, "conversations": 0,
                                    "messages": 0, "new": 0, "already in memory": 0})
    skipped: Counter[str] = Counter()
    first, last = "", ""
    samples: list[str] = []
    added_ids: list[str] = []
    carried: Counter[str] = Counter()  # new rows' marks moved in from older rows (``carried``)
    moved: dict[str, list[str]] = {"aside": [], "back": [], "unformed": []}
    try:
        for conversation in conversations(source, path):
            totals["conversations seen"] += 1
            if not chosen(conversation, only):
                continue
            left_out = within(conversation, since, until)
            stored = records(conversation)
            states = existing.place(stored)
            _follow_branch(existing, dev, conversation, stored, states, left_out, moved)
            if not conversation.messages:
                continue
            totals["conversations"] += 1
            skipped.update(conversation.skipped)
            for record, state in zip(stored, states):
                totals["messages"] += 1
                if state == "forgotten":
                    totals["forgotten earlier (stay forgotten)"] += 1
                    continue
                if state == "withdrawn":
                    totals["withdrawn earlier (stay withdrawn)"] += 1
                    continue
                if state in ("present", "aside"):
                    totals["already in memory"] += 1
                    if dev is not None:
                        _replace_older(dev, record, record.evidence_id)
                    continue
                if record.role == "user" and _sha(record.text) in live:
                    totals["already captured from Claude Code"] += 1
                    continue
                first = min(first or record.at, record.at)
                last = max(last, record.at)
                if len(samples) < SAMPLES:
                    who = "User" if record.role == "user" else SPEAKERS[source]
                    samples.append(f"  {record.at[:16].replace('T', ' ')}  {who}: "
                                   + " ".join(record.text.split())[:100])
                if dev is None:
                    totals["new"] += 1
                    carried[existing.carried(record.replaces)] += 1
                    continue
                new = dev.store.capture(
                    record.text, role=record.role, thread_id=conversation.thread_id,
                    occurred_at=record.at, turn_id=record.turn, revision=str(record.revision),
                    branch_id=f"{conversation.thread_id}:{BRANCH}", scope=scope,
                    speaker="User" if record.role == "user" else SPEAKERS[source],
                    metadata={"host": f"import:{source}", "imported_from": source,
                              "project": (conversation.project if source == "claude-mem"
                                          else conversation.title),
                              "title": conversation.title,
                              "source_project": conversation.project,
                              "source_conversation_id": conversation.id,
                              "source_message_ids": record.source_ids})
                if new:
                    totals["new"] += 1
                    added_ids.append(new)
                    carried[existing.carried(record.replaces)] += 1
                    _replace_older(dev, record, new)
                else:
                    totals["already in memory"] += 1
            if dev is not None and totals["conversations"] % 200 == 0:
                out(f"  ... {totals['conversations']:,} conversations, {totals['new']:,} "
                    "messages added")
    finally:
        existing.close()
    for what, ids in ((_ASIDE, moved["aside"]), (_BACK, moved["back"])):
        if ids:
            totals[what] += len(ids)
    name = SOURCES[source]
    out(f"{name}: {totals['conversations']:,} of {totals['conversations seen']:,} "
        f"conversations chosen, {totals['messages']:,} messages.")
    if first:
        out(f"New messages run from {_day(first)} to {_day(last)}.")
    out(f"{'Added' if apply else 'Would add'}: {totals['new']:,} messages."
        + "".join(f" {what.capitalize()}: {totals[what]:,}." for what in (
            "already in memory", "already captured from Claude Code",
            "forgotten earlier (stay forgotten)", "withdrawn earlier (stay withdrawn)", _BACK,
            _ASIDE) if totals[what]))
    out(f"Skipped (not text): {_counts(skipped)}.")
    if samples:
        out("Sample:")
        for line in samples:
            out(line)
    out(f"Stored as import:{source}:<conversation id>, scope {scope}. "
        f"`neocore forget 'import:{source}:*'` removes them all again.")
    # What background syncs will form facts from: the new messages, and those back in recall
    # that did not come in with --no-facts (facts formed before went when they were set aside).
    # A reply stored again as the turn's newest revision is the same message: it keeps the
    # older row's facts, or its --no-facts mark (``Store.move``).
    unmarked = totals["new"] - carried["formed"] - carried["skipped"]
    forming = [what for what, count in (("new messages", unmarked),
                                        ("messages back in recall", len(moved["unformed"])))
               if count]
    model = _fact_model(home) if facts and (forming or carried["skipped"]) else ""
    if model and forming:
        out(f"Facts: later background syncs form facts from {' and '.join(forming)} with "
            f"{model}, a few batches per sync (model calls, none during the import). "
            "--no-facts keeps these out of that.")
    if model and carried["skipped"]:
        out(f"Facts: {carried['skipped']:,} messages the chat shows again keep the --no-facts "
            "mark an earlier import gave them; no facts are formed from them.")
    if not apply:
        out("Nothing was written (a preview). Add --yes to import.")
        return {**totals, "skipped": dict(+skipped)}
    if (added_ids or moved["back"]) and not facts:
        # Kept out of fact formation: the background syncs spend no model calls on them.
        dev.recall_engine._mark_formed(added_ids + moved["back"], "skipped")
    # The index takes in what is new or back, and lets go of what was set aside.
    changed = added_ids or moved["aside"] or moved["back"]
    indexed = dev.recall_engine.backfill(2048) if changed else {}
    from neocore.assistant import changes

    changes.log(home, {"what": "import", "by": "cli", "source": source,
                       "conversations": totals["conversations"], "messages": totals["new"],
                       "set_aside": len(moved["aside"]), "back": len(moved["back"]),
                       "scope": scope, "facts": facts,
                       "note": f"neocore forget 'import:{source}:*' removes them"})
    out("Imported. Recall finds them now, in every assistant that shares this memory.")
    if added_ids and indexed.get("spans_added", 0) and dev.recall_engine.embedder is not None:
        out("Meaning search (the embedder) covers the first 2,048 passages now and the rest "
            "over the next background syncs (`neocore embed-all` does it now, no model calls).")
    return {**totals, "skipped": dict(+skipped), "index": indexed}

