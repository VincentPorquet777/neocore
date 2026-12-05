"""Recover existing host compaction summaries locally. No model, network or transcript copies.

Offsets are independent of message ingestion: upgrading also visits already ingested chats.
Only complete lines advance the checkpoint; the save precedes it, making interruption safe.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

from neocore._time import instant
from neocore.assistant import cards as chat_cards
from neocore.assistant import copies

READ_BYTES = 32 * 1024 * 1024  # deterministic work per ordinary sync, never a model wake


def _summary(host: str, record: dict[str, Any]) -> str:
    from neocore.assistant.memory import _text_blocks

    if host == "claude-code" and record.get("isCompactSummary"):
        return _text_blocks((record.get("message") or {}).get("content"), ("text",))
    if host == "codex" and record.get("type") == "compacted":
        payload = record.get("payload") or {}
        return str(payload.get("message") or "")
    return ""


def cards(memory: Any, *, keep: Callable[[], None] = lambda: None) -> dict[str, Any]:
    """Backfill summaries from both hosts, respecting all existing card authority gates."""
    from neocore.assistant import codex_cards
    from neocore.assistant import memory as host_memory

    config = memory.config
    if (config.get("first_install_catchup", True) is False or not chat_cards.enabled(config)
            or os.environ.get("NEOCORE_DISABLED")):
        return {"skipped": "off"}
    path = memory.home / "card-catchup.json"
    try:
        with copies.file_lock(memory.home / "card-catchup.lock", 0):
            state = host_memory._read_json(path)
            read = saved = 0
            for host, root, _ in host_memory.transcript_sources():
                if host not in ("claude-code", "codex") or not root.is_dir():
                    continue
                for transcript in sorted(root.rglob("*.jsonl")):
                    if "subagents" in transcript.parts:
                        continue
                    stat = transcript.stat()
                    key = str(transcript)
                    old = state.get(key) or {}
                    if old.get("size") == stat.st_size and old.get("mtime") == stat.st_mtime_ns:
                        continue
                    start = int(old.get("offset", 0))
                    if start > stat.st_size or (start == stat.st_size and old):
                        start = 0  # rewritten host file, even when its size stayed the same
                    offset = start
                    with transcript.open("rb") as handle:
                        header = handle.readline()
                        try:
                            head = json.loads(header)
                        except ValueError:
                            head = {}
                        if not isinstance(head, dict):
                            head = {}
                        meta = (head.get("payload") or {}) if host == "codex" else head
                        if not isinstance(meta, dict):
                            meta = {}
                        session = str((meta.get("id") or "") if host == "codex" else
                                      meta.get("sessionId") or transcript.stem)
                        project = str(meta.get("cwd") or "")
                        allowed = not host_memory.is_scratch_project(project)
                        if host == "codex":
                            allowed = allowed and meta.get("source") in codex_cards.SOURCES
                        handle.seek(start)
                        while allowed and read < READ_BYTES:
                            raw = handle.readline()
                            if not raw or not raw.endswith(b"\n"):
                                break
                            read += len(raw)
                            offset = handle.tell()
                            try:
                                record = json.loads(raw)
                            except ValueError:
                                continue
                            if not isinstance(record, dict) or record.get("isSidechain"):
                                continue
                            summary = _summary(host, record)
                            stamp = str(record.get("timestamp") or "")
                            if not summary or instant(stamp) is None or not session:
                                continue
                            chat = f"{host}:{session}"
                            newest = memory.store.rows(
                                "SELECT 1 FROM chat_cards WHERE chat_key=? AND sensitivity=? "
                                "AND neocore_instant(as_of)>=neocore_instant(?) LIMIT 1",
                                (chat, host_memory.SCOPE, stamp))
                            if newest:
                                continue
                            result = chat_cards.save(
                                memory.store, host=host, session_id=session, text=summary,
                                as_of=stamp, title=chat_cards.title_of(str(transcript)),
                                scope=host_memory.SCOPE, historical=True)
                            saved += result == "captured"
                    if not allowed:
                        offset = stat.st_size
                    state[key] = {"offset": offset, "size": stat.st_size if offset == stat.st_size
                                  else -1, "mtime": stat.st_mtime_ns}
                    host_memory._write_json(path, state)
                    keep()
                    if read >= READ_BYTES:
                        return {"cards": saved, "bytes": read, "pending": True}
            return {"cards": saved, "bytes": read, "pending": False}
    except TimeoutError:
        return {"skipped": "busy"}
