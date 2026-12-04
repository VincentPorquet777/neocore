"""Cards and threads participate in the updater's environment safety boundary."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from neocore import update
from neocore.assistant import cards, codex_cards, memory
from neocore.shared import client
from neocore.shared.tools import INSTRUCTIONS


@pytest.mark.parametrize("entry", [
    "sync", "card", "status", "index", "session", "compact", "codex-compact",
    "codex-writer", "mcp", "upload",
])
def test_entry_points_register_their_home_before_using_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str,
) -> None:
    home = memory.HOME
    home.mkdir(parents=True)
    (home / "config.json").write_text('{"codex_cards": true}', encoding="utf-8")

    def registered() -> bool:
        return any(json.loads(p.read_text())["home"] == str(home.resolve())
                   for p in update._bindings().glob("*.json"))

    def load(root: Path) -> None:
        assert root == home and registered()

    monkeypatch.setattr(client, "load", load)
    monkeypatch.setattr(memory, "read_event", lambda: {"session_id": "test-chat"})
    monkeypatch.setattr(memory, "DevMemory", lambda root: SimpleNamespace(
        ingest=lambda keep: 0, maintain=lambda keep: {}))
    monkeypatch.setattr(memory, "_maybe_update", lambda home=None: {})
    monkeypatch.setattr(memory, "_mcp_loop", lambda *args: None)
    if entry == "sync":
        memory._sync(home)
    elif entry == "upload":
        memory._upload()
    elif entry == "card":
        cards.keep(home, host="codex", session_id="test-chat", text="")
    elif entry == "status":
        cards.chat_status(home, "codex", "test-chat")
    elif entry == "index":
        cards.index_text(home)
    elif entry == "session":
        cards.session_hook()
    elif entry == "compact":
        cards.compact_hook()
    elif entry == "codex-compact":
        codex_cards.compact_hook()
    elif entry == "codex-writer":
        event = tmp_path / "event.json"
        event.write_text('{"session_id": "test-chat"}', encoding="utf-8")
        assert codex_cards.writer(event, home) == "no-rollout"
    else:
        memory.mcp_server()
    assert registered()


@pytest.mark.parametrize("remote", [False, True])
def test_sync_checks_the_home_it_serves_instead_of_the_process_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remote: bool,
) -> None:
    home = tmp_path / "other-memory"
    checked = []
    monkeypatch.setattr(client, "load", lambda root: object() if remote else None)
    monkeypatch.setattr(client, "upload_new", lambda *args, **kwargs: {})
    monkeypatch.setattr(memory, "DevMemory", lambda root: SimpleNamespace(
        ingest=lambda keep: 0, maintain=lambda keep: {}))
    monkeypatch.setattr(update, "check", lambda root: (
        checked.append(root) or {"status": "current"}))
    memory._sync(home)
    assert checked == [home] and home != memory.HOME


@pytest.mark.parametrize("entry", ["sync", "card", "status", "index", "upload"])
def test_new_home_refused_during_install_never_reaches_memory(
    monkeypatch: pytest.MonkeyPatch, entry: str,
) -> None:
    def refused(home: Path) -> None:
        raise BlockingIOError("environment installation in progress")

    def never_load(home: Path) -> None:
        pytest.fail("opened memory before registering its home")

    monkeypatch.setattr(update, "register_served_home", refused)
    monkeypatch.setattr(client, "load", never_load)
    with pytest.raises(BlockingIOError):
        if entry == "sync":
            memory._sync(memory.HOME)
        elif entry == "upload":
            memory._upload()
        elif entry == "card":
            cards.keep(memory.HOME, host="codex", session_id="test-chat", text="")
        elif entry == "status":
            cards.chat_status(memory.HOME, "codex", "test-chat")
        else:
            cards.index_text(memory.HOME)


def test_codex_prompt_keeps_index_recall_and_both_notices(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(memory, "read_event", lambda: {"session_id": "test-chat"})
    monkeypatch.setattr(memory, "recall_for_prompt", lambda *args, **kwargs: (
        {"text": "recalled memory", "notice": "recall notice"}, None))
    monkeypatch.setattr(memory, "confirm_delivery", lambda *args: None)
    monkeypatch.setattr(cards, "codex_index", lambda *args: "other chats index")
    monkeypatch.setattr(update, "take_notice", lambda home: "update notice")
    memory.claude_prompt_hook("codex")
    reply = json.loads(capsys.readouterr().out)
    assert reply["hookSpecificOutput"]["additionalContext"] == (
        "other chats index\n\nrecalled memory")
    assert reply["systemMessage"] == "recall notice update notice"


@pytest.mark.parametrize("remote", [False, True])
def test_relay_loop_preserves_chat_exclusion_and_initialize_instructions(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], remote: bool,
) -> None:
    requests = [
        {"id": 1, "method": "initialize", "params": {}},
        {"id": 2, "method": "tools/call", "params": {
            "name": "neocore_chats", "arguments": {},
            "_meta": {"neocore/exclude_chat": "codex:asking"}}},
    ]
    monkeypatch.setattr(memory.sys, "stdin", io.StringIO(
        "".join(json.dumps(r) + "\n" for r in requests)))
    seen = []
    if remote:
        def transport(connection, home, request):
            seen.append(request["params"]["arguments"])
            return {"id": request["id"], "result": {"content": []}}

        monkeypatch.setattr(client, "mcp", transport)
        memory._remote_mcp(object())
    else:
        monkeypatch.setattr(memory, "_tool_daemon", lambda name, args: (
            seen.append(args) or {"text": "other chats", "is_error": False}))
        memory._local_mcp(memory._Relay())
    replies = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert replies[0]["result"]["instructions"] == INSTRUCTIONS
    assert replies[0]["result"]["capabilities"]["tools"]["listChanged"]
    assert seen == [{"_exclude_chat": "codex:asking"}]
