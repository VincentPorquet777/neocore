"""Round-six erasure and send-boundary regressions, with fake models/transports only."""

from __future__ import annotations

import json
import threading
from argparse import Namespace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from neocore import cli
from neocore.assistant import card_queue as queue
from neocore.assistant import cards, memory, threads
from neocore.assistant.memory import DevMemory, Turn
from neocore.shared import client, manage
from neocore.shared.server import MemoryService
from neocore.store import Store
from tests.test_cards import CARD
from tests.test_cards_round5 import _connect, _legacy_store, home  # noqa: F401
from tests.test_threads import MAP, _night, world  # noqa: F401


def test_0315_unknown_erasure_blocks_old_chats_even_with_a_new_summary(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    old = _legacy_store(path)
    gone = old.capture_turn(thread_id="codex:legacy", user="Old private note", assistant="Noted")
    old.forget_many(gone, reason="test")
    vanished = old.capture_turn(thread_id="codex:vanished", user="Erased entire chat")
    old.forget_many(vanished, reason="test")
    old.capture("Unrelated surviving turn", role="user", thread_id="codex:legacy")
    old.capture("An unaffected old chat", role="user", thread_id="codex:other")
    old.close()
    store = Store(path)
    try:
        fresh = f"As of: {cards.now()}\nGoal: a newly dated summary."
        for chat in ("legacy", "other", "unverified"):
            assert cards.save(store, host="codex", session_id=chat, text=fresh) == "rejected"
        store.capture("A later turn cannot establish a chat's birth", role="user",
                      thread_id="codex:vanished")
        assert cards.save(store, host="codex", session_id="vanished", text=fresh) == "rejected"
        store.capture("A new chat's first turn", role="user", thread_id="codex:new")
        cards.chat_started(store, "codex:new", cards.now())
        assert cards.save(store, host="codex", session_id="new", text=fresh) == "captured"
        store.close()
        store = Store(path)
        assert cards.save(store, host="codex", session_id="legacy", text=fresh) == "rejected"
    finally:
        store.close()


def test_cards_allow_is_explicit_recorded_reversible_and_never_overrides_forget(
    home: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    path = home / "neocore.db"
    old = _legacy_store(path)
    gone = old.capture("Old note", role="user", thread_id="codex:erased")
    old.forget(gone, reason="test")
    old.capture("Old turn", role="user", thread_id="codex:legacy")
    old.close()
    fresh = f"As of: {cards.now()}\nGoal: an approved summary."
    monkeypatch.setattr(cli, "_loaded_embedder", lambda *_: None)
    cli.main(["cards", "allow", "codex:legacy"])
    store = Store(path)
    try:
        assert cards.save(store, host="codex", session_id="legacy", text=fresh) == "captured"
        assert cards.readable(store.rows, {"internal"})
        cli.main(["cards", "block", "codex:legacy"])
        assert cards.readable(store.rows, {"internal"}) == []
        assert cards.save(store, host="codex", session_id="legacy", text=fresh) == "rejected"
        assert [r[0] for r in store.rows(
            "SELECT allowed FROM chat_cards_permissions ORDER BY rowid")] == [1, 0]
        store.forget_chat_cards(["codex:legacy"])
        cli.main(["cards", "allow", "codex:legacy"])
        assert cards.save(store, host="codex", session_id="legacy", text=fresh) == "forgotten"
    finally:
        store.close()


@pytest.mark.parametrize("path", ["turns", "transcripts"])
def test_pending_erasure_governs_ordinary_message_sync(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str,  # noqa: F811
) -> None:
    _connect(home)
    monkeypatch.setattr(client, "_call", lambda *a: {"status": "pending"})
    cards.forget_remote(home, "codex:erased*")
    calls: list[str] = []
    sent: list[dict[str, Any]] = []

    def transport(remote: Any, method: str, endpoint: str, body: Any, *args: Any) -> Any:
        calls.append(endpoint)
        if endpoint == "/v1/forget":
            return {"status": "forgotten", "request_id": body["request_id"]}
        sent.extend(body["turns"])
        return {"captured": len(body["turns"]), "results": [
            {"status": "captured"} for _ in body["turns"]]}

    monkeypatch.setattr(client, "_call", transport)
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)
    turns = [Turn("codex", chat, "t1", "C:/work/sample", cards.now(), "A note", "Noted")
             for chat in ("erased-chat", "safe")]
    remote = client.load(home)
    assert remote is not None
    if path == "turns":
        result = client.send_turns(remote, home, turns)
    else:
        root = tmp_path / "transcripts"
        root.mkdir()
        transcript = root / "chat.jsonl"
        transcript.write_text("test transcript", encoding="utf-8")
        monkeypatch.setattr(memory, "transcript_sources", lambda: [(
            "codex", root, lambda file, start: iter([(turns[0], 5), (turns[1], 15)]))])
        result = client.upload_new(remote, home)
        assert json.loads((home / client.UPLOAD_OFFSETS).read_text())[str(transcript)] == 15
    assert calls[0] == "/v1/forget"
    assert [t["session_id"] for t in sent] == ["safe"]
    assert result["captured"] == 1 and result["rejected"] == 1
    assert json.loads((home / queue.STATE).read_text())["pending"] == {}


def test_server_intake_rejects_chat_tombstones_in_just_the_write_scope(tmp_path: Path) -> None:
    dev = DevMemory(tmp_path, embedder=None)
    try:
        dev.store.forget_chat_cards(["codex:erased"], scope="internal")
        turn = Turn("codex", "erased", "new-id", "C:/work/sample", cards.now(), "Backlog", "")
        assert dev.capture_status(turn) == "rejected"
        assert dev.capture_status(turn, "work") == "captured"
        with dev.store.connection() as db:
            db.execute("INSERT INTO chat_cards_forgotten_prefixes VALUES(?,?,?)",
                       ("codex:prefix", "internal", cards.now()))
        turn = Turn("codex", "prefix-unseen", "new-id", "C:/work/sample", cards.now(), "Old", "")
        assert dev.capture_status(turn) == "rejected"
    finally:
        dev.store.close()


@pytest.mark.parametrize("entry", ["forget", "inspect"])
def test_connected_erasure_cleans_local_copies_and_schedules_authoritative_erasure(
    home: Path, monkeypatch: pytest.MonkeyPatch, entry: str,  # noqa: F811
) -> None:
    local = DevMemory(home, embedder=None)
    turn = Turn("codex", "local", "t1", "C:/work/sample", cards.now(), "Private note", "")
    assert local.capture(turn)
    ident = str(local.store.rows("SELECT evidence_id FROM evidence")[0][0])
    cards.save(local.store, host="codex", session_id="local", text=CARD)
    local.store.close()
    _connect(home)
    requests: list[Any] = []
    monkeypatch.setattr(client, "_call", lambda *args: requests.append(args) or {"status": "pending"})
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)
    monkeypatch.setattr(cli, "_loaded_embedder", lambda *_: None)
    if entry == "forget":
        cli.forget(Namespace(conversation="codex:local", reason="test", dry_run=False))
    else:
        cli.inspect_command(["--forget", ident, "--apply", "--json"])
    local = Store(home / "neocore.db")
    try:
        assert local.rows("SELECT 1 FROM evidence WHERE evidence_id=?", (ident,)) == []
        assert cards.readable(local.rows, {"internal"}) == []
        state = json.loads((home / queue.STATE).read_text())
        assert state["erased"] == ["codex:local"] and state["pending"]
        assert any(args[2] == "/v1/forget" for args in requests)
        manage.disconnect(home)
        assert cards.index_text(home) == ""
    finally:
        local.close()


@pytest.mark.parametrize("cleanup", ["disconnect", "forget"])
def test_cleanup_between_connection_preparation_and_send_prevents_disclosure(
    home: Path, monkeypatch: pytest.MonkeyPatch, cleanup: str,  # noqa: F811
) -> None:
    _connect(home)
    sent: list[Any] = []
    monkeypatch.setattr(client, "_call", lambda *args: sent.append(args) or {"status": "captured"})

    def tunnel(*args: Any) -> bool:
        if cleanup == "disconnect":
            manage.disconnect(home)
        else:
            with queue.locked(home):
                state, _, _ = queue.refresh(home)
                state["erased"].append("codex:race")
                queue.write(home, state)
            cards.drop_held(home)
        return True

    monkeypatch.setattr(client, "ensure_tunnel", tunnel)
    assert cards.keep(home, host="codex", session_id="race", text=CARD) != "captured"
    assert sent == []


def test_disconnect_waits_for_an_inflight_send_with_a_bounded_transport_timeout(
    home: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    _connect(home)
    entered, release, disconnected = threading.Event(), threading.Event(), threading.Event()
    timeouts: list[float] = []
    errors: list[BaseException] = []
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)

    def call(*args: Any) -> Any:
        timeouts.append(args[-1])
        entered.set()
        assert release.wait(5)
        return {"status": "captured"}

    def run(action: Any) -> None:
        try:
            action()
        except BaseException as error:
            errors.append(error)

    monkeypatch.setattr(client, "_call", call)
    sender = threading.Thread(target=lambda: run(lambda: cards.keep(
        home, host="codex", session_id="inflight", text=CARD)))
    closer = threading.Thread(target=lambda: run(lambda: (
        manage.disconnect(home), disconnected.set())))
    sender.start()
    try:
        assert entered.wait(5)
        closer.start()
        assert not disconnected.wait(0.1)
    finally:
        release.set()
        sender.join(5)
        if closer.ident is not None:
            closer.join(5)
    assert not errors and disconnected.is_set()
    assert timeouts and all(0 < seconds <= 10 for seconds in timeouts)


@pytest.mark.parametrize("bad", [
    {"threads": 42, "rejected": []},
    {"threads": [{"name": "Blue Harbour", "aliases": 42, "parents": [], "kind": "customer"}],
     "rejected": []},
    {"threads": [], "rejected": 42},
])
def test_malformed_thread_response_waits_across_four_consecutive_days(
    world: tuple[DevMemory, list[str]], bad: Any,  # noqa: F811
) -> None:
    dev, _ = world
    calls: list[str] = []

    def ask(prompt: str, schema: Any) -> Any:
        calls.append(prompt)
        return bad

    for day in range(6, 10):
        threads.form(dev.store, "internal", ask, now=_night(day))
    state = json.loads(dev.store.rows(
        "SELECT state_json FROM thread_state WHERE sensitivity='internal'")[0][0])
    assert 0 < len(calls) < 4
    assert state["failures"] == len(calls) and state["retry_on"]


def test_thread_attempt_is_durable_before_a_model_process_crashes(
    world: tuple[DevMemory, list[str]],  # noqa: F811
) -> None:
    dev, _ = world

    def crash(prompt: str, schema: Any) -> Any:
        state = json.loads(dev.store.rows(
            "SELECT state_json FROM thread_state WHERE sensitivity='internal'")[0][0])
        assert state["failures"] == 1 and state["signature"] and state["retry_on"]
        raise KeyboardInterrupt("simulated process exit")

    with pytest.raises(KeyboardInterrupt):
        threads.form(dev.store, "internal", crash, now=_night(6))
    called: list[Any] = []
    held = threads.form(dev.store, "internal", lambda *args: called.append(args),
                        now=_night(6) + timedelta(hours=1))
    assert held["calls"] == 0 and called == []


@pytest.mark.parametrize("bad", [{"story": 42, "about": "A subject"},
                                 {"story": "A story", "about": []}])
def test_malformed_story_response_uses_the_same_failure_backoff(
    world: tuple[DevMemory, list[str]], bad: Any,  # noqa: F811
) -> None:
    dev, _ = world
    stories: list[str] = []

    def ask(prompt: str, schema: Any) -> Any:
        if "story" not in schema["properties"]:
            return MAP
        stories.append(prompt)
        return bad

    for day in range(6, 10):
        threads.form(dev.store, "internal", ask, now=_night(day))
    state = json.loads(dev.store.rows(
        "SELECT state_json FROM thread_state WHERE sensitivity='internal'")[0][0])
    assert 0 < len(stories) < 4 and state["failures"] == len(stories)


def test_inspector_message_erasure_reaches_the_server_without_erasing_its_other_messages(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    service = MemoryService(tmp_path / "server")
    _, token = service.keys.issue("device", "tester")
    local = DevMemory(home, embedder=None)
    _connect(home, token)
    monkeypatch.setattr(cli, "_loaded_embedder", lambda *_: None)
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)

    def transport(remote: Any, method: str, endpoint: str, body: Any, key: str, *args: Any) -> Any:
        raw = json.dumps(body).encode()
        reply = service.handle(method, endpoint, f"Bearer {key}", lambda: raw, len(raw))
        assert reply.status == 200, reply.body
        return reply.body

    monkeypatch.setattr(client, "_call", transport)
    try:
        for ident in ("one", "two"):
            turn = Turn("codex", "precise", ident, "C:/work/sample", cards.now(), ident, "")
            assert local.capture(turn) and service.writer.capture(turn)
        said = str(local.store.rows("SELECT evidence_id FROM evidence WHERE content='one'")[0][0])
        cli.inspect_command(["--forget", said, "--apply", "--json"])
        for store in (local.store, service.writer.store):
            assert [r[0] for r in store.rows("SELECT content FROM evidence")] == ["two"]
        state = json.loads((home / queue.STATE).read_text())
        assert state["pending"] == {} and state["erased"] == ["codex:precise"]
    finally:
        local.store.close()
        service.recaller.stop()
        service.memory.store.close()
        service.writer.store.close()


@pytest.mark.parametrize("source", ["startup", "resume"])
def test_host_start_distinguishes_new_chats_from_new_summaries_of_old_chats(
    home: Path, monkeypatch: pytest.MonkeyPatch, source: str,  # noqa: F811
) -> None:
    old = _legacy_store(home / "neocore.db")
    gone = old.capture("Old erased material", role="user", thread_id="claude-code:old")
    old.forget(gone, reason="test")
    old.close()
    monkeypatch.setattr(memory, "read_event", lambda: {
        "source": source, "session_id": "new" if source == "startup" else "old",
        "cwd": "C:/work/sample"})
    cards.session_hook()
    chat = "new" if source == "startup" else "old"
    fresh = f"As of: {cards.now()}\nGoal: a new summary."
    assert cards.keep(home, host="claude-code", session_id=chat, text=fresh) == (
        "captured" if source == "startup" else "rejected")


def test_connecting_cannot_bypass_a_local_legacy_card_quarantine(
    home: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    old = _legacy_store(home / "neocore.db")
    gone = old.capture("Old erased material", role="user", thread_id="codex:old")
    old.forget(gone, reason="test")
    old.capture("A surviving turn", role="user", thread_id="codex:legacy")
    old.close()
    _connect(home)
    sent: list[Any] = []
    monkeypatch.setattr(client, "_call", lambda *args: sent.append(args) or {"status": "captured"})
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)
    assert cards.chat_status(home, "codex", "legacy")[0] == "unchecked"
    fresh = f"As of: {cards.now()}\nGoal: a newly dated summary."
    assert cards.keep(home, host="codex", session_id="legacy", text=fresh) != "captured"
    assert sent == []


@pytest.mark.parametrize("tools_only", [False, True])
def test_plain_sync_retries_pending_erasures_even_without_transcript_uploads(
    home: Path, monkeypatch: pytest.MonkeyPatch, tools_only: bool,  # noqa: F811
) -> None:
    _connect(home)
    if tools_only:
        source = home / "source.key"
        manage.connect(home, url="http://127.0.0.1:9", key_file=source, tools_only=True)
    monkeypatch.setattr(client, "_call", lambda *args: {"status": "pending"})
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)
    cards.forget_remote(home, "codex:pending")
    requests: list[str] = []

    def transport(remote: Any, method: str, path: str, body: Any, *args: Any) -> Any:
        requests.append(path)
        assert path == "/v1/forget"
        return {"status": "forgotten", "request_id": body["request_id"]}

    monkeypatch.setattr(client, "_call", transport)
    monkeypatch.setattr(memory, "transcript_sources", lambda: [])
    monkeypatch.setattr(memory, "_maybe_update", lambda home=None: {})
    result = memory._sync(home)
    assert requests == ["/v1/forget"]
    assert result["captured"] == 0 and result["error"] == ("tools-only" if tools_only else None)
    assert json.loads((home / queue.STATE).read_text())["pending"] == {}
