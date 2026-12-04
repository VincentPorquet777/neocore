"""Shared erasure coordination and exact-instant privacy checks; all transports are fake."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from neocore.assistant import cards, changes, inspector, memory, threads, viewer
from neocore.assistant.memory import DevMemory, Turn
from neocore.shared import client
from neocore.shared.server import MemoryService
from neocore.store import Store
from tests.test_cards import CARD
from tests.test_cards_round5 import _connect, home  # noqa: F401


@pytest.mark.parametrize("entry", ["viewer", "inspector"])
def test_shared_inspector_erasure_registers_before_cleanup_and_retries_server_afterwards(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str,  # noqa: F811
) -> None:
    local = DevMemory(home, embedder=None)
    service = MemoryService(tmp_path / "server")
    _, token = service.keys.issue("device", "tester")
    _connect(home, token)
    turn = Turn("codex", "shared", "one", "C:/work/sample", cards.now(), "Erase this note", "")
    assert local.capture(turn) and service.writer.capture(turn)
    ident = str(local.store.rows("SELECT evidence_id FROM evidence")[0][0])
    for store in (local.store, service.writer.store):
        assert cards.save(store, host="codex", session_id="shared", text=CARD) == "captured"
        [card] = cards.readable(store.rows, {"internal"})
        with store.connection() as db:
            db.execute("INSERT INTO threads(sensitivity,thread_id,name,story,named_from_json,"
                       "updated_at) VALUES('internal','thr_test','A subject','A story',?,?)",
                       (json.dumps([card.card_id]), cards.now()))
    real_revoke = Store.revoke_many
    order: list[str] = []

    def changing(store: Store, *args: Any, **kwargs: Any) -> Any:
        if store.path == str(home / "neocore.db"):
            state = json.loads((home / "cards-authority.json").read_text())
            assert state["erased"] == ["codex:shared"] and state["pending"]
            order.append("local")
        return real_revoke(store, *args, **kwargs)

    online = [False]

    def transport(remote: Any, method: str, path: str, body: Any, key: str, *args: Any) -> Any:
        assert path == "/v1/forget"
        assert local.store.state(ident) == "forgotten"
        order.append("server")
        if not online[0]:
            raise client.RemoteError("offline")
        raw = json.dumps(body).encode()
        reply = service.handle(method, path, f"Bearer {key}", lambda: raw, len(raw))
        assert reply.status == 200, reply.body
        return reply.body

    monkeypatch.setattr(Store, "revoke_many", changing)
    monkeypatch.setattr(client, "_call", transport)
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)
    monkeypatch.setattr(memory, "transcript_sources", lambda: [])
    app = viewer._App(home, {"internal"}, None)
    try:
        if entry == "viewer":
            status, receipt = app.handle("POST", "/api/apply", {}, {
                "action": "forget", "id": ident, "confirm": True})
            assert status == 200
        else:
            receipt = inspector.apply(home, "forget", ident)
        assert receipt["model_calls"] == 0
        assert order == ["local", "server"]
        assert local.store.rows("SELECT 1 FROM evidence") == []
        assert cards.readable(local.store.rows, {"internal"}) == []
        assert local.store.rows("SELECT 1 FROM threads") == []
        assert service.writer.store.rows("SELECT 1 FROM evidence")
        assert json.loads((home / "cards-authority.json").read_text())["pending"]
        online[0] = True
        remote = client.load(home)
        assert remote is not None
        assert client.upload_new(remote, home)["error"] is None
        assert service.writer.store.rows("SELECT 1 FROM evidence") == []
        assert cards.readable(service.writer.store.rows, {"internal"}) == []
        assert service.writer.store.rows("SELECT 1 FROM threads") == []
        assert json.loads((home / "cards-authority.json").read_text())["pending"] == {}
    finally:
        app.close()
        local.store.close()
        service.recaller.stop()
        service.memory.store.close()
        service.writer.store.close()


@pytest.mark.parametrize("message,saved", [
    ("2026-11-01T12:00:00+02:00", "2026-11-01T10:05:00Z"),
    ("2026-11-01T10:00:00Z", "2026-11-01T10:00:00.000001Z"),
    ("not-a-time", "2026-11-01T10:05:00Z"),
    ("2026-11-01T10:00:00", "2026-11-01T10:05:00Z"),
])
def test_withdrawal_uses_exact_instants_for_cards_and_thread_sources(
    message: str, saved: str,
) -> None:
    store = Store(":memory:")
    try:
        said = store.capture("Blue Harbour note", role="user", thread_id="codex:time",
                              occurred_at=message)
        assert said
        assert cards.save(store, host="codex", session_id="time", text=CARD,
                           saved_at=saved) == "captured"
        [card] = cards.readable(store.rows, {"internal"})
        assert threads._sources_readable(store.rows, [card.card_id], {"internal"})
        store.revoke(said, reason="test")
        assert cards.readable(store.rows, {"internal"}) == []
        assert not threads._sources_readable(store.rows, [card.card_id], {"internal"})
    finally:
        store.close()


@pytest.mark.parametrize("column", ["saved_at", "as_of"])
def test_invalid_stored_card_times_fail_closed(column: str) -> None:
    store = Store(":memory:")
    try:
        cards.save(store, host="codex", session_id="bad", text=CARD)
        with store.connection() as db:
            db.execute(f"UPDATE chat_cards SET {column}='invalid'")
        assert cards.readable(store.rows, {"internal"}) == []
    finally:
        store.close()


@pytest.mark.parametrize("message,saved", [
    ("2026-11-01T10:00:00.000003Z", "2026-11-01T10:00:00.000002Z"),
    ("2026-11-01T10:00:00.000001+00:00", "2026-11-01T10:00:00Z"),
])
def test_a_later_withdrawal_does_not_hide_a_card_saved_before_its_message(
    message: str, saved: str,
) -> None:
    store = Store(":memory:")
    try:
        said = store.capture("A later note", role="user", thread_id="codex:time",
                              occurred_at=message)
        cards.save(store, host="codex", session_id="time", text=CARD, saved_at=saved)
        # Exercise existing seconds-only stored representation, not just save's normalizer.
        with store.connection() as db:
            db.execute("UPDATE chat_cards SET saved_at=?", (saved,))
        store.revoke(said, reason="test")
        assert cards.readable(store.rows, {"internal"})
    finally:
        store.close()


@pytest.mark.parametrize("boundary,start", [
    ("2026-11-01T10:00:00Z", "2026-11-01T11:00:00+02:00"),
    ("2026-11-01T10:00:00.000001Z", "2026-11-01T10:00:00Z"),
    ("2026-11-01T10:00:00Z", "invalid"),
])
def test_legacy_erasure_gate_compares_session_birth_as_an_instant(boundary: str, start: str) -> None:
    store = Store(":memory:")
    try:
        with store.connection() as db:
            db.execute("UPDATE chat_cards_policy SET legacy_before=?", (boundary,))
            db.execute("INSERT INTO chat_cards_starts VALUES('codex:old',?)", (start,))
        assert cards.save(store, host="codex", session_id="old", text=CARD) == "rejected"
    finally:
        store.close()


@pytest.mark.parametrize("active,revoked", [
    ("2026-11-01T12:00:00+02:00", "2026-11-01T10:05:00Z"),
    ("2026-11-01T10:00:00Z", "2026-11-01T10:00:00.000001Z"),
    ("invalid", "2026-11-01T10:00:00Z"),
])
def test_access_decisions_compare_instants_and_invalid_times_cannot_authorize(
    tmp_path: Path, active: str, revoked: str,
) -> None:
    dev = DevMemory(tmp_path, embedder=None)
    try:
        said = dev.store.capture("Restricted note", role="user", thread_id="codex:decisions")
        fact = dev.recall_engine.add_fact("Restricted note", [said], former="test")
        dev.recall_engine.refresh()
        with dev.store.connection() as db:
            for ident, state, stamp in (("a", "active", active), ("r", "revoked", revoked)):
                db.execute("INSERT INTO evidence_access(disposition_id,evidence_id,state,reason,"
                           "authorized_by,created_at) VALUES(?,?,?,'test','test',?)",
                           (ident, said, state, stamp))
        assert dev.store.state(said) != "active"
        assert said in dev.store.not_live([said])
        assert inspector._states(dev, [said])[said] == "withdrawn"
        assert not threads._sources_readable(dev.store.rows, [fact], {"internal"})
        dev.recall_engine.refresh()
        assert dev.store.rows("SELECT 1 FROM recall_spans") == []
        assert dev.store.rows("SELECT 1 FROM recall_facts") == []
    finally:
        dev.store.close()


@pytest.mark.parametrize("stamp", ["2026-11-01T09:30:00-02:00", "!invalid", "20261101T100000"])
def test_undo_erasure_log_uses_instants_and_keeps_invalid_times(tmp_path: Path, stamp: str) -> None:
    (tmp_path / changes.ERASED).write_text(json.dumps({"at": stamp, "ids": ["fact_erased"]})
                                         + "\n", encoding="utf-8")
    assert changes.erased(tmp_path, since="20261101T100000000000") == {"fact_erased"}
    if stamp == "!invalid":
        changes.note_erased(tmp_path, ["fact_another"])
        assert "fact_erased" in changes.erased(tmp_path)


@pytest.mark.parametrize("stamp", ["2026-11-01T12:00:00+02:00", "invalid"])
def test_migration_classifies_old_or_invalid_message_instants_as_legacy(
    tmp_path: Path, stamp: str,
) -> None:
    path = tmp_path / "memory.db"
    store = Store(path)
    store.capture("A pre-upgrade turn", role="user", thread_id="codex:old", occurred_at=stamp)
    with store.connection() as db:
        db.execute("UPDATE chat_cards_policy SET legacy_before='2026-11-01T10:05:00Z',chats_checked=0")
    cards.chat_started(store, "codex:old", "2026-11-01T10:10:00Z")
    store.close()
    store = Store(path)
    try:
        assert cards.save(store, host="codex", session_id="old", text=CARD) == "rejected"
    finally:
        store.close()


@pytest.mark.parametrize("stamp", ["2026-12-01T12:00:00+12:00", "invalid"])
def test_outbox_retention_uses_instants_and_discards_invalid_times(
    home: Path, monkeypatch: pytest.MonkeyPatch, stamp: str,  # noqa: F811
) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return datetime(2026, 12, 8, 1, tzinfo=timezone.utc)

    monkeypatch.setattr(cards, "datetime", Clock)
    _connect(home)
    monkeypatch.setattr(client, "send_card", lambda *args, **kwargs: "error")
    assert cards.keep(home, host="codex", session_id="queued", text=CARD) == "held"
    [path] = (home / cards.OUTBOX).glob("*.json")
    entry = json.loads(path.read_text())
    path.write_text(json.dumps({**entry, "at": stamp}), encoding="utf-8")
    sent: list[Any] = []
    monkeypatch.setattr(client, "send_card", lambda *args, **kwargs: sent.append(args) or "captured")
    assert cards.send_held(home, client.load(home)) == 0
    assert sent == [] and not path.exists()


def test_card_until_cut_uses_the_stored_instant_with_microsecond_precision() -> None:
    store = Store(":memory:")
    try:
        cards.save(store, host="codex", session_id="cut", text=CARD,
                   saved_at="2026-11-01T10:00:00Z")
        with store.connection() as db:
            db.execute("UPDATE chat_cards SET saved_at='2026-11-01T09:00:00-02:00'")
        assert cards.readable(store.rows, {"internal"}, until="2026-11-01T10:00:00Z") == []
        with store.connection() as db:
            db.execute("UPDATE chat_cards SET saved_at='2026-11-01T10:00:00Z'")
        assert cards.readable(store.rows, {"internal"}, until="2026-11-01T10:00:00.000001Z")
    finally:
        store.close()


def test_undo_tracks_only_facts_with_known_formation_instants_after_the_run_start(tmp_path: Path) -> None:
    dev = DevMemory(tmp_path, embedder=None)
    try:
        added = []
        for label, stamp in (("older", "2026-11-01T12:00:00+02:00"),
                             ("unknown", "invalid"), ("newer", "2026-11-01T10:06:00Z")):
            said = dev.store.capture(f"The {label} note", role="user", thread_id="codex:" + label)
            fact = dev.recall_engine.add_fact(f"The {label} note", [said], former="test")
            assert fact
            with dev.store.connection() as db:
                db.execute("UPDATE recall_facts SET formed_at=? WHERE fact_id=?", (stamp, fact))
            if label == "newer":
                added.append(fact)
        assert changes._facts_since(dev.store, "2026-11-01T10:05:00Z") == added
    finally:
        dev.store.close()
