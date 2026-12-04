"""Admin erasure, abandoned queue writes and manual retry gates; no real model or transport."""

from __future__ import annotations

import json
from argparse import Namespace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from neocore.assistant import card_queue as queue
from neocore.assistant import cards, codex_cards, inspector, memory, threads
from neocore.assistant.memory import DevMemory, Turn
from neocore.shared import admin, client, manage
from neocore.shared.server import MemoryService
from tests.test_cards import CARD
from tests.test_cards_round5 import _connect, home  # noqa: F401
from tests.test_codex_cards import Asker as CardAsker
from tests.test_codex_cards import _event, _rollout
from tests.test_threads import Asker, _night, world  # noqa: F401


@pytest.mark.parametrize("selector", ["turn", "session", "scope"])
def test_admin_permanent_erasure_includes_withdrawn_evidence_and_scrubs_derived_copies(
    home: Path, selector: str,  # noqa: F811
) -> None:
    dev = DevMemory(home, embedder=None)
    try:
        ids = dev.store.capture_turn(thread_id="codex:erase", turn_id="turn", user="A private note",
                                     assistant="A private answer")
        fact = dev.recall_engine.add_fact("A private note", ids, former="test")
        assert fact
        cards.save(dev.store, host="codex", session_id="erase", text=CARD)
        with dev.store.connection() as db:
            db.execute("INSERT INTO threads(sensitivity,thread_id,name,story,story_sources_json,"
                       "updated_at) VALUES('internal','thr_erase','A subject','A story',?,?)",
                       (json.dumps([fact]), cards.now()))
        (home / "profile.json").write_text(json.dumps({"internal": {
            "text": "A private note", "inputs": [{"fact_id": fact, "sources": ids}]}}))
        admin.forget(home, turn=ids[0], reason="withdraw", authorized_by="admin:test", apply=True)
        target = {selector: {"turn": ids[0], "session": "codex:erase", "scope": "internal"}[selector]}
        before = admin.forget(home, **target, reason="erase", authorized_by="admin:test", erase=True)
        assert before["messages"] == 2 and before["facts"] == 1 and before["chat_cards"] == 1
        assert len(dev.store.rows("SELECT 1 FROM evidence")) == 2  # dry run only
        done = admin.forget(home, **target, reason="erase", authorized_by="admin:test",
                            apply=True, erase=True)
        assert done["messages"] == 2
        assert dev.store.rows("SELECT 1 FROM evidence") == []
        assert dev.store.rows("SELECT 1 FROM recall_facts") == []
        assert dev.store.rows("SELECT 1 FROM chat_cards") == []
        assert dev.store.rows("SELECT 1 FROM threads") == []
        assert "A private note" not in (home / "profile.json").read_text()
        assert dev.store.state(ids[0]) == "forgotten"
        with pytest.raises(ValueError, match="forgotten"):
            dev.store.restore(ids[0], reason="undo")
    finally:
        dev.store.close()


@pytest.mark.parametrize("card_only", [False, True])
def test_admin_erasure_uses_shared_remote_pipeline_and_clears_the_outbox(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, card_only: bool,  # noqa: F811
) -> None:
    dev = DevMemory(home, embedder=None)
    service = MemoryService(tmp_path / "server")
    _, token = service.keys.issue("device", "tester")
    _connect(home, token)
    for owner in (dev, service.writer):
        if not card_only:
            assert owner.capture(Turn("codex", "remote", "one", "C:/work/sample", cards.now(),
                                      "A note to erase", ""))
        cards.save(owner.store, host="codex", session_id="remote", text=CARD)
    monkeypatch.setattr(client, "send_card", lambda *args, **kwargs: "error")
    assert cards.keep(home, host="codex", session_id="remote", text=CARD) == "held"
    order: list[str] = []
    online = [False]

    def transport(remote: Any, method: str, path: str, body: Any, key: str, *args: Any) -> Any:
        assert path == "/v1/forget"
        assert dev.store.rows("SELECT 1 FROM chat_cards") == []
        order.append("server")
        if not online[0]:
            raise client.RemoteError("offline")
        raw = json.dumps(body).encode()
        reply = service.handle(method, path, f"Bearer {key}", lambda: raw, len(raw))
        assert reply.status == 200, reply.body
        return reply.body

    monkeypatch.setattr(client, "_call", transport)
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)
    try:
        admin.forget(home, session="codex:remote", reason="erase", authorized_by="admin:test",
                     apply=True, erase=True)
        assert order == ["server"]
        assert list((home / cards.OUTBOX).glob("*")) == []
        state = json.loads((home / queue.STATE).read_text())
        assert state["erased"] == ["codex:remote"] and state["pending"]
        online[0] = True
        assert cards.send_pending(home, client.load(home)) == 1
        assert service.writer.store.rows("SELECT 1 FROM evidence") == []
        assert service.writer.store.rows("SELECT 1 FROM chat_cards") == []
    finally:
        dev.store.close()
        service.recaller.stop()
        service.memory.store.close()
        service.writer.store.close()


@pytest.mark.parametrize("cleanup", ["forget", "disconnect", "authority", "refresh"])
@pytest.mark.parametrize("partial", [False, True])
def test_interrupted_outbox_temporary_files_are_disposable_during_locked_cleanup(
    home: Path, monkeypatch: pytest.MonkeyPatch, cleanup: str, partial: bool,  # noqa: F811
) -> None:
    _connect(home)
    monkeypatch.setattr(client, "send_card", lambda *args, **kwargs: "error")
    real_replace = Path.replace

    def interrupted(path: Path, target: Any) -> Any:
        if path.parent == home / cards.OUTBOX:
            raise OSError("interrupted replacement")
        return real_replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            cards.keep(home, host="codex", session_id="temp", text=CARD)
    [temporary] = (home / cards.OUTBOX).glob("*.tmp")
    if partial:
        temporary.write_bytes(b'\xff{"card":')
    else:
        assert "text" in temporary.read_text()
    monkeypatch.setattr(client, "_call", lambda *args: {"status": "pending"})
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)
    if cleanup == "forget":
        cards.forget_remote(home, "codex:temp")
    elif cleanup == "disconnect":
        manage.disconnect(home)
    elif cleanup == "refresh":
        with queue.locked(home):
            queue.refresh(home)
    else:
        _connect(home, "ncm_test_second")
    assert list((home / cards.OUTBOX).glob("*")) == []


def test_manual_thread_run_waits_for_failure_deadline_even_with_changed_material(
    world: tuple[DevMemory, list[str]],  # noqa: F811
) -> None:
    dev, _ = world
    away = Asker(fail=True)
    for day in (6, 7):
        threads.form(dev.store, "internal", away, now=_night(day))
    budget = threads.Budget.night(dev.store, {}, "2026-11-08")
    before = budget.remaining()
    for changed in (False, True):
        if changed:
            said = dev.store.capture("Blue Harbour paid.", role="user", thread_id="codex:new")
            dev.recall_engine.add_fact("Blue Harbour paid.", [said], former="test")
        receipt = threads.form(dev.store, "internal", away, now=_night(8), force=True, budget=budget)
        assert receipt["calls"] == 0 and receipt["waiting"] == "until 2026-11-09"
        assert budget.remaining() == before
    assert len(away.prompts) == 2
    good = Asker()
    assert threads.form(dev.store, "internal", good, now=_night(9), force=True)["calls"]
    assert threads.form(dev.store, "internal", good, now=_night(9), force=True)["calls"] == 0


def test_threads_run_command_reports_the_persisted_retry_deadline(
    home: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    dev = DevMemory(home, embedder=None)
    today = datetime.now().astimezone()
    retry = (today + timedelta(days=2)).strftime("%Y-%m-%d")
    with dev.store.connection() as db:
        db.execute("INSERT INTO thread_state VALUES('internal',?)", (json.dumps({
            "day": today.strftime("%Y-%m-%d"), "failures": 2, "retry_on": retry}),))
    asked: list[Any] = []
    monkeypatch.setattr(memory, "_ask", lambda *_: lambda *args: asked.append(args) or {})
    dev.config["chat_threads"] = True
    monkeypatch.setattr(memory, "DevMemory", lambda **kwargs: dev)
    try:
        [receipt] = json.loads(memory._cards_command(Namespace(command="threads", name="",
                                                               run=True, clear=False)))
        assert receipt["calls"] == 0 and receipt["waiting"] == f"until {retry}"
        assert asked == []
    finally:
        dev.store.close()


def test_codex_direct_writer_has_no_manual_failure_backoff_bypass(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    clock = [datetime.now(timezone.utc).replace(microsecond=0)]
    monkeypatch.setattr(codex_cards, "_now", lambda: clock[0].isoformat())
    rollout = _rollout(tmp_path)
    away, good = CardAsker(RuntimeError("offline")), CardAsker()
    assert codex_cards.writer(_event(tmp_path, rollout), home, away) == "error"
    for _ in range(3):
        assert codex_cards.writer(_event(tmp_path, rollout), home, good) == "waiting"
    assert good.prompts == []
    clock[0] += timedelta(seconds=61)
    assert codex_cards.writer(_event(tmp_path, rollout), home, good) == "captured"


@pytest.mark.parametrize("card_only", [False, True])
def test_admin_scope_erasure_preserves_other_scopes_of_the_same_chat(
    home: Path, card_only: bool,  # noqa: F811
) -> None:
    dev = DevMemory(home, embedder=None)
    try:
        for scope in ("internal", "work"):
            if not card_only:
                dev.store.capture("The " + scope + " note", role="user", thread_id="codex:scoped",
                                   scope=scope, turn_id=scope)
            cards.save(dev.store, host="codex", session_id="scoped", text=CARD + scope, scope=scope)
        assert sorted(r[0] for r in dev.store.rows("SELECT sensitivity FROM chat_cards")) == [
            "internal", "work"]
        admin.forget(home, scope="internal", reason="erase", authorized_by="admin:test",
                     apply=True, erase=True)
        assert [r[0] for r in dev.store.rows("SELECT sensitivity FROM chat_cards")] == ["work"]
        assert [r[0] for r in dev.store.rows("SELECT sensitivity FROM evidence")] == (
            [] if card_only else ["work"])
    finally:
        dev.store.close()


def test_interrupted_admin_card_only_erasure_resumes_its_remote_registration_and_cleanup(
    home: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    dev = DevMemory(home, embedder=None)
    cards.save(dev.store, host="codex", session_id="resume", text=CARD)
    _connect(home)
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)
    calls: list[Any] = []
    monkeypatch.setattr(client, "_call", lambda *args: calls.append(args) or {"status": "pending"})

    def interrupted(*args: Any) -> Any:
        raise OSError("interrupted before cleanup")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(inspector, "_finish", interrupted)
            with pytest.raises(OSError, match="interrupted"):
                admin.forget(home, session="codex:resume", reason="erase", authorized_by="admin:test",
                             apply=True, erase=True)
        assert (home / inspector.JOB).exists() and calls == []
        assert inspector.finish_forget(dev)
        assert dev.store.rows("SELECT 1 FROM chat_cards") == []
        state = json.loads((home / queue.STATE).read_text())
        assert state["pending"] and state["erased"] == ["codex:resume"]
        assert len(calls) == 1 and calls[0][2] == "/v1/forget"
    finally:
        dev.store.close()


def test_remote_batch_erasure_is_bounded_by_request_size_instead_of_turn_upload_count(tmp_path: Path) -> None:
    service = MemoryService(tmp_path / "server")
    _, token = service.keys.issue("device", "tester")
    store = service.writer.store
    wanted = store.capture("A selected note", role="user", thread_id="codex:batch")
    other = store.capture("An unrelated note", role="user", thread_id="codex:other")
    body = {"conversation": "codex:batch", "request_id": "a" * 32,
            "messages": [wanted, *(f"ev_absent{i}" for i in range(401))]}
    raw = json.dumps(body).encode()
    try:
        reply = service.handle("POST", "/v1/forget", f"Bearer {token}", lambda: raw, len(raw))
        assert reply.status == 200 and reply.body["status"] == "forgotten"
        assert [r[0] for r in store.rows("SELECT evidence_id FROM evidence")] == [other]
    finally:
        service.recaller.stop()
        service.memory.store.close()
        store.close()
