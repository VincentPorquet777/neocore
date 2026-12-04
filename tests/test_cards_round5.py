"""Round-five authority regressions. Models and remote transports are stand-ins only."""

from __future__ import annotations

import json
import subprocess
import threading
import types
from argparse import Namespace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from neocore import cli
from neocore.assistant import cards, codex_cards, memory, threads
from neocore.assistant.memory import DevMemory
from neocore.shared import client, manage
from neocore.shared.server import MemoryService
from neocore.store import Store
from tests.test_cards import CARD
from tests.test_codex_cards import OTHER, SESSION, Asker, _event, _rollout
from tests.test_threads import Echo, _night, world  # noqa: F401 - fixture


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "memory"
    folder.mkdir()
    monkeypatch.setattr(memory, "HOME", folder)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    (folder / "config.json").write_text('{"codex_cards": true}', encoding="utf-8")
    return folder


def test_withdrawal_hides_about_and_naming_metadata(
    world: tuple[DevMemory, list[str]],  # noqa: F811
) -> None:
    dev, ids = world
    threads.form(dev.store, "internal", Echo(), now=_night(6))
    with dev.store.connection() as db:
        db.execute("UPDATE threads SET about='Restricted about wording' WHERE name='Blue Harbour'")
    dev.store.revoke(ids[4], reason="test")
    assert "Restricted about wording" not in threads.open_text(
        dev.store.rows, {"internal"}, "Blue Harbour")
    # The first sample named the threads, although readable members remain.
    dev.store.revoke(ids[0], reason="test")
    assert "Blue Harbour" not in threads.map_text(dev.store.rows, {"internal"})
    assert threads.visible(dev.store.rows, {"internal"}, threads.load(
        dev.store.rows, {"internal"})) == []


def test_withdrawn_card_prose_is_never_reused_in_a_model_prompt(
    world: tuple[DevMemory, list[str]],  # noqa: F811
) -> None:
    dev, _ = world
    said = dev.store.capture("Blue Harbour briefing.", role="user", thread_id="codex:card")
    assert said
    cards.save(dev.store, host="codex", session_id="card", text=CARD)
    [card] = cards.readable(dev.store.rows, {"internal"})
    threads.form(dev.store, "internal", Echo(), now=_night(6))
    with dev.store.connection() as db:
        db.execute("UPDATE threads SET story='Restricted card wording',about='Restricted card "
                   "wording',story_sources_json=? WHERE name='Blue Harbour'",
                   (json.dumps([card.card_id]),))
    dev.store.revoke(said, reason="test")
    ask = Echo()
    threads.form(dev.store, "internal", ask, now=_night(7), force=True)
    assert ask.prompts and all("Restricted card wording" not in p for p in ask.prompts)


def _legacy_store(path: Path) -> Any:
    result = subprocess.run(["git", "show", "77395c5:src/neocore/store.py"],
                            capture_output=True, check=True)
    module = types.ModuleType("legacy_store_0315")
    exec(compile(result.stdout, "legacy_store_0315.py", "exec"), module.__dict__)
    return module.Store(path)


def test_upgrade_attributes_0315_erasure_to_a_surviving_turn_side(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    old = _legacy_store(path)
    user, _ = old.capture_turn(thread_id="codex:old", user="Old note", assistant="Noted",
                               turn_id="t1")
    old.forget(user, reason="test")
    old.close()
    store = Store(path)
    try:
        assert cards.save(store, host="codex", session_id="old", text=CARD) == "forgotten"
        assert store.rows("SELECT chat_key FROM chat_cards_forgotten")[0][0] == "codex:old"
    finally:
        store.close()


def test_upgrade_with_unattributable_0315_erasure_requires_a_fresh_summary(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    old = _legacy_store(path)
    said = old.capture("Old note", role="user", thread_id="codex:old")
    old.forget(said, reason="test")
    old.close()
    store = Store(path)
    try:
        assert cards.save(store, host="codex", session_id="old", text=CARD) == "rejected"
        assert cards.save(store, host="codex", session_id="unknown", text="Old summary") == (
            "rejected")
        fresh = f"As of: {cards.now()}\nGoal: a fresh post-upgrade note."
        cards.chat_started(store, "codex:new", cards.now())
        assert cards.save(store, host="codex", session_id="new", text=fresh) == "captured"
    finally:
        store.close()


@pytest.mark.parametrize("failure", ["error", "malformed", "held"])
def test_codex_attempts_wait_on_unchanged_input_and_grow_the_wait(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    clock = [datetime.now(timezone.utc).replace(microsecond=0)]
    monkeypatch.setattr(codex_cards, "_now", lambda: clock[0].isoformat())
    if failure == "held":
        monkeypatch.setattr(cards, "keep", lambda *args, **kwargs: "held")
    reply = RuntimeError("away") if failure == "error" else {"card": "bad"} if (
        failure == "malformed") else None
    ask, rollout = Asker(reply), _rollout(tmp_path)
    expected = {"error": "error", "malformed": "bad-card", "held": "held"}[failure]
    assert codex_cards.writer(_event(tmp_path, rollout), home, ask) == expected
    for _ in range(3):
        assert codex_cards.writer(_event(tmp_path, rollout), home, ask) == "waiting"
    assert len(ask.prompts) == 1
    first = json.loads((home / codex_cards.FOLDER / "attempts.json").read_text())[SESSION]
    clock[0] += timedelta(seconds=61)
    assert codex_cards.writer(_event(tmp_path, rollout), home, ask) == expected
    second = json.loads((home / codex_cards.FOLDER / "attempts.json").read_text())[SESSION]
    assert second["failures"] == 2 and first["input_sha256"] == second["input_sha256"]
    assert datetime.fromisoformat(second["retry_on"]) - clock[0] > timedelta(seconds=61)
    assert not (home / codex_cards.FOLDER / "state.json").exists()


def _connect(home: Path, key: str = "ncm_test_first", *, ssh: str = "", socket: str = "") -> None:
    source = home / "source.key"
    source.write_text(key, encoding="utf-8")
    manage.connect(home, url="http://127.0.0.1:9", key_file=source, ssh_host=ssh, socket=socket)


def test_connected_forget_erases_server_cards_and_messages_in_the_write_scope_only(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = MemoryService(tmp_path / "server")
    _, token = service.keys.issue("device", "tester", read_scopes=("internal", "work"),
                                  write_scope="internal")
    _connect(home, token)
    calls: list[str] = []

    def transport(remote: Any, method: str, path: str, body: Any, key: str, seconds: float) -> Any:
        calls.append(path)
        raw = json.dumps(body).encode()
        reply = service.handle(method, path, f"Bearer {key}", lambda: raw, len(raw))
        assert reply.status == 200, reply.body
        return reply.body

    monkeypatch.setattr(client, "_call", transport)
    store = service.writer.store
    try:
        for scope in ("internal", "work"):
            said = store.capture(f"The {scope} note.", role="user", thread_id="codex:remote",
                                 scope=scope, turn_id=scope)
            service.writer.recall_engine.add_fact(f"The {scope} note.", [said], former="test")
            assert cards.save(store, host="codex", session_id="remote", scope=scope,
                              text=CARD + scope) == "captured"
        cli.forget(Namespace(conversation="codex:remote", reason="test", dry_run=True))
        assert len(store.rows("SELECT * FROM chat_cards")) == 2
        cli.forget(Namespace(conversation="codex:remote", reason="test", dry_run=False))
        assert "/v1/forget" in calls
        assert [r[0] for r in store.rows("SELECT sensitivity FROM chat_cards")] == ["work"]
        assert [r[0] for r in store.rows("SELECT sensitivity FROM evidence")] == ["work"]
        assert [r[0] for r in store.rows("SELECT text FROM recall_facts")] == ["The work note."]
        before = list(calls)
        assert cards.keep(home, host="codex", session_id="remote", text=CARD) == "forgotten"
        assert calls == before
        state = json.loads((home / "cards-authority.json").read_text())
        assert state["pending"] == {} and state["erased"] == ["codex:remote"]
        cli.forget(Namespace(conversation="codex:future-*", reason="test", dry_run=False))
        assert cards.save(store, host="codex", session_id="future-unseen", text=CARD) == (
            "forgotten")  # the server has never seen this chat, so enumeration is insufficient
    finally:
        service.recaller.stop()
        service.memory.store.close()
        service.writer.store.close()


def test_pending_server_forget_blocks_uploads_until_and_after_acknowledgement(
    home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(home)
    sent: list[Any] = []
    monkeypatch.setattr(client, "send_card", lambda *args, **kwargs: sent.append(args) or "captured")

    def away(*args: Any, **kwargs: Any) -> Any:
        raise client.RemoteError("away")

    monkeypatch.setattr(client, "_call", away)
    cli.forget(Namespace(conversation="codex:pending", reason="test", dry_run=False))
    assert cards.keep(home, host="codex", session_id="pending", text=CARD) == "forgotten"
    assert sent == []
    state = json.loads((home / "cards-authority.json").read_text())
    assert len(state["pending"]) == 1
    monkeypatch.setattr(client, "_call", lambda remote, method, path, body, key, seconds: {
        "status": "forgotten", "request_id": body["request_id"]})
    assert cards.chat_status(home, "codex", "pending") == ("forgotten", "")
    state = json.loads((home / "cards-authority.json").read_text())
    assert state["pending"] == {} and state["erased"] == ["codex:pending"]
    assert sent == []


def test_local_tombstone_is_checked_before_remote_card_upload(
    home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = Store(home / "neocore.db")
    said = store.capture("A forgotten note.", role="user", thread_id="codex:local")
    store.forget(said, reason="test")
    store.close()
    _connect(home)
    sent: list[Any] = []
    monkeypatch.setattr(client, "send_card", lambda *a, **k: sent.append(a) or "captured")
    assert cards.keep(home, host="codex", session_id="local", text=CARD) != "captured"
    assert sent == []


@pytest.mark.parametrize("cleanup", ["forget", "disconnect"])
def test_failed_send_after_cleanup_never_requeues_a_card(
    home: Path, monkeypatch: pytest.MonkeyPatch, cleanup: str,
) -> None:
    _connect(home)
    monkeypatch.setattr(client, "_call", lambda *args, **kwargs: {"status": "pending"})

    def fail_after_cleanup(*args: Any, **kwargs: Any) -> str:
        if cleanup == "forget":
            cli.forget(Namespace(conversation="codex:race", reason="test", dry_run=False))
        else:
            manage.disconnect(home)
        return "error"

    monkeypatch.setattr(client, "send_card", fail_after_cleanup)
    cards.keep(home, host="codex", session_id="race", text=CARD)
    assert list((home / cards.OUTBOX).glob("*.json")) == []


def test_retry_bookkeeping_cannot_recreate_a_queue_deleted_during_send(
    home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(home)
    monkeypatch.setattr(client, "send_card", lambda *a, **k: "error")
    assert cards.keep(home, host="codex", session_id="retry", text=CARD) == "held"

    def removed(*args: Any, **kwargs: Any) -> str:
        cards.drop_held(home)
        return "error"

    monkeypatch.setattr(client, "send_card", removed)
    cards.send_held(home, client.load(home))
    assert list((home / cards.OUTBOX).glob("*.json")) == []


@pytest.mark.parametrize("changed", ["key", "ssh", "socket"])
def test_outbox_is_bound_to_key_and_ssh_authority_at_the_same_url(
    home: Path, monkeypatch: pytest.MonkeyPatch, changed: str,
) -> None:
    _connect(home, ssh="first", socket="/first")
    monkeypatch.setattr(client, "send_card", lambda *a, **k: "error")
    assert cards.keep(home, host="codex", session_id="queued", text=CARD) == "held"
    [path] = (home / cards.OUTBOX).glob("*.json")
    raw = path.read_text()
    assert "ncm_test_first" not in raw
    _connect(home, "ncm_test_second" if changed == "key" else "ncm_test_first",
             ssh="second" if changed == "ssh" else "first",
             socket="/second" if changed == "socket" else "/first")
    assert list((home / cards.OUTBOX).glob("*.json")) == []


def test_key_replaced_just_before_send_cannot_receive_the_old_authoritys_card(
    home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(home)
    real = client.send_card
    sent: list[Any] = []
    monkeypatch.setattr(client, "_call", lambda *a, **k: sent.append(a) or {"status": "captured"})

    def switched(remote: Any, folder: Path, card: Any, **kwargs: Any) -> str:
        (home / "memory.key").write_text("ncm_test_second", encoding="utf-8")
        return real(remote, folder, card, **kwargs)

    monkeypatch.setattr(client, "send_card", switched)
    cards.keep(home, host="codex", session_id="switch", text=CARD)
    assert sent == [] and list((home / cards.OUTBOX).glob("*.json")) == []


def test_cleanup_wins_over_a_real_concurrent_late_writer(
    home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(home)
    started, release = threading.Event(), threading.Event()
    results: list[str] = []

    def sending(*args: Any, **kwargs: Any) -> str:
        started.set()
        assert release.wait(5)
        return "error"

    monkeypatch.setattr(client, "send_card", sending)
    worker = threading.Thread(target=lambda: results.append(cards.keep(
        home, host="codex", session_id="threaded", text=CARD)))
    worker.start()
    try:
        assert started.wait(5)
        manage.disconnect(home)
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert results != ["held"] and list((home / cards.OUTBOX).glob("*.json")) == []


def test_codex_success_resets_failure_state_and_unchanged_success_costs_nothing(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [datetime.now(timezone.utc).replace(microsecond=0)]
    monkeypatch.setattr(codex_cards, "_now", lambda: clock[0].isoformat())
    rollout, failed, good = _rollout(tmp_path), Asker(RuntimeError("away")), Asker()
    assert codex_cards.writer(_event(tmp_path, rollout), home, failed) == "error"
    assert codex_cards.writer(_event(tmp_path, rollout), home, good) == "waiting"
    assert good.prompts == []
    clock[0] += timedelta(seconds=61)
    assert codex_cards.writer(_event(tmp_path, rollout), home, good) == "captured"
    for _ in range(2):
        assert codex_cards.writer(_event(tmp_path, rollout), home, good) == "nothing-new"
    attempt = json.loads((home / codex_cards.FOLDER / "attempts.json").read_text())[SESSION]
    assert attempt["failures"] == 0 and attempt["retry_on"] == "" and len(good.prompts) == 1


def test_codex_budget_counts_output_that_is_stripped_before_saving(home: Path, tmp_path: Path) -> None:
    (home / "config.json").write_text(json.dumps({
        "codex_cards": True, "codex_card_tokens": 6000}), encoding="utf-8")
    raw = CARD + "\nContinue the conversation from where it left off " + "notes " * 20_000
    ask = Asker({"card": raw})
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home, ask) == "captured"
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path, session=OTHER), OTHER),
                              home, ask) == "capped"
    assert len(ask.prompts) == 1
