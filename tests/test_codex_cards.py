"""Codex chat cards (opt-in): at most one model call per compaction, within the day's caps, none
when the chat has nothing new, none for a chat with a forgotten or withdrawn message; every call
is counted before it is made. The model is a fake asker."""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from neocore import llm
from neocore.assistant import cards, codex_cards, copies, memory
from neocore.shared import client, keys
from neocore.store import Store
from tests.test_cards import CARD, _Rig, rig  # noqa: F401 - the memory server fixture

SESSION = "0199aaaa-bbbb-4ccc-8ddd-eeeeffff0001"
OTHER = "0199aaaa-bbbb-4ccc-8ddd-eeeeffff0002"


class Asker:
    def __init__(self, reply: Any = None) -> None:
        self.prompts: list[str] = []
        self.reply = reply

    def __call__(self, prompt: str, schema: dict[str, Any]) -> Any:
        self.prompts.append(prompt)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply if self.reply is not None else {
            "card": f"As of: 2026-11-01 10:05 UTC\n1. Goal: tidy the shed planner, take "
                    f"{len(self.prompts)}."}


def _line(kind: str, payload: dict[str, Any], at: str = "") -> str:
    return json.dumps({"timestamp": at, "type": kind, "payload": payload})


def _message(role: str, text: str, at: str) -> str:
    return _line("response_item", {"type": "message", "role": role,
                                   "content": [{"type": "input_text", "text": text}]}, at)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / ".neocore"
    folder.mkdir()
    monkeypatch.setattr(memory, "HOME", folder)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.delenv("NEOCORE_DISABLED", raising=False)
    (folder / "config.json").write_text(json.dumps({"codex_cards": True}), encoding="utf-8")
    return folder


def _rollout(tmp_path: Path, source: str = "cli", session: str = SESSION) -> Path:
    path = tmp_path / "codex" / "sessions" / f"rollout-2026-11-01-{session}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([
        _line("session_meta", {"id": session, "source": source}),
        _message("user", "<neocore_recall>recalled text</neocore_recall>Plan the shed.",
                 "2026-11-01T10:00:00Z"),
        _message("assistant", "Planned it.", "2026-11-01T10:01:00Z"),
    ]) + "\n", encoding="utf-8")
    return path


def _event(tmp_path: Path, rollout: Path, session: str = SESSION) -> Path:
    path = tmp_path / f"event-{len(list(tmp_path.glob('event-*')))}.json"
    path.write_text(json.dumps({"session_id": session, "transcript_path": str(rollout)}),
                    encoding="utf-8")
    return path


def _ledger(home: Path) -> list[dict[str, Any]]:
    path = home / codex_cards.FOLDER / "ledger.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _calls(home: Path) -> int:
    """Model calls the ledger counted (a reservation is one; its settle row none)."""
    return sum(int(row.get("calls", 1)) for row in _ledger(home))


def test_one_call_makes_the_card_and_a_chat_with_nothing_new_costs_none(
    home: Path, tmp_path: Path,
) -> None:
    rollout, ask = _rollout(tmp_path), Asker()
    assert codex_cards.writer(_event(tmp_path, rollout), home, ask) == "captured"
    assert len(ask.prompts) == 1 and "Plan the shed." in ask.prompts[0]
    assert "recalled text" not in ask.prompts[0]  # NeoCore's own recall is not the chat
    store = Store(home / "neocore.db")
    try:
        [card] = cards.readable(store.rows, {"internal"})
    finally:
        store.close()
    assert card.chat_key == f"codex:{SESSION}" and card.source == "writer"
    assert codex_cards.writer(_event(tmp_path, rollout), home, ask) == "nothing-new"
    assert len(ask.prompts) == 1 and _calls(home) == 1
    state = json.loads((home / codex_cards.FOLDER / "state.json").read_text(encoding="utf-8"))
    assert state == {SESSION: {"last_message_utc": "2026-11-01T10:01:00Z"}}  # no card text

    with open(rollout, "a", encoding="utf-8") as handle:
        handle.write(_message("user", "Add the timber prices.", "2026-11-01T11:00:00Z") + "\n")
    assert codex_cards.writer(_event(tmp_path, rollout), home, ask) == "captured"
    assert "<previous_card>" in ask.prompts[1] and "Plan the shed." not in ask.prompts[1]


def test_off_unless_opted_in_and_never_for_automation(home: Path, tmp_path: Path) -> None:
    ask = Asker()
    (home / "config.json").write_text("{}", encoding="utf-8")
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home, ask) == "off"
    (home / "config.json").write_text(json.dumps({"codex_cards": True, "chat_cards": False}),
                                      encoding="utf-8")
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home, ask) == "off"
    (home / "config.json").write_text(json.dumps({"codex_cards": True}), encoding="utf-8")
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path, "exec")), home,
                              ask) == "nothing-new"
    assert ask.prompts == [] and _ledger(home) == []


def test_the_days_caps_hold_and_config_can_only_lower_them(home: Path, tmp_path: Path) -> None:
    assert codex_cards.caps({"codex_card_limit": 99, "codex_card_tokens": 5}) == (15, 5)
    ledger = home / codex_cards.FOLDER / "ledger.jsonl"
    ledger.parent.mkdir()
    today = datetime.now(timezone.utc).isoformat()
    ledger.write_text("\n".join(json.dumps({"utc": today, "tokens": 10})
                                for _ in range(15)) + "\n", encoding="utf-8")
    ask = Asker()
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home, ask) == "capped"
    ledger.write_text(json.dumps({"utc": today, "tokens": 10}) + "\n", encoding="utf-8")
    (home / "config.json").write_text(json.dumps({"codex_cards": True, "codex_card_limit": 1}),
                                      encoding="utf-8")
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home, ask) == "capped"
    (home / "config.json").write_text(json.dumps({"codex_cards": True,
                                                  "codex_card_tokens": 50}), encoding="utf-8")
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home, ask) == "capped"
    assert ask.prompts == []  # the prompt alone would pass the tokens left: no call


def test_every_call_is_counted_even_when_it_fails(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rollout = _rollout(tmp_path)
    clock = [datetime.now(timezone.utc).replace(microsecond=0)]
    monkeypatch.setattr(codex_cards, "_now", lambda: clock[0].isoformat())
    assert codex_cards.writer(_event(tmp_path, rollout), home,
                              Asker(RuntimeError("away"))) == "error"
    clock[0] += timedelta(seconds=61)
    assert codex_cards.writer(_event(tmp_path, rollout), home,
                              Asker({"card": "Here is your card"})) == "bad-card"
    rows = _ledger(home)
    reserved = [row for row in rows if row.get("calls") == 1]
    settled = [row for row in rows if row.get("calls") == 0]
    assert len(reserved) == 2 and len(settled) == 2 and reserved[1]["tokens"] > 0
    assert settled[0]["error"] == "RuntimeError" and "error" not in settled[1]
    assert codex_cards.spent_today(home / codex_cards.FOLDER / "ledger.jsonl")[0] == 2
    assert not (home / codex_cards.FOLDER / "state.json").exists()  # success state stays separate


def test_a_codex_compaction_rearms_the_index_and_starts_the_writer_only_when_opted_in(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[tuple[str, ...]] = []
    monkeypatch.setattr(memory, "_detached", lambda *args: started.append(args))
    monkeypatch.setattr(memory, "read_event", lambda: {"session_id": SESSION})
    events = tmp_path / "events"
    events.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(events))
    shown = cards._armed_path(home, SESSION)
    shown.parent.mkdir(parents=True)
    shown.write_text(json.dumps({"shown": True}), encoding="utf-8")
    (home / "config.json").write_text("{}", encoding="utf-8")
    codex_cards.compact_hook()
    assert not shown.exists() and started == []
    (home / "config.json").write_text(json.dumps({"codex_cards": True}), encoding="utf-8")
    codex_cards.compact_hook()  # models off (the session's NEOCORE_NO_MODEL): no writer, no file
    assert started == [] and list(events.iterdir()) == []
    monkeypatch.delenv(llm.NO_MODEL)  # this test only: `_detached` is stubbed above
    codex_cards.compact_hook()
    assert len(started) == 1 and started[0][0] == "codex-card-writer"
    event = json.loads(Path(started[0][1]).read_text(encoding="utf-8"))
    assert event == {"session_id": SESSION, "transcript_path": None}
    Path(started[0][1]).unlink()


def test_a_codex_chat_in_a_scratch_folder_gets_no_card_and_no_call(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rollout = _rollout(tmp_path)
    lines = rollout.read_text(encoding="utf-8").splitlines()
    lines[0] = _line("session_meta", {"id": SESSION, "source": "cli", "cwd": "/tmp/try-it"})
    rollout.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ask = Asker()
    assert codex_cards.writer(_event(tmp_path, rollout), home, ask) == "scratch"
    assert ask.prompts == [] and _ledger(home) == []
    started: list[tuple[str, ...]] = []
    monkeypatch.setattr(memory, "_detached", lambda *args: started.append(args))
    monkeypatch.setattr(memory, "read_event", lambda: {
        "session_id": SESSION, "cwd": r"C:\Users\pat\AppData\Local\Temp\try-it"})
    monkeypatch.delenv(llm.NO_MODEL)  # this test only: `_detached` is stubbed above
    codex_cards.compact_hook()
    assert started == []  # no writer started for it either


# -- forgotten and withdrawn chats (checked before anything is read or sent) -----------------


@pytest.mark.parametrize(("step", "status"), [("forget", "forgotten"), ("revoke", "withdrawn")])
def test_a_forgotten_or_withdrawn_codex_chat_is_never_sent_to_the_model(
    home: Path, tmp_path: Path, step: str, status: str,
) -> None:
    store = Store(home / "neocore.db")
    try:
        said = store.capture("Plan the shed.", role="user", thread_id=f"codex:{SESSION}",
                             occurred_at="2026-11-01T10:00:00+00:00")
        assert said
        getattr(store, step)(said, reason="test")
    finally:
        store.close()
    ask = Asker()
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home, ask) == status
    assert ask.prompts == [] and _ledger(home) == []  # no call, nothing counted


def _connect(home: Path, url: str, key: str) -> None:
    keys.write_key_file(home / "device.key", key)
    (home / "remote.json").write_text(json.dumps({"url": url,
                                                  "key_file": str(home / "device.key")}),
                                      encoding="utf-8")


def test_on_a_memory_server_the_server_is_asked_first_and_unable_to_ask_means_no_card(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect(home, "http://127.0.0.1:9", "ncm_device_key")

    def away(*args: Any, **kwargs: Any) -> Any:
        raise client.RemoteError("away")

    monkeypatch.setattr(client, "_call", away)
    ask = Asker()
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home, ask) == "unchecked"
    # A server too old to know the question answers it as a card it rejects.
    monkeypatch.setattr(client, "_call", lambda *args, **kwargs: {"status": "rejected"})
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home, ask) == "unchecked"
    assert ask.prompts == [] and _ledger(home) == []


def test_the_server_refuses_a_forgotten_chat_and_gives_the_previous_card(
    home: Path, tmp_path: Path, rig: _Rig,  # noqa: F811
) -> None:
    key = rig.key("pc1", "internal")
    _connect(home, f"http://127.0.0.1:{rig.port}", key)
    store = rig.service.writer.store
    said = store.capture("Plan the other shed.", role="user", thread_id=f"codex:{OTHER}",
                         occurred_at="2026-11-01T10:00:00+00:00")
    assert said
    store.forget(said, reason="test")
    ask = Asker()
    rollout = _rollout(tmp_path, session=OTHER)
    assert codex_cards.writer(_event(tmp_path, rollout, OTHER), home, ask) == "forgotten"
    assert ask.prompts == [] and _ledger(home) == []  # never sent to the model

    previous = {"host": "codex", "session_id": SESSION, "title": "Shed",
                "text": CARD.replace("garden shed planner", "garden shed plan, take one")}
    assert rig.call(key, "/v1/cards", previous) == {"status": "captured"}
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home, ask) == "captured"
    assert "<previous_card>" in ask.prompts[0] and "take one" in ask.prompts[0]
    assert _calls(home) == 1


def test_the_server_tells_a_forget_or_withdrawal_only_in_the_asking_keys_scopes(
    rig: _Rig,  # noqa: F811
) -> None:
    own, other = rig.key("pc1", "internal"), rig.key("pc2", "work")
    store = rig.service.writer.store
    for session, step in ((SESSION, "forget"), (OTHER, "revoke")):
        said = store.capture("Plan the work shed.", role="user", thread_id=f"codex:{session}",
                             scope="work", occurred_at="2026-11-01T10:00:00+00:00")
        assert said
        getattr(store, step)(said, reason="test")

    def check(key: str, session: str) -> str:
        return str(rig.call(key, "/v1/cards", {"check": True, "host": "codex",
                                               "session_id": session})["status"])

    assert check(other, SESSION) == "forgotten" and check(other, OTHER) == "withdrawn"
    assert check(own, SESSION) == "ok" and check(own, OTHER) == "ok"  # not its scope: not told
    card = {"host": "codex", "session_id": SESSION, "text": CARD}
    assert rig.call(own, "/v1/cards", card) == {"status": "rejected"}  # refused all the same
    assert rig.call(other, "/v1/cards", card) == {"status": "forgotten"}


def test_legacy_forgets_with_unknown_scopes_are_not_disclosed_to_server_keys(
    rig: _Rig,  # noqa: F811
) -> None:
    store = rig.service.writer.store
    with store.connection() as db:
        db.execute("INSERT INTO chat_cards_forgotten(chat_key,at) VALUES(?,?)",
                   (f"codex:{SESSION}", cards.now()))
    for scope in ("internal", "work"):
        key = rig.key(scope, scope)
        assert rig.call(key, "/v1/cards", {"check": True, "host": "codex",
                                            "session_id": SESSION}) == {
                                                "status": "ok", "previous": ""}
        assert rig.call(key, "/v1/cards", {"host": "codex", "session_id": SESSION,
                                            "text": CARD}) == {"status": "rejected"}
    assert cards.status_of(store.rows, f"codex:{SESSION}", {"internal"}) == ("forgotten", "")


# -- one writer per chat, and the caps held by writers running at once -------------------------


def test_a_second_writer_for_the_same_chat_is_busy_and_costs_nothing(
    home: Path, tmp_path: Path,
) -> None:
    lock = home / codex_cards.FOLDER / "locks" / f"{SESSION}.lock"
    ask = Asker()
    with copies.file_lock(lock):
        assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home, ask) == "busy"
    assert ask.prompts == [] and _ledger(home) == []
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home, ask) == "captured"


def test_a_call_is_counted_before_it_is_made_so_writers_at_once_keep_the_cap(
    home: Path, tmp_path: Path,
) -> None:
    (home / "config.json").write_text(json.dumps({"codex_cards": True, "codex_card_limit": 1}),
                                      encoding="utf-8")
    other = _rollout(tmp_path, session=OTHER)
    seen: list[str] = []

    class Meanwhile(Asker):
        def __call__(self, prompt: str, schema: dict[str, Any]) -> Any:
            assert _calls(home) == 1  # this call is on the ledger already
            seen.append(codex_cards.writer(_event(tmp_path, other, OTHER), home, Asker()))
            return super().__call__(prompt, schema)

    ask = Meanwhile()
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home, ask) == "captured"
    assert seen == ["busy"] and len(ask.prompts) == 1 and _calls(home) == 1


def test_the_ledger_keeps_only_todays_rows_once_it_grows(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(codex_cards, "LEDGER_BYTES", 200)
    ledger = home / codex_cards.FOLDER / "ledger.jsonl"
    ledger.parent.mkdir()
    ledger.write_text("".join(json.dumps({"utc": "2020-01-01T00:00:00+00:00", "tokens": 1})
                              + "\n" for _ in range(20)), encoding="utf-8")
    assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home, Asker()) == "captured"
    rows = _ledger(home)
    assert rows and all(not row["utc"].startswith("2020") for row in rows)
