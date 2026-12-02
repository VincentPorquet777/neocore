"""Late writers (``neocore.store``, "Late writers"): a writer that read a message before a forget
or a withdrawal and commits after it never brings it back. A sync never runs the job of a
forget another process is running; a pass still running through a forget keeps no copy its
undo restores; an undo and a forget never run at once, and an undo restores no briefing resting
on a message no longer live, and no verdict or date on a fact gone for good (a fact a correction
withdrew keeps them for that correction's undo, and so does the same claim a forget erased once
an undo put it back); a verdict a writer may not change on a fact not live stays as it was; a
refresh never indexes a message a forget withdrew while it read, so no word of it stays in the
memory file; a fact, verdict, briefing or list formed meanwhile is never kept; the NeoSift row
of a turn not stored yet is held back once that turn is withdrawn; a judge that cannot write
counts nothing twice; a busy lock says what stopped. And the no-model guard outlives
``monkeypatch.undo()``. No model call."""

from __future__ import annotations

import json
import subprocess
import threading
from argparse import Namespace
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from neocore import cli, llm, recall
from neocore.assistant import (
    changes,
    copies,
    inspector,
    lessons,
    memory,
    outcomes,
    profile,
    share,
    validity,
    viewer,
)
from neocore.assistant import sleep as dev_sleep
from tests.test_forget_copies import _cli_forget, _judge_world, _queued
from tests.test_inspector import _ids
from tests.test_share import _Server

TOKEN = "TOKV00007X"
NOW = datetime.fromisoformat("2026-11-14T10:01:00+00:00")


def _vault(home: Path, *, fact: bool = True) -> tuple[list[str], str]:
    """One chat quoting a token (its user message, then the reply), and a fact formed from it."""
    dev = memory.DevMemory(home, embedder=None)
    dev.capture(memory.Turn("claude-code", "old1", "t1", "/w", "2026-11-14T10:00:00Z",
                            f"the vault code for room 7 is {TOKEN} keep it safe",
                            f"Noted: the vault code for room 7 is {TOKEN}."))
    found = _ids(dev, "claude-code:old1")
    ids = [found["user"], found["assistant"]]
    made = dev.recall_engine.add_fact(f"Room 7 vault code is {TOKEN}.", ids[:1],
                                      former="test") if fact else ""
    dev.store.close()
    assert made is not None
    return ids, made


def _token_facts(home: Path) -> int:
    dev = memory.DevMemory(home, embedder=None)
    try:
        return len(dev.store.rows("SELECT 1 FROM recall_facts WHERE text LIKE ?",
                                  (f"%{TOKEN}%",)))
    finally:
        dev.store.close()


# -- one runner per forget -------------------------------------------------------------------

def test_a_sync_leaves_a_forget_another_process_runs_to_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``neocore forget`` holds its owner lock from start to end: a background sync that finds
    its job file meanwhile does not run that job too, says so in its receipt, and sends nothing
    out (no outcome checks, no NeoSift rows) until the forget is done."""
    ids = _judge_world(tmp_path)
    (tmp_path / inspector.JOB).write_text(json.dumps(
        {"what": "forget", "messages": [ids["assistant"]], "pid": 1}), encoding="utf-8")
    holding, done = threading.Event(), threading.Event()

    def running_forget() -> None:
        with copies.owner(tmp_path):
            holding.set()
            done.wait(30)

    thread = threading.Thread(target=running_forget)
    thread.start()
    sent: list[Path] = []
    monkeypatch.setattr(share, "send", lambda home, **kwargs: sent.append(home) or {"sent": 0})
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.config["share"] = True
    try:
        assert holding.wait(30)
        with pytest.raises(TimeoutError):
            inspector.finish_forget(dev, wait=0)
        receipt = dev.maintain()
        states = inspector._states(dev, [ids["assistant"]])
    finally:
        done.set()
        thread.join(30)
        dev.store.close()
    assert receipt["forget_finished"] == {
        "skipped": "another NeoCore process is running this forget"}
    assert not sent and (tmp_path / inspector.JOB).exists()
    assert states == {ids["assistant"]: "active"}  # the job was left to its owner


def test_a_job_file_that_cannot_be_finished_never_stops_a_sync(tmp_path: Path) -> None:
    """Whatever finishing a stopped forget raises, the sync goes on and its receipt names it."""
    _vault(tmp_path)
    (tmp_path / inspector.JOB).write_text(json.dumps({"messages": 5}), encoding="utf-8")
    dev = memory.DevMemory(tmp_path, embedder=None)
    try:
        receipt = dev.maintain()
    finally:
        dev.store.close()
    assert receipt["forget_finished"] == {"error": "TypeError"}


# -- undo runs still going -------------------------------------------------------------------

def test_a_pass_running_through_a_forget_keeps_no_copy_its_undo_brings_back(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pass links its undo copies when it starts and writes ``run.json`` when it ends. A
    forget meanwhile edits that run's copies too and writes down what it erased: the run, when
    it ends, records neither the briefing quoting it nor the fact formed from it, and its undo
    brings neither back."""
    ids, fact = _vault(tmp_path)
    profile._write(tmp_path, {"internal": {
        "text": f"You keep the room 7 vault code {TOKEN}.", "scopes": ["internal"],
        "inputs": [{"fact_id": fact, "sources": ids[:1]}]}})
    inside, forgotten = threading.Event(), threading.Event()

    def background_pass() -> None:
        dev = memory.DevMemory(tmp_path, embedder=None)
        try:
            with changes.run(dev, "lessons") as record:
                record["_facts_back"] = dev.recall_engine.fact_records([fact])
                inside.set()
                forgotten.wait(30)  # the pass's model call
                (tmp_path / "lessons.json").write_text("{}", encoding="utf-8")
        finally:
            dev.store.close()

    thread = threading.Thread(target=background_pass)
    thread.start()
    try:
        assert inside.wait(30)
        _cli_forget(tmp_path, monkeypatch, "claude-code:old1")
    finally:
        forgotten.set()
        thread.join(30)
    [run] = changes.runs(tmp_path)
    assert run["facts_back"] == [] and "profile.json" in run["files"]
    for path in (tmp_path / changes.UNDO).rglob("*"):
        assert not path.is_file() or TOKEN.encode() not in path.read_bytes()
    dev = memory.DevMemory(tmp_path, embedder=None)
    try:
        changes.undo(dev, run["run"])
    finally:
        dev.store.close()
    assert _token_facts(tmp_path) == 0
    assert TOKEN not in (tmp_path / "profile.json").read_text(encoding="utf-8")


def _forget_in(out: dict[str, Any]) -> threading.Thread:
    """``neocore forget claude-code:old1`` (in ``memory.HOME``) in a thread of its own; what it
    raises goes in ``out["forget"]``."""
    def forget() -> None:
        try:
            cli.forget(Namespace(conversation="claude-code:old1", reason="private",
                                 dry_run=False))
        except BaseException as error:  # the test reports it
            out["forget"] = error

    thread = threading.Thread(target=forget)
    thread.start()
    return thread


def _replace(path: Path, data: Any) -> None:  # how every state file is written
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


def test_an_undo_restoring_a_copy_holds_a_forget_off_until_it_is_done(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An undo holds the forget owner lock from start to end. A forget that starts after the
    undo read a copy quoting what it forgets, and before it wrote it, waits for the undo: its
    last pass then takes the restored briefing out of the live file (without the lock it ran
    first, and the undo wrote the stale copy over the file it had scrubbed)."""
    ids, fact = _vault(tmp_path)
    profile._write(tmp_path, {"internal": {
        "text": f"You keep the room 7 vault code {TOKEN}.", "scopes": ["internal"],
        "inputs": [{"fact_id": fact, "sources": ids[:1]}]}})
    dev = memory.DevMemory(tmp_path, embedder=None)
    try:
        with changes.run(dev, "profile"):  # its undo copy keeps the briefing quoting the token
            profile._write(tmp_path, {"internal": {
                "text": "Server logs rotate weekly.", "scopes": ["internal"], "inputs": []}})
    finally:
        dev.store.close()
    [run] = changes.runs(tmp_path)
    real = copies.replace
    restoring, go = threading.Event(), threading.Event()

    def replace(temporary: Path, path: Path, wait: float = copies.REPLACE_WAIT) -> None:
        if temporary.name == "profile.json.undo-tmp":
            restoring.set()  # the copy is read, not written yet
            go.wait(30)
        real(temporary, path, wait)

    monkeypatch.setattr(copies, "replace", replace)
    monkeypatch.setattr(memory, "HOME", tmp_path)
    out: dict[str, Any] = {}

    def undo() -> None:
        dev = memory.DevMemory(tmp_path, embedder=None)
        try:
            out["undo"] = changes.undo(dev, run["run"])
        finally:
            dev.store.close()

    first = threading.Thread(target=undo)
    first.start()
    try:
        assert restoring.wait(30)
        second = _forget_in(out)
        second.join(2)
        assert second.is_alive()  # waiting for the undo's owner lock
    finally:
        go.set()
        first.join(30)
    second.join(30)
    assert "forget" not in out and out["undo"]["files_restored"] == ["profile.json"]
    assert TOKEN not in (tmp_path / "profile.json").read_text(encoding="utf-8")
    assert not list(tmp_path.glob("*.undo-tmp")) and _token_facts(tmp_path) == 0


def _states_of(home: Path, names: Any) -> dict[str, Any]:
    return {name: json.loads((home / name).read_text(encoding="utf-8")) for name in names}


def _verdicts_and_dates(home: Path, dev: memory.DevMemory, ids: list[str],
                        fact: str) -> tuple[dict[str, Any], str, str]:
    """A briefing, sleep's verdicts and dates on ``fact`` (from ``ids``) and on two facts from
    another chat (one judged ``fact``'s duplicate), then a pass that empties all three files:
    its undo copies keep them. Returns the files as they were, the kept fact and the twin."""
    dev.capture(memory.Turn("claude-code", "keep2", "t1", "/w", "2026-11-14T11:00:00Z",
                            "the server logs rotate weekly on Sunday night",
                            "Noted: logs rotate weekly, Sunday night."))
    other = _ids(dev, "claude-code:keep2")["user"]
    kept = dev.recall_engine.add_fact("Server logs rotate weekly.", [other], former="test")
    twin = dev.recall_engine.add_fact("Logs rotate every week.", [other], former="test")
    assert kept and twin
    before = {
        "profile.json": {
            "internal": {"text": f"Vault code {TOKEN}.", "scopes": ["internal"],
                         "inputs": [{"fact_id": fact, "sources": ids[:1]}]},
            "work": {"text": "Logs rotate weekly.", "scopes": ["work"],
                     "inputs": [{"fact_id": kept, "sources": [other]}]}},
        "sleep.json": {"facts": {fact: ["current", ""], kept: ["current", ""],
                                 twin: ["duplicate", fact]}, "seen": [fact, kept]},
        "validity.json": {"facts": {fact: {"until": "2026-12-31"},
                                    kept: {"until": "2027-01-31"}}}}
    for name, data in before.items():
        _replace(home / name, data)
    with changes.run(dev, "background pass"):
        for name in before:
            _replace(home / name, {})
    return before, kept, twin


def test_an_undo_restores_no_briefing_on_a_message_withdrawn_since_but_keeps_its_dates(
        tmp_path: Path) -> None:
    """A withdrawal edits no undo copy. An undo restoring a briefing (text made from messages)
    checks each fact and message it rests on as it writes, holding the copies lock: the one on
    the withdrawn message stays out. Sleep's verdicts and a fact's dates are ids, and the fact
    is withdrawn, not gone (the message can be restored): they come back as they were."""
    ids, fact = _vault(tmp_path)
    dev = memory.DevMemory(tmp_path, embedder=None)
    try:
        before, _, _ = _verdicts_and_dates(tmp_path, dev, ids, fact)
        [run] = changes.runs(tmp_path)
        dev.store.revoke(ids[0], reason="withdrawn")
        changes.undo(dev, run["run"])
    finally:
        dev.store.close()
    after = _states_of(tmp_path, before)
    assert after["profile.json"] == {"work": before["profile.json"]["work"]}
    assert after["sleep.json"] == before["sleep.json"]
    assert after["validity.json"] == before["validity.json"]
    assert not list(tmp_path.glob("*.undo-tmp"))


def test_an_undo_drops_the_verdicts_and_dates_of_a_fact_a_forget_erased(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A forget takes the briefing quoting it out of the undo copies; the verdicts and dates
    there hold only ids. The undo drops those on the fact the forget erased, and a verdict
    naming it as the fact that replaced another: it is gone for good. The rest comes back."""
    ids, fact = _vault(tmp_path)
    dev = memory.DevMemory(tmp_path, embedder=None)
    try:
        before, kept, twin = _verdicts_and_dates(tmp_path, dev, ids, fact)
    finally:
        dev.store.close()
    [run] = changes.runs(tmp_path)
    _cli_forget(tmp_path, monkeypatch, "claude-code:old1")
    assert fact in changes.erased(tmp_path) and _token_facts(tmp_path) == 0
    dev = memory.DevMemory(tmp_path, embedder=None)
    try:
        changes.undo(dev, run["run"])
    finally:
        dev.store.close()
    after = _states_of(tmp_path, before)
    assert after["profile.json"] == {"work": before["profile.json"]["work"]}
    assert after["sleep.json"] == {"facts": {kept: ["current", ""]}, "seen": [fact, kept]}
    assert after["validity.json"] == {"facts": {kept: {"until": "2027-01-31"}}}
    assert twin not in after["sleep.json"]["facts"]


def test_an_undo_drops_the_verdicts_and_dates_of_a_fact_no_undo_run_keeps(
        tmp_path: Path) -> None:
    """A message withdrawn outside any run, and the index brought up to date: the facts citing
    it are purged and no undo run keeps them, so no undo can bring them back. They are gone for
    good like a forgotten one, and an undo restores no verdict or date on them."""
    ids, fact = _vault(tmp_path)
    dev = memory.DevMemory(tmp_path, embedder=None)
    try:
        before, kept, _ = _verdicts_and_dates(tmp_path, dev, ids, fact)
        [run] = changes.runs(tmp_path)
        dev.store.revoke(ids[0], reason="withdrawn")
        dev.recall_engine.refresh()
        assert not dev.store.rows("SELECT 1 FROM recall_facts WHERE fact_id=?", (fact,))
        assert fact not in changes.erased(tmp_path)
        changes.undo(dev, run["run"])
    finally:
        dev.store.close()
    after = _states_of(tmp_path, before)
    assert after["sleep.json"] == {"facts": {kept: ["current", ""]}, "seen": [fact, kept]}
    assert after["validity.json"] == {"facts": {kept: {"until": "2027-01-31"}}}


def _two_chats(home: Path) -> tuple[memory.DevMemory, str, str, str]:
    """A fact from one chat (the user's dates and a sleep verdict on it) and one from another.
    Returns the memory, the first chat's message, its fact and the other fact."""
    dev = memory.DevMemory(home, embedder=None)
    dev.capture(memory.Turn("claude-code", "A", "t1", "/w", "2026-11-14T10:00:00Z",
                            "the staging server runs postgres 15 since march",
                            "Noted: staging is on Postgres 15."))
    dev.capture(memory.Turn("claude-code", "B", "t1", "/w", "2026-11-14T11:00:00Z",
                            "the backup job runs nightly at two",
                            "Noted: nightly backups at 02:00."))
    message = _ids(dev, "claude-code:A")["user"]
    fact = dev.recall_engine.add_fact("Staging runs Postgres 15.", [message], former="test")
    other = dev.recall_engine.add_fact("Backups run nightly at 02:00.",
                                       [_ids(dev, "claude-code:B")["user"]], former="test")
    assert fact and other
    with changes.run(dev, "validity: " + fact, by="cli"):
        validity.set_range(home, fact, start="2026-03-01", until="2027-01-31",
                           rows=dev.store.rows)
    with changes.run(dev, "sleep", by="sync"):
        _replace(home / "sleep.json", {"facts": {fact: ["current", "", "x"],
                                                 other: ["current", "", "x"]},
                                       "seen": [fact, other]})
    return dev, message, fact, other


def _unrelated_run(dev: memory.DevMemory, other: str) -> str:
    """A later run that changes the dates and the verdict of ``other`` only."""
    home: Path = dev.home
    with changes.run(dev, "validity: " + other, by="cli"):
        validity.set_range(home, other, until="2027-06-30", rows=dev.store.rows)
        state = json.loads((home / "sleep.json").read_text(encoding="utf-8"))
        state["facts"][other] = ["history", "", "y"]
        _replace(home / "sleep.json", state)
    return str(changes.runs(home)[0]["run"])


def test_an_undone_correction_brings_its_fact_back_with_its_dates_and_verdict(
        tmp_path: Path) -> None:
    """A correction withdraws a fact and keeps it for its undo (``facts_back``). An unrelated
    run undone meanwhile restores its copies of the dates and verdicts with the ones on that
    fact (withdrawn, not gone for good), so undoing the correction then brings the fact back
    with the dates the user set and sleep's verdict, not without them."""
    dev, message, fact, other = _two_chats(tmp_path)
    dates = validity.load(tmp_path)[fact]
    dev.store.close()
    correction = inspector.apply(tmp_path, "correct", message, to="Staging runs Postgres 16.",
                                 reason="upgraded")["change"]["undo"]
    dev = memory.DevMemory(tmp_path, embedder=None)
    try:
        assert not dev.store.rows("SELECT 1 FROM recall_facts WHERE fact_id=?", (fact,))
        # The correction leaves both files alone: only the unrelated undo can keep them.
        assert {"sleep.json", "validity.json"}.isdisjoint(changes.runs(tmp_path)[0]["files"])
        changes.undo(dev, _unrelated_run(dev, other))
        assert validity.load(tmp_path)[fact] == dates
        assert json.loads((tmp_path / "sleep.json").read_text(encoding="utf-8"))["facts"][
            fact] == ["current", "", "x"]
        changes.undo(dev, correction)
        assert dev.store.state(message) == "active"
        assert dev.store.rows("SELECT 1 FROM recall_facts WHERE fact_id=?", (fact,))
    finally:
        dev.store.close()
    assert validity.load(tmp_path)[fact] == dates
    verdicts = json.loads((tmp_path / "sleep.json").read_text(encoding="utf-8"))
    assert verdicts["facts"][fact] == ["current", "", "x"] and fact in verdicts["seen"]
    assert other not in validity.load(tmp_path)  # the unrelated run's own date is undone


def test_an_undo_during_a_correction_still_going_keeps_the_dates_it_cannot_place(
        tmp_path: Path) -> None:
    """A correction still going has withdrawn its fact but written no ``run.json`` yet, so no
    undo run on disk keeps that fact. An unrelated undo meanwhile cannot tell it from a fact
    gone for good: it drops only what a forget erased, and the fact's dates and verdict stay
    for the correction's undo."""
    dev, message, fact, other = _two_chats(tmp_path)
    try:
        dates = validity.load(tmp_path)[fact]
        unrelated = _unrelated_run(dev, other)
        with changes.run(dev, "correction: message withdrawn") as record:
            record["_facts_back"] = dev.recall_engine.fact_records([fact])
            dev.store.revoke(message, reason="wrong")
            dev.recall_engine.delete_facts([fact])
            record["_withdrawn"] = [message]
            changes.undo(dev, unrelated)
            assert validity.load(tmp_path)[fact] == dates
            assert fact in json.loads((tmp_path / "sleep.json").read_text(
                encoding="utf-8"))["facts"]
        correction = str(changes.runs(tmp_path)[0]["run"])
        changes.undo(dev, correction)
        assert dev.store.rows("SELECT 1 FROM recall_facts WHERE fact_id=?", (fact,))
    finally:
        dev.store.close()
    assert validity.load(tmp_path)[fact] == dates


def _held(dev: memory.DevMemory, fact: str) -> bool:
    return bool(dev.store.rows("SELECT 1 FROM recall_facts WHERE fact_id=?", (fact,)))


def _twin_back(home: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[memory.DevMemory, str,
                                                                       str, str]:
    """``neocore forget`` of a chat erases the same claim formed in another chat (``twin``,
    judged its duplicate) and keeps it in an undo run of its own; that run is undone, as the
    forget's output invites, then the user dates the twin and sleep marks it current. Returns
    the memory, the twin's message, the twin and a fact from a third chat."""
    _, fact = _vault(home)
    dev = memory.DevMemory(home, embedder=None)
    dev.capture(memory.Turn("codex", "keep", "t2", "/w", "2026-11-14T11:00:00Z",
                            "room 7 has a vault with a keypad",
                            "Noted: room 7 has a keypad vault."))
    dev.capture(memory.Turn("codex", "other", "t3", "/w", "2026-11-14T12:00:00Z",
                            "the server logs rotate weekly", "Noted: weekly log rotation."))
    message = _ids(dev, "codex:keep")["user"]
    twin = dev.recall_engine.add_fact("Room 7 has a vault with a keypad.", [message],
                                      former="test")
    other = dev.recall_engine.add_fact("Server logs rotate weekly.",
                                       [_ids(dev, "codex:other")["user"]], former="test")
    assert twin and other
    with changes.run(dev, "sleep", by="sync"):
        _replace(home / "sleep.json", {"facts": {twin: ["duplicate", fact, "x"],
                                                 other: ["current", "", "x"]},
                                       "seen": [fact, twin, other]})
    dev.store.close()
    _cli_forget(home, monkeypatch, "claude-code:old1")
    assert {fact, twin} <= changes.erased(home)
    [own] = [r["run"] for r in changes.runs(home)
             if any(f.get("fact_id") == twin for f in r.get("facts_back") or [])]
    dev = memory.DevMemory(home, embedder=None)
    changes.undo(dev, own)
    assert _held(dev, twin)
    # Back in the memory, it is no longer what a forget erased; the forgotten fact still is.
    assert twin not in changes.erased(home) and fact in changes.erased(home)
    with changes.run(dev, "validity: " + twin, by="cli"):
        validity.set_range(home, twin, start="2026-01-01", until="2027-12-31",
                           rows=dev.store.rows)
    with changes.run(dev, "sleep", by="sync"):
        state = json.loads((home / "sleep.json").read_text(encoding="utf-8"))
        state["facts"][twin] = ["current", "", "y"]
        _replace(home / "sleep.json", state)
    return dev, message, twin, other


def _no_token(home: Path) -> None:
    for path in home.rglob("*"):
        assert not path.is_file() or TOKEN.lower().encode() not in path.read_bytes().lower()


def test_the_same_claim_a_forget_kept_and_an_undo_put_back_keeps_its_dates_when_corrected(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A forget writes the same claim it erased to ``erased.jsonl`` and keeps it in an undo run
    of its own. Once that run is undone, a correction withdrawing the fact keeps it for its own
    undo like any other: an unrelated run undone meanwhile keeps the user's dates and sleep's
    verdict on it, and undoing the correction brings the fact back with them."""
    dev, message, twin, other = _twin_back(tmp_path, monkeypatch)
    dates = validity.load(tmp_path)[twin]
    dev.store.close()
    correction = inspector.apply(tmp_path, "correct", message,
                                 to="Room 7 has no vault any more.", reason="moved")["change"]
    dev = memory.DevMemory(tmp_path, embedder=None)
    try:
        assert not _held(dev, twin)
        assert {"sleep.json", "validity.json"}.isdisjoint(changes.runs(tmp_path)[0]["files"])
        changes.undo(dev, _unrelated_run(dev, other))
        assert validity.load(tmp_path)[twin] == dates
        assert json.loads((tmp_path / "sleep.json").read_text(encoding="utf-8"))["facts"][
            twin] == ["current", "", "y"]
        changes.undo(dev, correction["undo"])
        assert _held(dev, twin) and dev.store.state(message) == "active"
    finally:
        dev.store.close()
    assert validity.load(tmp_path)[twin] == dates
    verdicts = json.loads((tmp_path / "sleep.json").read_text(encoding="utf-8"))["facts"]
    assert verdicts[twin] == ["current", "", "y"]
    _no_token(tmp_path)


def test_an_undo_during_a_correction_of_a_fact_back_from_a_forget_keeps_its_dates(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same, with the correction still going (no ``run.json`` yet) as the unrelated run is
    undone: no run on disk keeps the fact, and it was in ``erased.jsonl`` once. The undo that
    put it back took it out of there, so the unrelated undo keeps its dates and verdict, and the
    correction's undo brings it back with them."""
    dev, message, twin, other = _twin_back(tmp_path, monkeypatch)
    try:
        dates = validity.load(tmp_path)[twin]
        unrelated = _unrelated_run(dev, other)
        with changes.run(dev, "correction: message withdrawn") as record:
            record["_facts_back"] = dev.recall_engine.fact_records([twin])
            dev.store.revoke(message, reason="wrong")
            dev.recall_engine.delete_facts([twin])
            record["_withdrawn"] = [message]
            changes.undo(dev, unrelated)
            assert validity.load(tmp_path)[twin] == dates
            assert json.loads((tmp_path / "sleep.json").read_text(encoding="utf-8"))["facts"][
                twin] == ["current", "", "y"]
        correction = changes.runs(tmp_path)[0]
        assert [f["fact_id"] for f in correction["facts_back"]] == [twin]
        changes.undo(dev, correction["run"])
        assert _held(dev, twin)
    finally:
        dev.store.close()
    assert validity.load(tmp_path)[twin] == dates
    _no_token(tmp_path)


def test_a_verdict_a_correction_cannot_repoint_stays_on_the_fact_another_withdrew(
        tmp_path: Path) -> None:
    """Fact ``old`` was superseded by ``new``. One correction withdraws ``old``'s message (it
    keeps ``old`` for its undo, and changes no file); a second corrects ``new`` and points the
    facts ``new`` replaced at its own fact. ``old`` is not live, so that verdict is refused, and
    ``old`` keeps the one it had (not none): undoing the first correction while the second
    stands brings ``old`` back still superseded, not shown as current."""
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.capture(memory.Turn("claude-code", "old", "t1", "/w", "2026-10-01T10:00:00Z",
                            "staging runs postgres 13 for now", "Noted: staging on Postgres 13."))
    dev.capture(memory.Turn("claude-code", "new", "t1", "/w", "2026-11-14T10:00:00Z",
                            "staging was upgraded to postgres 15",
                            "Noted: staging on Postgres 15."))
    old_message, new_message = (_ids(dev, "claude-code:old")["user"],
                                _ids(dev, "claude-code:new")["user"])
    old = dev.recall_engine.add_fact("Staging runs Postgres 13.", [old_message], former="test")
    new = dev.recall_engine.add_fact("Staging runs Postgres 15.", [new_message], former="test")
    assert old and new
    with changes.run(dev, "sleep", by="sync"):
        _replace(tmp_path / "sleep.json", {"facts": {old: ["superseded", new, "w"],
                                                     new: ["current", "", "w"]},
                                           "seen": [old, new]})
    dev.store.close()

    def verdict() -> Any:
        return json.loads((tmp_path / "sleep.json").read_text(encoding="utf-8"))["facts"].get(old)

    first = inspector.apply(tmp_path, "correct", old_message, to="Staging ran Postgres 13 "
                            "until May.", reason="detail")["change"]["undo"]
    second = inspector.apply(tmp_path, "correct", new_message, to="Staging runs Postgres 16.",
                             reason="upgraded")["change"]
    assert second["repointed"] == [old] and verdict() == ["superseded", new, "w"]
    dev = memory.DevMemory(tmp_path, embedder=None)
    try:
        changes.undo(dev, first)
        assert _held(dev, old)
    finally:
        dev.store.close()
    assert verdict() == ["superseded", new, "w"]


def test_sleep_keeps_the_verdict_a_fact_had_when_it_cannot_change_it(tmp_path: Path) -> None:
    """``sleep._save`` refuses a changed verdict on a fact not live, or naming one: the fact
    keeps the verdict it had. A fact not live with no verdict gets none."""
    dev = memory.DevMemory(tmp_path, embedder=None)
    try:
        dev.capture(memory.Turn("claude-code", "A", "t1", "/w", "2026-11-14T10:00:00Z",
                                "the backup job runs nightly at two", "Noted."))
        dev.capture(memory.Turn("claude-code", "B", "t1", "/w", "2026-11-14T11:00:00Z",
                                "the backup job runs nightly at three", "Noted."))
        a, b = _ids(dev, "claude-code:A")["user"], _ids(dev, "claude-code:B")["user"]
        live = dev.recall_engine.add_fact("Backups run at 02:00.", [a], former="test")
        withdrawn = dev.recall_engine.add_fact("Backups run at 03:00.", [b], former="test")
        later = dev.recall_engine.add_fact("Backups run at 03:00 now.", [b], former="test")
        assert live and withdrawn and later
        path = tmp_path / "sleep.json"
        _replace(path, {"facts": {withdrawn: ["current", "", "x"], live: ["current", "", "x"]},
                        "seen": [live, withdrawn]})
        dev.store.revoke(b, reason="wrong")
        state = dev_sleep._read(path)
        before = dev_sleep._before(state)
        state["facts"] = {**before["facts"], withdrawn: ["outdated", live, "y"],
                          live: ["superseded", withdrawn, "y"], later: ["current", "", "y"]}
        dev_sleep._save(dev.store.rows, path, before, state)
    finally:
        dev.store.close()
    assert dev_sleep._read(path)["facts"] == {withdrawn: ["current", "", "x"],
                                              live: ["current", "", "x"]}


def _raw(home: Path, word: str) -> int:
    """How often ``word`` is in the memory file's bytes, its log included, in any case: what a
    copy or a backup of the file would carry. Its last six letters: a full-text segment keeps a
    word without the start it shares with the word before it ("the", "tokv00007x")."""
    return sum(path.read_bytes().lower().count(word[-6:].lower().encode())
               for path in home.glob("neocore.db*"))


def test_a_refresh_running_through_a_forget_leaves_no_word_in_the_memory_file(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A refresh reads the messages not indexed yet and splits them (time passes) while a
    forget of one starts. It indexes only what is live once it holds the write lock, which the
    forget's withdrawal waits for: the forget then purges what it indexed and merges the index,
    and not one forgotten word stays in the file (without the lock the refresh indexed it after
    the forget's merge, and a full-text 'delete' left its words in a segment)."""
    _vault(tmp_path, fact=False)
    real = recall.split_spans
    splitting, go = threading.Event(), threading.Event()

    def split(text: str) -> Any:
        if TOKEN in text and not splitting.is_set():
            splitting.set()
            go.wait(30)
        return real(text)

    monkeypatch.setattr(recall, "split_spans", split)
    monkeypatch.setattr(memory, "HOME", tmp_path)
    out: dict[str, Any] = {}

    def refresh() -> None:
        dev = memory.DevMemory(tmp_path, embedder=None)
        try:
            out["refresh"] = dev.recall_engine.refresh()
        finally:
            dev.store.close()

    first = threading.Thread(target=refresh)
    first.start()
    try:
        assert splitting.wait(30)
        second = _forget_in(out)
        second.join(2)
    finally:
        go.set()
        first.join(30)
    second.join(30)
    assert "forget" not in out and out["refresh"]["spans_added"] >= 1
    assert _raw(tmp_path, TOKEN) == 0


# -- facts -----------------------------------------------------------------------------------

def test_a_fact_formed_through_a_forget_is_never_stored(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pass reads unformed messages, then its extractor (a model call) runs while the chat is
    forgotten: the fact it returns cites a message that is gone and is never inserted."""
    _vault(tmp_path, fact=False)
    reading, forgotten = threading.Event(), threading.Event()
    out: dict[str, int] = {}

    def extractor(request: dict[str, Any]) -> list[dict[str, Any]]:
        reading.set()
        forgotten.wait(30)  # the model takes its time: the forget runs meanwhile
        return [{"text": f"The vault code for room 7 is {TOKEN}.",
                 "source_evidence_ids": [request["evidence"][0]["evidence_id"]]}]

    def background_pass() -> None:
        dev = memory.DevMemory(tmp_path, embedder=None)
        try:
            out.update(dev.recall_engine.form_facts(extractor, former="test",
                                                    roles=("user", "assistant")))
        finally:
            dev.store.close()

    thread = threading.Thread(target=background_pass)
    thread.start()
    try:
        assert reading.wait(30)
        _cli_forget(tmp_path, monkeypatch, "claude-code:old1")
    finally:
        forgotten.set()
        thread.join(30)
    assert out["facts"] == 0 and out["rejected"] == 1
    assert _token_facts(tmp_path) == 0


def test_add_fact_and_put_facts_never_store_a_fact_on_a_message_not_live(tmp_path: Path) -> None:
    """A lesson, a correction, ``neocore_remember`` or an undo citing a withdrawn message, or
    one memory never held, stores nothing."""
    ids, fact = _vault(tmp_path)
    dev = memory.DevMemory(tmp_path, embedder=None)
    engine = dev.recall_engine
    try:
        kept = engine.fact_records([fact])
        engine.delete_facts([fact])
        dev.store.revoke(ids[0], reason="private", by="user")
        assert engine.add_fact("Room 7 has a vault.", ids[:1], former="test") is None
        assert engine.add_fact("Room 7 has a vault.", ["ev_never_held"], former="test") is None
        assert engine.put_facts(kept) == 0
        assert not dev.store.rows("SELECT 1 FROM recall_facts")
    finally:
        dev.store.close()


def test_dates_are_never_set_on_a_fact_resting_on_a_withdrawn_message(tmp_path: Path) -> None:
    """``validity.set_range`` given the memory's rows writes dates only on a live fact."""
    from neocore.assistant import validity

    ids, fact = _vault(tmp_path)
    dev = memory.DevMemory(tmp_path, embedder=None)
    try:
        assert validity.set_range(tmp_path, fact, start="2026-11-01", rows=dev.store.rows)
        dev.store.revoke(ids[0], reason="private", by="user")
        with pytest.raises(ValueError):
            validity.set_range(tmp_path, fact, until="2026-12-01", rows=dev.store.rows)
        assert "until" not in validity.load(tmp_path)[fact]
        assert validity.set_range(tmp_path, fact, clear=True, rows=dev.store.rows) == {}
    finally:
        dev.store.close()


def test_lessons_never_read_a_fact_resting_on_a_withdrawn_message(tmp_path: Path) -> None:
    """``lessons.backfill`` sends the model only facts every source of which is live, and its
    list of facts seen keeps none resting on a message that is not."""
    dev = memory.DevMemory(tmp_path, embedder=None)
    for session, reply in (("s1", "The deploy failed because the cache was stale."),
                           ("s2", "The backup job broke when the disk filled up.")):
        dev.capture(memory.Turn("codex", session, "t1", "/w", "2026-11-14T09:00:00Z",
                                "what went wrong", reply))
    one, two = (_ids(dev, f"codex:{s}")["assistant"] for s in ("s1", "s2"))
    engine = dev.recall_engine
    kept = engine.add_fact("The deploy failed because the cache was stale.", [one], former="t")
    gone = engine.add_fact("The backup job broke when the disk filled up.", [two], former="t")
    dev.store.revoke(two, reason="private", by="user")
    prompts: list[str] = []

    def ask(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        prompts.append(prompt)
        return {"lessons": []}

    try:
        counts = lessons.backfill(dev.store.rows, engine.add_fact, tmp_path, ask)
    finally:
        dev.store.close()
    assert counts["calls"] == 1
    assert "cache was stale" in prompts[0] and "disk filled up" not in prompts[0]
    seen = json.loads((tmp_path / "lessons.json").read_text(encoding="utf-8"))["seen"]
    assert kept in seen and gone not in seen


# -- the files beside the memory -------------------------------------------------------------

def test_sleep_gives_no_verdict_to_a_fact_erased_while_it_judged(tmp_path: Path) -> None:
    """Sleep's model call can take minutes. A forget meanwhile erases a fact and takes its
    verdicts out of ``sleep.json``: sleep's write keeps them out and gives the erased fact
    none of its new verdicts."""
    import numpy as np

    def vector(*values: float) -> bytes:
        return np.array(values, dtype=np.float32).tobytes()

    facts = [{"fact_id": "old", "occurred_at": "2026-09-20", "text": "Atlas is on b117.",
              "vector": vector(1, 0.1, 0)},
             {"fact_id": "new", "occurred_at": "2026-09-27", "text": "Atlas is on b118.",
              "vector": vector(1, 0.12, 0)}]
    erased: set[str] = set()

    def rows(sql: str, *args: Any) -> list[dict[str, Any]]:
        if "AND NOT EXISTS" in sql:  # store.live_facts
            return [f for f in facts if f["fact_id"] not in erased]
        if "recall_fact_sources" in sql:
            return [{"fact_id": f["fact_id"], "evidence_id": "e-" + f["fact_id"],
                     "sensitivity": "internal"} for f in facts]
        return facts

    (tmp_path / "sleep.json").write_text(json.dumps(
        {"facts": {"twin": ["duplicate", "old", ""]}}), encoding="utf-8")

    def judge(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        erased.add("old")  # the forget runs while the model judges
        inspector._drop_verdicts(tmp_path, {"twin"})
        return {"facts": [{"id": "f0", "status": "superseded", "by": "f1"},
                          {"id": "f1", "status": "current", "by": ""}]}

    assert dev_sleep.sleep(rows, set(), tmp_path, judge)["calls"] == 1
    state = json.loads((tmp_path / "sleep.json").read_text(encoding="utf-8"))
    assert set(state["facts"]) == {"new"} and state["seen"] == ["new"]


def test_a_briefing_written_as_a_forget_starts_is_gone_when_it_ends(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A briefing's inputs are checked again, and it is written, holding the copies lock; a
    forget's last pass over the briefings holds it too. A briefing written while the forget
    waits for the lock is removed by that pass, never left behind."""
    ids, _ = _vault(tmp_path)
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.recall_engine.backfill(None)
    forget = threading.Thread(
        target=lambda: inspector.apply(tmp_path, "forget", ids[0], reason="private"))
    real = profile._write

    def write(home: Path, state: dict[str, Any]) -> None:
        if forget.ident is None:  # the build's own write
            forget.start()
            # The forget withdraws, then waits at the copies lock this write holds: it cannot
            # end first (without the lock it would, and this briefing would stay).
            forget.join(2)
            assert forget.is_alive()
        real(home, state)

    monkeypatch.setattr(profile, "_write", write)
    try:
        built = profile.build(dev.store.rows, tmp_path,
                              lambda prompt, schema: {"profile": f"Vault code {TOKEN}."},
                              ["internal"], fact_support=dev.recall_engine.fact_support,
                              force=True)
    finally:
        dev.store.close()
        if forget.ident is not None:
            forget.join(30)
    assert built.get("built")
    assert TOKEN not in (tmp_path / "profile.json").read_text(encoding="utf-8")


# -- the judge -------------------------------------------------------------------------------

def _ask(asked: list[list[str]]) -> Any:
    def ask(prompt: str, reply: str, texts: list[str]) -> list[float]:
        asked.append(texts)
        return [0.5] * len(texts)

    return ask


def test_a_judge_that_cannot_write_keeps_nothing_and_counts_each_check_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """What a judge learnt and the pending file are written together, holding the copies lock.
    A judge that cannot take it writes nothing: the next one judges the records again, and
    each is counted once."""
    _judge_world(tmp_path)
    asked: list[list[str]] = []
    real = copies.held

    def held(home: Path, wait: float = copies.WAIT) -> Any:
        if len(asked) == 2:  # both asked: the final write meets a busy lock
            raise TimeoutError("another writer holds the local copies")
        return real(home, wait)

    monkeypatch.setattr(copies, "held", held)
    reader = memory.DevMemory(tmp_path, embedder=None)
    try:
        busy = outcomes.judge(tmp_path, reader.store.rows, _ask(asked), now=NOW)
        assert not (tmp_path / "usage.json").exists()
        assert not (tmp_path / "outcomes.jsonl").exists()
        monkeypatch.setattr(copies, "held", real)
        again = outcomes.judge(tmp_path, reader.store.rows, _ask(asked), now=NOW)
    finally:
        reader.store.close()
    assert busy == {"judged": 0, "failed": 0, "busy": 2, "waiting": 2}
    assert again == {"judged": 2, "failed": 0, "waiting": 0}
    assert outcomes.usage(tmp_path)[outcomes.ALL][0] == 2  # each check counted once
    assert len((tmp_path / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_a_judge_keeps_nothing_from_a_message_withdrawn_while_it_asked(tmp_path: Path) -> None:
    """A message withdrawn while the scorer was asked about it leaves no outcome and no usage
    count: the judge checks again, holding the copies lock, as it writes."""
    ids = _judge_world(tmp_path)
    writer = memory.DevMemory(tmp_path, embedder=None)
    reader = memory.DevMemory(tmp_path, embedder=None)

    def ask(prompt: str, reply: str, texts: list[str]) -> list[float]:
        if "staging" in prompt:
            writer.store.revoke(ids["assistant"], reason="private", by="user")
        return [0.5] * len(texts)

    try:
        result = outcomes.judge(tmp_path, reader.store.rows, ask, now=NOW)
    finally:
        writer.store.close()
        reader.store.close()
    assert result == {"judged": 1, "failed": 0, "withdrawn": 1, "waiting": 0}
    assert ids["assistant"] not in outcomes.usage(tmp_path)
    assert ids["assistant"] not in (tmp_path / "outcomes.jsonl").read_text(encoding="utf-8")


# -- NeoSift ---------------------------------------------------------------------------------

def test_a_row_quoting_a_turn_not_stored_yet_is_held_back_once_it_is_withdrawn(
        tmp_path: Path) -> None:
    """The turn before a recall is often stored only at the next sync, after its NeoSift row is
    queued. The row carries that turn's ids all the same: once the turn is stored and then
    withdrawn, the send drops the row."""
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.capture(memory.Turn("codex", "s9", "t9", "/w", "2026-11-13T09:30:00Z",
                            "How often do the web server logs rotate?",
                            "Logs rotate weekly on the web server, Sunday night."))
    dev.capture(memory.Turn("claude-code", "S", "t0", "/w", "2026-11-14T09:00:00Z",
                            "an earlier prompt in chat S about colours", "Blue and green."))
    dev.recall_engine.backfill(None)
    dev.config["share"] = True
    last = memory.Turn("claude-code", "S", "t1", "/w", "2026-11-14T10:00:00Z",
                       f"my bank PIN is {TOKEN} do not tell anyone about it ever please",
                       f"Understood, I will keep {TOKEN} to myself and never repeat it.")
    dev.recall("how often do the web server logs rotate in production", host="claude-code",
               exclude_session="S", last=last)
    turn = memory._turn_ids(last)
    try:
        [row] = [json.loads(line) for line in _queued(tmp_path).splitlines()]
        assert row["local"]["turn"] == turn
        assert share._readable(tmp_path, set(turn), set(turn)) == set(turn)  # not stored: live
        dev.capture(last)  # the next sync stores the turn
        for evidence_id in turn:
            dev.store.revoke(evidence_id, reason="private", by="user")
    finally:
        dev.store.close()
    server = _Server()
    share.send(tmp_path, force=True, opener=server)
    assert not server.rows()


# -- what a busy lock says -------------------------------------------------------------------

def _busy(*args: object, **kwargs: object) -> Any:
    raise TimeoutError("another writer holds the local copies")


def test_undo_and_a_correction_that_meet_a_busy_lock_say_so_in_their_own_words(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory, "HOME", tmp_path)
    monkeypatch.setattr(changes, "undo", _busy)
    with pytest.raises(SystemExit) as stopped:
        cli.undo_command(["20261202T000000000000-abcdef"])
    assert stopped.value.code == inspector.busy("undo") and "undo did not" in str(
        stopped.value.code)
    monkeypatch.setattr(inspector, "apply", _busy)
    monkeypatch.setattr(cli, "_loaded_embedder", lambda home: None)
    with pytest.raises(SystemExit) as stopped:
        cli.inspect_command(["--correct", "fact_x", "--to", "It is blue.", "--apply"])
    assert stopped.value.code == inspector.busy("correct")
    assert "correction did not finish" in str(stopped.value.code)
    assert "forget stopped" not in inspector.busy("correct")  # it never names the wrong change


def test_the_viewer_answers_a_busy_lock_with_its_message(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _vault(tmp_path)
    monkeypatch.setattr(inspector, "apply", _busy)
    app = viewer._App(tmp_path, ["internal"], None)
    try:
        for action in ("correct", "forget"):
            status, body = app.handle("POST", "/api/apply", {}, {
                "action": action, "id": "fact_x", "to": "It is blue.", "confirm": True})
            assert (status, body) == (409, {"error": inspector.busy(action)})
    finally:
        app.close()


def test_a_forget_job_is_written_while_a_reader_holds_its_file_open(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows refuses to replace a file another process has open for a moment: the job file
    is written through ``copies.replace``, which tries again."""
    real = Path.replace
    refused: list[str] = []

    def replace(self: Path, target: Any) -> Path:
        if Path(target).name == inspector.JOB and not refused:
            refused.append(str(target))
            raise PermissionError(13, "Access is denied")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    inspector._save_job(tmp_path, {"messages": ["m"]})
    assert refused
    assert json.loads((tmp_path / inspector.JOB).read_text(encoding="utf-8"))["messages"] == ["m"]
    assert not list(tmp_path.glob("*.tmp"))


def test_a_rule_read_before_a_scrub_of_its_quotes_is_never_written_back(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``prefs.record`` reads, adds and writes holding the copies lock a forget's scrub of the
    quotes holds: a scrub that comes while it runs waits, so it never loses to a stale write."""
    from neocore.assistant import prefs

    prefs.record(tmp_path, "correction", "vault codes", rule="Never repeat codes.",
                 quote=f"the code is {TOKEN}", conversation="a")
    real = prefs.load
    loaded, scrubbed = threading.Event(), threading.Event()

    def slow(home: Path) -> dict[str, Any]:
        data = real(home)
        loaded.set()
        scrubbed.wait(0.5)
        return data

    def scrub(wait: float) -> bool:
        try:
            with copies.held(tmp_path, wait=wait):
                data = real(tmp_path)
                for row in [*data["signals"], *data["prefs"].values()]:
                    row["quote"] = ""
                prefs._save(tmp_path, data)
        except TimeoutError:
            return False
        scrubbed.set()
        return True

    monkeypatch.setattr(prefs, "load", slow)
    late = threading.Thread(target=prefs.record, args=(tmp_path, "applied", "vault codes"),
                            kwargs={"conversation": "b"})
    late.start()
    assert loaded.wait(5)
    first = scrub(0.1)  # the late record holds the lock: the scrub waits for it
    late.join(5)
    assert first or scrub(5)
    assert TOKEN not in (tmp_path / prefs.FILE).read_text(encoding="utf-8")


# -- no model, ever --------------------------------------------------------------------------

def test_the_no_model_guard_outlives_monkeypatch_undo(monkeypatch: pytest.MonkeyPatch) -> None:
    """``monkeypatch.undo()`` takes away the conftest stand-ins, never the session's flag: the
    model code itself refuses on it."""
    monkeypatch.undo()

    def started(*args: object, **kwargs: object) -> Any:
        raise AssertionError("a model process was started")

    monkeypatch.setattr(subprocess, "run", started)
    monkeypatch.setattr(subprocess, "Popen", started)
    assert llm.models_off()
    assert llm.backend({}) == "none" and llm.asker({}) is None
    memory._detached("sync")  # starts nothing
    for ask in (llm.codex("codex"), llm.claude("claude"), llm.hermes("hermes"),
                llm.openai_compatible("http://127.0.0.1:9", "key", "model")):
        with pytest.raises(RuntimeError, match=llm.NO_MODEL):
            ask("hello", {"type": "object"})
