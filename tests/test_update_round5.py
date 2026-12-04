"""Sealed regressions for safe update review round 5; no external service is used."""

from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from neocore import update
from tests.test_update import (
    HOUR,
    REAL_ENTRY_POINTS_ERROR,
    REAL_RELIABLE_TURNS,
    REAL_RESTART,
    UNIT_FILE,
    Machine,
    T,
    _cut_short,
    _done,
    _idle,
    _old_copy_installs,
)
from tests.test_update import _here as _here


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Machine:
    result = Machine(monkeypatch, tmp_path, "0.4.0")
    result.publish("0.4.0")
    result.publish("0.4.1")
    return result


@pytest.mark.parametrize("choice", [["off"], ["pin", "0.4.0"]])
def test_r5_legacy_fetch_cannot_overwrite_new_choices(machine: Machine, choice: list[str]) -> None:
    machine.look(now=T)
    spec = importlib.util.spec_from_file_location(
        "legacy_race", Path(__file__).with_name("legacy_update_0_3_15.py"))
    assert spec and spec.loader
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old.installed = lambda: "0.3.15"
    old.managed = lambda: "test-managed"

    def fetch() -> str:
        update.command(choice, machine.home)
        return "0.4.1"

    old.check(machine.home, fetch=fetch, now=T + 25 * HOUR)
    state = update._read(machine.home)
    assert update.mode(state) == "off" if choice == ["off"] else state.get("pin") == "0.4.0"


def test_r5_legacy_failed_is_imported_and_cannot_be_erased(machine: Machine) -> None:
    machine.look(now=T)
    path = machine.home / "update.json"
    legacy = json.loads(path.read_text("utf-8"))
    legacy["failed"] = "0.4.1"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    with update._editing(machine.home):
        pass
    assert update.choose(update._read(machine.home), "0.4.0") is None
    path.write_text("{}", encoding="utf-8")
    assert update.choose(update._read(machine.home), "0.4.0") is None


def test_r5_settings_lock_timeout_never_writes_unlocked(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    update._write(machine.home, {"mode": "off"})
    before = (machine.home / update.STATE).read_bytes()
    lock = machine.home / f"{update.STATE}.lock"
    lock.write_text("", encoding="utf-8")
    ticks = iter([0.0, 4.0, 8.0])
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks, 8.0))
    with pytest.raises(BlockingIOError):
        with update._editing(machine.home) as state:
            state["mode"] = "auto"
    assert (machine.home / update.STATE).read_bytes() == before


def test_r5_old_copies_are_always_notice_only(machine: Machine) -> None:
    machine.look(now=T)
    assert _old_copy_installs(machine.home, "0.3.15", "0.4.1", T + 25 * HOUR) == []
    legacy = json.loads((machine.home / "update.json").read_text("utf-8"))
    assert legacy["auto"] is False and legacy["auto_for_old_copies"] is True


@pytest.mark.parametrize("when,change", [
    ("download", "off"), ("download", "pin"), ("download", "failed"),
    ("stop", "activity"), ("stop", "off"),
])
def test_r5_final_gate_rechecks_choices_and_activity(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, when: str, change: str) -> None:
    now = _idle(machine.home)
    machine.look(now=now)

    def changed() -> None:
        if change == "activity":
            update.turn_started(machine.home, "queued-prompt")
        elif change == "failed":
            legacy = machine.home / "update.json"
            state = json.loads(legacy.read_text("utf-8"))
            state["failed"] = "0.4.1"
            legacy.write_text(json.dumps(state), encoding="utf-8")
        else:
            update.command(["off"] if change == "off" else ["pin", "0.4.0"], machine.home)

    def download(url: str) -> bytes | None:
        changed()
        return machine.download(url)

    def stop(home: Path) -> bool:
        changed()
        return True

    monkeypatch.setattr(update, "_download", download) if when == "download" else \
        monkeypatch.setattr(update, "stop_daemon", stop)
    result = update.apply(machine.home, auto=True, now=now)
    assert result["status"] in ("waiting", "off", "available")
    assert machine.installs == []


def test_r5_recovery_takes_both_locks_and_rechecks_after_verification(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    now = _idle(machine.home)
    machine.look(now=now)
    journal = _cut_short(machine, to="0.4.1", **{"from": "0.4.0"})
    machine.version = "0.4.1"
    seen: list[bool] = []

    def verify(version: str) -> str | None:
        seen.append(all((machine.home / p).exists() for p in ("sync.lock", "updates/apply.lock")))
        update.turn_started(machine.home, "new-prompt")
        return "bad new version"

    monkeypatch.setattr(update, "verify", verify)
    result = update.recover(machine.home, auto=True, now=now)
    assert "recovery_waiting" in result and seen and all(seen)
    assert machine.installs == [] and journal.exists()
    assert not (machine.home / "sync.lock").exists()


def test_r5_hosts_without_turn_hooks_default_to_notify(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "_reliable_turns", REAL_RELIABLE_TURNS)
    assert update.mode({}) == "notify"


def test_r5_automatic_format_change_is_notice_only(machine: Machine) -> None:
    machine.index.clear()
    machine.publish("0.4.0")
    machine.publish("0.4.1", data_format=2)
    now = _idle(machine.home)
    machine.look(now=now)
    result = update.apply(machine.home, auto=True, now=now)
    assert result["status"] == "available" and machine.installs == []
    assert "format" in result["message"] and "neocore update" in result["message"]
    machine.spawned = 0
    for minute in range(60):
        assert machine.look(now=now + HOUR + minute * 60)["status"] == "available"
    assert machine.spawned == 0


@pytest.mark.parametrize("host", ["cursor", "copilot-cli", "opencode"])
def test_r5_unreliable_host_defaults_to_notify(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    monkeypatch.setattr(update, "_reliable_turns", REAL_RELIABLE_TURNS)
    update.record_turn_hooks(machine.home)  # a second, reliable host shares this home
    update.record_host(machine.home, host)  # observed use, not a permanent installed-host flag
    result = machine.look(now=_idle(machine.home))
    assert result["status"] == "available" and machine.spawned == 0


def test_r5_store_records_highest_writer_format_and_rejects_old_reader(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from neocore.store import Store

    monkeypatch.setattr(update, "DATA_FORMAT", 2)
    store = Store(tmp_path / "neocore.db")
    store.close()
    assert update.store_format(tmp_path) == 2
    monkeypatch.setattr(update, "DATA_FORMAT", 1)
    with pytest.raises(RuntimeError, match="shared memory format"):
        Store(tmp_path / "neocore.db")
    assert update.store_format(tmp_path) == 2


def test_r5_recovery_waits_for_sync_without_claiming_the_journal(machine: Machine) -> None:
    machine.look(now=T)
    journal = _cut_short(machine, to="0.4.1", **{"from": "0.4.0"})
    before = journal.read_bytes()
    lock = machine.home / "sync.lock"
    lock.write_text(str(os.getpid()), encoding="utf-8")
    result = update.recover(machine.home)
    assert "sync" in result["recovery_waiting"]
    assert journal.read_bytes() == before and lock.exists() and machine.installs == []


def test_r5_imported_restrictions_survive_a_later_legacy_clear(machine: Machine) -> None:
    machine.look(now=T)
    legacy = machine.home / "update.json"
    legacy.write_text(json.dumps({"auto": False, "failed": "0.4.1"}), encoding="utf-8")
    machine.look(now=T + 1)
    legacy.write_text("{}", encoding="utf-8")
    state = update._read(machine.home)
    assert update.mode(state) == "notify" and update.choose(state, "0.4.0") is None


def test_r5_conflicting_legacy_pin_only_restricts_and_can_be_resolved(machine: Machine) -> None:
    machine.look(now=T)
    update.command(["pin", "0.4.0"], machine.home)
    path = machine.home / "update.json"
    state = json.loads(path.read_text("utf-8"))
    state["pin"] = "0.4.1"
    path.write_text(json.dumps(state), encoding="utf-8")
    assert machine.look(now=T + 1)["status"] == "waiting"
    assert "conflicts" in update.apply(machine.home)["message"]
    assert update._read(machine.home)["pin"] == "0.4.0" and machine.installs == []
    update.command(["pin", "0.4.0"], machine.home)
    assert not update._read(machine.home).get("legacy_pin_conflict")


def test_r5_missing_entry_point_is_not_healthy(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "_python", lambda: str(tmp_path / "python.exe"))
    monkeypatch.setattr(update, "entry_points_error", REAL_ENTRY_POINTS_ERROR)
    monkeypatch.setattr(update, "mcp_probe", lambda *args: None)
    error = update.verify("0.4.0", lambda *args, **kw: _done(out="0.4.0 0.4.0"))
    assert error and "script" in error


@pytest.mark.parametrize("entry", ["apply", "rollback"])
def test_r5_shared_format_blocks_older_reader_in_another_environment(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, entry: str) -> None:
    machine.index.clear()
    machine.publish("0.4.0")
    machine.publish("0.4.1", data_format=2)
    machine.look(now=T)
    assert update.apply(machine.home)["status"] == "updated"
    machine.version = "0.3.15"  # another environment still running a format-1 reader
    monkeypatch.setattr(update, "env_key", lambda: "other-environment")
    machine.publish("0.4.2", data_format=1)
    machine.publish("0.3.15", data_format=1)
    machine.look(force=True, now=T + 1)
    before = len(machine.installs)
    result = update.apply(machine.home) if entry == "apply" else update.rollback(machine.home, "0.4.0")
    assert result["status"] in ("failed", "deferred", "available")
    assert "format" in result["message"] and len(machine.installs) == before


@pytest.mark.parametrize("healthy_restore", [True, False])
def test_r5_rollback_restarts_previously_running_failed_service(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, healthy_restore: bool) -> None:
    real_restart = REAL_RESTART
    unit = UNIT_FILE.rstrip() + f" --home '{machine.home.as_posix()}'\n"
    monkeypatch.setattr(update, "_unit", lambda python: unit)
    monkeypatch.setattr(update, "SETTLE_SECONDS", 0)
    calls: list[str] = []
    service = {"active": True, "version": "0.4.0"}

    def run(command: list[str], **kw: Any) -> Any:
        action = command[2]
        calls.append(action)
        if action == "restart":
            service["active"] = machine.version == "0.4.0"
            return _done()
        return _done(0 if service["active"] else 3,
                     out="active" if service["active"] else "failed")

    monkeypatch.setattr(update.subprocess, "run", run)
    monkeypatch.setattr(update, "restart_services", lambda **kw: real_restart(
        run, lambda port: None if healthy_restore else "the restored service is unhealthy", **kw))
    now = _idle(machine.home)
    machine.look(now=now)
    result = update.apply(machine.home, auto=True, now=now)
    assert result["status"] == ("failed" if healthy_restore else "broken")
    assert machine.version == "0.4.0"
    assert service["active"] and calls.count("restart") == 2
    if not healthy_restore:
        assert "unhealthy" in result["message"]
        assert json.loads(update._journal(machine.home).read_text("utf-8"))["service_running"]


def test_r5_daemon_waits_keep_bounded_spawn_history(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "stop_daemon", lambda home: False)
    now = _idle(machine.home)
    machine.look(now=now)
    for minute in range(1, 6 * 60):
        at = now + minute * 60
        if machine.look(now=at)["status"] == "applying":
            assert update.apply(machine.home, auto=True, now=at)["status"] == "waiting"
    assert machine.spawned == update.MAX_SPAWNS and machine.installs == []
    assert "without an outcome" in update.status(machine.home)["stopped"]


@pytest.mark.parametrize("entry", ["apply", "rollback", "pin", "install", "put_back", "recover"])
def test_r5_disable_flag_blocks_every_install_entry(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, entry: str) -> None:
    machine.look(now=T)
    _cut_short(machine, to="0.4.1", **{"from": "0.4.0"})
    machine.version = ""
    monkeypatch.setenv("NEOCORE_NO_UPDATE", "1")
    if entry == "pin":
        result = update.command(["pin", "0.4.1"], machine.home)
        assert result == 1 and not update._read(machine.home).get("pin")
    else:
        operation = getattr(update, entry)
        # Exercise the real installer entry, rather than Machine's substitute.
        if entry == "install":
            from tests.test_update import REAL_INSTALL

            operation = REAL_INSTALL
        result = operation(machine.home, "0.4.0") if entry in ("install", "put_back", "rollback") \
            else operation(machine.home)
        assert "NEOCORE_NO_UPDATE" in str(result)
    assert machine.installs == []
