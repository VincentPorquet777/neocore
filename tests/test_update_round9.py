"""Environment-scoped updater regressions; all memory, installers and network are sealed."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import time
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from neocore import update
from neocore.assistant import hosts, memory
from tests.test_update import REAL_ENVIRONMENT, Machine, T, _cut_short, _idle, _keep_test_wheel
from tests.test_update import _here as _here


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Machine:
    result = Machine(monkeypatch, tmp_path / "a", "0.4.0")
    result.home.mkdir()
    result.publish("0.4.0")
    result.publish("0.4.1")
    return result


def _other(machine: Machine) -> Path:
    other = machine.home.parent / "b"
    other.mkdir()
    return other


@pytest.mark.parametrize("entry", ["activity", "host", "turn", "end", "store", "daemon", "mcp", "probe-tool", "prompt", "host-hook"])
def test_r9_local_entry_points_register_before_use(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, entry: str) -> None:
    other = _other(machine)
    update.register_served_home(machine.home)
    monkeypatch.setattr(memory, "HOME", other)
    monkeypatch.setattr(memory, "read_event", lambda: {"session_id": "chat", "prompt": "hello"})
    monkeypatch.setattr(memory, "recall_for_prompt", lambda *a, **kw: None)
    if entry == "activity":
        update.touch_activity(other)
    elif entry == "host":
        update.record_host(other, "other-client")
    elif entry == "turn":
        update.turn_started(other, "chat")
    elif entry == "end":
        update.turn_ended(other, "chat")
    elif entry == "store":
        from neocore.store import Store

        store = Store(other / "neocore.db")
        store.close()
    elif entry == "daemon":
        claim = memory._claim_daemon
        monkeypatch.setattr(memory, "_claim_daemon", lambda path=None, **kw: claim(path, **kw)
                            if path == update._bindings().with_suffix(".lock") else False)
        memory.serve()
    elif entry == "mcp":
        from neocore.shared import client

        monkeypatch.setattr(client, "load", lambda home: None)
        monkeypatch.setattr(memory, "_Relay", lambda: types.SimpleNamespace())
        monkeypatch.setattr(memory, "_mcp_loop", lambda *a: None)
        monkeypatch.setattr(memory.threading, "Thread", lambda **kw: types.SimpleNamespace(
            start=lambda: None, join=lambda **kw: None))
        memory.mcp_server()
    elif entry == "prompt":
        memory.claude_prompt_hook("codex")
    elif entry == "probe-tool":
        monkeypatch.setenv("NEOCORE_UPDATE_PROBE", "1")
        monkeypatch.setattr(memory.sys, "stdin", io.StringIO(json.dumps({
            "id": 1, "method": "tools/call", "params": {"name": "recall"}})))
        relay = types.SimpleNamespace(due=lambda: False, send=lambda value: None, close=lambda: None)

        def answer(request: dict[str, Any]) -> dict[str, Any]:
            assert other in update._served_homes(machine.home)[0]  # before serving the memory call
            return {}

        memory._mcp_loop(relay, answer)
    else:
        monkeypatch.setattr(hosts, "prompt_hook", lambda *a: None)
        hosts.main(["gemini-cli", "prompt"])
    assert other in update._served_homes(machine.home)[0]


def test_r9_foreign_home_transaction_is_recovered_before_current_is_reported(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    other = _other(machine)
    update.register_served_home(machine.home)
    update.register_served_home(other)
    machine.look(now=_idle(machine.home))
    _idle(other)
    journal = _cut_short(machine, to="0.4.1", **{"from": "0.4.0"})
    machine.version = "0.4.1"
    verified: list[str] = []

    def verify(version: str) -> None:
        assert journal.exists()
        assert all((root / "sync.lock").exists() for root in (machine.home, other))
        verified.append(version)

    monkeypatch.setattr(update, "verify", verify)
    result = update.apply(other)
    assert result.get("recovered") == "0.4.1" and verified == ["0.4.1"]
    assert not journal.exists()


def test_r9_recovery_never_replaces_an_arbitrary_local_install(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    machine.look(now=_idle(machine.home))
    journal = _cut_short(machine, to="0.4.1", **{"from": "0.4.0"})
    machine.version = "0.4.1"
    machine.broken_check.add("0.4.1")
    monkeypatch.setattr(update, "environment", lambda: (None, "an arbitrary local install"))
    monkeypatch.setattr(update, "_has", lambda name: name == update.PACKAGE)
    result = update.recover(machine.home)
    assert machine.installs == [] and journal.exists(), result
    assert "recovery_failed" in result or "recovery_waiting" in result


def test_r9_exact_legacy_auto_off_is_detected_without_changing_the_mirror(machine: Machine) -> None:
    update._write(machine.home, {"mode": "auto", "auto_opt_in": True})
    assert update.mode(update._read(machine.home)) == "auto"
    before = (machine.home / update.LEGACY_STATE).read_bytes()
    spec = importlib.util.spec_from_file_location(
        "legacy_round9", Path(__file__).with_name("legacy_update_0_3_15.py"))
    assert spec and spec.loader
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    assert old.command(["auto", "off"], machine.home) == 0
    assert (machine.home / update.LEGACY_STATE).read_bytes() == before
    assert old._read(machine.home)["auto_for_old_copies"] is True
    assert update.mode(update._read(machine.home)) == "notify"


@pytest.mark.parametrize("limit", ["tries", "spawns", "format-hold", "format-change"])
def test_r9_switching_home_cannot_reset_an_environment_limit(machine: Machine, limit: str) -> None:
    other = _other(machine)
    for root in (machine.home, other):
        update.register_served_home(root)
        _idle(root)
    now = _idle(machine.home)
    if limit == "tries":
        for _ in range(update.MAX_TRIES):
            update._tried(machine.home, "0.4.1", now)
    if limit == "format-hold":
        update.record_store_format(machine.home, 2)
    if limit == "format-change":
        machine.index.clear()
        machine.publish("0.4.0")
        machine.publish("0.4.1", data_format=2)
    machine.look(now=now)
    if limit in ("format-hold", "format-change"):
        assert update.apply(machine.home, auto=True, now=now)["status"] == "available"
    before = machine.spawned
    update.check(other, fetch=machine.read, spawn=machine.spawn, now=now + 60)
    assert machine.spawned == before


def test_r9_rollback_target_is_shared_by_the_environment(machine: Machine) -> None:
    other = _other(machine)
    for root in (machine.home, other):
        update.register_served_home(root)
    machine.look(now=T)
    assert update.apply(machine.home)["status"] == "updated"
    result = update.rollback(other)
    assert result["status"] == "rolled-back" and machine.version == "0.4.0"


@pytest.mark.parametrize("restriction", ["off", "notify", "pin", "reply", "activity", "floor", "sync", "missing"])
def test_r9_every_registered_home_must_allow_automatic_install(
        machine: Machine, restriction: str) -> None:
    other = _other(machine)
    now = _idle(machine.home)
    _idle(other)
    machine.look(now=now)
    if restriction in ("off", "notify"):
        update.command([restriction], other)
    elif restriction == "pin":
        update.command(["pin", "0.4.0"], other)
    elif restriction == "reply":
        update.turn_started(other, "active-chat", at=now)
    elif restriction == "activity":
        update.touch_activity(other)
    elif restriction == "floor":
        update.record_store_format(other, 2)
    elif restriction == "sync":
        (other / "sync.lock").write_text("", encoding="utf-8")  # holder has not published its PID yet
    else:
        other.rename(other.with_name("unavailable"))
    result = update.apply(machine.home, auto=True, now=now)
    assert result["status"] != "updated" and machine.installs == [], result


@pytest.mark.parametrize("damage", ["registry", "ledger", "ledger-shape", "journal"])
def test_r9_unreadable_environment_state_never_allows_install(machine: Machine, damage: str) -> None:
    machine.look(now=_idle(machine.home))
    if damage == "registry":
        path = next(update._bindings().glob("*.json"))
    elif damage == "journal":
        path = update._journal(machine.home)
        path.parent.mkdir(exist_ok=True)
    else:
        path = update._environment_path()
    path.write_text(json.dumps({"env": update.env_key(), "attempt": "broken"})
                    if damage == "ledger-shape" else "{broken", encoding="utf-8")
    result = update.apply(machine.home, auto=True)
    assert result["status"] != "updated" and machine.installs == [], result
    assert path.read_text(encoding="utf-8").endswith("broken" if damage != "ledger-shape" else "}")


def test_r9_manual_command_recovers_foreign_home_offline(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    other = _other(machine)
    machine.look(now=T)
    update.register_served_home(other)
    journal = _cut_short(machine, to="0.4.1", **{"from": "0.4.0"})
    machine.version = "0.4.1"

    def offline(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("recovery fetched the index")

    monkeypatch.setattr(update, "fetch_index", offline)
    assert update.command([], other) == 0
    assert machine.restarts == 1 and not journal.exists()


@pytest.mark.parametrize("eligible", [True, False])
def test_r9_missing_metadata_requires_owned_environment_and_verified_journal(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, eligible: bool) -> None:
    machine.look(now=T)
    known = update._wheel(update._read(machine.home), "0.4.0")
    assert known and update.keep_wheel(machine.home, known)
    journal = _cut_short(machine, to="0.4.1", **{"from": "0.4.0"},
                         **update._repair_instructions(machine.home, "0.4.0"))
    machine.version = ""
    monkeypatch.setattr(update, "environment", REAL_ENVIRONMENT)
    monkeypatch.setattr(update, "_has", lambda name: False)
    monkeypatch.setattr(update, "_owned_environment", lambda: "venv" if eligible else None)
    result = update.recover(machine.home)
    if eligible:
        assert result == {"recovered": "0.4.0"} and not journal.exists()
    else:
        assert "recovery_waiting" in result and journal.exists() and machine.installs == []


def test_r9_migration_combines_existing_home_counters_once(machine: Machine) -> None:
    other = _other(machine)
    for root, count in ((machine.home, 1), (other, 2)):
        update.register_served_home(root)
        update._dump(root / update.STATE, {"attempt": {update.env_key(): {
            "version": "0.4.1", "count": count, "at": T}}})
    machine.look(now=T)
    assert update._attempt(update._read(other))["count"] == 3
    for root in (machine.home, other, machine.home):
        with update._editing(root):
            pass
    assert update._attempt(update._read(other))["count"] == 3


def test_r9_cached_wheel_from_another_home_is_verified_and_used_offline(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    other = _other(machine)
    machine.look(now=T)
    update.register_served_home(other)
    known = update._wheel(update._read(machine.home), "0.4.0")
    assert known
    cached = update.keep_wheel(machine.home, known)
    assert cached

    def offline(*args: Any) -> Any:
        raise AssertionError("cached wheel recovery reached the network")

    monkeypatch.setattr(update, "_download", offline)
    assert update._kept(other, "0.4.0") == cached
    copied = update.keep_wheel(other, known)
    assert copied and copied.parent == other / update.FOLDER / "wheels"
    cached.write_bytes(b"corrupted")
    copied.write_bytes(b"corrupted")
    assert update._kept(other, "0.4.0") is None


def test_r9_failed_release_is_held_across_homes(machine: Machine) -> None:
    other = _other(machine)
    machine.look(now=T)
    update.register_served_home(other)
    machine.broken_check.add("0.4.1")
    assert update.apply(machine.home)["status"] == "failed"  # unhealthy release was put back
    assert update.choose(update._read(other), "0.4.0") is None


def test_r9_external_positive_mirror_edits_never_loosen_settings(machine: Machine) -> None:
    update.command(["off"], machine.home)
    update._dump(machine.home / update.LEGACY_STATE, {"auto": True, "mode": "auto"})
    assert update.mode(update._read(machine.home)) == "off"


def test_r9_environment_outcome_is_visible_and_notice_consumed_once_across_homes(machine: Machine) -> None:
    other = _other(machine)
    machine.look(now=T)
    update.register_served_home(other)
    assert update.apply(machine.home)["status"] == "updated"
    info = update.status(other)
    assert info["rollback_to"] == "0.4.0"
    assert "neocore_memory-0.4.0-py3-none-any.whl" in info["kept_wheels"]
    assert info["recent"][-1]["event"] == "updated"
    assert update.take_notice(other)
    assert update.take_notice(machine.home) == ""


def test_r9_pending_transactions_are_never_overwritten_when_order_is_unknown(machine: Machine) -> None:
    other = _other(machine)
    machine.look(now=T)
    update.register_served_home(other)
    first = _cut_short(machine, to="0.4.1", **{"from": "0.4.0"})
    second = update._journal(other)
    update._dump(second, {**json.loads(first.read_text(encoding="utf-8")), "stage": "rollback"})
    saved = first.read_bytes(), second.read_bytes()
    result = update.apply(other)
    assert result["status"] == "waiting" and machine.installs == []
    assert saved == (first.read_bytes(), second.read_bytes())


@pytest.mark.parametrize("restriction", [{"mode": "unreadable"}, {"hosts": []}, {"attempt": "broken"}])
def test_r9_home_with_unknown_restrictions_is_notify_only(machine: Machine, restriction: dict[str, Any]) -> None:
    other = _other(machine)
    machine.look(now=T)
    update.register_served_home(other)
    update._dump(other / update.STATE, restriction)
    assert update.status(machine.home)["mode"] == "notify"
    assert update.apply(machine.home, auto=True)["status"] != "updated"


def test_r9_owned_verified_recovery_with_missing_metadata_can_be_scheduled(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    machine.look(now=T)
    known = update._wheel(update._read(machine.home), "0.4.0")
    assert known and update.keep_wheel(machine.home, known)
    _cut_short(machine, to="0.4.1", **{"from": "0.4.0"},
               **update._repair_instructions(machine.home, "0.4.0"))
    machine.version = ""
    monkeypatch.setattr(update, "environment", REAL_ENVIRONMENT)
    monkeypatch.setattr(update, "_has", lambda name: False)
    monkeypatch.setattr(update, "_owned_environment", lambda: "venv")
    now = _idle(machine.home)
    result = update.check(machine.home, network=False, now=now, spawn=machine.spawn)
    assert result["status"] == "applying", result


def test_r9_rollback_recovers_foreign_transaction_before_selecting_previous(machine: Machine) -> None:
    other = _other(machine)
    machine.look(now=T)
    update.register_served_home(other)
    journal = _cut_short(machine, to="0.4.1", **{"from": "0.4.0"})
    machine.version = "0.4.1"
    result = update.rollback(other)
    assert result["status"] == "rolled-back" and result["current"] == "0.4.0"
    assert not journal.exists() and machine.restarts == 2


@pytest.mark.parametrize("lock", ["environment", "apply", "sync"])
def test_r9_lost_installation_lock_prevents_the_next_change(machine: Machine, lock: str) -> None:
    machine.look(now=T)
    with update._installation_locks(machine.home) as reason:
        assert not reason
        path = update._bindings().with_suffix(".lock") if lock == "environment" else \
            machine.home / ("updates/apply.lock" if lock == "apply" else "sync.lock")
        path.write_text("424242", encoding="utf-8")
        assert "lock was lost" in update._gate(machine.home, auto=False, current="0.4.0",
                                              target="0.4.1", now=T)


def test_r9_all_installation_leases_are_renewed_together(machine: Machine) -> None:
    other = _other(machine)
    update.register_served_home(other)
    with update._installation_locks(machine.home) as reason:
        assert not reason
        paths = [update._bindings().with_suffix(".lock"), *(
            root / name for root in (machine.home, other) for name in ("updates/apply.lock", "sync.lock"))]
        old = time.time() - update.INSTALL_SECONDS
        for path in paths:
            os.utime(path, (old, old))
        update._renew_sync_locks(machine.home)
        assert all(time.time() - path.stat().st_mtime < 5 for path in paths)


def test_r9_prune_preserves_another_environments_repair_receipt(machine: Machine) -> None:
    _keep_test_wheel(machine.home, "0.4.0")
    wheel = update._kept(machine.home, "0.4.0")
    assert wheel
    machine.version = "0.4.1"
    update._write(machine.home, {
        "versions": {update.env_key(): "0.4.1", "other-env": "0.3.15"},
        "repair_origins": {"other-env": {"version": "0.4.0", "file": wheel.name,
            "path": str(wheel), "sha256": update._sha256(wheel)}}})
    update.prune_wheels(machine.home, {"0.4.1"})
    assert wheel.exists()


def test_r9_prefix_only_receipts_do_not_force_mirror_rewrites(machine: Machine) -> None:
    machine.look(now=T)
    assert update.apply(machine.home)["status"] == "updated"
    update._ensure_mirror(machine.home)
    before = update._mirror_fingerprint(machine.home / update.LEGACY_STATE)
    update._ensure_mirror(machine.home)
    assert update._mirror_fingerprint(machine.home / update.LEGACY_STATE) == before


@pytest.mark.parametrize("owned", [False, True])
def test_r9_read_only_prefix_never_causes_an_unlocked_write_or_unmanaged_install(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, owned: bool) -> None:
    lock_file = update._file_lock

    @contextmanager
    def read_only(path: Path) -> Any:
        if path == update._environment_path().with_suffix(".lock"):
            raise PermissionError("read-only environment")
        with lock_file(path):
            yield

    monkeypatch.setattr(update, "_file_lock", read_only)
    monkeypatch.setattr(update, "_owned_environment", lambda: "venv" if owned else None)
    monkeypatch.setattr(update, "environment", REAL_ENVIRONMENT)
    monkeypatch.setattr(update, "_has", lambda name: name == update.PACKAGE)
    monkeypatch.setattr(update, "_direct_url", lambda: {})
    if owned:
        with pytest.raises(PermissionError):
            update.record_host(machine.home, "local-client")
        assert not (machine.home / update.STATE).exists()
    else:
        update.record_host(machine.home, "local-client")
        assert "local-client" in update._read(machine.home)["hosts"]
        result = machine.look(now=T)
        assert result["status"] == "available" and machine.spawned == 0 and machine.installs == []


def test_r9_mcp_background_stops_before_a_home_can_change(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    from neocore import llm
    from neocore.shared import client

    threads = []
    thread = memory.threading.Thread

    def start_thread(**kwargs: Any) -> Any:
        worker = thread(**kwargs)
        threads.append(worker)
        return worker

    monkeypatch.setattr(memory, "HOME", machine.home)
    monkeypatch.setattr(memory.threading, "Thread", start_thread)
    monkeypatch.setattr(memory, "_sync_due", lambda: False)
    # Exercise worker shutdown without lifting the session's no-model environment guard.
    monkeypatch.setattr(llm, "models_off", lambda: False)
    monkeypatch.setattr(memory, "_mcp_loop", lambda *args: None)
    monkeypatch.setattr(memory, "_Relay", lambda: types.SimpleNamespace(due=lambda: False))
    monkeypatch.setattr(client, "load", lambda home: None)
    memory.mcp_server()
    assert threads and not any(worker.is_alive() for worker in threads)


@pytest.mark.parametrize("command", ["auto", "off", "unpin"])
def test_r9_unknown_settings_are_never_overwritten_by_a_settings_command(
        machine: Machine, command: str) -> None:
    path = machine.home / update.STATE
    update._dump(path, {"mode": "unreadable", "pin": "0.4.0"})
    before = path.read_bytes()
    assert update.command([command], machine.home) == 1
    assert path.read_bytes() == before


def test_r9_invalid_settings_never_hide_a_stores_higher_format(machine: Machine) -> None:
    from neocore.store import Store

    update._dump(machine.home / update.STATE, {"mode": "unreadable", "store_format": 2})
    database = machine.home / "neocore.db"
    with pytest.raises(RuntimeError):
        Store(database)
    assert not database.exists()
