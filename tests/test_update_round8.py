"""Sealed regressions for served homes, REST clients and configured readiness addresses."""

from __future__ import annotations

import http.server
import json
import os
import socketserver
import subprocess
import threading
import types
from pathlib import Path
from typing import Any

import pytest

from neocore import update
from neocore.shared.server import MemoryService, Reply
from tests.test_update import (
    REAL_RELIABLE_TURNS,
    REAL_RESTART,
    UNIT_FILE,
    Machine,
    _cut_short,
    _done,
    _idle,
)
from tests.test_update import _here as _here
from tests.test_update_round6 import console_environment as console_environment


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Machine:
    result = Machine(monkeypatch, tmp_path / "assistant", "0.4.0")
    result.home.mkdir()
    result.publish("0.4.0")
    result.publish("0.4.1")
    return result


@pytest.mark.parametrize("restriction", ["activity", "sync", "format", "pin", "off", "hosts", "failed"])
def test_r8_separate_service_home_prevents_unsafe_apply(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, restriction: str) -> None:
    service = machine.home.parent / "service"
    service.mkdir()
    unit = UNIT_FILE.rstrip() + f" --home '{service.as_posix()}'\n"
    monkeypatch.setattr(update, "_unit", lambda python: unit)
    now = _idle(machine.home)
    _idle(service)
    if restriction == "activity":
        update.touch_activity(service)
    elif restriction == "sync":
        (service / "sync.lock").write_text(str(os.getpid()), encoding="utf-8")
    elif restriction == "format":
        update.record_store_format(service, 2)
    elif restriction == "pin":
        update.command(["pin", "0.4.0"], service)
    elif restriction == "off":
        update.command(["off"], service)
    elif restriction == "failed":
        update._write(service, {"failed": "0.4.1"})
    else:
        monkeypatch.setattr(update, "_reliable_turns", REAL_RELIABLE_TURNS)
        update.record_turn_hooks(machine.home, "claude-code")
        update.record_host(service, "other-client")
    machine.look(now=now)
    result = update.apply(machine.home, auto=True, now=now)
    assert machine.installs == [] and machine.version == "0.4.0", result


def _rest_service(home: Path) -> MemoryService:
    service = object.__new__(MemoryService)  # no memory, models, sockets or real credentials
    service.home, service._used = home, float("-inf")
    key = types.SimpleNamespace(key_id="test-device", device="test-device")
    service.keys = types.SimpleNamespace(verify=lambda token: key if token == "test" else None)
    service.limiter = types.SimpleNamespace(allow=lambda key_id: True)
    service.audit = lambda record: None
    service.recall = service.ack = service.capture = lambda *args: Reply(200, {"ok": True})
    return service


def test_r8_authenticated_rest_caller_cannot_borrow_turn_signals(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "_reliable_turns", REAL_RELIABLE_TURNS)
    update.record_turn_hooks(machine.home, "claude-code")
    body = json.dumps({"host": "claude-code"}).encode()
    service = _rest_service(machine.home)
    assert service.handle("POST", "/v1/recall", "Bearer test", lambda: body, len(body)).status == 200
    assert update.mode(update._read(machine.home)) == "notify"
    assert update.command(["auto"], machine.home) == 0
    assert update.mode(update._read(machine.home)) == "auto"


def test_r8_health_probe_uses_the_configured_bind_address(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "_unit", lambda python: UNIT_FILE.rstrip() + " --host 127.0.0.2\n")
    monkeypatch.setattr(update, "SETTLE_SECONDS", 0)
    probed: list[Any] = []
    assert REAL_RESTART(lambda *a, **kw: _done(out="active"),
                        lambda endpoint: probed.append(endpoint), required=True) is None
    assert probed == [("127.0.0.2", 8793)]


def _registered(machine: Machine, count: int = 2) -> list[Path]:
    homes = [machine.home]
    for index in range(count):
        home = machine.home.parent / f"service-{index}"
        home.mkdir()
        update.register_served_home(home)
        _idle(home)
        homes.append(home)
    return homes


@pytest.mark.parametrize("operation", ["apply", "rollback", "recover"])
def test_r8_all_served_homes_are_locked_and_released_for_every_transaction(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, operation: str) -> None:
    homes = _registered(machine)
    now = _idle(machine.home)
    machine.look(now=now)
    for version in ("0.4.0", "0.4.1"):
        assert update.keep_wheel(machine.home, update._wheel(update._read(machine.home), version))
    seen: list[bool] = []
    stopped: list[Path] = []
    monkeypatch.setattr(update, "stop_daemon", lambda root: stopped.append(root) or True)

    def installed(version: str) -> None:
        seen.append(all((root / name).exists() for root in homes
                        for name in ("updates/apply.lock", "sync.lock")))
        assert all(update.installing(root) for root in homes)

    machine.on_install = installed
    if operation == "apply":
        assert update.apply(machine.home, auto=True, now=now)["status"] == "updated"
    elif operation == "rollback":
        machine.version = "0.4.1"
        assert update.rollback(machine.home, "0.4.0")["status"] == "rolled-back"
    else:
        _cut_short(machine, to="0.4.1", **{"from": "0.4.0"})
        machine.version = ""
        assert update.recover(machine.home)["recovered"] == "0.4.0"
    assert seen and all(seen)
    assert set(stopped) == set(homes)
    assert not any((root / name).exists() for root in homes
                   for name in ("updates/apply.lock", "sync.lock"))
    assert not update._bindings().with_suffix(".lock").exists()


@pytest.mark.parametrize("operation", ["apply", "rollback", "recover"])
def test_r8_partial_lock_acquisition_preserves_another_sync_and_leaks_no_locks(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, operation: str) -> None:
    from neocore.assistant import memory

    homes = _registered(machine)
    machine.look(now=_idle(machine.home))
    lock = homes[-1] / "sync.lock"
    lock.write_text("999001", encoding="utf-8")
    monkeypatch.setattr(memory, "_alive", lambda pid: pid in (os.getpid(), 999001))
    if operation == "recover":
        _cut_short(machine, to="0.4.1", **{"from": "0.4.0"})
        result = update.recover(machine.home)
        assert "recovery_waiting" in result
    else:
        result = update.apply(machine.home) if operation == "apply" else \
            update.rollback(machine.home, "0.4.1")
        assert result["status"] in ("waiting", "busy")
    assert machine.installs == [] and lock.read_text("utf-8") == "999001"
    assert not any((root / "updates/apply.lock").exists() for root in homes)
    assert not any((root / "sync.lock").exists() for root in homes[:-1])
    assert not update._bindings().with_suffix(".lock").exists()


@pytest.mark.parametrize("change", ["activity", "pin", "format"])
def test_r8_rechecks_service_home_after_stopping_the_daemon(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    service = _registered(machine, 1)[-1]
    now = _idle(machine.home)
    machine.look(now=now)

    def stop(home: Path) -> bool:
        if change == "activity":
            update.touch_activity(service)
        elif change == "pin":
            update.command(["pin", "0.4.0"], service)
        else:
            update.record_store_format(service, 2)
        return True

    monkeypatch.setattr(update, "stop_daemon", stop)
    assert update.apply(machine.home, auto=True, now=now)["status"] == "waiting"
    assert machine.installs == []


@pytest.mark.parametrize("unknown", ["relative", "environment-file", "missing", "settings", "format"])
def test_r8_unestablished_service_home_is_notify_even_after_explicit_auto(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, unknown: str) -> None:
    service = machine.home.parent / "service"
    service.mkdir()
    text = UNIT_FILE.rstrip() + f" --home '{service.as_posix()}'\n"
    if unknown == "relative":
        text = UNIT_FILE.rstrip() + " --home relative\n"
    elif unknown == "environment-file":
        text = UNIT_FILE + "EnvironmentFile=/not-resolved\n"
    elif unknown == "missing":
        service.rmdir()
    elif unknown == "settings":
        (service / update.STATE).write_text("{", encoding="utf-8")
    else:
        (service / update.STATE).write_text('{"store_format":"unknown"}', encoding="utf-8")
    monkeypatch.setattr(update, "_unit", lambda python: text)
    update.command(["auto"], machine.home)
    info = update.status(machine.home)
    assert info["mode"] == "notify" and "could not be established" in info["mode_reason"]
    result = update.apply(machine.home, version="0.4.1")
    assert result["status"] in ("busy", "waiting") and machine.installs == []
    if unknown == "settings":
        assert (service / update.STATE).read_text("utf-8") == "{"


def test_r8_new_home_registration_is_serialized_with_an_installation(machine: Machine) -> None:
    service = _registered(machine, 1)[-1]
    new = machine.home.parent / "new-service"
    new.mkdir()
    with update._installation_locks(machine.home) as reason:
        assert not reason
        update.register_served_home(service)  # an already known service can restart
        with pytest.raises(BlockingIOError):
            update.register_served_home(new)
    assert new not in update._served_homes(machine.home)[0]
    update.register_served_home(new)
    assert new in update._served_homes(machine.home)[0]


def test_r8_changed_service_home_requires_a_new_lock_scope(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    homes = _registered(machine)
    unit = [UNIT_FILE.rstrip() + f" --home '{homes[1].as_posix()}'\n"]
    monkeypatch.setattr(update, "_unit", lambda python: unit[0])
    other = machine.home.parent / "replacement"
    other.mkdir()
    with update._installation_locks(machine.home) as reason:
        assert not reason
        unit[0] = UNIT_FILE.rstrip() + f" --home '{other.as_posix()}'\n"
        assert "served homes changed" in update._gate(
            machine.home, auto=False, current="0.4.0", target="0.4.1", now=0)


@pytest.mark.parametrize("host,expected", [
    ("127.0.0.2", ("127.0.0.2", 8793)), ("192.0.2.30", ("192.0.2.30", 8793)),
    ("0.0.0.0", 8793), ("::", ("::1", 8793)), ("2001:db8::1", ("2001:db8::1", 8793)),
])
def test_r8_readiness_maps_wildcards_but_preserves_specific_binds(host: str, expected: Any) -> None:
    assert update._service_endpoint(UNIT_FILE.rstrip() + f" --host={host}\n") == expected


def test_r8_tcp_health_reaches_a_nondefault_loopback_address() -> None:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200 if self.path == "/v1/health" else 404)
            self.end_headers()

        def log_message(self, *args: Any) -> None:
            pass

    class LocalServer(http.server.HTTPServer):
        def server_bind(self) -> None:
            socketserver.TCPServer.server_bind(self)  # no reverse-DNS lookup
            self.server_name, self.server_port = self.server_address

    try:
        server = LocalServer(("127.0.0.2", 0), Handler)
    except OSError:  # macOS configures only 127.0.0.1 on its loopback interface
        pytest.skip("this machine has no 127.0.0.2 loopback address")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert update.healthy(("127.0.0.2", server.server_port), wait=0) is None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest.mark.parametrize("operation", ["apply", "rollback", "recover"])
def test_r8_manual_changes_cannot_cross_any_served_store_format_floor(
        machine: Machine, operation: str) -> None:
    service = _registered(machine, 1)[-1]
    machine.look(now=_idle(machine.home))
    update.record_store_format(service, 2)
    if operation == "recover":
        _cut_short(machine, to="0.4.1", **{"from": "0.4.0"})
        result = update.recover(machine.home)
        assert "recovery_waiting" in result and update._journal(machine.home).exists()
    else:
        result = update.apply(machine.home) if operation == "apply" else \
            update.rollback(machine.home, "0.4.1")
        assert result["status"] in ("available", "failed")
        assert "requires format 2" in result["message"]
    assert machine.installs == []


def test_r8_manual_format_change_backs_up_and_reserves_every_served_home(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    homes = _registered(machine)
    machine.index.clear()
    machine.publish("0.4.0")
    machine.publish("0.4.1", data_format=2)
    machine.look(now=_idle(machine.home))
    backed_up: list[Path] = []
    journals: list[dict[str, Any]] = []

    def backup(home: Path, before: str, after: str) -> Path:
        assert all((root / "sync.lock").exists() for root in homes)
        backed_up.append(home)
        return home / "backup.zip"

    monkeypatch.setattr(update, "backup_memory", backup)
    machine.on_install = lambda version: journals.append(update._json(update._journal(machine.home)))
    assert update.apply(machine.home)["status"] == "updated"
    assert set(backed_up) == set(homes)
    assert set(journals[0]["backups"]) == {str(root) for root in homes}
    assert all(update.store_format(root) == 2 for root in homes)


def test_r8_all_sync_leases_are_renewed_between_installer_attempts(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    homes = _registered(machine)
    machine.look(now=_idle(machine.home))
    assert update.keep_wheel(machine.home, update._wheel(update._read(machine.home), "0.4.1"))
    attempts: list[int] = []
    real_install = update.install
    # Machine replaces the installer; restore the decorated production function for this test.
    from tests.test_update import REAL_INSTALL

    assert real_install == machine.install

    def run(command: list[str], **kw: Any) -> Any:
        assert all(time.time() - (root / "sync.lock").stat().st_mtime < 5 for root in homes)
        attempts.append(1)
        old = time.time() - update.INSTALL_SECONDS
        for root in homes:
            os.utime(root / "sync.lock", (old, old))
        return _done(1 if len(attempts) == 1 else 0)

    assert REAL_INSTALL(machine.home, "0.4.1", offline_first=True, run=run) is None
    assert len(attempts) == 2


@pytest.mark.parametrize("route", ["recall", "ack", "capture"])
def test_r8_rest_host_window_expires_and_explicit_auto_overrides(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    from tests.test_update import T

    clock = [T]
    monkeypatch.setattr(update.time, "time", lambda: clock[0])
    monkeypatch.setattr(update, "_reliable_turns", REAL_RELIABLE_TURNS)
    update.record_turn_hooks(machine.home, "claude-code")
    service = _rest_service(machine.home)
    body = b'{"host":"claude-code"}'
    assert service.handle("POST", "/v1/" + route, "Bearer test", lambda: body, len(body)).status == 200
    assert update.mode(update._read(machine.home)) == "notify"
    update.command(["auto"], machine.home)
    assert update.mode(update._read(machine.home)) == "auto"
    with update._editing(machine.home) as state:
        state.pop("mode")
        state.pop("auto_opt_in")
    clock[0] += 15 * update.CHECK_EVERY
    update.record_turn_hooks(machine.home, "claude-code")
    assert update.mode(update._read(machine.home)) == "auto"


def test_r8_monitors_and_rejected_rest_callers_do_not_register_hosts(machine: Machine) -> None:
    service = _rest_service(machine.home)
    service.health = lambda key: {"ok": True}
    assert service.handle("GET", "/v1/health", "", lambda: b"", 0).status == 200
    assert service.handle("GET", "/v1/health", "Bearer test", lambda: b"", 0).status == 200
    assert service.handle("POST", "/v1/recall", "Bearer bad", lambda: b"{}", 2).status == 401
    assert not update._read(machine.home).get("hosts")


def test_r8_default_service_home_uses_unit_environment_not_the_callers_home(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    service = machine.home.parent / "custom-service"
    service.mkdir()
    unit = UNIT_FILE + f'Environment="NEOCORE_SERVER_HOME={service.as_posix()}"\n'
    monkeypatch.setattr(update, "_unit", lambda python: unit)
    assert service in update._served_homes(machine.home)[0]
    unit = UNIT_FILE + f'Environment="HOME={service.as_posix()}"\n'
    assert update._service_home(unit) == service / ".neocore" / "server"
    assert update._service_home(unit.replace("--port 8793", "--home '~/memory'")) == service / "memory"


def test_r8_registration_failure_happens_before_opening_service_memory(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from neocore.shared import server

    def failed(home: Path) -> None:
        raise OSError("registration unavailable")

    monkeypatch.setattr(update, "register_served_home", failed)
    monkeypatch.setattr(server, "DevMemory", lambda *a, **kw: pytest.fail("opened unregistered memory"))
    with pytest.raises(OSError, match="registration unavailable"):
        MemoryService(tmp_path / "unregistered-service")


@pytest.mark.parametrize("changed", [False, True])
def test_r8_cross_home_pin_restore_exception_checks_the_recorded_choices(
        machine: Machine, changed: bool) -> None:
    service = _registered(machine, 1)[-1]
    update.command(["pin", "0.4.1"], service)
    machine.broken_check.add("0.4.1")
    if changed:
        machine.on_install = lambda version: update.command(["pin", "0.4.2"], service)
    now = _idle(machine.home)
    machine.look(now=now)
    result = update.apply(machine.home, auto=True, now=now)
    assert result["status"] == ("broken" if changed else "failed")
    assert machine.version == ("0.4.1" if changed else "0.4.0")


def test_r8_idle_preference_applies_to_the_service_activity_clock(machine: Machine) -> None:
    service = _registered(machine, 1)[-1]
    update.command(["idle", "30"], machine.home)
    _idle(service, minutes=20)
    now = _idle(machine.home, minutes=60)
    assert machine.look(now=now)["status"] == "waiting"
    assert update.apply(machine.home, auto=True, now=now)["status"] == "waiting"
    assert machine.installs == []


def test_r8_real_environment_registration_survives_different_process_homes(
        console_environment: tuple[Path, Path, dict[str, str], Path]) -> None:
    prefix, primary, env, _ = console_environment
    python = str(prefix / "Scripts" / "python.exe")
    service, other_user = primary.parent / "service", primary.parent / "other-user"
    service.mkdir()
    primary.mkdir(exist_ok=True)
    other_user.mkdir()
    first = subprocess.run([python, "-I", "-c",
                            "import sys; from pathlib import Path; from neocore import update; "
                            "update.register_served_home(Path(sys.argv[1]))", str(service)],
                           env={**env, "HOME": str(other_user), "USERPROFILE": str(other_user)},
                           capture_output=True, text=True, timeout=20, **update._quiet())
    assert first.returncode == 0, first.stderr
    second = subprocess.run([python, "-I", "-c",
                             "import json, sys; from pathlib import Path; from neocore import update; "
                             "roots, reason = update._served_homes(Path(sys.argv[1])); "
                             "print(json.dumps({'homes': list(map(str, roots)), 'reason': reason}))",
                             str(primary)], env=env, capture_output=True, text=True, timeout=20,
                            **update._quiet())
    assert second.returncode == 0, second.stderr
    discovered = json.loads(second.stdout)
    assert not discovered["reason"] and str(service) in discovered["homes"]
    assert list((prefix / "neocore-update" / "served").glob("*.json"))


@pytest.mark.parametrize("unreadable", ["activity", "replies"])
def test_r8_unreadable_service_activity_is_notify_and_cannot_install(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, unreadable: str) -> None:
    service = _registered(machine, 1)[-1]
    update.command(["auto"], machine.home)
    if unreadable == "activity":
        original_stat = Path.stat

        def denied_stat(path: Path, *args: Any, **kwargs: Any) -> Any:
            if path == service / update.ACTIVITY:
                raise PermissionError("activity unavailable")
            return original_stat(path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", denied_stat)
    else:
        original_iterdir = Path.iterdir

        def denied_iterdir(path: Path) -> Any:
            if path == service / update.FOLDER / update.TURNS:
                raise PermissionError("reply marks unavailable")
            return original_iterdir(path)

        monkeypatch.setattr(Path, "iterdir", denied_iterdir)
    assert update.status(machine.home)["mode"] == "notify"
    assert update.apply(machine.home)["status"] in ("busy", "waiting")
    assert machine.installs == []
