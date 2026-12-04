"""Offline regressions for updater host admission, readiness and manual recovery."""

from __future__ import annotations

import io
import json
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from neocore import update
from neocore.assistant import memory
from tests.test_update import (
    REAL_ENVIRONMENT,
    REAL_RELIABLE_TURNS,
    REAL_RESTART,
    UNIT_FILE,
    Machine,
    T,
    _cut_short,
    _done,
)
from tests.test_update import _here as _here
from tests.test_update_round6 import console_environment as console_environment


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Machine:
    result = Machine(monkeypatch, tmp_path, "0.4.0")
    result.publish("0.4.0")
    result.publish("0.4.1")
    return result


def test_r7_mcp_only_client_downgrades_reliable_host(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "_reliable_turns", REAL_RELIABLE_TURNS)
    monkeypatch.setattr(memory, "HOME", machine.home)
    update.record_turn_hooks(machine.home)
    assert update.mode(update._read(machine.home)) == "auto"
    message = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
               "params": {"clientInfo": {"name": "other-client", "version": "1"}}}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(message) + "\n"))

    class Relay:
        params: dict[str, Any] = {}

        def due(self) -> bool:
            return False

        def send(self, text: str) -> None:
            pass

        def close(self) -> None:
            pass

    memory._mcp_loop(Relay(), lambda request: memory._mcp_answer(request, lambda r: {}))
    assert update.mode(update._read(machine.home)) == "notify"


@pytest.mark.parametrize("listener", ["socket", "tcp-default"])
def test_r7_restart_requires_readiness_for_socket_and_default_port(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listener: str) -> None:
    endpoint: int | Path = tmp_path / "http socket" if listener == "socket" else 8793
    options = f"--port 0 --socket '{endpoint.as_posix()}'" if isinstance(endpoint, Path) else ""
    monkeypatch.setattr(update, "_unit", lambda python: UNIT_FILE.replace("--port 8793", options))
    monkeypatch.setattr(update, "SETTLE_SECONDS", 0)
    probed: list[int | Path] = []

    def probe(address: int | Path) -> str:
        probed.append(address)
        return "the service is not ready"

    assert REAL_RESTART(lambda *a, **kw: _done(out="active"), probe, required=True) == \
        "the service is not ready"
    assert probed == [endpoint]


def _interrupted_repair(machine: Machine, monkeypatch: pytest.MonkeyPatch,
                        kind: str = "venv") -> None:
    prefix = machine.home / "owned-env"
    prefix.mkdir()
    if kind == "pipx":
        (prefix / "pipx_metadata.json").write_text(json.dumps(
            {"main_package": {"package": update.PACKAGE}}), encoding="utf-8")
    elif kind == "uv-tool":
        (prefix / "uv-receipt.toml").write_text(
            '[tool]\nrequirements = [{ name = "neocore-memory" }]\n', encoding="utf-8")
    else:
        (prefix / update.OWNED).touch()
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(memory, "HOME", machine.home)
    monkeypatch.setattr(update, "_has", lambda name: name == update.PACKAGE)
    machine.look(now=T)

    def cut_off(version: str) -> None:
        raise RuntimeError("test interruption")

    machine.on_install = cut_off
    with pytest.raises(RuntimeError, match="test interruption"):
        update.apply(machine.home)
    wheel = update._kept(machine.home, "0.4.0")
    assert wheel is not None and update._journal(machine.home).exists()
    direct = {"url": wheel.resolve().as_uri(),
              "archive_info": {"hashes": {"sha256": update._sha256(wheel)}}}
    monkeypatch.setattr(update, "_direct_url", lambda: direct)
    assert REAL_ENVIRONMENT() == (kind, "")


@pytest.mark.parametrize("kind", ["venv", "pipx", "uv-tool"])
def test_r7_journal_verified_repair_remains_managed(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    _interrupted_repair(machine, monkeypatch, kind)


def test_r7_manual_recovery_uses_cached_wheels_before_any_index_request(
        machine: Machine, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    machine.look(now=T)
    for version in ("0.4.0", "0.4.1"):
        assert update.keep_wheel(machine.home, update._wheel(update._read(machine.home), version))
    journal = _cut_short(machine, to="0.4.1", **{"from": "0.4.0"})
    machine.version = ""
    locks: list[bool] = []
    machine.on_install = lambda version: locks.append(all(
        (machine.home / p).exists() for p in ("sync.lock", "updates/apply.lock")))

    def offline() -> None:
        raise AssertionError("manual repair must not request the index")

    monkeypatch.setattr(update, "fetch_index", offline)
    monkeypatch.setattr(update, "_download", lambda url: pytest.fail("cached wheel not used"))
    assert update.command([], machine.home) == 0
    assert "0.4.0" in capsys.readouterr().out
    assert machine.version == "0.4.0" and not journal.exists()
    assert locks and all(locks)


def test_r7_host_observations_and_hook_evidence_expire_independently(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "_reliable_turns", REAL_RELIABLE_TURNS)
    clock = [T]
    monkeypatch.setattr(update.time, "time", lambda: clock[0])
    update._write(machine.home, {"reliable_turns": True})
    assert update.mode(update._read(machine.home)) == "notify"  # old global flag is no proof
    update.record_host(machine.home, "other-client")
    update.record_turn_hooks(machine.home, "codex")
    assert update.mode(update._read(machine.home)) == "notify"
    clock[0] += 13 * update.CHECK_EVERY
    update.record_turn_hooks(machine.home, "codex")
    clock[0] += 2 * update.CHECK_EVERY
    assert update.mode(update._read(machine.home)) == "auto"  # unknown host aged out
    clock[0] += 13 * update.CHECK_EVERY
    update.record_host(machine.home, "codex-mcp-client")  # MCP traffic is not a hook
    assert update.mode(update._read(machine.home)) == "notify"  # hook evidence also aged out
    update.record_turn_hooks(machine.home, "codex")
    assert update.mode(update._read(machine.home)) == "auto"
    assert set(update._read(machine.home)["hosts"]) == {"codex", "other-client"}


def test_r7_explicit_auto_explains_missing_signals_in_status(
        machine: Machine, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(update, "_reliable_turns", REAL_RELIABLE_TURNS)
    update.record_turn_hooks(machine.home, "claude-code")
    update.record_host(machine.home, "other-client")
    assert update.command(["status"], machine.home) == 0
    text = capsys.readouterr().out
    assert "other-client" in text and "14 days" in text and "neocore update auto" in text
    assert "claude-code (whole-reply signals)" in text
    assert update.command(["auto"], machine.home) == 0
    assert "unmarked reply may still be running" in capsys.readouterr().out
    info = update.status(machine.home)
    assert info["mode"] == "auto" and info["host_recent_days"] == 14
    assert "Explicit" in info["mode_reason"]
    assert {row["host"]: row["reliable_turns"] for row in info["active_hosts"]} == {
        "claude-code": True, "other-client": False}
    assert update.command(["notify"], machine.home) == 0
    assert update.mode(update._read(machine.home)) == "notify"


def test_r7_socket_health_requires_an_http_success(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    endpoint = tmp_path / "health.sock"
    sent: list[bytes] = []
    connected: list[str] = []
    closed: list[bool] = []
    status = [b"200 OK"]
    # This Windows Python has no AF_UNIX; exercise the HTTP parser over a socket double.
    monkeypatch.setattr(socket, "AF_UNIX", getattr(socket, "AF_UNIX", 999), raising=False)

    class UnixSocket:
        def settimeout(self, seconds: float) -> None:
            pass

        def connect(self, path: str) -> None:
            connected.append(path)

        def sendall(self, data: bytes) -> None:
            sent.append(data)

        def makefile(self, mode: str) -> io.BytesIO:
            return io.BytesIO(b"HTTP/1.1 " + status[0] + b"\r\nContent-Length: 0\r\n\r\n")

        def close(self) -> None:
            closed.append(True)

    def make_socket(family: int, kind: int) -> UnixSocket:
        assert family == socket.AF_UNIX and kind == socket.SOCK_STREAM
        return UnixSocket()

    monkeypatch.setattr(socket, "socket", make_socket)
    assert update.healthy(endpoint, wait=0) is None
    status[0] = b"503 Unavailable"
    assert "did not answer on socket" in str(update.healthy(endpoint, wait=0))
    assert connected == [str(endpoint), str(endpoint)] and len(closed) == 2
    assert len(sent) == 2 and all(b"GET /v1/health HTTP/1.1" in data for data in sent)


def test_r7_socket_rollback_keeps_journal_when_service_is_unhealthy(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    machine.version = "0.4.1"
    machine.look(now=T)
    endpoint = machine.home / "http.sock"
    unit = UNIT_FILE.replace("--port 8793", f"--port=0 --home '{machine.home.as_posix()}'")
    monkeypatch.setattr(update, "_unit", lambda python: unit)
    monkeypatch.setattr(update, "service_running", lambda: True)
    monkeypatch.setattr(update, "SETTLE_SECONDS", 0)
    probed: list[int | Path] = []

    def unhealthy(address: int | Path) -> str:
        probed.append(address)
        return "the service is not ready"

    monkeypatch.setattr(update, "restart_services", lambda **kw: REAL_RESTART(
        lambda *a, **kwargs: _done(out="active"), unhealthy, **kw))
    result = update.rollback(machine.home, "0.4.0")
    assert result["status"] == "failed" and "not ready" in result["message"]
    assert update._journal(machine.home).exists() and probed == [endpoint]


@pytest.mark.parametrize("change", ["path", "hash", "cache", "ownership", "environment", "version"])
def test_r7_local_origin_exception_is_bound_to_verified_wheel_and_environment(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    _interrupted_repair(machine, monkeypatch)
    direct = update._direct_url()
    wheel = update._kept(machine.home, "0.4.0")
    assert wheel is not None
    if change == "path":
        other = machine.home / wheel.name
        other.write_bytes(wheel.read_bytes())
        direct["url"] = other.resolve().as_uri()
    elif change == "hash":
        direct["archive_info"]["hashes"]["sha256"] = "0" * 64
    elif change == "cache":
        wheel.write_bytes(b"modified wheel")
    elif change == "ownership":
        (Path(sys.prefix) / update.OWNED).unlink()
    elif change == "environment":
        prefix = machine.home / "another-env"
        prefix.mkdir()
        (prefix / update.OWNED).touch()
        monkeypatch.setattr(sys, "prefix", str(prefix))
    else:
        machine.version = "0.4.1"
    assert REAL_ENVIRONMENT()[0] is None


def test_r7_real_offline_repair_retains_management_after_journal_removal(
        console_environment: tuple[Path, Path, dict[str, str], Path],
        monkeypatch: pytest.MonkeyPatch) -> None:
    prefix, home, env, original = console_environment
    python = str(prefix / "Scripts" / "python.exe")
    (prefix / update.OWNED).touch()
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(update, "_python", lambda: python)
    kept = home / "updates" / "wheels" / original.name
    kept.parent.mkdir(parents=True)
    kept.write_bytes(original.read_bytes())
    update._write(home, {"releases": {"0.4.0": {
        "file": kept.name, "sha256": update._sha256(kept)}}})
    entry = {"env": update.env_key(), "from": "0.4.0", "to": "0.4.1", "pid": 0,
             **update._repair_instructions(home, "0.4.0")}
    update._progress(home, entry, "install")
    result = subprocess.run(entry["repair_argv"], env=env, capture_output=True, text=True,
                            timeout=30, **update._quiet())
    assert result.returncode == 0, result.stderr
    code = "import json; from neocore import update; print(json.dumps(update.environment()))"

    def kind() -> Any:
        probe = subprocess.run([python, "-I", "-c", code], env=env, capture_output=True,
                               text=True, timeout=15, **update._quiet())
        assert probe.returncode == 0, probe.stderr
        return json.loads(probe.stdout)

    assert kind() == ["venv", ""]
    update._journal(home).unlink()
    assert kind() == ["venv", ""]
    # Identical bytes from an arbitrary local path are not the authorized repair origin.
    result = subprocess.run([str(shutil.which("uv")), "pip", "install", "--python",
                             python, "--no-index", "--no-deps", "--reinstall-package",
                             update.PACKAGE, str(original)], env=env, capture_output=True,
                            text=True, timeout=30, **update._quiet())
    assert result.returncode == 0, result.stderr
    assert kind()[0] is None


@pytest.mark.parametrize("blocked", ["sync", "health"])
def test_r7_manual_recovery_failure_never_falls_through_to_the_index(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, blocked: str) -> None:
    machine.look(now=T)
    journal = _cut_short(machine, to="0.4.1", **{"from": "0.4.0"})
    if blocked == "sync":
        monkeypatch.setattr(memory, "_claim_sync", lambda path: False)
    else:
        machine.version = "0.4.1"
        machine.broken_restart.update({"0.4.0", "0.4.1"})
    monkeypatch.setattr(update, "fetch_index", lambda: pytest.fail("repair requested the index"))
    assert update.command([], machine.home) == 1
    assert journal.exists()


@pytest.mark.parametrize("host", ["claude-code", "codex", "gemini-cli", "cursor"])
def test_r7_prompt_hooks_record_the_actual_host(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    from neocore.assistant import hosts

    monkeypatch.setattr(memory, "HOME", machine.home)
    monkeypatch.setattr(memory, "read_event", lambda: {
        "session_id": "chat", "conversation_id": "chat", "prompt": "hello"})
    monkeypatch.setattr(memory, "recall_for_prompt", lambda *a, **kw: None)
    monkeypatch.setattr(hosts, "prompt_hook", lambda *a: None)
    if host in ("claude-code", "codex"):
        memory.claude_prompt_hook(host)
    else:
        hosts.main([host, "prompt"])
    state = update._read(machine.home)
    assert set(state["hosts"]) == {host}
    assert REAL_RELIABLE_TURNS(state) == (host != "cursor")


def test_r7_http_mcp_clients_cannot_borrow_another_hosts_signals(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    from neocore.shared.server import MemoryService

    monkeypatch.setattr(update, "_reliable_turns", REAL_RELIABLE_TURNS)
    clock = [T]
    monkeypatch.setattr(update.time, "time", lambda: clock[0])
    update.record_turn_hooks(machine.home, "claude-code")
    service = object.__new__(MemoryService)  # initialize and ping never load memory or models
    service.home = machine.home
    service._mcp_one(None, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                            "params": {"clientInfo": {"name": "other-client"}}})
    assert update.mode(update._read(machine.home)) == "notify"
    clock[0] += 15 * update.CHECK_EVERY
    update.record_turn_hooks(machine.home, "claude-code")
    assert update.mode(update._read(machine.home)) == "auto"
    service._mcp_one(None, {"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert update.mode(update._read(machine.home)) == "notify"  # stateless calls have no clientInfo
