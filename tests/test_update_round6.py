"""Round 6 regressions, sealed from the real home, installers and external services."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest

from neocore import update
from tests.test_update import HOUR, Machine, T, _another_process, _idle, _old_copy_installs
from tests.test_update import _here as _here


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Machine:
    result = Machine(monkeypatch, tmp_path, "0.4.0")
    result.publish("0.4.0")
    result.publish("0.4.1")
    return result


def test_r6_overlap_with_exact_legacy_check_repairs_mirror_before_return(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location(
        "legacy_overlap", Path(__file__).with_name("legacy_update_0_3_15.py"))
    assert spec and spec.loader
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old.installed = lambda: "0.3.15"
    old.managed = lambda: "test-managed"  # the overlapping fetch never invokes a real installer
    entered, resume = threading.Event(), threading.Event()
    errors: list[BaseException] = []

    def fetch() -> str:
        entered.set()
        assert resume.wait(10)
        return "0.4.1"

    def daily() -> None:
        try:
            old.check(machine.home, fetch=fetch, now=T)
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=daily)
    worker.start()
    assert entered.wait(10)
    try:
        update._write(machine.home, {"versions": {update.env_key(): "0.4.0"}})

        def installed() -> str:
            resume.set()  # the stale legacy writer finishes after the safe check's entry gate
            worker.join(10)
            assert not worker.is_alive() and not errors
            return "0.4.0"

        monkeypatch.setattr(update, "installed", installed)
        assert update.check(machine.home, network=False, now=T + 60)["status"] == "current"
        mirror = json.loads((machine.home / "update.json").read_text("utf-8"))
        assert mirror["auto"] is False and mirror["auto_for_old_copies"] is True
        assert _old_copy_installs(machine.home, "0.3.15", "0.4.1", T + 25 * HOUR) == []
    finally:
        resume.set()
        worker.join(10)


@pytest.mark.parametrize("failure", ["check", "restart"])
def test_r6_pin_allows_restoring_its_recorded_previous_version(
        machine: Machine, failure: str) -> None:
    update.command(["pin", "0.4.1"], machine.home)
    now = _idle(machine.home)
    machine.look(now=now)
    (machine.broken_check if failure == "check" else machine.broken_restart).add("0.4.1")
    result = update.apply(machine.home, auto=True, now=now)
    assert result["status"] == "failed" and machine.version == "0.4.0"
    assert [v for v, _ in machine.installs] == ["0.4.1", "0.4.0"]
    assert not update._journal(machine.home).exists()


@pytest.mark.parametrize("change", ["pin", "mode", "activity", "disabled"])
def test_r6_restore_exception_still_checks_new_choices_and_activity(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    update.command(["pin", "0.4.1"], machine.home)
    now = _idle(machine.home)
    machine.look(now=now)
    machine.broken_check.add("0.4.1")

    def change_choice(version: str) -> None:
        if version != "0.4.1":
            return
        if change == "pin":
            update.command(["pin", "0.4.2"], machine.home)
        elif change == "mode":
            update.command(["off"], machine.home)
        elif change == "activity":
            update.turn_started(machine.home, "queued-prompt")
        else:
            monkeypatch.setenv("NEOCORE_NO_UPDATE", "1")

    machine.on_install = change_choice
    assert update.apply(machine.home, auto=True, now=now)["status"] == "broken"
    assert [v for v, _ in machine.installs] == ["0.4.1"]
    entry = json.loads(update._journal(machine.home).read_text("utf-8"))
    assert entry["from"] == "0.4.0" and entry["original_pin"] == "0.4.1"


def test_r6_recovery_uses_the_recorded_pin_exception(machine: Machine) -> None:
    update.command(["pin", "0.4.1"], machine.home)
    now = _idle(machine.home)
    machine.look(now=now)
    machine.broken_check.add("0.4.1")
    machine.broken_install.add("0.4.0")
    assert update.apply(machine.home, auto=True, now=now)["status"] == "broken"
    _another_process(machine.home)
    machine.broken_install.clear()
    assert update.recover(machine.home, auto=True, now=now + HOUR + 1) == {"recovered": "0.4.0"}
    assert machine.version == "0.4.0" and not update._journal(machine.home).exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows console launchers")
@pytest.mark.parametrize("argv", [[], ["rollback"]])
def test_r6_manual_launcher_hands_off_to_environment_python(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        argv: list[str]) -> None:
    calls: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(sys, "argv", [str(machine.home / "Scripts" / "neocore.exe"), "update"])

    def spawn(command: list[str], **kw: Any) -> Any:
        calls.append((command, kw))
        return type("Child", (), {"pid": 12345})()

    monkeypatch.setattr(subprocess, "Popen", spawn)
    assert update.command(argv, machine.home) == 0
    assert len(calls) == 1 and calls[0][0][0] == update._python()
    assert ["-m", "neocore", "update", *argv] == calls[0][0][-3 - len(argv):]
    assert calls[0][1]["creationflags"] & 0x8  # DETACHED_PROCESS
    said = capsys.readouterr().out
    assert "after" in said and "neocore update status" in said and ".log" in said
    assert machine.installs == []


@pytest.mark.parametrize("installer", ["pip", "pipx", "uv"])
def test_r6_journal_records_exact_offline_repair_before_install(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, installer: str) -> None:
    python = str(machine.home / "own env" / "Scripts" / "python.exe")
    base = [python, "-m", "pip", "install"] if installer != "uv" else [
        str(machine.home / "uv.exe"), "pip", "install", "--python", python]
    monkeypatch.setattr(update, "_installer", lambda run=None: base)
    seen: list[dict[str, Any]] = []

    def installed(version: str) -> None:
        if version == "0.4.1":
            seen.append(json.loads(update._journal(machine.home).read_text("utf-8")))

    machine.on_install = installed
    now = _idle(machine.home)
    machine.look(now=now)
    assert update.apply(machine.home, auto=True, now=now)["status"] == "updated"
    entry = seen[0]
    command = entry["repair_argv"]
    assert command[:len(base)] == base and "--no-index" in command and "--no-deps" in command
    assert Path(command[-1]) == update._kept(machine.home, "0.4.0")
    assert Path(command[-1]).is_file() and command[-1] in entry["repair_command"]
    assert "--reinstall-package" in command if installer == "uv" else "--force-reinstall" in command


def test_r6_format_floor_hold_prevents_minute_respawns(machine: Machine) -> None:
    update.record_store_format(machine.home, 2)
    now = _idle(machine.home)
    for minute in range(7):
        at = now + minute * 60
        if machine.look(now=at)["status"] == "applying":
            result = update.apply(machine.home, auto=True, now=at)
            assert result["status"] == "available" and "format" in result["message"]
    assert machine.spawned == 1 and machine.installs == []
    assert "format" in update.take_notice(machine.home)


@pytest.mark.parametrize("changed", ["target", "store"])
def test_r6_format_hold_expires_when_its_conditions_change(machine: Machine, changed: str) -> None:
    update.record_store_format(machine.home, 2)
    now = _idle(machine.home)
    machine.look(now=now)
    assert update.apply(machine.home, auto=True, now=now)["status"] == "available"
    assert machine.look(now=now + HOUR)["status"] == "available"
    if changed == "target":
        machine.publish("0.4.2")
    else:
        update.record_store_format(machine.home, 3)
    assert machine.look(force=True, now=now + 2 * HOUR)["status"] == "applying"


def test_r6_mirror_repair_respects_a_legacy_sync_lock(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    from neocore.assistant import memory

    machine.look(now=T)
    mirror = machine.home / "update.json"
    mirror.write_text("{}", encoding="utf-8")
    sync = machine.home / "sync.lock"
    sync.write_text("712345", encoding="utf-8")
    monkeypatch.setattr(memory, "_alive", lambda pid: True)
    assert "sync" in update.check(machine.home, network=False, now=T + HOUR)["reason"]
    assert sync.read_text("utf-8") == "712345" and mirror.read_text("utf-8") == "{}"
    sync.unlink()
    update.check(machine.home, network=False, now=T + HOUR)
    assert json.loads(mirror.read_text("utf-8"))["auto"] is False


@pytest.fixture
def console_environment(tmp_path: Path) -> tuple[Path, Path, dict[str, str], Path]:
    if os.name != "nt" or not shutil.which("uv"):
        pytest.skip("Windows and offline uv required")
    cache, prefix, home = tmp_path / "cache", tmp_path / "venv", tmp_path / "home"
    root = [str(shutil.which("uv")), "--offline", "--no-config", "--cache-dir", str(cache)]
    subprocess.run([*root, "venv", "--python", sys.executable, str(prefix)],
                   check=True, capture_output=True, timeout=30, **update._quiet())
    source = Path(__file__).resolve().parents[1] / "src" / "neocore"
    files = {"neocore/" + p.relative_to(source).as_posix(): p.read_bytes()
             for p in source.rglob("*.py")}
    files["neocore/cli.py"] = b'''import json, os, sys
from pathlib import Path
def main():
    from neocore import update
    home = Path(os.environ["NEOCORE_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    update.installed = update.installed_version = lambda: "0.4.0"
    update.environment = lambda: ("venv", "")
    update.fetch_index = lambda: {"releases": {}, "yanked": {}}
    code = update.command(sys.argv[2:], home)
    if Path(sys.argv[0]).name == "__main__.py":
        result = {"locked": update.locked_launcher(), "python": sys.executable,
                  "argv": sys.argv, "code": code}
        (home / "finished.json").write_text(json.dumps(result), encoding="utf-8")
    raise SystemExit(code)
'''
    info = "neocore_memory-0.4.0.dist-info"
    files.update({
        f"{info}/METADATA": b"Metadata-Version: 2.1\nName: neocore-memory\nVersion: 0.4.0\n",
        f"{info}/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{info}/entry_points.txt": b"[console_scripts]\nneocore = neocore.cli:main\n"
                                    b"neocore-memory = neocore.cli:main\n",
    })
    rows = []
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        rows.append(f"{name},sha256={digest},{len(data)}")
    files[f"{info}/RECORD"] = ("\n".join([*rows, f"{info}/RECORD,,"]) + "\n").encode()
    wheel = tmp_path / "neocore_memory-0.4.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    python = str(prefix / "Scripts" / "python.exe")
    subprocess.run([*root, "pip", "install", "--python", python, "--no-index", str(wheel)],
                   check=True, capture_output=True, timeout=30, **update._quiet())
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(NEOCORE_HOME=str(home), HOME=str(home), USERPROFILE=str(home), NEOCORE_NO_MODEL="1")
    env["UV_CACHE_DIR"] = str(cache)
    env["UV_OFFLINE"] = "1"
    env["UV_NO_CONFIG"] = "1"
    return prefix, home, env, wheel


@pytest.mark.parametrize("argv", [[], ["rollback"]])
def test_r6_real_console_launcher_exits_before_python_worker(
        console_environment: tuple[Path, Path, dict[str, str], Path], argv: list[str]) -> None:
    """Actual uv console trampoline and production updater; only the CLI/index are stand-ins."""
    prefix, home, env, _ = console_environment
    python = str(prefix / "Scripts" / "python.exe")
    result = subprocess.run([str(prefix / "Scripts" / "neocore.exe"), "update", *argv],
                            env=env, capture_output=True, text=True, timeout=20, **update._quiet())
    assert result.returncode == 0 and "after this launcher exits" in result.stdout
    assert "neocore update status" in result.stdout
    completed = home / "finished.json"
    deadline = time.monotonic() + 15
    while not completed.exists() and time.monotonic() < deadline:
        time.sleep(0.05)  # bounded local process completion, never an AI wake or external request
    assert completed.exists(), "\n".join(p.read_text("utf-8") for p in (home / "updates").glob("manual-*.log"))
    worker = json.loads(completed.read_text("utf-8"))
    assert worker["code"] == 0 and worker["locked"] == ""
    assert Path(worker["python"]) == Path(python)
    assert Path(worker["argv"][0]).name == "__main__.py"
    assert worker["argv"][1:] == ["update", *argv]


def test_r6_recorded_offline_command_repairs_unimportable_package(
        console_environment: tuple[Path, Path, dict[str, str], Path],
        monkeypatch: pytest.MonkeyPatch) -> None:
    prefix, home, env, wheel = console_environment
    python = str(prefix / "Scripts" / "python.exe")
    monkeypatch.setattr(update, "_python", lambda: python)
    kept = home / "updates" / "wheels" / wheel.name
    kept.parent.mkdir(parents=True)
    kept.write_bytes(wheel.read_bytes())
    entry = {"from": "0.4.0", **update._repair_instructions(home, "0.4.0")}
    journal = home / "updates" / "manual-repair.json"
    journal.write_text(json.dumps(entry), encoding="utf-8")
    # No NeoCore code in this environment can start now; the saved command needs none.
    cli = prefix / "Lib" / "site-packages" / "neocore" / "cli.py"
    cli.unlink()
    (prefix / "Scripts" / "neocore-memory.exe").unlink()
    probe = [python, "-I", "-c", "import neocore.cli"]
    assert subprocess.run(probe, env=env, capture_output=True, timeout=10).returncode != 0
    saved = json.loads(journal.read_text("utf-8"))
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                             saved["repair_command"]], env=env, capture_output=True,
                            text=True, timeout=30, **update._quiet())
    assert result.returncode == 0, result.stderr
    assert subprocess.run(probe, env=env, capture_output=True, timeout=10).returncode == 0
    assert (prefix / "Scripts" / "neocore-memory.exe").is_file()
