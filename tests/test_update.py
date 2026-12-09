"""NeoCore keeps itself up to date safely: one PyPI look a day (never a model call), stable
releases only, installed only in an environment it owns and only once the assistant is idle,
with the old version kept, the new one checked, and the old one put back on any failure.

The network, the installer, the clock and every process are stand-ins: nothing is installed."""

from __future__ import annotations

import base64
import hashlib
import http.server
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import types
import zipfile
from pathlib import Path
from typing import Any

import pytest

from neocore import update
from neocore.assistant import memory as dev_memory

T = 2_000_000_000.0  # any real clock time
HOUR = 3600.0
REAL_ENVIRONMENT = update.environment  # before the fixture replaces it
REAL_SPAWN = update.spawn_apply  # conftest replaces it for every test
REAL_MEMSERVER = update._memserver
REAL_UNIT = update._unit
REAL_STOP_DAEMON = update.stop_daemon
REAL_INSTALL = update.install
REAL_RESTART = update.restart_services
REAL_RELIABLE_TURNS = getattr(update, "_reliable_turns", lambda state: False)
REAL_ENTRY_POINTS_ERROR = getattr(update, "entry_points_error", lambda: None)
REAL_LOCKED_LAUNCHER = getattr(update, "locked_launcher", lambda: "")


def _wheel(version: str, data_format: int = update.DATA_FORMAT) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("neocore/update.py", f"DATA_FORMAT = {data_format}\n")
        archive.writestr("neocore/__init__.py", f'__version__ = "{version}"\n')
    return buffer.getvalue()


def _keep_test_wheel(home: Path, version: str) -> None:
    path = home / "updates" / "wheels" / f"neocore_memory-{version}-py3-none-any.whl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_wheel(version))
    update._remember_wheel(home, path, {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()})


class Machine:
    """PyPI, this environment's installer and its checks, as stand-ins."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, home: Path, version: str = "0.3.15"
                 ) -> None:
        self.home, self.version = home, version
        self.files: dict[str, bytes] = {}
        self.index: list[dict[str, Any]] = []
        self.installs: list[tuple[str, bool]] = []
        self.broken_install: set[str] = set()
        self.broken_check: set[str] = set()
        self.broken_restart: set[str] = set()
        self.downloads: list[str] = []
        self.spawned = 0
        self.restarts = 0
        self.on_install: Any = None
        monkeypatch.setattr(update, "installed_version", lambda: self.version)
        monkeypatch.setattr(update, "installed", lambda: self.version)
        monkeypatch.setattr(update, "install", self.install)
        monkeypatch.setattr(update, "verify", self.verify)
        monkeypatch.setattr(update, "restart_services", self.restart)
        monkeypatch.setattr(update, "stop_daemon", lambda home: True)
        monkeypatch.setattr(update, "_installer", lambda run=None: ["pip", "install"])
        monkeypatch.setattr(update, "_download", self.download)
        monkeypatch.setattr(update, "fetch_index", lambda opener=None: self.read())

    def publish(self, version: str, *, yanked: bool = False, python: str = ">=3.10",
                data_format: int = update.DATA_FORMAT, sha: str | None = None) -> None:
        url = f"https://files.example/neocore_memory-{version}-py3-none-any.whl"
        self.files[url] = _wheel(version, data_format)
        self.index.append({"filename": url.rsplit("/", 1)[1], "url": url,
                           "hashes": {"sha256": sha or hashlib.sha256(self.files[url])
                                      .hexdigest()},
                           "requires-python": python, "yanked": yanked})

    def read(self) -> dict[str, Any]:
        return update.read_index({"files": self.index})

    def look(self, **kw: Any) -> dict[str, Any]:
        """A sync's check, with today's index."""
        return update.check(self.home, fetch=self.read, spawn=self.spawn, **kw)

    def spawn(self) -> None:
        self.spawned += 1

    def download(self, url: str) -> bytes | None:
        self.downloads.append(url)
        return self.files.get(url)

    def install(self, home: Path, version: str, *, offline_first: bool = False,
                reinstall: bool = False,
                run: Any = None, gate: Any = None) -> str | None:
        if gate and (reason := gate()):
            return str(reason)
        self.installs.append((version, offline_first))
        if self.on_install is not None:
            self.on_install(version)
        if version in self.broken_install:
            return "the installer failed: no space left on device"
        self.version = version
        return None

    def restart(self, run: Any = None, *, required: bool = False) -> str | None:
        self.restarts += 1
        if self.version in self.broken_restart:
            return "the memory server is failed after a restart"
        return None

    def verify(self, version: str, run: Any = None) -> str | None:
        if version in self.broken_check:
            return "the new code does not load"
        return None if self.version == version else f"it reports {self.version}"


@pytest.fixture(autouse=True)
def _here(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEOCORE_NO_UPDATE", raising=False)
    monkeypatch.delenv(update.PINNED_BY, raising=False)  # set for a sync a pinning host starts
    monkeypatch.setattr(update, "pinned_by", "")  # set in-process by the Hermes plugin
    monkeypatch.delenv("NEOCORE_UPDATE_IDLE_MINUTES", raising=False)
    monkeypatch.setattr(update, "environment", lambda: ("venv", ""))
    monkeypatch.setattr(update, "_reliable_turns", lambda state: True, raising=False)
    monkeypatch.setattr(update, "entry_points_error", lambda: None, raising=False)
    monkeypatch.setattr(update, "locked_launcher", lambda: "", raising=False)

    def offline(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a test reached the network")

    monkeypatch.setattr(update, "fetch_index", offline)
    monkeypatch.setattr(update, "_download", offline)


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Machine:
    found = Machine(monkeypatch, tmp_path)
    found.publish("0.3.15")
    found.publish("0.3.16")
    return found


def _state(home: Path) -> dict[str, Any]:
    return json.loads((home / update.STATE).read_text(encoding="utf-8"))


def _events(home: Path) -> list[str]:
    return [row["event"] for row in update.history(home, 50)]


# -- versions and the index -----------------------------------------------------------------------


def test_versions_compare_as_numbers_and_pre_releases_are_never_offered() -> None:
    assert update.newer("0.3.16", "0.3.15") and update.newer("0.10.0", "0.9.9")
    assert not update.newer("0.3.15", "0.3.15") and not update.newer("0.4.0rc1", "0.3.15")
    assert update.parse("0.3.16rc1") is None and update.parse("0.3.16.post1") is None
    assert update.parse("1.0") == update.parse("1.0.0") and not update.newer("1.0.0", "1.0")
    assert update.choose({"releases": {"1.0.0": {}}}, "1.0") is None  # the same release


@pytest.mark.parametrize(("spec", "python", "ok"), [
    ("", (3, 12, 1), True), (">=3.10", (3, 12, 1), True), (">=3.13", (3, 12, 1), False),
    (">=3.10, <3.12", (3, 12, 1), False), ("==3.12.*", (3, 12, 1), True),
    ("!=3.12.*", (3, 12, 1), False), ("~=3.10", (3, 12, 1), True), ("~=3.10.1", (3, 11, 0), False),
    ("<4", (3, 12, 1), True), ("odd-marker", (3, 12, 1), False),
])
def test_requires_python_is_respected(spec: str, python: tuple[int, ...], ok: bool) -> None:
    assert update.python_ok(spec, python) is ok


def test_the_index_keeps_stable_wheels_with_their_hashes() -> None:
    good = "a" * 64
    found = update.read_index({"files": [
        {"filename": "neocore_memory-0.3.16-py3-none-any.whl", "url": "../../f/a.whl",
         "hashes": {"sha256": good}, "requires-python": ">=3.10"},
        {"filename": "neocore_memory-0.3.17rc1-py3-none-any.whl", "url": "https://x/b.whl",
         "hashes": {"sha256": good}},
        {"filename": "neocore_memory-0.3.17.tar.gz", "url": "https://x/c", "hashes": {"sha256": good}},
        {"filename": "neocore_memory-0.3.14-py3-none-any.whl", "url": "https://x/d.whl",
         "hashes": {"sha256": good}, "yanked": "broke recall"},
        {"filename": "neocore_memory-0.3.13-py3-none-any.whl", "url": "https://x/e.whl",
         "hashes": {}},
        {"filename": "neocore_memory-0.3.12-py3-none-any.whl", "url": "http://x/f.whl",
         "hashes": {"sha256": good}},
    ]})
    assert list(found["releases"]) == ["0.3.16"] and list(found["yanked"]) == ["0.3.14"]
    wheel = found["releases"]["0.3.16"]
    assert wheel["url"] == "https://pypi.org/f/a.whl" and wheel["sha256"] == good
    assert wheel["python"] == ">=3.10"
    assert update.latest(found) == "0.3.16"


def test_choosing_a_release() -> None:
    def state(**extra: Any) -> dict[str, Any]:
        wheel = {"python": ">=3.10"}
        return {"releases": {"0.3.14": wheel, "0.3.15": wheel, "0.3.16": wheel,
                             "0.3.17": {"python": ">=99"}}, "yanked": {"0.3.18": wheel},
                **extra}

    assert update.choose(state(), "0.3.15") == "0.3.16"  # 0.3.17 needs another Python
    assert update.choose(state(), "0.3.16") is None
    assert update.choose(state(), "0.3.18") == "0.3.16"  # pulled by its maintainer: moved off
    assert update.choose(state(skip=["0.3.16"]), "0.3.15") is None
    assert update.choose(state(skip=["0.3.16"]), "0.3.15", skip=False) == "0.3.16"
    assert update.choose(state(pin="0.3.14"), "0.3.15") == "0.3.14"  # a pin may go back
    assert update.choose(state(pin="0.3.15"), "0.3.15") is None
    assert update.choose(state(pin="0.3.99"), "0.3.15") is None
    assert update.choose({"releases": {}}, "0.3.15") is None


# -- the daily check ------------------------------------------------------------------------------


def test_one_look_at_pypi_a_day(machine: Machine) -> None:
    looks: list[int] = []

    def fetch() -> dict[str, Any]:
        looks.append(1)
        return machine.read()

    for now in (T, T + HOUR, T + update.CHECK_EVERY + 1):
        update.check(machine.home, fetch=fetch, spawn=machine.spawn, now=now)
    assert len(looks) == 2 and _state(machine.home)["latest"] == "0.3.16"
    update.check(machine.home, fetch=fetch, network=False, now=T + 9 * update.CHECK_EVERY)
    assert len(looks) == 2  # the warm daemon's minute check never asks PyPI


def test_offline_means_no_change_until_the_next_day(machine: Machine) -> None:
    looks: list[int] = []

    def fetch() -> None:
        looks.append(1)

    assert update.check(machine.home, fetch=fetch, now=T)["status"] == "unreachable"
    update.check(machine.home, fetch=fetch, now=T + HOUR)
    assert looks == [1] and machine.installs == []


def test_off_means_no_look_at_all(machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    assert update.command(["off"], machine.home) == 0
    assert machine.look(now=T) == {"status": "off"} and not machine.downloads
    update.command(["on"], machine.home)
    monkeypatch.setenv("NEOCORE_NO_UPDATE", "1")
    assert machine.look(now=T) == {"status": "off"}
    assert update.mode({"auto": False}) == "off"  # the variable wins over any setting
    monkeypatch.delenv("NEOCORE_NO_UPDATE")
    assert update.mode({"auto": False}) == "notify"  # 0.3.11-0.3.15's setting is kept


def test_notify_only_tells_once(machine: Machine) -> None:
    update.command(["notify"], machine.home)
    result = machine.look(now=T)
    assert result["status"] == "available" and machine.spawned == 0
    assert "0.3.16 is out" in update.take_notice(machine.home)
    machine.look(now=T + update.CHECK_EVERY + 1)
    assert update.take_notice(machine.home) == ""  # the same release is not told twice


def test_a_copy_neocore_does_not_own_is_only_told(machine: Machine,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "environment", lambda: (None, update.HERMES))
    assert machine.look(now=T)["status"] == "available" and machine.spawned == 0
    notice = update.take_notice(machine.home)
    assert "hermes plugins update neocore" in notice and "hermes gateway restart" in notice
    assert update.apply(machine.home)["status"] == "available" and machine.installs == []


def test_only_an_environment_neocore_owns_updates_itself(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prefix, home = tmp_path / "env", tmp_path / "user"
    prefix.mkdir()
    has = {update.PACKAGE}
    direct: dict[str, Any] = {}
    monkeypatch.setattr(update, "_has", lambda name: name in has)
    monkeypatch.setattr(update, "_direct_url", lambda: direct)
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(Path, "home", lambda: home)

    def kind() -> str | None:
        return REAL_ENVIRONMENT()[0]

    assert kind() is None and "pip install -U" in REAL_ENVIRONMENT()[1]  # someone else's
    (prefix / "pipx_metadata.json").write_text(json.dumps(
        {"main_package": {"package": "neocore_memory"}}), encoding="utf-8")
    assert kind() == "pipx"
    (prefix / "pipx_metadata.json").unlink()
    (prefix / "uv-receipt.toml").write_text('[tool]\nrequirements = [{ name = "neocore-memory" }]\n',
                                            encoding="utf-8")
    assert kind() == "uv-tool"
    (prefix / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "other-tool" }, { name = "neocore-memory" }]\n',
        encoding="utf-8")
    assert kind() is None  # `uv tool install other-tool --with neocore-memory`: the other tool's
    (prefix / "uv-receipt.toml").unlink()
    (prefix / update.OWNED).touch()
    assert kind() == "venv"
    direct.update(url="https://github.com/VincentPorquet777/neocore.git", vcs_info={"vcs": "git"})
    assert kind() == "venv"  # the installer's old source: moves on to PyPI releases
    direct.update(url="https://github.com/someone/neocore-fork")
    assert kind() is None  # a fork is its owner's to update
    direct.clear()
    direct.update(url="file:///tmp/neocore", dir_info={"editable": True})
    assert "source checkout" in REAL_ENVIRONMENT()[1]
    direct.clear()
    has.add("hermes-agent")
    assert REAL_ENVIRONMENT() == (None, update.HERMES)
    has.discard("hermes-agent")
    assert REAL_ENVIRONMENT() == ("venv", "")
    # Hermes's plugin pins its copy even where the hermes-agent metadata is not visible: in its
    # own process, and in the sync it starts.
    monkeypatch.setattr(update, "pinned_by", "hermes")
    assert REAL_ENVIRONMENT() == (None, update.HERMES)
    monkeypatch.setattr(update, "pinned_by", "")
    monkeypatch.setenv(update.PINNED_BY, "acme")
    assert REAL_ENVIRONMENT()[0] is None and "acme pins this copy" in REAL_ENVIRONMENT()[1]
    monkeypatch.delenv(update.PINNED_BY)
    assert REAL_ENVIRONMENT() == ("venv", "")
    (prefix / update.OWNED).unlink()
    monkeypatch.setattr(sys, "prefix", str(home / ".neocore" / "venv"))
    assert kind() == "venv"  # the installer's venv from before the marker
    has.clear()
    assert kind() is None


# -- when it installs -----------------------------------------------------------------------------


def test_it_waits_until_the_assistant_is_idle(machine: Machine) -> None:
    update.touch_activity(machine.home)
    now = os.stat(machine.home / update.ACTIVITY).st_mtime
    result = machine.look(now=now + 60)
    assert result["status"] == "waiting" and "idle" in result["reason"] and machine.spawned == 0
    assert machine.look(now=now + 11 * 60)["status"] == "applying" and machine.spawned == 1
    assert machine.look(now=now + 12 * 60)["status"] == "waiting"  # one run at a time
    assert machine.spawned == 1
    update.command(["idle", "30"], machine.home)
    assert machine.look(now=now + 25 * 60)["status"] == "waiting"


def test_the_background_run_also_waits_for_idle(machine: Machine) -> None:
    machine.look(now=T)
    update.touch_activity(machine.home)
    assert update.apply(machine.home, auto=True)["status"] == "waiting"
    assert machine.installs == []


# -- installing -----------------------------------------------------------------------------------


def test_an_update_keeps_the_old_version_and_says_so(machine: Machine) -> None:
    machine.look(now=T)
    result = update.apply(machine.home, auto=True, now=T)
    assert result["status"] == "updated" and machine.version == "0.3.16"
    assert machine.installs == [("0.3.16", False)]
    wheels = sorted(p.name for p in (machine.home / "updates" / "wheels").glob("*.whl"))
    assert wheels == ["neocore_memory-0.3.15-py3-none-any.whl",
                      "neocore_memory-0.3.16-py3-none-any.whl"]
    assert not (update._journal(machine.home)).exists()
    assert not (machine.home / "updates" / "apply.lock").exists()
    assert "updated to 0.3.16 (was 0.3.15)" in update.take_notice(machine.home)
    assert _state(machine.home)["previous"][update.env_key()] == "0.3.15"
    assert _events(machine.home) == ["installing", "updated"]
    assert update.apply(machine.home, auto=True)["status"] == "current"


def test_a_release_that_fails_its_checks_is_undone_and_not_tried_again(machine: Machine) -> None:
    machine.broken_check.add("0.3.16")
    machine.look(now=T)
    result = update.apply(machine.home, auto=True, now=T)
    assert result["status"] == "failed" and machine.version == "0.3.15"
    assert machine.installs == [("0.3.16", False), ("0.3.15", True)]  # back from the kept wheel
    assert _state(machine.home)["skip"] == ["0.3.16"]
    assert "did not pass its checks" in update.take_notice(machine.home)
    assert _events(machine.home) == ["installing", "failed", "rolled-back"]
    assert machine.look(now=T + update.CHECK_EVERY + 1)["status"] == "current"
    machine.broken_check.clear()
    assert update.apply(machine.home)["status"] == "updated"  # `neocore update` still may


def test_a_memory_server_that_does_not_come_back_undoes_the_update(machine: Machine) -> None:
    machine.broken_restart.add("0.3.16")
    machine.look(now=T)
    result = update.apply(machine.home, auto=True, now=T)
    assert result["status"] == "failed" and "failed after a restart" in result["message"]
    assert machine.version == "0.3.15" and _state(machine.home)["skip"] == ["0.3.16"]


def test_when_even_the_old_version_fails_it_says_how_to_fix_it(machine: Machine) -> None:
    machine.broken_restart.update({"0.3.15", "0.3.16"})
    machine.look(now=T)
    result = update.apply(machine.home, auto=True, now=T)
    assert result["status"] == "broken" and "Run:" in result["message"]
    assert "-m" in result["message"] and "neocore" in result["message"]
    assert update.take_notice(machine.home) == result["message"]
    assert (update._journal(machine.home)).exists()  # finished at the next run


def test_an_install_that_fails_is_tried_again_later_then_left(machine: Machine) -> None:
    machine.broken_install.add("0.3.16")
    machine.look(now=T)
    assert update.apply(machine.home, auto=True, now=T)["status"] == "failed"
    assert "skip" not in _state(machine.home)  # the installer, not the release
    assert "tried again later" in update.take_notice(machine.home)
    waiting = update.apply(machine.home, auto=True, now=T + 60)
    assert waiting["status"] == "waiting" and "later" in waiting["reason"]
    update.apply(machine.home, auto=True, now=T + HOUR + 1)
    update.apply(machine.home, auto=True, now=T + 2 * HOUR + 2)
    gave_up = update.apply(machine.home, auto=True, now=T + 9 * HOUR)
    assert gave_up["status"] == "waiting" and "3 times" in gave_up["reason"]
    assert [v for v, offline in machine.installs if not offline] == ["0.3.16"] * 3


def test_without_a_way_back_nothing_is_installed(machine: Machine) -> None:
    machine.index = [f for f in machine.index if "0.3.15" not in f["filename"]]
    machine.look(now=T)
    result = update.apply(machine.home, auto=True, now=T)
    assert result["status"] == "deferred" and "kept for rollback" in result["message"]
    assert machine.installs == [] and machine.version == "0.3.15"


def test_a_wheel_that_does_not_match_its_hash_is_never_installed(machine: Machine) -> None:
    machine.index = []
    machine.publish("0.3.15")
    machine.publish("0.3.16", sha="b" * 64)
    machine.look(now=T)
    result = update.apply(machine.home, auto=True, now=T)
    assert result["status"] == "deferred" and machine.installs == []
    assert not list((machine.home / "updates" / "wheels").glob("*0.3.16*"))


def test_a_release_that_stores_memory_differently_backs_it_up_first(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    machine.index = []
    machine.publish("0.3.15")
    machine.publish("0.3.16", data_format=update.DATA_FORMAT + 1)
    machine.look(now=T)
    backups: list[tuple[str, str]] = []

    def backup(home: Path, current: str, target: str) -> Path:
        backups.append((current, target))
        if len(backups) == 1:
            raise OSError("disk full")
        return home / "updates" / "backups" / "memory.zip"

    monkeypatch.setattr(update, "backup_memory", backup)
    first = update.apply(machine.home, now=T)
    assert first["status"] == "deferred" and "backed up" in first["message"]
    assert machine.installs == []  # no backup, no install
    assert update.apply(machine.home, now=T + HOUR + 1)["status"] == "updated"
    assert backups == [("0.3.15", "0.3.16")] * 2
    assert update.history(machine.home)[-2]["backup"].endswith("memory.zip")


def test_no_release_goes_back_to_a_version_that_cannot_read_the_memory(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    machine.look(now=T)
    update.apply(machine.home, auto=True, now=T)
    monkeypatch.setattr(update, "DATA_FORMAT", update.DATA_FORMAT + 1)  # 0.3.16 stores anew
    result = update.rollback(machine.home)
    assert result["status"] == "failed" and "backups" in result["message"]
    machine.index[1]["yanked"] = True  # 0.3.16 pulled: installs would move back to 0.3.15
    machine.look(now=T + update.CHECK_EVERY + 1)
    moved = update.apply(machine.home, auto=True, now=T + update.CHECK_EVERY + 1)
    assert moved["status"] == "available" and "cannot read" in moved["message"]
    assert machine.version == "0.3.16"


def test_an_update_cut_short_is_finished_or_undone(machine: Machine) -> None:
    machine.look(now=T)
    journal = update._journal(machine.home)
    journal.parent.mkdir(parents=True)
    entry = {"from": "0.3.15", "to": "0.3.16", "env": update.env_key(), "pid": 0}
    journal.write_text(json.dumps(entry), encoding="utf-8")  # the machine went off
    machine.version = "0.3.16"  # it had finished installing
    update.touch_activity(machine.home)
    assert update.apply(machine.home, auto=True)["status"] == "waiting"  # in use: not yet
    assert journal.exists() and machine.restarts == 0
    idle = time.time() + 11 * 60
    assert update.apply(machine.home, auto=True, now=idle)["recovered"] == "0.3.16"
    assert not journal.exists() and machine.installs == [] and machine.restarts == 1
    journal.write_text(json.dumps(entry), encoding="utf-8")
    machine.version = ""  # half installed
    (machine.home / "updates" / "wheels").mkdir(parents=True, exist_ok=True)
    assert update.recover(machine.home) == {"recovered": "0.3.15"}
    assert machine.installs == [("0.3.15", True)] and not journal.exists()


def test_rollback_goes_back_and_holds_the_release(machine: Machine,
                                                  capsys: pytest.CaptureFixture[str]) -> None:
    assert update.command(["rollback"], machine.home) == 0  # nothing kept yet
    assert "No earlier version" in capsys.readouterr().out
    machine.look(now=T)
    update.apply(machine.home, auto=True, now=T)
    assert update.command(["rollback"], machine.home) == 0
    assert "Back on NeoCore 0.3.15" in capsys.readouterr().out
    assert machine.version == "0.3.15" and machine.installs[-1] == ("0.3.15", True)
    assert _state(machine.home)["skip"] == ["0.3.16"]
    assert machine.look(now=T + update.CHECK_EVERY + 1)["status"] == "current"


# -- the pieces -----------------------------------------------------------------------------------


def _done(code: int = 0, out: str = "", err: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, out, err)


def test_the_environment_s_own_installer_is_used(tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    _keep_test_wheel(tmp_path, "0.3.16")
    pip = {"ok": True, "install": 0}

    def run(command: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command[-1] == "--version":
            return _done(0 if pip["ok"] else 1)
        return _done(pip["install"], err="ERROR: No matching distribution\n")

    monkeypatch.setattr(update, "_has", lambda name: True)
    assert update.install(tmp_path, "0.3.16", offline_first=True, run=run) is None
    command = calls[1]
    assert command[1:4] == ["-m", "pip", "install"] and "--no-index" in command
    assert command[-1] == "neocore-memory[embed]==0.3.16"
    assert command[command.index("--find-links") + 1] == str(tmp_path / "updates" / "wheels")
    pip["install"], calls[:] = 1, []
    error = update.install(tmp_path, "0.3.16", offline_first=True, run=run)
    assert error == "the installer failed: ERROR: No matching distribution" and len(calls) == 3
    pip.update(ok=False, install=0)
    monkeypatch.setattr(update.shutil, "which", lambda name: "/usr/bin/uv")
    calls.clear()
    assert update.install(tmp_path, "0.3.16", run=run) is None
    assert calls[1][:3] == ["/usr/bin/uv", "pip", "install"] and "--python" in calls[1]
    monkeypatch.setattr(update.shutil, "which", lambda name: None)
    assert update.install(tmp_path, "0.3.16", run=run) == "neither pip nor uv is available"
    monkeypatch.setattr(update, "_has", lambda name: name != "onnxruntime")
    assert update._spec("0.3.16") == "neocore-memory==0.3.16"  # extras only when installed


def test_a_new_version_must_load_and_its_mcp_server_answer_as_itself() -> None:
    def run(command: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if "-c" in command:
            return _done(out="0.3.16 0.3.16\n")
        assert kw["env"]["NEOCORE_NO_UPDATE"] == "1" and kw["env"]["NEOCORE_UPDATE_PROBE"] == "1"
        sent = [json.loads(line) for line in kw["input"].splitlines()]
        assert [m["method"] for m in sent] == ["initialize", "notifications/initialized",
                                               "tools/list"]  # no tool is ever called
        return _done(out="\n".join(json.dumps(m) for m in (
            {"jsonrpc": "2.0", "id": 1, "result": {"serverInfo": {"version": "0.3.16"}}},
            {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"},
            {"jsonrpc": "2.0", "id": 2, "result": {"tools": [{"name": "neocore_search"}]}})))

    assert update.verify("0.3.16", run) is None
    assert "instead of 0.3.17" in str(update.verify("0.3.17", run))
    assert update.verify("0.3.16", lambda *a, **k: _done(1)) == "the new code does not load"
    assert "answers as 0.3.16" in str(update.mcp_probe("0.3.17", run))


UNIT_FILE = "[Service]\nExecStart=/opt/nc/bin/neocore server serve --port 8793\n"


def test_the_memory_server_is_restarted_and_must_answer_again(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "SETTLE_SECONDS", 0)
    unit_file = {"text": UNIT_FILE}
    monkeypatch.setattr(update, "_unit", lambda python: unit_file["text"])
    unit = {"before": 0, "after": "active"}
    calls: list[str] = []
    probed: list[int] = []

    def run(command: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command[2])
        if command[2] == "is-active":
            return _done(unit["before"]) if "--quiet" in command else _done(out=unit["after"])
        return _done()

    def probe(port: int) -> str | None:
        probed.append(port)
        return None

    assert update.restart_services(run, probe) is None
    assert calls == ["is-active", "restart", "is-active"] and probed == [8793]
    # systemd says "active" the moment a simple unit starts: the server itself must answer.
    silent = "the memory server did not answer on port 8793 after a restart"
    assert update.restart_services(run, lambda port: silent) == silent
    unit_file["text"] = "[Service]\nExecStart=/opt/nc/bin/neocore server serve\n"
    probed.clear()
    assert update.restart_services(run, probe) is None and probed == [8793]  # serve's default
    unit["after"] = "failed"
    assert update.restart_services(run, probe) == "the memory server is failed after a restart"
    unit["before"], calls[:] = 3, []
    assert update.restart_services(run, probe) is None and calls == ["is-active"]  # stopped
    unit_file["text"] = None  # type: ignore[assignment]
    calls.clear()
    assert update.restart_services(run, probe) is None and calls == []  # not this environment's


def test_the_memory_server_unit_is_found_by_its_python(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    folder = tmp_path / ".config" / "systemd" / "user"
    folder.mkdir(parents=True)
    (folder / f"{update.UNIT}.service").write_text(UNIT_FILE, encoding="utf-8")
    assert REAL_UNIT("/opt/nc/bin/python") == UNIT_FILE
    assert REAL_MEMSERVER("/opt/nc/bin/python") and not REAL_MEMSERVER("/usr/bin/python3")


def test_the_health_check_waits_for_an_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    class Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - the standard library's name
            self.send_response(200 if self.path == "/v1/health" else 404)
            self.end_headers()

        def log_message(self, *args: Any) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Health)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        assert update.healthy(port, wait=5) is None
    finally:
        server.shutdown()
        server.server_close()
    monkeypatch.setattr(update.time, "sleep", lambda seconds: None)
    assert "did not answer on port" in str(update.healthy(port, wait=0))


def test_the_warm_daemon_is_asked_to_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                          ) -> None:
    server = socket.create_server(("127.0.0.1", 0))
    heard: list[dict[str, Any]] = []

    def answer() -> None:
        connection, _ = server.accept()
        with connection:
            heard.append(json.loads(connection.makefile("r", encoding="utf-8").readline()))
            connection.sendall(b'{"state": "ok"}\n')

    thread = threading.Thread(target=answer)
    thread.start()
    daemon = {"pid": 4242, "port": server.getsockname()[1], "token": "t", "stop": True}
    (tmp_path / "daemon.json").write_text(json.dumps(daemon), encoding="utf-8")
    alive = iter([True])
    monkeypatch.setattr(dev_memory, "_alive", lambda pid: next(alive, False))
    try:
        assert update.stop_daemon(tmp_path)
    finally:
        thread.join(5)
        server.close()
    assert heard == [{"token": "t", "action": "stop"}]
    monkeypatch.setattr(dev_memory, "_alive", lambda pid: True)
    old = socket.create_server(("127.0.0.1", 0))
    try:
        (tmp_path / "daemon.json").write_text(json.dumps(
            {**daemon, "port": old.getsockname()[1], "stop": False}), encoding="utf-8")
        assert update.stop_daemon(tmp_path) is False  # a daemon before 0.3.16 stops by itself
    finally:
        old.close()
    # Nothing listens on its port: its id belongs to another process now (after a restart).
    assert update.stop_daemon(tmp_path) is True


def test_a_daemon_that_does_not_stop_in_time_is_reported(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = socket.create_server(("127.0.0.1", 0))

    def answer() -> None:
        connection, _ = server.accept()
        with connection:
            connection.makefile("r", encoding="utf-8").readline()
            connection.sendall(b'{"state": "busy"}\n')

    thread = threading.Thread(target=answer)
    thread.start()
    (tmp_path / "daemon.json").write_text(json.dumps(
        {"pid": 4242, "port": server.getsockname()[1], "token": "t", "stop": True}),
        encoding="utf-8")
    monkeypatch.setattr(dev_memory, "_alive", lambda pid: True)
    monkeypatch.setattr(update, "STOP_WAIT", 0.3)
    try:
        assert update.stop_daemon(tmp_path) is False
    finally:
        thread.join(5)
        server.close()


def test_the_background_run_has_no_window_and_no_api_keys(monkeypatch: pytest.MonkeyPatch
                                                          ) -> None:
    started: dict[str, Any] = {}
    monkeypatch.setattr(subprocess, "Popen", lambda args, **kw: started.update(args=args, **kw))
    monkeypatch.setenv("OPENAI_API_KEY", "not-for-the-updater")
    monkeypatch.setenv("PIP_INDEX_URL", "https://mirror.example/simple")
    REAL_SPAWN()
    assert started["args"][1:] == ["-m", "neocore", "update", "apply", "--auto"]
    assert "OPENAI_API_KEY" not in started["env"]
    assert started["env"]["PIP_INDEX_URL"] == "https://mirror.example/simple"
    assert started["stdin"] is subprocess.DEVNULL


# -- the command ----------------------------------------------------------------------------------


def test_the_command_settings(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                              monkeypatch: pytest.MonkeyPatch) -> None:
    Machine(monkeypatch, tmp_path)
    for argv, mode in ((["notify"], "notify"), (["auto", "on"], "auto"),
                       (["auto", "off"], "notify"), (["off"], "off"), (["on"], "auto")):
        assert update.command(argv, tmp_path) == 0 and _state(tmp_path)["mode"] == mode
    assert update.command(["pin", "0.3.14"], tmp_path) == 0 and _state(tmp_path)["pin"] == "0.3.14"
    assert update.command(["pin", "latest"], tmp_path) == 2
    assert update.command(["unpin"], tmp_path) == 0 and "pin" not in _state(tmp_path)
    assert update.command(["idle", "0"], tmp_path) == 0
    assert update.idle_minutes(_state(tmp_path)) == 0
    monkeypatch.setenv("NEOCORE_UPDATE_IDLE_MINUTES", "45")
    assert update.idle_minutes(_state(tmp_path)) == 45
    assert update.command(["-h"], tmp_path) == 0 and "rollback" in capsys.readouterr().out
    assert update.command(["sideways"], tmp_path) == 2


def test_status_says_what_is_kept_and_what_happened(machine: Machine,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    machine.look(now=T)
    update.apply(machine.home, auto=True, now=T)
    capsys.readouterr()
    assert update.command(["status", "--json"], machine.home) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["installed"] == "0.3.16" and info["rollback_to"] == "0.3.15"
    assert info["mode"] == "auto" and info["environment"] == "venv" and not info["in_progress"]
    assert [row["event"] for row in info["recent"]] == ["installing", "updated"]
    assert update.command(["status"], machine.home) == 0
    assert "Rollback to: 0.3.15" in capsys.readouterr().out


def test_update_now_installs_the_newest_release(machine: Machine,
                                                capsys: pytest.CaptureFixture[str]) -> None:
    update.touch_activity(machine.home)  # the user's own command does not wait for idle
    assert update.command([], machine.home) == 0
    assert "updated to 0.3.16" in capsys.readouterr().out
    assert update.take_notice(machine.home) == ""  # said there; not again at the next prompt
    assert update.command(["check"], machine.home) == 0
    assert "0.3.16 is the latest" in capsys.readouterr().out


def test_notices_are_per_environment(tmp_path: Path) -> None:
    update._write(tmp_path, {"notices": {"elsewhere": "for another Python"},
                             "notice": "from 0.3.15"})
    assert update.take_notice(tmp_path) == ""
    assert _state(tmp_path)["notice"] == "from 0.3.15"  # belongs to the legacy environment
    assert update.take_notice(tmp_path) == ""
    assert _state(tmp_path)["notices"] == {"elsewhere": "for another Python"}


# -- the assistant's side -------------------------------------------------------------------------


def test_a_sync_reports_only_what_matters(monkeypatch: pytest.MonkeyPatch) -> None:
    for status, shown in (("current", False), ("off", False), ("waiting", True),
                          ("applying", True)):
        monkeypatch.setattr(update, "check", lambda home, status=status: {"status": status})
        assert bool(dev_memory._maybe_update()) is shown


def test_no_daemon_starts_on_code_being_replaced(tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dev_memory, "HOME", tmp_path)
    monkeypatch.setattr(update, "installing", lambda home: True)

    def claim(lock: Path | None = None, **kw: Any) -> bool:
        raise AssertionError("a daemon started during an update")

    monkeypatch.setattr(dev_memory, "_claim_daemon", claim)
    dev_memory.serve()


NEW_RELEASE = r"""
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        print(json.dumps({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}),
              flush=True)
        continue
    if msg["method"] == "initialize":
        result = {"capabilities": {"tools": {"listChanged": True}}}
    elif msg["method"] == "tools/list":
        result = {"tools": [{"name": "neocore_newer"}]}
    else:
        result = {"content": [{"type": "text", "text": "from the new release"}]}
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
"""
INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "x"}}
READY = {"jsonrpc": "2.0", "method": "notifications/initialized"}
LIST = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
CALL = {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "neocore_newer", "arguments": {}}}
CHANGED = "notifications/tools/list_changed"


def _chat(monkeypatch: pytest.MonkeyPatch, home: Path, messages: list[dict[str, Any]],
          versions: list[str], child: str = NEW_RELEASE) -> list[dict[str, Any]]:
    """One chat's MCP server; ``versions``: what is installed at start, then from then on."""
    found = iter(versions)
    last = [versions[-1]]

    def installed_version() -> str:
        last[0] = next(found, last[0])
        return last[0]

    monkeypatch.setattr(dev_memory, "HOME", home)
    monkeypatch.setenv("NEOCORE_UPDATE_PROBE", "1")  # no background sync in a test
    monkeypatch.setattr(update, "installed_version", installed_version)
    monkeypatch.setattr(dev_memory._Relay, "command",
                        staticmethod(lambda: [sys.executable, "-c", child]))
    monkeypatch.setattr("sys.stdin", io.StringIO("".join(json.dumps(m) + "\n" for m in messages)))
    output = io.StringIO()
    monkeypatch.setattr("sys.stdout", output)
    dev_memory.mcp_server()
    return [json.loads(line) for line in output.getvalue().splitlines()]


def test_an_open_chat_moves_to_a_new_release(tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    out = _chat(monkeypatch, tmp_path, [INIT, READY, LIST, CALL], ["0.3.15", "0.3.16"])
    replies = {m["id"]: m for m in out if "id" in m}
    assert replies[1]["result"]["capabilities"]["tools"] == {"listChanged": True}
    assert replies[2]["result"] == {"tools": [{"name": "neocore_newer"}]}
    assert replies[3]["result"]["content"][0]["text"] == "from the new release"
    assert "neocore-upgrade" not in replies  # the relay's own handshake stays private
    assert out[1] == {"jsonrpc": "2.0", "method": CHANGED}  # the host is told at once
    assert (tmp_path / update.ACTIVITY).exists()  # a tool call marks the assistant in use


def test_a_chat_waits_for_an_install_to_finish(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "installing", lambda home: True)
    out = _chat(monkeypatch, tmp_path, [INIT, LIST], ["0.3.15", "0.3.16"], child="raise SystemExit")
    replies = {m["id"]: m for m in out if "id" in m}
    assert "neocore_search" in {t["name"] for t in replies[2]["result"]["tools"]}


def test_a_new_release_that_will_not_start_is_answered_here(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[int] = []
    real = subprocess.Popen

    def popen(*args: Any, **kw: Any) -> Any:
        started.append(1)
        return real(*args, **kw)

    monkeypatch.setattr(dev_memory.subprocess, "Popen", popen)
    out = _chat(monkeypatch, tmp_path, [INIT, LIST, {**LIST, "id": 4}], ["0.3.15", "0.3.16"],
                child="import sys; sys.exit(3)")
    replies = {m["id"]: m for m in out if "id" in m}
    for ident in (2, 4):
        assert "neocore_search" in {t["name"] for t in replies[ident]["result"]["tools"]}
    assert started == [1]  # one failed start, then this process answers without retrying


def test_a_chat_on_a_memory_server_moves_too(tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    from neocore.shared import client

    class Remote:
        upload = False

    monkeypatch.setattr(client, "load", lambda home: Remote())
    monkeypatch.setattr(client, "mcp", lambda remote, home, request: pytest.fail("answered here"))
    out = _chat(monkeypatch, tmp_path, [INIT, CALL], ["0.3.15", "0.3.16"])
    replies = {m["id"]: m for m in out if "id" in m}
    assert replies[3]["result"]["content"][0]["text"] == "from the new release"


SILENT_RELEASE = r"""
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("method") == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {}}), flush=True)
"""


def test_a_new_release_that_stops_answering_is_answered_here(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dev_memory, "RELAY_WAIT", 1.0)
    out = _chat(monkeypatch, tmp_path, [INIT, LIST], ["0.3.15", "0.3.16"], child=SILENT_RELEASE)
    replies = {m["id"]: m for m in out if "id" in m}
    assert "neocore_search" in {t["name"] for t in replies[2]["result"]["tools"]}


# -- a reply in progress --------------------------------------------------------------------------


def _idle(home: Path, minutes: float = 60) -> float:
    """The assistant was last used ``minutes`` ago; returns now."""
    now = time.time()
    update.touch_activity(home)
    os.utime(home / update.ACTIVITY, (now - minutes * 60, now - minutes * 60))
    return now


def test_a_reply_in_progress_holds_an_update_however_long_it_runs(machine: Machine) -> None:
    now = _idle(machine.home)
    update.turn_started(machine.home, "chat-1")
    later = now + 45 * 60  # 45 minutes of edits and commands, without one memory call
    result = machine.look(now=later)
    assert result["status"] == "waiting" and "reply is in progress" in result["reason"]
    assert machine.spawned == 0
    assert update.apply(machine.home, auto=True, now=later)["status"] == "waiting"
    assert machine.installs == []
    update.turn_ended(machine.home, "chat-1")
    assert machine.look(now=later)["status"] == "applying"
    assert update.apply(machine.home, auto=True, now=later)["status"] == "updated"


def test_a_reply_that_never_ended_stops_holding_updates(tmp_path: Path) -> None:
    update.turn_started(tmp_path, "interrupted")
    now = time.time()
    assert update.open_turns(tmp_path, now) == 1
    assert update.open_turns(tmp_path, now + update.TURN_SECONDS + 1) == 0  # its Stop never came
    assert list((tmp_path / update.FOLDER / update.TURNS).iterdir()) == []
    update.turn_started(tmp_path, "a")
    update.turn_started(tmp_path, "b")
    update.turn_ended(tmp_path, "a")
    assert "in progress in 1 chat;" in update.busy(tmp_path, {}, time.time())


def test_the_hooks_mark_a_reply_from_its_prompt_to_its_end(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from neocore.assistant import hosts

    monkeypatch.setattr(dev_memory, "HOME", tmp_path)
    monkeypatch.setattr(dev_memory, "_ask_daemon", lambda *a, **k: None)
    monkeypatch.setattr(dev_memory, "recall_for_prompt", lambda *a, **k: None)
    monkeypatch.setattr("sys.stdout", io.StringIO())
    # Each hook is a process of its own, started when the host fires its event.
    monkeypatch.setattr(update, "process_started", time.time)
    later = time.time() + 30 * 60

    def send(event: dict[str, Any]) -> None:
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))

    send({"prompt": "refactor the parser", "session_id": "chat-1"})
    dev_memory.claude_prompt_hook()
    assert update.open_turns(tmp_path, later) == 1
    assert "reply is in progress" in update.busy(tmp_path, {}, later)
    send({"session_id": "chat-1", "hook_event_name": "Stop"})
    dev_memory.claude_stop_hook()
    assert update.open_turns(tmp_path, later) == 0 and update.busy(tmp_path, {}, later) == ""
    send({"session_id": "g1", "prompt": "which port?", "cwd": str(tmp_path)})
    hosts.main(["gemini-cli", "prompt"])
    assert update.open_turns(tmp_path, later) == 1
    send({"session_id": "g1", "prompt": "which port?", "prompt_response": "8793."})
    hosts.main(["gemini-cli", "reply"])
    assert update.open_turns(tmp_path, later) == 0


ROOT = Path(__file__).resolve().parents[1]


def _hermes_plugin(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[Any]]:
    """The Hermes plugin, loaded beside a stand-in for Hermes's own ``agent.memory_provider``."""
    started: list[Any] = []

    class Thread:
        def __init__(self, target: Any) -> None:
            self.target = target

        def start(self) -> None:
            started.append(self.target)

    provider = types.ModuleType("agent.memory_provider")
    provider.MemoryProvider = type("MemoryProvider", (), {})  # type: ignore[attr-defined]
    provider.RecallStatus = dict  # type: ignore[attr-defined]
    provider.is_trivial_prompt = lambda query: False  # type: ignore[attr-defined]
    provider.spawn_context_thread = (  # type: ignore[attr-defined]
        lambda target, name="": Thread(target))
    monkeypatch.setitem(sys.modules, "agent", types.ModuleType("agent"))
    monkeypatch.setitem(sys.modules, "agent.memory_provider", provider)
    spec = importlib.util.spec_from_file_location(
        "neocore_hermes_plugin_under_test", ROOT / "integrations" / "hermes" / "__init__.py")
    assert spec is not None and spec.loader is not None
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    return plugin, started


def test_hermes_marks_its_turns_and_never_asks_an_older_updater(
        monkeypatch: pytest.MonkeyPatch) -> None:
    plugin, started = _hermes_plugin(monkeypatch)
    home = plugin.sift_home()
    plugin.turn("s1", started=True)
    assert update.open_turns(home) == 1
    plugin.turn("s1", started=False)
    assert update.open_turns(home) == 0
    plugin.look_for_update()
    assert len(started) == 1  # the day's look, in the background (not run here)
    # neocore-memory 0.3.12-0.3.15: its check installs a newer release into the Python that
    # calls it, which in Hermes is Hermes's own.
    monkeypatch.delattr(update, "turn_started")
    plugin._UPDATE_LOOKED.clear()
    started.clear()
    plugin.look_for_update()
    assert started == []
    monkeypatch.setattr(update, "touch_activity", lambda home: pytest.fail("old updater asked"))
    monkeypatch.setattr(update, "turn_ended", lambda *a, **k: pytest.fail("old updater asked"))
    plugin._USED[0] = float("-inf")
    plugin.in_use()
    plugin.turn("s2", started=False)


def test_the_hermes_plugin_floor_requires_safe_updates_after_first_publication() -> None:
    import re

    from neocore import __version__

    text = (ROOT / "integrations" / "hermes" / "pyproject.toml").read_text(encoding="utf-8")
    found = re.search(r'"neocore-memory(?:\[[^\]]*\])?>=([0-9.]+)', text)
    assert found is not None
    floor = update.parse(found.group(1))
    # The first safe release must exist on PyPI before the plugin can depend on it. The
    # 0.4.0 preparation alone retains the published floor; its post-publication follow-up
    # raises it and the Hermes lock together. The runtime rejects unsafe updater modules.
    if __version__ == "0.4.0" and floor == update.parse("0.3.15"):
        return
    assert floor >= update.parse(update.SAFE_FROM)


# -- bounded tries --------------------------------------------------------------------------------


def _another_process(home: Path) -> None:
    """The journal as the next run finds it: written by a process that has ended."""
    journal = update._journal(home)
    if journal.exists():
        entry = json.loads(journal.read_text(encoding="utf-8"))
        journal.write_text(json.dumps({**entry, "pid": 0}), encoding="utf-8")


def test_an_update_that_leaves_things_broken_is_tried_at_most_three_times(
        machine: Machine) -> None:
    machine.broken_restart.update({"0.3.15", "0.3.16"})
    machine.look(now=T)
    result: dict[str, Any] = {}
    for at in (T, T + 60, T + HOUR + 1, T + 2 * HOUR + 2, T + 9 * HOUR, T + 30 * HOUR):
        result = update.apply(machine.home, auto=True, now=at)
        _another_process(machine.home)
    # Neither version's memory server comes back: putting 0.3.15 back is what keeps failing,
    # three times, then only `neocore update` tries again.
    assert result["status"] == "broken" and "neocore update" in result["message"]
    assert update._attempt(_state(machine.home))["count"] == update.MAX_TRIES
    assert [v for v, offline in machine.installs if not offline] == ["0.3.16"]


def test_an_update_cut_short_that_cannot_be_undone_is_tried_at_most_three_times(
        machine: Machine) -> None:
    machine.look(now=T)
    journal = update._journal(machine.home)
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps({"from": "0.3.15", "to": "0.3.16", "env": update.env_key(),
                                   "pid": 0}), encoding="utf-8")
    machine.version = ""  # half installed
    machine.broken_install.add("0.3.15")
    results = [update.apply(machine.home, auto=True, now=at)
               for at in (T, T + 60, T + HOUR + 1, T + 2 * HOUR + 2, T + 9 * HOUR)]
    assert [r["status"] for r in results] == ["broken"] * 5
    assert machine.installs == [("0.3.15", True)] * 3
    assert "neocore update" in results[-1]["message"]
    machine.broken_install.clear()
    assert update.recover(machine.home) == {"recovered": "0.3.15"}  # the user's own command


def test_a_pinned_release_that_failed_is_not_tried_again_by_itself() -> None:
    state = {"releases": {"0.3.15": {}, "0.3.16": {}}, "pin": "0.3.16", "skip": ["0.3.16"]}
    assert update.choose(state, "0.3.15") is None
    assert update.choose(state, "0.3.15", skip=False) == "0.3.16"
    assert update.choose({"releases": {"0.3.15": {}}, "pin": "0.3.15"}, "0.3.15.0") is None


# -- memory formats -------------------------------------------------------------------------------


def _new_format(machine: Machine) -> None:
    machine.index = []
    machine.publish("0.3.15")
    machine.publish("0.3.16", data_format=update.DATA_FORMAT + 1)


def test_a_new_format_release_whose_server_fails_is_held_not_undone(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    _new_format(machine)
    machine.broken_restart.add("0.3.16")
    monkeypatch.setattr(update, "backup_memory",
                        lambda home, current, target: home / "updates" / "backups" / "memory.zip")
    machine.look(now=T)
    result = update.apply(machine.home, now=T)
    assert result["status"] == "broken" and result["current"] == "0.3.16"
    # The new server ran: the memory may already be in a form 0.3.15 cannot read.
    assert machine.installs == [("0.3.16", False)] and machine.version == "0.3.16"
    assert "memory.zip" in result["message"] and "neocore restore" in result["message"]
    assert update._journal(machine.home).exists()  # forward repair is still required
    assert update._attempt(_state(machine.home))["count"] == update.MAX_TRIES
    assert "neocore restore" in update.take_notice(machine.home)


def test_an_update_to_a_new_format_cut_short_is_finished_not_undone(machine: Machine) -> None:
    _new_format(machine)
    machine.look(now=T)
    journal = update._journal(machine.home)
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps({
        "from": "0.3.15", "to": "0.3.16", "env": update.env_key(), "pid": 0, "stage": "restart",
        "format_from": update.DATA_FORMAT, "format_to": update.DATA_FORMAT + 1}),
        encoding="utf-8")
    machine.version = ""  # the machine went off half way
    assert update.recover(machine.home) == {"recovered": "0.3.16"}
    assert machine.installs == [("0.3.16", True)] and machine.version == "0.3.16"
    assert _state(machine.home)["previous"][update.env_key()] == "0.3.15"
    assert not journal.exists()


def test_the_memory_format_a_wheel_declares(tmp_path: Path) -> None:
    def wheel(name: str, files: dict[str, str]) -> Path:
        path = tmp_path / name
        with zipfile.ZipFile(path, "w") as archive:
            for inner, text in files.items():
                archive.writestr(inner, text)
        return path

    assert update.data_format(wheel("a.whl", {"neocore/update.py": "DATA_FORMAT = 3\n"})) == 3
    assert update.data_format(wheel("b.whl", {"neocore/__init__.py": ""})) is None
    assert update.data_format(wheel("c.whl", {"neocore/update.py": "CHECK_EVERY = 1\n"})) == 1
    (tmp_path / "d.whl").write_bytes(b"not a wheel")
    assert update.data_format(tmp_path / "d.whl") is None
    assert update.data_format(tmp_path / "missing.whl") is None


def test_a_wheel_that_cannot_be_read_is_never_installed(machine: Machine) -> None:
    url = machine.index[1]["url"]
    machine.files[url] = b"not a wheel"
    machine.index[1]["hashes"]["sha256"] = hashlib.sha256(b"not a wheel").hexdigest()
    machine.look(now=T)
    result = update.apply(machine.home, auto=True, now=T)
    assert result["status"] == "deferred" and "could not be read" in result["message"]
    assert machine.installs == []


def test_going_by_hand_to_a_release_that_stores_memory_anew_backs_it_up_first(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    machine.publish("0.3.17", data_format=update.DATA_FORMAT + 1)
    machine.look(now=T)
    backups: list[tuple[str, str]] = []
    seen: dict[str, Any] = {}

    def backup(home: Path, current: str, target: str) -> Path:
        backups.append((current, target))
        if len(backups) == 1:
            raise OSError("disk full")
        return home / "updates" / "backups" / "memory.zip"

    def install(home: Path, version: str, **kw: Any) -> str | None:
        seen.update(journal=json.loads((update._journal(home)).read_text("utf-8")),
                    synced=(home / "sync.lock").exists())
        return machine.install(home, version, **kw)

    monkeypatch.setattr(update, "backup_memory", backup)
    monkeypatch.setattr(update, "install", install)
    failed = update.rollback(machine.home, "0.3.17")
    assert failed["status"] == "failed" and "backed up" in failed["message"]
    assert machine.installs == []  # no backup, no change
    result = update.rollback(machine.home, "0.3.17")
    assert result["status"] == "rolled-back" and machine.version == "0.3.17"
    assert backups == [("0.3.15", "0.3.17")] * 2
    assert seen["synced"]  # no sync runs meanwhile
    assert seen["journal"]["stage"] == "rollback" and seen["journal"]["to"] == "0.3.17"
    assert not (update._journal(machine.home)).exists()
    assert update.history(machine.home)[-1]["backup"].endswith("memory.zip")


# -- the run itself -------------------------------------------------------------------------------


def test_an_update_looks_again_for_idle_just_before_it_stops_anything(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    now = _idle(machine.home)
    machine.look(now=now)

    def download(url: str) -> bytes | None:  # a prompt is sent while the wheels download
        update.turn_started(machine.home, "chat-2")
        return machine.download(url)

    monkeypatch.setattr(update, "_download", download)
    result = update.apply(machine.home, auto=True, now=now)
    assert result["status"] == "waiting" and "in progress" in result["reason"]
    assert machine.installs == [] and "attempt" not in _state(machine.home)  # not a failed try
    assert _events(machine.home)[-1] == "postponed"
    assert not (update._journal(machine.home)).exists()


def test_automatic_format_change_takes_no_backup(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    _new_format(machine)
    now = _idle(machine.home)
    machine.look(now=now)
    out = machine.home / "updates" / "backups" / "memory.zip"

    def backup(home: Path, current: str, target: str) -> Path:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"zip")
        update.touch_activity(home)  # someone types meanwhile
        return out

    monkeypatch.setattr(update, "backup_memory", backup)
    result = update.apply(machine.home, auto=True, now=now)
    assert result["status"] == "available" and "format" in result["message"]
    assert machine.installs == [] and not out.exists()


def test_a_daemon_that_will_not_stop_postpones_without_a_failed_try(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "stop_daemon", lambda home: False)
    machine.look(now=T)
    result = update.apply(machine.home, auto=True, now=T)
    assert result["status"] == "waiting" and "did not stop" in result["reason"]
    assert machine.installs == [] and update._attempt(_state(machine.home)) == {}
    assert not (update._journal(machine.home)).exists()


def test_a_journal_or_lock_left_long_ago_holds_nothing_up(machine: Machine) -> None:
    journal = update._journal(machine.home)
    journal.parent.mkdir(parents=True)
    journal.write_text(json.dumps({"from": "0.3.15", "to": "0.3.16", "env": update.env_key(),
                                   "pid": os.getpid()}), encoding="utf-8")
    assert update.installing(machine.home)  # a live process wrote it just now
    old = time.time() - update.STALE_SECONDS - 60
    os.utime(journal, (old, old))
    assert not update.installing(machine.home)  # by now its id may be another process's
    journal.unlink()
    lock = machine.home / "updates" / "apply.lock"
    lock.write_text(str(os.getpid()), encoding="utf-8")
    machine.look(now=T)
    assert update.apply(machine.home, auto=True, now=T)["status"] == "busy"
    os.utime(lock, (old, old))
    assert update.apply(machine.home, auto=True, now=T)["status"] == "updated"


def test_a_lock_being_written_counts_as_held(tmp_path: Path) -> None:
    lock = tmp_path / "apply.lock"
    lock.write_text("", encoding="utf-8")
    assert not dev_memory._claim_daemon(lock)  # its holder writes its id next
    old = time.time() - 60
    os.utime(lock, (old, old))
    assert dev_memory._claim_daemon(lock) and lock.read_text(encoding="utf-8") == str(os.getpid())


def test_an_assistant_never_seen_counts_as_just_used(tmp_path: Path) -> None:
    assert update.idle_seconds(tmp_path) == 0.0 and (tmp_path / update.ACTIVITY).exists()
    assert "in use 0 min ago" in update.busy(tmp_path, {}, time.time())


def test_a_check_dated_in_the_future_is_due_now(machine: Machine) -> None:
    update._write(machine.home, {"safe_checked_at": T + 30 * update.CHECK_EVERY})
    looks: list[int] = []

    def fetch() -> dict[str, Any]:
        looks.append(1)
        return machine.read()

    update.check(machine.home, fetch=fetch, spawn=machine.spawn, now=T)
    assert looks == [1] and _state(machine.home)["safe_checked_at"] == T


def test_a_settings_file_being_read_elsewhere_is_written_on_a_later_try(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = os.replace
    refusals = [True, True]

    def replace(src: Any, dst: Any) -> None:
        if refusals and refusals.pop():
            raise PermissionError("being read by another process")
        real(src, dst)

    monkeypatch.setattr(update.os, "replace", replace)
    monkeypatch.setattr(update.time, "sleep", lambda seconds: None)
    update._write(tmp_path, {"mode": "notify"})
    saved = _state(tmp_path)
    assert saved["mode"] == "notify" and saved["mirror_fingerprint"]
    refusals[:] = [True] * update.WRITE_TRIES
    with pytest.raises(PermissionError):
        update._write(tmp_path, {"mode": "off"})
    assert _state(tmp_path) == saved
    assert list(tmp_path.glob("*.tmp")) == []


def test_a_rollback_cut_short_still_holds_back_what_was_left(machine: Machine) -> None:
    machine.look(now=T)
    update.apply(machine.home, auto=True, now=T)
    journal = update._journal(machine.home)
    journal.write_text(json.dumps({"from": "0.3.16", "to": "0.3.15", "env": update.env_key(),
                                   "pid": 0, "stage": "rollback"}), encoding="utf-8")
    machine.version = "0.3.15"  # the machine went off after the old version was back
    assert update.recover(machine.home) == {"recovered": "0.3.15"}
    assert _state(machine.home)["skip"] == ["0.3.16"] and not journal.exists()
    assert machine.look(now=T + update.CHECK_EVERY + 1)["status"] == "current"


# -- copies from before 0.4.0 sharing the memory folder ------------------------------------------


def _old_copy_installs(home: Path, current: str, newest: str, now: float) -> list[str]:
    """What the daily check of a 0.3.15 copy sharing ``home`` installs by itself."""
    spec = importlib.util.spec_from_file_location(
        "legacy_update_0_3_15", Path(__file__).with_name("legacy_update_0_3_15.py"))
    assert spec is not None and spec.loader is not None
    old: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old.managed = lambda: None  # installed from PyPI into an environment of its own
    old.installed = lambda: current
    put: list[str] = []
    old.check(home, fetch=lambda: newest, now=now,
              put=lambda version, previous: (put.append(version), (True, "ok"))[1])
    return put


def test_older_copies_sharing_the_folder_keep_what_was_chosen_here(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    machine = Machine(monkeypatch, tmp_path, version="0.4.0")
    machine.publish("0.3.15")
    machine.publish("0.4.0")
    day = iter(range(1, 100))

    def old_copy(current: str = "0.3.15") -> list[str]:
        return _old_copy_installs(tmp_path, current, "0.4.0", T + next(day) * 25 * HOUR)

    assert old_copy() == ["0.4.0"]  # its default: at once, no idle gate
    for word in ("notify", "off"):
        update.command([word], tmp_path)
        assert old_copy() == [] and _state(tmp_path)["mode"] == word
    update.command(["on"], tmp_path)
    assert old_copy() == [] and "auto" not in _state(tmp_path)

    # A pin to an older release: once there, its own updater must not undo it every day.
    machine.look(now=T)
    update.command(["pin", "0.3.15"], tmp_path)
    assert "before safe updates" in capsys.readouterr().out
    update.command(["auto"], tmp_path)  # a legacy edit conservatively disabled automatic apply
    assert update.apply(tmp_path, auto=True, now=_idle(tmp_path))["current"] == "0.3.15"
    assert old_copy(machine.version) == []
    update.command(["unpin"], tmp_path)

    # Going back to an older release: the release left is not installed by itself again.
    machine.version = "0.4.0"
    result = update.rollback(tmp_path, "0.3.15")
    assert result["status"] == "rolled-back" and "does not update itself" in result["message"]
    assert old_copy(machine.version) == [] and _state(tmp_path)["failed"] == "0.4.0"
    machine.version = "0.4.0"  # installed again by hand: this environment's updater is back
    machine.look(now=T + 1)
    assert "old_copies" not in _state(tmp_path) and "auto" not in _state(tmp_path)
    assert _state(tmp_path)["mode"] == "notify"  # the later legacy check is another external edit


# -- finishing an update cut short ---------------------------------------------------------------


def _cut_short(machine: Machine, stage: str = "install", **entry: Any) -> Path:
    journal = update._journal(machine.home)
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps({"from": "0.3.15", "to": "0.3.16", "env": update.env_key(),
                                   "pid": 0, "stage": stage, **entry}), encoding="utf-8")
    return journal


def test_finishing_an_update_cut_short_waits_for_a_reply_in_progress(machine: Machine) -> None:
    machine.look(now=T)
    journal = _cut_short(machine)
    machine.version = ""  # half installed
    update.turn_started(machine.home, "chat-in-progress")
    now = time.time()
    result = update.apply(machine.home, auto=True, now=now)
    assert result["status"] == "waiting" and "reply is in progress" in result["reason"]
    assert machine.installs == [] and journal.exists()
    assert machine.look(now=now)["status"] == "waiting" and machine.spawned == 0
    # `neocore update` does it at once, and counts as installing while it does.
    seen: list[bool] = []
    machine.on_install = lambda version: seen.append(update.installing(machine.home))
    assert update.recover(machine.home) == {"recovered": "0.3.15"}
    assert machine.installs == [("0.3.15", True)] and seen == [True] and not journal.exists()


def test_an_update_cut_short_after_its_install_restarts_the_memory_server(
        machine: Machine) -> None:
    machine.look(now=T)
    journal = _cut_short(machine, "check")
    machine.version = "0.3.16"  # installed; the run stopped before its restart step
    assert update.recover(machine.home) == {"recovered": "0.3.16"}
    assert machine.restarts == 1 and machine.installs == [] and not journal.exists()
    assert _state(machine.home)["previous"][update.env_key()] == "0.3.15"


def test_nothing_is_reinstalled_over_a_daemon_that_did_not_stop(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "stop_daemon", lambda home: False)
    assert "did not stop" in str(update.put_back(machine.home, "0.3.15"))
    machine.look(now=T)
    journal = _cut_short(machine)
    machine.version = ""
    result = update.recover(machine.home)
    assert "did not stop" in result["recovery_failed"] and machine.installs == []
    assert json.loads(journal.read_text(encoding="utf-8"))["pid"] == 0  # for a later run


def test_runs_that_cannot_finish_an_update_cut_short_are_not_started_again(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    machine.look(now=T)
    _cut_short(machine)
    machine.broken_install.update({"0.3.15", "0.3.16"})
    monkeypatch.setattr(update, "installed_version", lambda: "")  # its metadata is gone
    for at in (T, T + HOUR + 1, T + 2 * HOUR + 2):
        update.apply(machine.home, auto=True, now=at)
    assert update._attempt(_state(machine.home))["count"] == update.MAX_TRIES
    machine.publish("0.3.17")  # a newer release does not start them again
    machine.look(now=T + 30 * HOUR)
    for i in range(36):  # six hours of the warm daemon's checks
        update.check(machine.home, network=False, spawn=machine.spawn,
                     now=T + 30 * HOUR + 1 + i * update.SPAWN_GAP)
    assert machine.spawned == 0 and len(machine.installs) == 3
    assert "0.3.16 failed 3 times" in update.status(machine.home)["stopped"]


def test_runs_that_end_without_an_outcome_are_started_less_often_then_not(
        machine: Machine) -> None:
    machine.look(now=T)
    for minute in range(1, 6 * 60):  # every run started stops before it gets anywhere
        machine.look(now=T + minute * 60)
    assert machine.spawned == update.MAX_SPAWNS
    assert "ended without an outcome" in update.status(machine.home)["stopped"]
    assert update.apply(machine.home, now=T + 7 * HOUR)["status"] == "updated"  # by hand
    assert update._spawns(_state(machine.home)) == {} and update.status(machine.home)[
        "stopped"] == ""


def test_two_environments_on_one_memory_folder_each_count_their_own_tries(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    machine.version = "0.3.16"
    machine.publish("0.3.17")
    machine.broken_install.add("0.3.17")  # a dependency that will not build here
    machine.look(now=T)
    failed = 0
    for i in range(48):  # two days, each environment getting a chance every hour
        monkeypatch.setattr(update, "env_key", lambda i=i: ("pipx", "venv")[i % 2])
        failed += update.apply(machine.home, auto=True, now=T + i * HOUR / 2 + 1)["status"] \
            == "failed"
    assert failed == 2 * update.MAX_TRIES
    assert set(_state(machine.home)["attempt"]) == {"pipx", "venv"}


# -- memory formats, marks, settings ------------------------------------------------------------


@pytest.mark.parametrize(("text", "found"), [
    ("DATA_FORMAT = 2\n", 2),
    ("DATA_FORMAT: int = 2\n", 2),
    ("DATA_FORMAT = 2  # bumped\n", 2),
    ("DATA_FORMAT = (2)\n", 2),
    ("from neocore.store import FORMAT as DATA_FORMAT\n", None),
    ("from neocore.store import FORMAT\nDATA_FORMAT = FORMAT\n", None),
    ("DATA_FORMAT = 1\nDATA_FORMAT = 2\n", None),
    ("DATA_FORMAT = '2'\n", None),
    ("def f(:\n    DATA_FORMAT\n", None),
    ("VERSION = 2\n", 1),
])
def test_a_release_s_memory_format_is_read_or_refused(tmp_path: Path, text: str,
                                                      found: int | None) -> None:
    wheel = tmp_path / "neocore_memory-9.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("neocore/update.py", text)
    assert update.data_format(wheel) == found


def test_the_memory_format_is_read_from_this_release_s_own_updater(tmp_path: Path) -> None:
    wheel = tmp_path / "neocore_memory-9.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.write(update.__file__, "neocore/update.py")
    assert update.data_format(wheel) == update.DATA_FORMAT


def test_a_late_reply_hook_clears_only_its_own_reply(tmp_path: Path) -> None:
    sent = update.turn_started(tmp_path, "chat-1")
    stop_fired = sent + 1  # reply 1 ended; its hook process started ...
    update.turn_started(tmp_path, "chat-1", at=sent + 2)  # ... then the queued prompt 2 was sent
    update.turn_ended(tmp_path, "chat-1", stop_fired)  # reply 1's hook finishes last
    assert update.open_turns(tmp_path, sent + 11 * 60) == 1  # reply 2 is still working
    update.turn_ended(tmp_path, "chat-1", sent + 3)
    assert update.open_turns(tmp_path, sent + 11 * 60) == 0


def test_a_long_reply_holds_updates_for_up_to_a_day(tmp_path: Path) -> None:
    sent = update.turn_started(tmp_path, "long-agent-run")
    assert update.open_turns(tmp_path, sent + 6 * HOUR + 60) == 1
    assert update.open_turns(tmp_path, sent + update.TURN_SECONDS + 1) == 0


def test_a_hook_knows_when_its_process_started() -> None:
    started = update.process_started()
    assert started <= update._IMPORTED <= time.time()
    assert update._IMPORTED - started < 24 * HOUR


def test_update_now_during_a_memory_sync_says_why_nothing_was_installed(
        machine: Machine, capsys: pytest.CaptureFixture[str]) -> None:
    (machine.home / "sync.lock").write_text(str(os.getpid()), encoding="utf-8")
    assert update.command([], machine.home) == 1
    out = capsys.readouterr().out
    assert "not installed now" in out and "memory sync is running" in out
    assert "latest version" not in out and machine.installs == []


def test_only_the_newest_memory_backups_are_kept(tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    from neocore.assistant import export

    (tmp_path / "neocore.db").write_bytes(b"")
    monkeypatch.setattr(export, "backup", lambda home, out: out.write_bytes(b"zip"))
    folder = tmp_path / "updates" / "backups"
    folder.mkdir(parents=True)
    for i in range(5):
        old = folder / f"memory-0.4.{i}-before-0.5.0-2026.zip"
        old.write_bytes(b"zip")
        os.utime(old, (time.time() - 1000 + i, time.time() - 1000 + i))
    out = update.backup_memory(tmp_path, "0.4.5", "0.5.0")
    kept = sorted(path.name for path in folder.glob("*.zip"))
    assert out is not None and out.name in kept and len(kept) == update.KEEP_BACKUPS
    assert "memory-0.4.4-before-0.5.0-2026.zip" in kept


def test_settings_are_changed_one_writer_at_a_time(tmp_path: Path) -> None:
    lock = tmp_path / f"{update.STATE}.lock"
    lock.write_text("", encoding="utf-8")
    os.utime(lock, (time.time() - 60, time.time() - 60))  # left by a process that is gone
    with update._editing(tmp_path) as state:
        state["mode"] = "notify"
    assert _state(tmp_path)["mode"] == "notify" and not lock.exists()
    lock.write_text("", encoding="utf-8")  # another process is writing now
    threading.Timer(0.3, lock.unlink).start()
    started = time.monotonic()
    with update._editing(tmp_path) as state:
        state["mode"] = "off"
        assert lock.exists()  # taken over by this writer once the other let go
    assert time.monotonic() - started >= 0.25 and _state(tmp_path)["mode"] == "off"
    assert not lock.exists()


# -- round 4: shared legacy settings, uncounted waits and recovery -------------------------------


@pytest.mark.parametrize("choice", ["failed-check", "rollback", "pin"])
def test_legacy_copy_cannot_undo_safe_version_choices(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, choice: str) -> None:
    machine = Machine(monkeypatch, tmp_path, version="0.4.0")
    machine.publish("0.4.0")
    machine.publish("0.4.1")
    machine.look(now=T)
    if choice == "pin":
        update.command(["pin", "0.4.0"], tmp_path)
    else:
        if choice == "failed-check":
            machine.broken_check.add("0.4.1")
        update.apply(tmp_path, auto=True, now=_idle(tmp_path))
        if choice == "rollback":
            assert update.rollback(tmp_path)["status"] == "rolled-back"
    assert machine.version == "0.4.0"
    assert _old_copy_installs(tmp_path, "0.3.15", "0.4.1", T + 25 * HOUR) == []


def test_legacy_failed_key_is_highest_skipped_version(tmp_path: Path) -> None:
    update._write(tmp_path, {"skip": ["0.4.2", "0.4.10", "0.4.1"]})
    assert _state(tmp_path)["failed"] == "0.4.10"


def test_sync_wait_never_spawns_or_spends_attempts(machine: Machine) -> None:
    now = _idle(machine.home)
    machine.look(now=now)  # an apply was queued before the sync started
    before = update._spawns(_state(machine.home)).copy()
    assert before
    (machine.home / "sync.lock").write_text(str(os.getpid()), encoding="utf-8")
    assert update.apply(machine.home, auto=True, now=now)["status"] == "waiting"
    assert update._spawns(_state(machine.home)) == before
    machine.spawned = 0
    for minute in range(60):
        result = update.check(machine.home, network=False, spawn=machine.spawn,
                              now=now + HOUR + minute * 60)
        assert result["status"] == "waiting" and "sync" in result["reason"]
    assert machine.spawned == 0 and machine.installs == []
    assert update._attempt(_state(machine.home)) == {}
    (machine.home / "sync.lock").unlink()
    assert machine.look(now=now + 3 * HOUR)["status"] == "applying"


def test_legacy_daemon_postpones_without_failed_tries(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    # A live pre-0.4 daemon has no stop capability. No actual socket or process is started.
    (machine.home / "daemon.json").write_text(json.dumps(
        {"pid": os.getpid(), "port": 1, "token": "test-only"}), encoding="utf-8")
    monkeypatch.setattr(update, "stop_daemon", REAL_STOP_DAEMON)
    monkeypatch.setattr(socket, "create_connection", lambda *args, **kw:
                        types.SimpleNamespace(close=lambda: None))
    now = _idle(machine.home)
    machine.look(now=now)
    for hour in range(4):
        result = update.apply(machine.home, auto=True, now=now + hour * (HOUR + 1))
        assert result["status"] == "waiting" and "did not stop" in result["reason"]
    assert machine.installs == [] and update._attempt(_state(machine.home)) == {}
    assert update.status(machine.home)["stopped"] == ""
    assert "did not stop" in update.take_notice(machine.home)


def test_local_decision_waits_for_live_sync_without_spawning(machine: Machine) -> None:
    now = _idle(machine.home)
    machine.look(now=now)
    machine.spawned = 0
    (machine.home / "sync.lock").write_text(str(os.getpid()), encoding="utf-8")
    result = machine.look(now=now + HOUR)
    assert result["status"] == "waiting" and "sync" in result["reason"]
    assert machine.spawned == 0


@pytest.mark.parametrize(("holder", "age", "alive", "wait"), [
    ("", 0, False, True), ("712345", 0, True, True),
    ("712345", 0, False, False), ("712345", 1801, True, False),
])
def test_sync_gate_respects_live_empty_dead_and_expired_locks(
        machine: Machine, monkeypatch: pytest.MonkeyPatch, holder: str, age: int,
        alive: bool, wait: bool) -> None:
    now = _idle(machine.home)
    machine.look(now=now)
    lock = machine.home / "sync.lock"
    lock.write_text(holder, encoding="utf-8")
    stamp = time.time() - age
    os.utime(lock, (stamp, stamp))
    monkeypatch.setattr(dev_memory, "_alive", lambda pid: alive)
    result = machine.look(now=now + HOUR)
    assert result["status"] == ("waiting" if wait else "applying")
    assert lock.read_text(encoding="utf-8") == holder  # local decision never takes the lock


def test_legacy_daily_check_is_not_starved_by_safe_checks(machine: Machine) -> None:
    machine.version = "0.4.0"
    checks = 0
    for day in range(7):
        now = T + day * 25 * HOUR
        machine.look(now=now)
        assert _old_copy_installs(machine.home, "0.3.15", "0.4.1", now + HOUR) == []
        legacy = json.loads((machine.home / "update.json").read_text("utf-8"))
        checks += legacy["checked_at"] == now + HOUR
    assert checks == 7


def test_legacy_auto_off_survives_safe_writes(machine: Machine) -> None:
    update._write(machine.home, {"mode": "auto"})
    # The exact legacy command writes this without changing the newer mode key.
    spec = importlib.util.spec_from_file_location(
        "legacy_settings", Path(__file__).with_name("legacy_update_0_3_15.py"))
    assert spec and spec.loader
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    # The real command preserves the marker and can replace the file with identical bytes.
    assert old.command(["auto", "off"], machine.home) == 0
    assert update.mode(update._read(machine.home)) == "notify"
    with update._editing(machine.home):
        pass
    assert update.mode(_state(machine.home)) == "notify"
    assert json.loads((machine.home / "update.json").read_text("utf-8"))["auto"] is False
    update.command(["on"], machine.home)
    assert update.mode(_state(machine.home)) == "auto"


def test_recovery_restart_failure_puts_back_before(machine: Machine) -> None:
    machine.look(now=T)
    journal = _cut_short(machine, "check")
    machine.version = "0.3.16"
    machine.broken_restart.add("0.3.16")
    assert update.recover(machine.home) == {"recovered": "0.3.15"}
    assert machine.installs == [("0.3.15", True)] and machine.version == "0.3.15"
    assert not journal.exists()
    assert "0.3.16" in _state(machine.home)["skip"]


@pytest.mark.parametrize("installer", ["pip", "uv"])
def test_put_back_repairs_partial_same_version_install(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, installer: str) -> None:
    _keep_test_wheel(tmp_path, "0.4.0")
    base = ["python", "-m", "pip", "install"] if installer == "pip" else [
        "uv.exe", "pip", "install", "--python", "python"]
    monkeypatch.setattr(update, "_installer", lambda run=None: base)
    monkeypatch.setattr(update, "stop_daemon", lambda home: True)
    monkeypatch.setattr(update, "restart_services", lambda: None)
    monkeypatch.setattr(update, "_has", lambda name: False)
    restored: list[bool] = []

    def run(command: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if installer == "uv":
            forced = "--reinstall-package" in command and command[
                command.index("--reinstall-package") + 1] == update.PACKAGE
        else:
            forced = "--force-reinstall" in command and "--no-deps" in command
        restored.append(forced)
        return _done()  # without force, metadata says installed although a script is missing

    real_install = update.install
    monkeypatch.setattr(update, "install", lambda home, version, **kw:
                        real_install(home, version, run=run, **kw))
    monkeypatch.setattr(update, "verify", lambda version: None if all(restored)
                        else "a console script is missing")
    assert update.put_back(tmp_path, "0.4.0") is None
    assert restored == [True]


@pytest.mark.skipif(os.name != "nt" or not shutil.which("uv"), reason="Windows and uv required")
def test_windows_uv_locked_executable_restores_deleted_script(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real offline uv venv and two tiny wheels: no user install or server is touched."""
    uv = str(shutil.which("uv"))
    cache, prefix = tmp_path / "cache", tmp_path / "venv"
    root = [uv, "--no-config", "--offline", "--cache-dir", str(cache)]
    subprocess.run([*root, "venv", "--python", sys.executable, str(prefix)],
                   check=True, capture_output=True, timeout=30, **update._quiet())
    wheels = tmp_path / "updates" / "wheels"
    wheels.mkdir(parents=True)
    for version in ("0.4.0", "0.4.1"):
        info = f"neocore_memory-{version}.dist-info"
        files = {
            "neocore/__init__.py": b'def main():\n    print("ready", flush=True)\n    input()\n',
            "neocore/update.py": b"DATA_FORMAT = 1\n",
            f"{info}/METADATA": (f"Metadata-Version: 2.1\nName: neocore-memory\n"
                                 f"Version: {version}\n").encode(),
            f"{info}/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
            f"{info}/entry_points.txt": b"[console_scripts]\nneocore = neocore:main\n"
                                        b"neocore-memory = neocore:main\n",
        }
        rows = []
        for name, data in files.items():
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            rows.append(f"{name},sha256={digest},{len(data)}")
        files[f"{info}/RECORD"] = ("\n".join([*rows, f"{info}/RECORD,,"]) + "\n").encode()
        with zipfile.ZipFile(wheels / f"neocore_memory-{version}-py3-none-any.whl", "w") as out:
            for name, data in files.items():
                out.writestr(name, data)
        path = wheels / f"neocore_memory-{version}-py3-none-any.whl"
        update._remember_wheel(tmp_path, path, {"sha256": update._sha256(path)})
    python = str(prefix / "Scripts" / "python.exe")
    base = [*root, "pip", "install", "--python", python]
    monkeypatch.setattr(update, "_python", lambda: python)
    monkeypatch.setattr(update, "locked_launcher", REAL_LOCKED_LAUNCHER)
    monkeypatch.setattr(update, "entry_points_error", REAL_ENTRY_POINTS_ERROR)
    monkeypatch.setattr(update, "installed_version", lambda: "0.4.0")
    monkeypatch.setattr(update, "installed", lambda: "0.4.0")
    monkeypatch.setattr(update, "_installer", lambda run=None: base)
    monkeypatch.setattr(update, "_has", lambda name: False)
    monkeypatch.setattr(update, "restart_services", lambda: None)
    assert update.install(tmp_path, "0.4.0", offline_first=True) is None
    script = prefix / "Scripts" / "neocore-memory.exe"
    child = subprocess.Popen([str(prefix / "Scripts" / "neocore.exe")],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True,
                             env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                             **update._quiet())
    deadline = threading.Timer(10, child.kill)
    deadline.start()
    try:
        assert child.stdout and child.stdout.readline().strip() == "ready"
        deadline.cancel()
        error = update.install(tmp_path, "0.4.1", offline_first=True)
        assert error and "locked" in error and script.is_file()  # no uninstall began
        script.unlink()  # simulate an incomplete installation made by an earlier updater
        journal = _cut_short(types.SimpleNamespace(home=tmp_path), to="0.4.1",
                             **{"from": "0.4.0"})
        monkeypatch.setattr(update, "verify", lambda version: REAL_ENTRY_POINTS_ERROR())
        result = update.recover(tmp_path)
        assert "locked" in result["recovery_waiting"]
        assert journal.exists() and not script.exists() and child.poll() is None
    finally:
        deadline.cancel()
        child.communicate(input="\n", timeout=10)
    assert update.recover(tmp_path) == {"recovered": "0.4.0"}
    assert not journal.exists()
    assert script.is_file() and (prefix / "Scripts" / "neocore.exe").is_file()


def test_installer_renews_sync_between_offline_and_online_tries(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _keep_test_wheel(tmp_path, "0.4.0")
    lock = tmp_path / "sync.lock"
    monkeypatch.setattr(update, "_installer", lambda run=None: ["pip", "install"])
    calls: list[float] = []

    def run(command: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        assert time.time() - lock.stat().st_mtime < 5
        calls.append(lock.stat().st_mtime)
        old = time.time() - update.INSTALL_SECONDS
        os.utime(lock, (old, old))
        return _done(1 if len(calls) == 1 else 0)

    with update._installation_locks(tmp_path) as reason:
        assert not reason
        old = time.time() - update.INSTALL_SECONDS
        os.utime(lock, (old, old))
        assert update.install(tmp_path, "0.4.0", offline_first=True, run=run) is None
    assert len(calls) == 2


def test_prune_keeps_other_environments_rollback_wheels(machine: Machine) -> None:
    machine.publish("0.3.14")
    machine.publish("0.4.0")
    machine.publish("0.4.1")
    machine.publish("0.4.2")
    machine.look(now=T)
    for wheel in machine.read()["releases"].values():
        assert update.keep_wheel(machine.home, wheel)
    with update._editing(machine.home) as state:
        state["previous"] = {"other-env": "0.3.14"}
        state["versions"] = {"other-env": "0.4.2"}
    other = machine.home / "updates" / "pending-other-env.json"
    update._dump(other, {"from": "0.4.0", "to": "0.4.1", "pid": 0})
    update.prune_wheels(machine.home, {"0.3.15"})
    assert all(update._kept(machine.home, v) for v in (
        "0.3.14", "0.3.15", "0.4.0", "0.4.1", "0.4.2"))
    assert update._kept(machine.home, "0.3.16") is None


def test_wheel_without_updater_has_unknown_format(tmp_path: Path) -> None:
    wheel = tmp_path / "missing.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("neocore/__init__.py", "")
    assert update.data_format(wheel) is None


def test_safe_notice_does_not_consume_legacy_notice(tmp_path: Path) -> None:
    update._write(tmp_path, {"notice": "another environment's notice"})
    assert update.take_notice(tmp_path) == ""
    update._say(tmp_path, "this environment's notice")
    assert update.take_notice(tmp_path) == "this environment's notice"
    assert update.take_notice(tmp_path) == ""
    assert _state(tmp_path)["notice"] == "another environment's notice"


@pytest.mark.parametrize("value", ["0", "false", "no", "off", ""])
def test_no_update_false_values_do_not_disable(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEOCORE_NO_UPDATE", value)
    assert update.mode({}) == "auto"


def test_auto_command_rejects_trailing_arguments(tmp_path: Path) -> None:
    assert update.command(["auto", "off", "unexpected"], tmp_path) == 2
    assert not (tmp_path / update.STATE).exists()


def test_deferred_download_leaves_notice(machine: Machine) -> None:
    machine.look(now=T)
    machine.files.clear()
    result = update.apply(machine.home, now=T)
    assert result["status"] == "deferred"
    assert update.take_notice(machine.home) == result["message"]


def test_macos_process_start_preserves_queued_prompt(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes

    start = 2_000_000_000.125
    calls: list[list[int]] = []

    class Sysctl:
        def __call__(self, mib: Any, count: int, out: Any, size: Any,
                     new: Any, new_size: int) -> int:
            calls.append(list(mib))
            length = ctypes.cast(size, ctypes.POINTER(ctypes.c_size_t))
            length.contents.value = 648  # kinfo_proc, only the timeval prefix is used
            if out is not None:
                ctypes.cast(out, ctypes.POINTER(ctypes.c_long))[0] = int(start)
                ctypes.c_int.from_address(ctypes.addressof(out) + ctypes.sizeof(
                    ctypes.c_long)).value = 125000
            return 0

    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kw: types.SimpleNamespace(sysctl=Sysctl()))
    monkeypatch.setattr(update, "os", types.SimpleNamespace(**{**vars(os), "name": "posix"}))
    monkeypatch.setattr(update.sys, "platform", "darwin")
    monkeypatch.setattr(update, "_IMPORTED", start + 0.3)
    update.turn_started(tmp_path, "queued-chat", at=start - 30)
    update.turn_started(tmp_path, "queued-chat", at=start + 0.05)
    began = update.process_started()
    assert began == start
    assert calls == [[1, 14, 1, os.getpid()]] * 2
    update.turn_ended(tmp_path, "queued-chat", upto=began)
    assert update.open_turns(tmp_path, start + 11 * 60) == 1
