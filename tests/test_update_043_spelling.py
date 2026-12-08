"""0.4.3: one environment reached under two spellings of its path (a Windows 8.3 short name on
PATH, a junction) wrote its home registration under one key and then refused it under the
other: ``BlockingIOError: An existing home registration cannot be established``. The reply hook
raised before it started the upload, so nothing reached the memory server again."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from neocore import update
from neocore.assistant import memory
from neocore.shared import client
from tests.test_update import Machine
from tests.test_update_round8 import machine as machine  # noqa: F401 - fixture


def _record(home: Path) -> Path:
    import hashlib

    name = hashlib.sha256(os.path.normcase(str(home.resolve())).encode()).hexdigest()
    return update._bindings() / f"{name}.json"


def test_a_registration_written_under_another_spelling_is_this_environments(
        machine: Machine) -> None:
    home = machine.home.parent / "spelled"
    update.register_served_home(home)
    path = _record(home)
    assert json.loads(path.read_text(encoding="utf-8"))["env"] == update.env_key()
    # The same environment, registered earlier through another spelling of its path.
    path.write_text(json.dumps({"home": str(home.resolve()), "env": "0123456789ab"}),
                    encoding="utf-8")
    update.register_served_home(home)  # used to raise BlockingIOError
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "home": str(home.resolve()), "env": update.env_key()}
    roots, reason = update._served_homes(machine.home)
    assert not reason and home.resolve() in roots


def test_a_record_that_names_another_home_still_stops_registration(machine: Machine) -> None:
    home = machine.home.parent / "guarded"
    path = _record(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"home": str(machine.home.parent / "elsewhere"),
                                "env": update.env_key()}), encoding="utf-8")
    with pytest.raises(BlockingIOError):
        update.register_served_home(home)


def _refused(home: Path) -> None:
    raise BlockingIOError("An existing home registration cannot be established; "
                          "resolve it before updating.")


def test_turn_marks_fail_open_when_the_home_cannot_register(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "register_served_home", _refused)
    at = update.turn_started(machine.home, "chat")
    marks = list((machine.home / update.FOLDER / update.TURNS).iterdir())
    assert len(marks) == 1
    update.turn_ended(machine.home, "chat", at + 1)
    assert list((machine.home / update.FOLDER / update.TURNS).iterdir()) == []


def test_the_reply_hook_still_starts_the_upload_when_the_home_cannot_register(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[tuple[str, ...]] = []
    monkeypatch.setattr(update, "register_served_home", _refused)
    monkeypatch.setattr(memory, "HOME", machine.home)
    monkeypatch.setattr(client, "load", lambda home: client.Remote(url="http://127.0.0.1:1",
                                                                     key_file="key"))
    monkeypatch.setattr(memory, "_detached", lambda *args: started.append(args))
    monkeypatch.delenv("NEOCORE_DISABLED", raising=False)
    memory.claude_stop_hook("chat")  # used to end in a traceback before the upload
    assert started == [("upload",)]


def test_the_upload_registers_the_same_home_written_under_another_spelling(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    """The upload still registers first (no upload while an install is running); a record
    from another spelling of this environment no longer stops it."""
    home = machine.home.parent / "uploading"
    path = _record(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"home": str(home.resolve()), "env": "0123456789ab"}),
                    encoding="utf-8")
    monkeypatch.setattr(memory, "HOME", home)
    monkeypatch.setattr(client, "load", lambda root: None)
    assert memory._upload() == {"skipped": "not connected to a memory server"}


def _short_name(path: Path) -> str:
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetShortPathNameW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    kernel.GetShortPathNameW.restype = wintypes.DWORD
    buffer = ctypes.create_unicode_buffer(1024)
    size = kernel.GetShortPathNameW(str(path), buffer, 1024)
    return buffer.value if 0 < size < 1024 else ""


@pytest.mark.skipif(os.name != "nt", reason="8.3 short names exist only on Windows")
def test_a_short_and_a_long_spelling_of_one_environment_share_one_key(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = tmp_path / "A Long Environment Name"
    prefix.mkdir()
    short = _short_name(prefix)
    if "~" not in short:
        pytest.skip("this volume does not keep 8.3 short names")
    keys: dict[str, Any] = {}
    for spelling in (str(prefix), short):
        monkeypatch.setattr(sys, "prefix", spelling)
        keys[spelling] = update.env_key()
    assert len(set(keys.values())) == 1, keys


def test_a_missing_or_unshortened_path_keeps_its_spelling() -> None:
    assert update._long_path("C:\\NO~1\\SUCH~1\\FOLDER~1") == "C:\\NO~1\\SUCH~1\\FOLDER~1"
    assert update._long_path("/opt/venv") == "/opt/venv"
