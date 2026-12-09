"""Every test runs in a home of its own, and the real one is guarded for the whole session.

Before each test, HOME and USERPROFILE point to a fresh temporary folder and NEOCORE_HOME to its
``.neocore``; CODEX_HOME, CLAUDE_CONFIG_DIR and the other folder overrides are cleared, so
``~/.codex`` and ``~/.claude`` are that folder's too (and follow a test that patches
``Path.home``). The module-level home path (``neocore.assistant.memory.HOME``) follows. A test
that wants its own folder still patches it.

The guard: a Python audit hook, installed when this file is imported, watches the real memory,
Codex and Claude folders (``~/.neocore``, ``~/.codex``, ``~/.claude`` and the folders the same
variables named when the session started). A write there (a file opened for writing, a database
connected, a folder made, a file renamed or deleted, times or modes changed) is refused with
``PermissionError``; every touch, reads and listings included, is recorded. The test that made
one fails, and the session fails when something outside a test made one. The repository, the
Python installation and the temporary folder are never counted. A hook, not a snapshot of the
folders: a live memory folder changes by the minute and is too large to walk.

Self-contained on purpose: other branches carry the same file.
"""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote, urlsplit

import pytest

_FOLDERS = {"NEOCORE_HOME": ".neocore", "CODEX_HOME": ".codex", "CLAUDE_CONFIG_DIR": ".claude",
            "HERMES_HOME": ".hermes", "COPILOT_HOME": ".copilot"}
_CLEARED = ("NEOCORE_SERVER_HOME", "NEOCORE_RULES_HOME", "XDG_CONFIG_HOME", "COPILOT_HOME",
            "CLAUDE_MEM_DATA_DIR", "CLAUDE_CODE_SESSION_ID", "HERMES_HOME", "NEOCORE_WHY_HOME",
            "CLINE_DATA_DIR", "CLINE_DIR")
_WRITES = {"os.mkdir", "os.remove", "os.rename", "os.rmdir", "shutil.rmtree", "os.utime",
           "os.chmod", "os.truncate", "os.link", "os.symlink", "sqlite3.connect"}
_READS = {"open", "os.listdir", "os.scandir"}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC


def _forms(path: Any) -> set[str]:
    try:
        text = os.fsdecode(os.fspath(path))
    except TypeError:
        return set()
    if text.startswith("file:"):
        uri = urlsplit(text)
        text = unquote(uri.path)
        if uri.netloc and uri.netloc != "localhost":
            text = "//" + uri.netloc + text
        elif (os.name == "nt" and len(text) >= 3 and text[0] == "/"
              and text[1].isalpha() and text[2] == ":"):
            text = text[1:]
    return {os.path.normcase(form).rstrip("\\/")
            for form in (os.path.abspath(text), os.path.realpath(text))}


def _roots() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(the real folders guarded, the folders never counted), as the session found them."""
    home = Path(os.path.expanduser("~"))
    real: set[str] = set()
    for variable, name in _FOLDERS.items():
        real |= _forms(home / name)
        if os.environ.get(variable):
            real |= _forms(os.environ[variable])
    for name in (".gemini", ".cursor", ".cline", "Documents/Cline"):
        real |= _forms(home / name)
    for variable in ("NEOCORE_SERVER_HOME", "NEOCORE_WHY_HOME", "NEOCORE_RULES_HOME"):
        if os.environ.get(variable):
            real |= _forms(os.environ[variable])
    exempt: set[str] = set()
    for path in (Path(__file__).resolve().parents[1], sys.prefix, sys.base_prefix,
                 sys.exec_prefix, tempfile.gettempdir()):
        exempt |= _forms(path)
    return tuple(sorted(real)), tuple(sorted(exempt))


_REAL, _EXEMPT = _roots()
_STATE: dict[str, Any] = {"test": "", "touches": []}
_LOCAL = threading.local()


def _within(path: str, roots: tuple[str, ...]) -> bool:
    return any(path == root or path.startswith(root + os.sep) for root in roots)


def guards(path: Any) -> bool:
    """True when ``path`` is in a real folder the guard watches."""
    for form in _forms(path):
        if _within(form, _REAL) and not _within(form, _EXEMPT):
            return True
    return False


def _for_writing(args: tuple[Any, ...]) -> bool:
    """An ``open`` event's (path, mode, flags): ``open()`` gives its mode, ``os.open`` flags."""
    mode = args[1] if len(args) > 1 else None
    flags = args[2] if len(args) > 2 else 0
    if isinstance(mode, str):
        return any(c in mode for c in "wax+")
    return isinstance(flags, int) and bool(flags & _WRITE_FLAGS)


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if (event not in _WRITES and event not in _READS) or getattr(_LOCAL, "busy", False):
        return
    _LOCAL.busy = True
    refuse = False
    try:
        for value in args[:2] if event in ("os.rename", "os.link", "os.symlink") else args[:1]:
            if isinstance(value, int) or value is None or value == ":memory:":
                continue
            for path in _forms(value):  # realpath expands Windows 8.3 aliases too
                if not _within(path, _REAL) or _within(path, _EXEMPT):
                    continue
                _STATE["touches"].append((_STATE["test"] or "outside a test", event, path))
                refuse = refuse or event in _WRITES or (event == "open" and _for_writing(args))
    except Exception:  # noqa: BLE001 - a guard must never break what it watches
        refuse = False
    finally:
        _LOCAL.busy = False
    if refuse:
        raise PermissionError(f"test guard: {event} in the real home is refused")


sys.addaudithook(_audit)


@pytest.fixture(autouse=True)
def _own_home(tmp_path_factory: pytest.TempPathFactory,
              monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(root))
    monkeypatch.setenv("USERPROFILE", str(root))
    monkeypatch.setenv("NEOCORE_HOME", str(root / ".neocore"))
    for variable in ("CODEX_HOME", "CLAUDE_CONFIG_DIR", *_CLEARED):
        monkeypatch.delenv(variable, raising=False)
    try:
        memory = importlib.import_module("neocore.assistant.memory")
    except ImportError:
        memory = None
    if memory is not None and hasattr(memory, "HOME"):
        monkeypatch.setattr(memory, "HOME", root / ".neocore")
    from neocore import update

    # Hook folders found through the OS (Cline's Documents) are the test home's too.
    tools = importlib.import_module("neocore.tools")
    if hasattr(tools, "_documents"):
        monkeypatch.setattr(tools, "_documents", lambda: Path.home() / "Documents")
    # Registry metadata belongs to the test home, never the runner environment.
    monkeypatch.setattr(update, "_bindings",
                        lambda: root / "update-environments" / update.env_key() / "served")
    _STATE["test"] = request.node.nodeid
    before = len(_STATE["touches"])
    yield root
    _STATE["test"] = ""
    touched = _STATE["touches"][before:]
    if touched:
        pytest.fail("touched the real home: " + "; ".join(
            f"{event} {path}" for _, event, path in touched[:5]), pytrace=False)


@contextmanager
def _expected() -> Iterator[None]:
    """A block whose touches of the real home are the test's point: not counted against it."""
    before = len(_STATE["touches"])
    try:
        yield
    finally:
        del _STATE["touches"][before:]


@pytest.fixture
def real_home_guard() -> SimpleNamespace:
    """For a test of the guard itself: ``guards(path)``, ``roots`` (the real folders watched)
    and ``expected()``."""
    return SimpleNamespace(guards=guards, roots=_REAL, expected=_expected)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    outside = [t for t in _STATE["touches"] if t[0] == "outside a test"]
    if outside:
        sys.stderr.write("\nThe real home was touched outside a test:\n" + "\n".join(
            f"  {event} {path}" for _, event, path in outside[:20]) + "\n")
        session.exitstatus = 1
