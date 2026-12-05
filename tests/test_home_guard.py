"""The suite's own guard (tests/conftest.py): every test has a home of its own, and the real
memory folders refuse a write for the whole session."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from neocore.assistant import cards, memory


def test_guard_refuses_read_only_sqlite_uris_without_opening_a_real_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, real_home_guard: SimpleNamespace,
) -> None:
    from tests import conftest as guard

    protected = tmp_path / "protected home"
    monkeypatch.setattr(guard, "_REAL", tuple(guard._forms(protected)))
    monkeypatch.setattr(guard, "_EXEMPT", ())
    for uri in ((protected / "memory.db").as_uri() + "?mode=ro",
                "file:" + (protected / "memory.db").as_posix() + "?mode=ro"):
        with real_home_guard.expected(), pytest.raises(PermissionError):
            sqlite3.connect(uri, uri=True)


@pytest.mark.skipif(os.name != "nt", reason="Windows 8.3 paths")
def test_guard_expands_short_paths_in_audit_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, real_home_guard: SimpleNamespace,
) -> None:
    import ctypes

    from tests import conftest as guard

    protected = tmp_path / "protected long folder"
    protected.mkdir()
    buffer = ctypes.create_unicode_buffer(32768)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    get_short_path = kernel.GetShortPathNameW
    get_short_path.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint)
    get_short_path.restype = ctypes.c_uint
    result = get_short_path(str(protected), buffer, len(buffer))
    if not result and ctypes.get_last_error() == 5:
        pytest.skip("Windows denies querying 8.3 names in this environment")
    assert result
    short = Path(buffer.value) / "absent.db"
    if str(short.parent).casefold() == str(protected).casefold():
        pytest.skip("8.3 names are disabled on this volume")
    monkeypatch.setattr(guard, "_REAL", tuple(guard._forms(protected)))
    monkeypatch.setattr(guard, "_EXEMPT", ())
    with real_home_guard.expected(), pytest.raises(PermissionError):
        sqlite3.connect(str(short))


def test_each_test_has_a_home_of_its_own(real_home_guard: SimpleNamespace) -> None:
    home = Path(os.environ["NEOCORE_HOME"])
    assert memory.HOME == home and Path.home() == home.parent
    assert "CODEX_HOME" not in os.environ and "CLAUDE_CONFIG_DIR" not in os.environ
    assert not real_home_guard.guards(home) and real_home_guard.roots
    cards.codex_index(memory.HOME, "cx-9")  # writes where a hook would, by default
    assert (home / "cards-shown" / "cx-9.json").is_file()


def test_the_real_home_refuses_a_write(real_home_guard: SimpleNamespace) -> None:
    # A folder that is not there: had the guard let a write through, it would fail anyway.
    probe = Path(real_home_guard.roots[0]) / "no-such-folder-for-a-test" / "probe.db"
    assert real_home_guard.guards(probe)
    with real_home_guard.expected():
        with pytest.raises(PermissionError):
            open(probe, "w")  # noqa: SIM115
        with pytest.raises(PermissionError):
            os.mkdir(probe.parent)
        with pytest.raises(PermissionError):
            sqlite3.connect(str(probe))
