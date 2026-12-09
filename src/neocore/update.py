"""Keeping NeoCore up to date safely, the way Claude Code and Codex update themselves.

**Check** (local code and at most one HTTPS request a day; never a model call). A background
sync asks PyPI's index for ``neocore-memory``'s releases and keeps the answer in
the environment's ``neocore-update/state.json``. A release is offered when it is stable
(``0.4.0``, never ``0.4.0rc1``), not yanked, has a wheel and runs on this Python.
A pinned version (``neocore update pin``), a
release rolled back here, ``neocore update off`` and ``NEOCORE_NO_UPDATE=1`` are respected.
Offline or on any error nothing happens until the next day. When the maintainer yanks a release
that already went out, everyone on it is moved to the newest release that is not yanked.

**Apply**, only in a Python environment NeoCore owns (pipx, ``uv tool``, or the installer's
``~/.neocore/venv``), and only once the assistant is idle: no reply in progress in any chat
(marked from its prompt to its end, for up to ``TURN_SECONDS``) and no prompt, reply or memory
tool call for ``idle_minutes`` (10). Hosts without reliable whole-reply hooks default to notify.
Settings, target and activity are rechecked after downloads, after the daemon stops, and before
every recovery reinstall. Apply and recovery hold the same update and sync locks. Until then
it waits; every failed try and every
background run that ends without an outcome is counted, per environment, and nothing is retried
in a tight loop. In a process of its own (``neocore update apply --auto``):

1. The current version's wheel is kept, its SHA-256 checked against PyPI's, so rollback needs
   no network. When it cannot be kept, nothing is installed.
2. Automatic updates never change ``DATA_FORMAT``. A manual format change first takes a backup
   (the one-file ``neocore backup`` format). No install may use a reader older than the shared
   store's highest recorded format. Coordinate all environments before a manual format change.
3. A journal is written, the warm memory daemon is asked to stop (the next prompt starts it on
   the new code), and the release is installed by the installer that made the environment.
4. The new code must load, and a fresh MCP server must answer on the new version and list its
   tools. A memory server unit (``neocore server init``) running from this Python is restarted
   and must come back up.
5. Any failure puts the kept version back the same way and checks it again. A release that
   failed its checks here is not tried again automatically.

Open chats keep working: each chat's MCP server sees the new version and hands every later
request to a fresh server running it, telling the host its tools changed (``memory.mcp_server``).

Anywhere else (Hermes's own Python, a project venv, conda, Docker, a source checkout) NeoCore
only says that an update is out and how to install it.

Copies from before this updater (0.3.12-0.3.15) only see the ``update.json`` compatibility mirror,
which always marks them notice-only. Their stale writes cannot erase authoritative choices;
legacy restrictions are imported conservatively. The very first old-to-new migration is still
performed by the old updater without an idle gate: disable its automatic updates first and
perform that upgrade by hand while assistants are closed. An old installer already running
before the mirror existed cannot be retroactively stopped by this code.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from functools import wraps
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGE = "neocore-memory"
INDEX = f"https://pypi.org/simple/{PACKAGE}/"
ACCEPT = "application/vnd.pypi.simple.v1+json"  # PEP 691: hashes, yanked, Requires-Python
REPO = "github.com/vincentporquet777/neocore"  # the installer's git source, before PyPI
STATE = "update-safe.json"  # authoritative home settings; runtime limits belong to the prefix
LEGACY_STATE = "update.json"  # notice-only compatibility mirror
# The first release with this updater. Older ones (0.3.12-0.3.15) install a new release at once,
# with no idle gate, and read only ``auto`` and ``failed`` in ``update.json``.
SAFE_FROM = "0.4.0"
FOLDER = "updates"  # kept wheels, journals, log, backups
ACTIVITY = "activity"  # touched by every prompt, reply and memory tool call
# One file per reply in progress, in ``updates/replies``, named after its chat and the time its
# prompt was sent: written at the prompt, removed when that reply ends. (``turns`` is the
# spool's: other hosts' conversations.)
TURNS = "replies"
OWNED = "neocore-owned"  # the installer marks the environment it makes with this file
UNIT = "neocore-memserver"  # the memory server's systemd user unit (``neocore server init``)
# Bump when a release stores memory in a way an older release cannot read: the updater reads
# this from the new wheel and backs the memory up before installing it, never installs a release
# with a lower one, and never puts older code back by itself once newer code may have run. Such a
# release must not convert the memory while ``installing()`` is true (its install is checked
# then, and the old code may still be put back).
DATA_FORMAT = 1

MODES = ("auto", "notify", "off")
CHECK_EVERY = 24 * 3600
HOST_RECENT = 14 * CHECK_EVERY  # observations expire; one host never opts another one in
IDLE_MINUTES = 10
# A reply holds updates back for this long at most. One still marked open after a day ended
# without its reply hook (it was interrupted and its chat closed; the chat's next reply clears
# such a mark sooner): it no longer holds an update back.
TURN_SECONDS = 24 * 3600
RETRY_EVERY = 3600  # an install that failed (not the release itself) is tried again this late
SPAWN_GAP = 600  # a background apply is started at most this often (doubled after each run
MAX_SPAWNS = 5  # that ends without an outcome; after this many it stops: `neocore update`)
MAX_TRIES = 3
SYNC_WAIT = "a memory sync is running; try again in a minute"
DISABLED = "NEOCORE_NO_UPDATE is set: unset it before changing the installation or pin."
KEEP_BACKUPS = 3  # memory backups taken before a newer-format release (the newest are kept)
# An update rewrites its journal (and renews its lock) at every step, and no step takes half this
# long: a journal or lock older than this was left by a process that is gone, even when another
# process now has its id (after a restart).
STALE_SECONDS = 2 * 3600
HEALTH_WAIT = 30.0
WRITE_TRIES = 5
FETCH_SECONDS = 10.0
DOWNLOAD_SECONDS = 120.0
INSTALL_SECONDS = 900.0
PROBE_SECONDS = 120.0
SETTLE_SECONDS = 5.0
STOP_WAIT = 20.0
LOG_BYTES = 256_000
EMBED = ("numpy", "onnxruntime", "tokenizers")
WHEEL = re.compile(r"neocore_memory-(?P<version>[^-]+)-(?:\d[^-]*-)?(?:py3|py2\.py3)-none-any\.whl")
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW

State = dict[str, Any]
Endpoint = int | Path | tuple[str, int]
_LOCKED_HOMES: ContextVar[tuple[Path, ...] | None] = ContextVar("update_homes", default=None)
# The environment lock names a process, not a thread: threads of one process register in turn.
_REGISTERING = threading.Lock()
# A registration holds the environment lock for milliseconds, an installation for its whole run:
# a new home waits this long for other registrations before concluding an update is running.
REGISTER_WAIT = 2.0
_ENV_EDIT: ContextVar[State | None] = ContextVar("update_environment_edit", default=None)
_HOME_EDITS: ContextVar[frozenset[Path]] = ContextVar("update_home_edits", default=frozenset())
ENV_MAPS = ("attempt", "spawns", "previous", "versions", "old_copies", "repair_origins",
            "format_holds", "format_notices", "notices", "told")
ENV_VALUES = ("safe_checked_at", "releases", "yanked", "latest", "skip", "failed", "wheels",
              "authorized_wheels")


# -- versions ---------------------------------------------------------------------------------


def parse(version: str) -> tuple[int, ...] | None:
    """``0.3.11`` -> (0, 3, 11); ``1.0`` and ``1.0.0`` are the same release. Pre-releases and
    anything unusual are never offered."""
    if not re.fullmatch(r"\d+(\.\d+)*", version):
        return None
    parts = [int(p) for p in version.split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def newer(candidate: str, current: str) -> bool:
    a, b = parse(candidate), parse(current)
    return a is not None and b is not None and a > b


def python_ok(spec: str | None, python: tuple[int, ...] | None = None) -> bool:
    """Whether this Python meets a release's ``Requires-Python``. A clause it cannot read counts
    as unmet: such a release is left to a manual install."""
    have = tuple(python or sys.version_info[:3])
    for clause in (spec or "").split(","):
        clause = clause.strip()
        if not clause:
            continue
        found = re.fullmatch(r"(~=|==|!=|>=|<=|>|<)\s*(\d+(?:\.\d+)*)(\.\*)?", clause)
        if not found:
            return False
        op, raw, star = found.groups()
        want = tuple(int(p) for p in raw.split("."))
        if star:
            if op not in ("==", "!=") or (have[:len(want)] == want) != (op == "=="):
                return False
            continue
        size = max(len(want), len(have))
        a, b = have + (0,) * (size - len(have)), want + (0,) * (size - len(want))
        ok = {"==": a == b, "!=": a != b, ">=": a >= b, "<=": a <= b, ">": a > b, "<": a < b,
              "~=": a >= b and len(want) > 1 and have[:len(want) - 1] == want[:-1]}[op]
        if not ok:
            return False
    return True


def installed_version() -> str:
    """The release installed on disk now ("" when none is found), which may be newer than the
    code this process loaded."""
    try:
        return metadata.version(PACKAGE)
    except metadata.PackageNotFoundError:
        return ""


def installed() -> str:
    from neocore import __version__

    return installed_version() or __version__


# -- state --------------------------------------------------------------------------------------


def _json(path: Path) -> State:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _mirror_fingerprint(path: Path) -> State:
    try:
        data = path.read_bytes()
        info = path.stat()
        return {"sha256": hashlib.sha256(data).hexdigest(), "mtime_ns": info.st_mtime_ns,
                "inode": info.st_ino, "device": info.st_dev}
    except OSError:
        return {}


def _local_state(home: Path) -> State:
    legacy = _json(home / LEGACY_STATE)
    state = _json(home / STATE) if (home / STATE).exists() else dict(legacy)
    # A stale legacy writer may only add restrictions. Its missing fields, counters and
    # preferences never replace the authoritative state after migration.
    edited = bool(legacy) and state.get("mirror_fingerprint") != _mirror_fingerprint(home / LEGACY_STATE)
    if legacy.get("auto") is False and (edited or not legacy.get("auto_for_old_copies")):
        if state.get("mode") != "off":
            state["mode"] = "notify"
    if edited and legacy.get("mode") in ("off", "notify") and state.get("mode") != "off":
        state["mode"] = legacy["mode"]
    held = {*(state.get("skip") or []), *(legacy.get("skip") or [])}
    for failed in (state.get("failed"), legacy.get("failed")):
        if isinstance(failed, str) and parse(failed) is not None:
            held.add(failed)
    if held:
        state["skip"] = sorted(held, key=lambda v: parse(v) or ())
    pin = legacy.get("pin")
    if pin:
        if state.get("pin") and state["pin"] != pin:
            state["legacy_pin_conflict"] = pin
        else:
            state["pin"] = pin
    # The mirror's false is our guard for old copies, not this updater's preference.
    state.pop("auto", None)
    state.pop("auto_for_old_copies", None)
    state.pop("reliable_turns", None)  # the former shared boolean proves nothing about each host
    return state


def _environment_path() -> Path:
    return _bindings().parent / "state.json"


def _environment_state() -> State:
    if (editing := _ENV_EDIT.get()) is not None:
        return editing
    try:
        value = json.loads(_environment_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        raise BlockingIOError("The environment's updater state cannot be read; updates are notify-only.") from None
    valid = isinstance(value, dict) and value.get("env") == env_key()
    if valid:
        for key in ("homes", "imported_homes", "skip"):
            if value.get(key) is not None and (not isinstance(value[key], list) or
                                 any(not isinstance(item, str) for item in value[key])):
                valid = False
        for key in ("attempt", "spawns", "repair_origins", "format_holds", "releases", "yanked", "wheels",
                    "authorized_wheels"):
            if value.get(key) is not None and not isinstance(value[key], dict):
                valid = False
        for key in ("releases", "yanked", "wheels", "authorized_wheels"):
            if isinstance(value.get(key), dict) and any(
                    not isinstance(row, dict) for row in value[key].values()):
                valid = False
        if value.get("events") is not None and (not isinstance(value["events"], list) or any(
                not isinstance(row, dict) for row in value["events"])):
            valid = False
        for key in ("previous", "versions", "old_copies", "format_notices", "failed", "latest", "notices", "told"):
            if value.get(key) is not None and not isinstance(value[key], str):
                valid = False
        try:
            if not math.isfinite(float(value.get("safe_checked_at") or 0)):
                valid = False
            for key in ("attempt", "spawns"):
                if row := value.get(key):
                    if not isinstance(row, dict):
                        valid = False
                        continue
                    if int(row.get("count") or 0) < 0 or not math.isfinite(float(row.get("at") or 0)):
                        valid = False
        except (TypeError, ValueError, OverflowError):
            valid = False
    if not valid:
        raise BlockingIOError("The environment's updater state cannot be established; updates are notify-only.")
    return value


def _read(home: Path) -> State:
    try:
        _known_settings(home)
    except (OSError, ValueError, TypeError, OverflowError):
        return {"mode": "notify", "_home_error": "This home's updater settings cannot be established."}
    state = _local_state(home)
    # These receipts are prefix-scoped, never inherited from another environment's home
    # snapshot. In particular an authorization for environment A cannot authorize B.
    state.pop("wheels", None)
    state.pop("authorized_wheels", None)
    try:
        environment = _environment_state()
    except BlockingIOError as error:
        state["_environment_error"] = str(error)
        return state
    for key in ENV_MAPS:
        if key not in environment:
            continue
        values = dict(state.get(key) or {})
        if key == "attempt" and "env" in values:
            values = {str(values["env"]): values}
        values.pop(env_key(), None)
        if environment[key] is not None:
            values[env_key()] = environment[key]
        if values:
            state[key] = values
        else:
            state.pop(key, None)
    for key in ENV_VALUES:
        if key not in environment:
            continue
        if key == "skip":
            state[key] = sorted({*(state.get(key) or []), *(environment[key] or [])},
                                key=lambda version: parse(version) or ())
            if not state[key]:
                state.pop(key, None)
        elif environment[key] is None:
            state.pop(key, None)
        else:
            state[key] = environment[key]
    return state


@contextlib.contextmanager
def _environment_edit() -> Iterator[State]:
    if (editing := _ENV_EDIT.get()) is not None:
        yield editing
        return
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(_file_lock(_environment_path().with_suffix(".lock")))
            editing = _environment_state()
        except (PermissionError, BlockingIOError):
            if _owned_environment() is not None:
                raise
            # Unmanaged installations cannot replace packages. Keep their home settings,
            # hosts and format floor writable under the home lock even in a read-only prefix.
            editing = {"read_only_unmanaged": True}
        token = _ENV_EDIT.set(editing)
        try:
            yield editing
        finally:
            _ENV_EDIT.reset(token)


@contextlib.contextmanager
def _home_edit(home: Path) -> Iterator[None]:
    root = home.resolve()
    if root in _HOME_EDITS.get():
        yield
        return
    with _file_lock(home / f"{STATE}.lock"):
        token = _HOME_EDITS.set(_HOME_EDITS.get() | {root})
        try:
            yield
        finally:
            _HOME_EDITS.reset(token)


def _import_environment(home: Path, environment: State) -> None:
    """Import pre-ledger records once, under the environment data lock. New writes are global."""
    imported = environment.setdefault("imported_homes", [])
    roots, _ = _served_homes(home)
    environment["homes"] = sorted({*(environment.get("homes") or []), *(str(root) for root in roots)})
    for root in roots:
        identity = os.path.normcase(str(root))
        if identity in imported:
            continue
        try:
            _known_settings(root)
        except (OSError, ValueError, TypeError):
            continue  # unresolved homes keep the installation notify-only, never erase their data
        local = _local_state(root)
        for key in ENV_MAPS:
            values = local.get(key) or {}
            record = values if key == "attempt" and values.get("env") == env_key() else values.get(env_key())
            if record is None:
                continue
            before = environment.get(key)
            if key in ("attempt", "spawns") and before:
                field = "version" if key == "attempt" else "target"
                if before.get(field) == record.get(field):
                    record = {**record, "count": int(before.get("count") or 0) + int(record.get("count") or 0),
                              "at": max(float(before.get("at") or 0), float(record.get("at") or 0))}
                elif float(before.get("at") or 0) > float(record.get("at") or 0):
                    continue
            if key not in environment or key in ("attempt", "spawns"):
                environment[key] = record
        if float(local.get("safe_checked_at") or 0) > float(environment.get("safe_checked_at") or 0):
            for key in ("safe_checked_at", "releases", "yanked", "latest"):
                if key in local:
                    environment[key] = local[key]
        held = {*(environment.get("skip") or []), *(local.get("skip") or [])}
        if held:
            environment["skip"] = sorted(held, key=lambda version: parse(version) or ())
        imported.append(identity)


def _write(home: Path, state: State, *, cleared: set[str] | None = None) -> None:
    register_served_home(home)
    with _environment_edit() as environment, _home_edit(home):
        _require_settings(home)
        _import_environment(home, environment)
        state = dict(state)
        held = {*(state.get("skip") or []), *(environment.get("skip") or [])}
        if held:
            state["skip"] = sorted(held, key=lambda version: parse(version) or ())
            state["failed"] = max(held, key=lambda version: parse(version) or ())
        for key in ENV_MAPS:
            if key in state:
                values = state[key] or {}
                environment[key] = values if key == "attempt" and values.get("env") == env_key() \
                    else values.get(env_key())
            elif key in (cleared or ()):
                environment[key] = None
        for key in ENV_VALUES:
            if key in state:
                environment[key] = state[key] if key != "skip" else sorted(
                    {*(environment.get(key) or []), *(state[key] or [])}, key=lambda v: parse(v) or ())
            elif key in (cleared or ()):
                environment[key] = None
        environment["env"] = env_key()
        if not environment.get("read_only_unmanaged"):
            _dump(_environment_path(), environment)  # durable global limits before publishing home state
        _write_home(home, state)


def _write_home(home: Path, state: State) -> None:
    state = dict(state)
    state.pop("wheels", None)
    state.pop("authorized_wheels", None)
    if state.get("auto") is False and not state.get("auto_for_old_copies") and \
            state.get("mode") != "off":
        state["mode"] = "notify"
    state.pop("auto", None)
    state.pop("auto_for_old_copies", None)
    state.pop("reliable_turns", None)
    held = [v for v in state.get("skip") or [] if parse(v) is not None]
    if held:
        state["failed"] = max(held, key=parse)
    legacy = _json(home / LEGACY_STATE)
    mirror = {k: legacy[k] for k in ("checked_at", "notice") if k in legacy}
    mirror.update(_for_old_copies(state))
    _dump(home / LEGACY_STATE, mirror)
    state["mirror_fingerprint"] = _mirror_fingerprint(home / LEGACY_STATE)
    _dump(home / STATE, state)


def older_than_safe(version: str) -> bool:
    """A release from before this updater (``SAFE_FROM``)."""
    found = parse(version)
    return found is not None and found < (parse(SAFE_FROM) or ())


def _for_old_copies(state: State) -> State:
    """Old copies are always notice-only once this updater shares their home. Their own
    manual update command still works. Never expose the authoritative settings to a legacy
    read/fetch/write cycle; only mirror the restrictions its daily check understands."""
    mirror = {k: state[k] for k in ("pin", "skip", "latest") if k in state}
    mirror.update(auto=False, auto_for_old_copies=True)
    skipped = [v for v in state.get("skip") or [] if parse(v) is not None]
    if skipped:
        mirror["failed"] = max(skipped, key=parse)
    elif state.get("failed"):
        mirror["failed"] = state["failed"]
    return mirror


@contextlib.contextmanager
def _file_lock(lock: Path) -> Iterator[None]:
    """Serialize authoritative state changes. After three seconds defer the write by raising
    BlockingIOError; hooks fail open, but no caller is allowed to write without this lock."""
    held = False
    end = time.monotonic() + 3
    while not held:
        try:
            lock.parent.mkdir(parents=True, exist_ok=True)
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            held = True
        except FileExistsError:
            if _stale(lock, 30):
                lock.unlink(missing_ok=True)
                continue
            if time.monotonic() > end:
                raise BlockingIOError("Update settings are busy; try again later.") from None
            time.sleep(0.02)
        except OSError:
            raise
    try:
        yield
    finally:
        if held:
            lock.unlink(missing_ok=True)


@contextlib.contextmanager
def _editing(home: Path) -> Iterator[State]:
    register_served_home(home)
    with _environment_edit() as environment, _home_edit(home):
        _require_settings(home)
        _import_environment(home, environment)
        state = _read(home)
        before = set(state)
        yield state
        _write(home, state, cleared=before - state.keys())


def _state_operation(operation: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(operation)
    def guarded(*args: Any, **kwargs: Any) -> Any:
        try:
            home = kwargs.get("home") or args[1 if operation.__name__ == "command" else 0]
            try:
                register_served_home(home)
            except OSError:
                raise BlockingIOError("The environment's home registry is busy or unavailable; "
                                      "no installation was changed.") from None
            if operation.__name__ != "command":
                _ensure_mirror(home)
                roots, unknown = _served_homes(home)
                if not unknown:
                    for root in roots:
                        if root != home.resolve():
                            _ensure_mirror(root)
            try:
                return operation(*args, **kwargs)
            finally:
                if operation.__name__ in ("check", "apply"):
                    _ensure_mirror(home)  # a legacy fetch may have written stale state meanwhile
        except BlockingIOError as error:
            reason = str(error)
            if operation.__name__ == "command":
                print(reason)
                return 1
            if operation.__name__ == "recover":
                return {"recovery_waiting": reason}
            return {"status": "waiting", "reason": reason, "message": reason}
    return guarded


def _require_settings(home: Path) -> None:
    try:
        _known_settings(home)
    except (OSError, ValueError, TypeError, OverflowError):
        raise BlockingIOError("Update settings could not be established; resolve them before updating.") from None


def _ensure_mirror(home: Path) -> None:
    """Repair the notice-only mirror on every check/apply, including after an overlapping
    legacy writer finishes. Honour its sync lock before publishing when another process owns it."""
    from neocore.assistant import memory as dev

    _require_settings(home)
    state, mirror = _read(home), _json(home / LEGACY_STATE)
    snapshot = {key: value for key, value in state.items() if key not in ("wheels", "authorized_wheels")}
    if snapshot == _json(home / STATE) and mirror.get("auto") is False and \
            mirror.get("auto_for_old_copies"):
        return
    home.mkdir(parents=True, exist_ok=True)
    sync = home / "sync.lock"
    try:
        owned = sync.read_text(encoding="utf-8").strip() == str(os.getpid())
    except OSError:
        owned = False
    if not owned and not dev._claim_sync(sync):
        raise BlockingIOError(SYNC_WAIT)
    try:
        with _editing(home):
            pass  # persist legacy restrictions without allowing them to erase new choices
    finally:
        if not owned:
            dev._release_sync(sync)


def _attempt(state: State) -> dict[str, Any]:
    """This environment's failed tries: ``{"version", "at", "count"}``. Each environment keeps
    its own, so two environments sharing a memory folder never reset each other's count."""
    tried = state.get("attempt") or {}
    if "env" in tried:  # one environment's record, as first written
        tried = {str(tried["env"]): tried}
    own = tried.get(env_key()) if isinstance(tried, dict) else None
    return own if isinstance(own, dict) else {}


def _set_attempt(state: State, record: dict[str, Any] | None) -> None:
    tried = state.get("attempt") or {}
    if "env" in tried:
        tried = {str(tried["env"]): tried}
    tried.pop(env_key(), None)
    if record:
        tried[env_key()] = record
    if tried:
        state["attempt"] = tried
    else:
        state.pop("attempt", None)


def _dump(path: Path, value: dict[str, Any]) -> None:
    """Write a JSON file whole. On Windows a file another process is reading cannot be replaced
    for a moment: that is tried again a few times before giving up."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=1), encoding="utf-8")
    for attempt in range(WRITE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == WRITE_TRIES - 1:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.1 * (attempt + 1))


def _configured_mode(state: State) -> str:
    if state.get("_environment_error"):
        return "notify"
    if state.get("auto") is False and not state.get("auto_for_old_copies"):
        return "notify"  # a user of the legacy CLI turned automatic installs off
    if state.get("mode") in MODES:
        chosen = str(state["mode"])
        if chosen != "auto" or state.get("auto_opt_in") or _reliable_turns(state):
            return chosen
    return "auto" if _reliable_turns(state) else "notify"


def _reliable_turns(state: State) -> bool:
    hosts = _active_hosts(state)
    return bool(hosts) and all(row["reliable_turns"] for row in hosts)


def _host_name(name: str) -> str:
    name = re.sub(r"[^a-z0-9.-]+", "-", name.strip().lower()).strip("-")[:128] or "unknown"
    return {"codex-mcp-client": "codex", "gemini": "gemini-cli"}.get(name, name)


def _active_hosts(state: State) -> list[State]:
    now = time.time()
    return [{"host": host, "last_seen": row["seen"],
             "reliable_turns": bool(row.get("turn_signals")) and
             0 <= now - float(row["turn_signals"]) <= HOST_RECENT}
            for host, row in sorted((state.get("hosts") or {}).items())
            if isinstance(row, dict) and float(row.get("seen") or 0) >= now - HOST_RECENT]


def record_host(home: Path, host: str, *, turn_signals: bool = False) -> None:
    """A recent MCP client or hook. Seeing a client never grants it another host's hooks.
    Refresh at most once a minute; observations are local deterministic state only."""
    register_served_home(home)
    host, now = _host_name(host), time.time()
    row = (_read(home).get("hosts") or {}).get(host) or {}
    if row and 0 <= now - float(row.get("seen") or 0) < 60 and (
            not turn_signals or 0 <= now - float(row.get("turn_signals") or 0) < 60):
        return
    try:
        with _editing(home) as state:
            row = state.setdefault("hosts", {}).setdefault(host, {})
            row["seen"] = now
            if turn_signals:
                row["turn_signals"] = now
    except OSError:
        pass  # hooks and MCP remain fail-open; the next observation can retry


def record_turn_hooks(home: Path, host: str = "claude-code") -> None:
    """Only a host's observed whole-reply hook establishes its own reliable signals."""
    record_host(home, host, turn_signals=_host_name(host) in (
        "claude-code", "codex", "gemini-cli", "hermes"))


def _mode_reason(state: State) -> str:
    if _disabled():
        return DISABLED
    if state.get("auto_opt_in") and state.get("mode") == "auto":
        return ("Explicit automatic updates: the idle clock applies even when a recent host "
                "cannot mark its whole reply; an unmarked reply may still be running.")
    hosts = _active_hosts(state)
    missing = [row["host"] for row in hosts if not row["reliable_turns"]]
    if missing or not hosts:
        return ("Notify by default: " + (", ".join(missing) + " lack" if missing else "no host has")
                + " recent whole-reply signals (14 days). `neocore update auto` explicitly "
                "opts in even without those signals; an unmarked reply may still be running.")
    return "Every host seen in the last 14 days has recent whole-reply signals."


def _disabled() -> bool:
    return os.environ.get("NEOCORE_NO_UPDATE", "").strip().lower() not in (
        "", "0", "false", "no", "off")


def mode(state: State) -> str:
    """auto (install when idle), notify (only say so) or off (no check at all)."""
    return "off" if _disabled() else _configured_mode(state)


def auto_enabled(home: Path) -> bool:
    return mode(_scope_state(home)) == "auto"


def _bindings() -> Path:
    return Path(sys.prefix) / "neocore-update" / "served"


def _binding(home: Path) -> None:
    """One independent, atomic record per home: no shared list can lose another registration."""
    home = home.resolve()
    payload = {"home": str(home), "env": env_key()}
    name = hashlib.sha256(os.path.normcase(str(home)).encode()).hexdigest()
    path = _bindings() / f"{name}.json"
    found = _json(path)
    if found != payload:
        # The registry lives inside this environment's own folder, so a record for this same
        # home is this environment's, written under another spelling of its path (a Windows
        # 8.3 short name, a junction): it is rewritten, never a reason to stop.
        same = os.path.normcase(str(found.get("home") or "")) == os.path.normcase(str(home))
        if path.exists() and not same:
            raise BlockingIOError("An existing home registration cannot be established; resolve it before updating.")
        try:
            _dump(path, payload)
        except OSError:
            if _json(path) != payload:
                raise  # a service must not silently start without a discoverable home


def register_served_home(home: Path) -> None:
    """Register before a service opens memory. Existing homes can restart under an update;
    a new home cannot enter the environment while its installation is being changed."""
    from neocore.assistant import memory as dev

    home = home.resolve()
    home.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(os.path.normcase(str(home)).encode()).hexdigest()
    known = {"home": str(home), "env": env_key()}
    if _json(_bindings() / f"{name}.json") == known:
        return
    lock = _bindings().with_suffix(".lock")
    with _REGISTERING:
        deadline = time.monotonic() + REGISTER_WAIT
        while True:
            if _json(_bindings() / f"{name}.json") == known:
                return  # another opener registered it meanwhile
            try:
                lock.parent.mkdir(parents=True, exist_ok=True)
                claimed = dev._claim_daemon(lock, max_age=STALE_SECONDS)
            except PermissionError:
                if _owned_environment() is None:
                    return  # a read-only, unowned environment cannot update itself
                raise
            if claimed:
                break
            if time.monotonic() >= deadline:
                raise BlockingIOError(
                    "An update is running; start the new memory service after it finishes.")
            time.sleep(0.05)
        _register_locked(home, lock)


def _register_locked(home: Path, lock: Path) -> None:
    try:
        _binding(home)
        with _environment_edit() as environment:
            environment["homes"] = sorted({*(environment.get("homes") or []), str(home)})
            environment["env"] = env_key()
            if not environment.get("read_only_unmanaged"):
                _dump(_environment_path(), environment)
    finally:
        _unlock(lock)


def _served_homes(home: Path) -> tuple[list[Path], str]:
    roots = {home.resolve()}
    try:
        environment = _environment_state()
        for name in environment.get("homes") or []:
            root = Path(name)
            if not root.is_absolute():
                raise ValueError("relative environment home registration")
            roots.add(root.resolve())
        if text := _unit(_python()):
            roots.add(_service_home(text))
        directory = _bindings()
        try:
            directory.stat()
        except FileNotFoundError:
            if environment.get("homes"):
                raise ValueError("missing home registry") from None
        else:
            for path in directory.iterdir():
                if path.suffix != ".json":
                    continue
                record = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(record, dict) or record.get("env") != env_key():
                    raise ValueError("invalid home registration")
                root = Path(record["home"])
                if not root.is_absolute():
                    raise ValueError("relative home registration")
                expected = hashlib.sha256(os.path.normcase(str(root.resolve())).encode()).hexdigest()
                if path.stem != expected:
                    raise ValueError("home registration name disagrees with its contents")
                roots.add(root.resolve())
        for root in roots:
            if root != home.resolve() and not root.is_dir():
                raise ValueError("a served home is unavailable")
            _known_settings(root)
            try:
                (root / ACTIVITY).stat()
            except FileNotFoundError:
                pass
            try:
                marks = list((root / FOLDER / TURNS).iterdir())
            except FileNotFoundError:
                marks = []
            for mark in marks:
                try:
                    mark.stat()
                except FileNotFoundError:
                    pass  # a completed reply may disappear during discovery
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return sorted(roots), ("A NeoCore home served by this environment could not be established. "
                               "Updates are notify-only; resolve its service home or registration "
                               "before changing the installation.")
    return sorted(roots), ""


def _known_settings(root: Path) -> None:
    for name in (STATE, LEGACY_STATE):
        try:
            value = json.loads((root / name).read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        if not isinstance(value, dict) or int(value.get("store_format") or 1) < 1:
            raise ValueError("unknown home settings or store format")
        for key in (*ENV_MAPS, "releases", "yanked", "wheels", "authorized_wheels"):
            if value.get(key) is not None and not isinstance(value[key], dict):
                raise ValueError("unknown updater records")
        for key in ("attempt", "spawns"):
            records = value.get(key) or {}
            rows = [records] if key == "attempt" and "env" in records else records.values()
            for row in rows:
                if not isinstance(row, dict) or int(row.get("count") or 0) < 0 or not math.isfinite(
                        float(row.get("at") or 0)):
                    raise ValueError("unknown updater counters")
        if value.get("mode") is not None and value["mode"] not in MODES:
            raise ValueError("unknown update mode")
        for key in ("pin", "failed"):
            if value.get(key) and (not isinstance(value[key], str) or parse(value[key]) is None):
                raise ValueError("unknown version restriction")
        if value.get("skip") is not None and (not isinstance(value["skip"], list) or any(
                not isinstance(version, str) or parse(version) is None for version in value["skip"])):
            raise ValueError("unknown skipped versions")
        if value.get("hosts") is not None:
            if not isinstance(value["hosts"], dict) or any(
                    not isinstance(row, dict) for row in value["hosts"].values()):
                raise ValueError("unknown host observations")
            for row in value["hosts"].values():
                if any(not math.isfinite(float(row.get(key) or 0)) for key in ("seen", "turn_signals")):
                    raise ValueError("unknown host observation time")
        if value.get("idle_minutes") is not None and (not math.isfinite(float(value["idle_minutes"]))
                                                       or float(value["idle_minutes"]) < 0):
            raise ValueError("unknown idle interval")


def _scope_state(home: Path, state: State | None = None) -> State:
    """A read-only view; conservative preferences and host evidence from every served home."""
    state = dict(_read(home) if state is None else state)
    roots, reason = _served_homes(home)
    if reason:
        state.update(mode="notify", hosts={}, served_homes=[str(root) for root in roots], homes_reason=reason)
        return state
    states = [(root, state if root == home.resolve() else _read(root)) for root in roots]
    state["hosts"] = {(host if root == home.resolve() else f"{root}/{host}"): row
                      for root, source in states for host, row in (source.get("hosts") or {}).items()}
    choices = [source.get("mode") for _, source in states]
    if reason:
        state["mode"] = "notify"
    elif "off" in choices:
        state["mode"] = "off"
    elif "notify" in choices:
        state["mode"] = "notify"
    elif any(source.get("mode") == "auto" and source.get("auto_opt_in") for _, source in states):
        state.update(mode="auto", auto_opt_in=True)
    state["served_homes"], state["homes_reason"] = [str(root) for root in roots], reason
    return state


def _format_floor(home: Path) -> int:
    roots, _ = _served_homes(home)
    return max(DATA_FORMAT, *(store_format(root) for root in roots))


def _renew_sync_locks(home: Path) -> None:
    from neocore.assistant import memory as dev

    roots = _LOCKED_HOMES.get() or _served_homes(home)[0]
    for path in [_bindings().with_suffix(".lock"), *(root / FOLDER / "apply.lock" for root in roots)]:
        try:
            if _lock_holder(path) == os.getpid():
                os.utime(path)
        except OSError:
            pass
    for root in roots:
        dev._renew_sync(root / "sync.lock")


def _reserve_formats(home: Path, number: int) -> None:
    for root in _LOCKED_HOMES.get() or _served_homes(home)[0]:
        record_store_format(root, number)


def _stop_daemons(home: Path) -> bool:
    return all(stop_daemon(root) for root in _LOCKED_HOMES.get() or _served_homes(home)[0])


def _backup_homes(home: Path, current: str, target: str) -> dict[str, str]:
    backups: dict[str, str] = {}
    try:
        for root in _LOCKED_HOMES.get() or _served_homes(home)[0]:
            path = backup_memory(root, current, target)
            if not path and (root / "neocore.db").exists():
                raise OSError("a served home's backup was not produced")
            backups[str(root)] = str(path) if path else ""  # an empty home has no database to back up
    except Exception:
        for path in backups.values():
            if path:
                Path(path).unlink(missing_ok=True)
        raise
    return backups


def idle_minutes(state: State) -> float:
    for value in (os.environ.get("NEOCORE_UPDATE_IDLE_MINUTES"), state.get("idle_minutes")):
        try:
            if value is not None and float(value) >= 0:
                return float(value)
        except (TypeError, ValueError):
            pass
    return float(IDLE_MINUTES)


def env_key() -> str:
    """This Python environment: notices, rollback targets and journals are kept per environment
    (Hermes's Python and NeoCore's own may share one memory folder). One environment has one
    key however its path is spelled: on Windows an 8.3 short name counts as its long name."""
    prefix = _long_path(os.path.abspath(sys.prefix))
    return hashlib.sha256(os.path.normcase(prefix).encode()).hexdigest()[:12]


def _long_path(path: str) -> str:
    """Windows: the long spelling of an existing path (an 8.3 short name such as
    ``PROGRA~1`` names the same folder as ``Program Files``). Elsewhere, or when it cannot
    be read, the path as given."""
    if os.name != "nt" or "~" not in path:
        return path
    try:
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetLongPathNameW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
        kernel.GetLongPathNameW.restype = wintypes.DWORD
        size = kernel.GetLongPathNameW(path, None, 0)
        if not size:
            return path
        buffer = ctypes.create_unicode_buffer(size)
        done = kernel.GetLongPathNameW(path, buffer, size)
        return buffer.value if 0 < done < size else path
    except (OSError, AttributeError, ValueError):
        return path


def _notice(state: State, text: str) -> None:
    state.setdefault("notices", {})[env_key()] = text


def take_notice(home: Path) -> str:
    """This environment's pending one-line notice, shown once."""
    state = _read(home)
    if not (state.get("notices") or {}).get(env_key()):
        return ""
    try:
        with _editing(home) as state:
            return str((state.get("notices") or {}).pop(env_key(), "") or "")
    except OSError:
        return ""


def log(home: Path, event: str, **fields: Any) -> None:
    """One line in ``updates/log.jsonl``: what the updater did and why."""
    row = {"at": _iso(), "event": event, "home": str(home.resolve()), **fields}
    try:
        with _environment_edit() as environment:
            environment["events"] = [*(environment.get("events") or []), row][-64:]
            environment["env"] = env_key()
            if not environment.get("read_only_unmanaged"):
                _dump(_environment_path(), environment)
    except OSError:
        pass  # logging must never lose a journal or interrupt repair
    path = home / FOLDER / "log.jsonl"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > LOG_BYTES:
            path.replace(path.with_name("log.1.jsonl"))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
    except OSError:
        pass


def history(home: Path, count: int = 8) -> list[dict[str, Any]]:
    try:
        if rows := _environment_state().get("events"):
            return list(rows[-count:])
    except OSError:
        pass
    try:
        lines = (home / FOLDER / "log.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows = []
    for line in lines[-count:]:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def _iso(at: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(at))


# -- activity (the idle gate) ---------------------------------------------------------------------


def touch_activity(home: Path) -> None:
    """Mark the assistant as in use now: a prompt, a reply or a memory tool call."""
    try:
        register_served_home(home)
    except OSError:
        return  # hooks fail open, but never publish activity for an unregistered home
    try:
        (home / ACTIVITY).touch()
    except OSError:
        try:
            home.mkdir(parents=True, exist_ok=True)
            (home / ACTIVITY).touch()
        except OSError:
            pass


def idle_seconds(home: Path, now: float | None = None) -> float:
    """Seconds since the assistant was last in use. Never marked yet (a new install, or a host
    whose hooks do not reach this file): the clock starts now, so an update still waits."""
    try:
        last = (home / ACTIVITY).stat().st_mtime
    except OSError:
        touch_activity(home)
        return 0.0
    return max(0.0, (time.time() if now is None else now) - last)


_IMPORTED = time.time()


def _chat(session: str) -> str:
    return hashlib.sha256((session or "-").encode("utf-8", "replace")).hexdigest()[:24]


def _sent(path: Path) -> float | None:
    """When the prompt a mark stands for was sent (from its name)."""
    _, _, ns = path.name.partition("-")
    return int(ns) / 1e9 if ns.isdigit() else None


def _register_for_hook(home: Path) -> None:
    """Hooks fail open: a home this environment cannot register keeps updates notify-only;
    it never costs a prompt its recall or a reply its upload."""
    try:
        register_served_home(home)
    except OSError:
        pass


def turn_started(home: Path, session: str, at: float | None = None) -> float:
    """A prompt was sent in chat ``session``: no update until its reply ends. A reply can work
    for many minutes (commands, edits) without one memory call, so the idle clock alone would
    let an update in half way through it. Returns the time the mark carries."""
    _register_for_hook(home)
    at = time.time() if at is None else at
    path = home / FOLDER / TURNS / f"{_chat(session)}-{int(at * 1e9)}"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    except OSError:
        pass
    return at


def turn_ended(home: Path, session: str, upto: float | None = None) -> None:
    """The reply in chat ``session`` whose prompt was sent at or before ``upto`` (default: now)
    has ended: its mark, and any older one of that chat (a reply interrupted before it), go. A
    hook passes the time its own process started (``process_started``): a reply hook the host
    runs in the background may finish after the next prompt's hook, whose mark must stay."""
    _register_for_hook(home)
    limit = int((time.time() if upto is None else upto) * 1e9)
    chat = _chat(session)
    try:
        marks = list((home / FOLDER / TURNS).glob(f"{chat}*"))
    except OSError:
        return
    for path in marks:
        name, _, ns = path.name.partition("-")
        if name == chat and (not ns or ns.isdigit() and int(ns) <= limit):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def process_started() -> float:
    """When this process started, by the system clock: for a hook, when the host fired its
    event. Where the system cannot say, when NeoCore's updater was loaded."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            kernel = ctypes.WinDLL("kernel32")
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [
                ctypes.POINTER(wintypes.FILETIME)] * 4
            times = [wintypes.FILETIME() for _ in range(4)]
            if kernel.GetProcessTimes(kernel.GetCurrentProcess(),
                                      *(ctypes.byref(t) for t in times)):
                ticks = times[0].dwHighDateTime << 32 | times[0].dwLowDateTime
                return ticks / 10_000_000 - 11_644_473_600  # 100 ns steps since 1601
        elif sys.platform.startswith("linux"):
            fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
            boot = next(float(line.split()[1]) for line in
                        Path("/proc/stat").read_text().splitlines() if line.startswith("btime "))
            return boot + int(fields[19]) / os.sysconf("SC_CLK_TCK")
        elif sys.platform == "darwin":
            import ctypes

            # kinfo_proc starts with extern_proc's p_un.__p_starttime (struct timeval).
            # Ask for the whole record's size; only its stable start-time prefix is needed.
            class Timeval(ctypes.Structure):
                _fields_ = [("seconds", ctypes.c_long), ("microseconds", ctypes.c_int)]

            sysctl = ctypes.CDLL(None, use_errno=True).sysctl
            sysctl.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_uint, ctypes.c_void_p,
                              ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t]
            sysctl.restype = ctypes.c_int
            mib = (ctypes.c_int * 4)(1, 14, 1, os.getpid())  # KERN_PROC_PID
            size = ctypes.c_size_t()
            if sysctl(mib, 4, None, ctypes.byref(size), None, 0) == 0 and \
                    ctypes.sizeof(Timeval) <= size.value <= 1_000_000:
                record = ctypes.create_string_buffer(size.value)
                if sysctl(mib, 4, record, ctypes.byref(size), None, 0) == 0 and \
                        size.value >= ctypes.sizeof(Timeval):
                    started = Timeval.from_buffer(record)
                    if started.seconds > 0 and 0 <= started.microseconds < 1_000_000:
                        return started.seconds + started.microseconds / 1_000_000
    except Exception:  # noqa: BLE001 - the time this module was loaded is close
        pass
    return _IMPORTED


def open_turns(home: Path, now: float | None = None) -> int:
    """Replies in progress on this machine. A mark older than ``TURN_SECONDS`` is a reply that
    ended without its reply hook (interrupted): it is removed and no longer counts."""
    now = time.time() if now is None else now
    count = 0
    try:
        marks = list((home / FOLDER / TURNS).iterdir())
    except OSError:
        return 0
    for path in marks:
        try:
            info = path.stat()
        except OSError:
            continue
        if not stat.S_ISREG(info.st_mode):
            continue
        sent = _sent(path)
        age = now - (info.st_mtime if sent is None else sent)
        if abs(age) < TURN_SECONDS:
            count += 1
        else:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                count += 1  # held open elsewhere: counted until it can be cleared
    return count


# -- the index ------------------------------------------------------------------------------------


def read_index(data: dict[str, Any]) -> State:
    """PyPI's simple index (JSON) as ``{"releases": {version: wheel}, "yanked": {version:
    wheel}}``: stable versions with a wheel only. A yanked wheel is never installed by choice,
    but it is still kept as the way back while someone is on it."""
    from urllib.parse import urljoin

    found_: dict[str, dict[str, dict[str, str]]] = {"releases": {}, "yanked": {}}
    for item in data.get("files") or []:
        if not isinstance(item, dict):
            continue
        found = WHEEL.fullmatch(str(item.get("filename") or ""))
        if not found or parse(found["version"]) is None:
            continue
        sha = str((item.get("hashes") or {}).get("sha256") or "").lower()
        url = urljoin(INDEX, str(item.get("url") or ""))
        if not (re.fullmatch(r"[0-9a-f]{64}", sha) and url.startswith("https://")):
            continue
        found_["yanked" if item.get("yanked") else "releases"][found["version"]] = {
            "file": found.group(0), "url": url, "sha256": sha,
            "python": str(item.get("requires-python") or "")}
    for version in found_["releases"]:
        found_["yanked"].pop(version, None)
    return dict(found_)


def _wheel(state: State, version: str) -> dict[str, str] | None:
    """Where ``version``'s wheel is, yanked or not."""
    for group in ("releases", "yanked"):
        wheel = (state.get(group) or {}).get(version)
        if isinstance(wheel, dict):
            return wheel
    return None


def fetch_index(opener: Callable[..., Any] | None = None) -> State | None:
    """Today's releases from PyPI, or None (offline, PyPI busy: try again another day). The
    request carries nothing but the package name."""
    import urllib.request

    request = urllib.request.Request(INDEX, headers={"Accept": ACCEPT,
                                                     "User-Agent": f"neocore/{installed()}"})
    try:
        with (opener or urllib.request.urlopen)(request, timeout=FETCH_SECONDS) as response:
            data = json.loads(response.read(5_000_000))
    except Exception:  # noqa: BLE001
        return None
    return read_index(data) if isinstance(data, dict) else None


def latest(state: State) -> str | None:
    return max((v for v in (state.get("releases") or {}) if parse(v)), key=parse, default=None)


def choose(state: State, current: str, *, python: tuple[int, ...] | None = None,
           skip: bool = True) -> str | None:
    """The release this environment should be on, when it is not ``current``: the pin, else the
    newest usable release, or the newest one at all when ``current`` was yanked."""
    if state.get("legacy_pin_conflict"):
        return None
    releases = state.get("releases") or {}
    held = {*(state.get("skip") or []), state.get("failed")}
    usable = [v for v, wheel in releases.items()
              if parse(v) and python_ok(wheel.get("python"), python)]
    pin = state.get("pin")
    if pin:
        if skip and pin in held:
            return None  # it failed here: only `neocore update` tries it again
        return pin if pin in usable and parse(pin) != parse(current) else None
    if skip:
        usable = [v for v in usable if v not in held]
    best = max(usable, key=parse, default=None)
    if best is None or best == current:
        return None
    if current in (state.get("yanked") or []):
        return best  # never left on a release its maintainer pulled
    return best if newer(best, current) else None


# -- where NeoCore runs ---------------------------------------------------------------------------

HERMES = ("Hermes runs its own copy: `hermes plugins update neocore`, then `hermes gateway "
          "restart` when no one is talking to your assistant")


def _direct_url() -> dict[str, Any]:
    try:
        raw = metadata.distribution(PACKAGE).read_text("direct_url.json")
        value = json.loads(raw) if raw else {}
    except (metadata.PackageNotFoundError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _has(name: str) -> bool:
    try:
        metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return False
    return True


PINNED_BY = "NEOCORE_PINNED_BY"  # a pinning host's name, for the NeoCore processes it starts
# Set in-process by a host that loads NeoCore as a pinned plugin (the Hermes plugin sets "hermes").
# Not an environment variable there: the host's other children (its terminal commands, a pipx
# NeoCore they run) must keep their own update rules.
pinned_by = ""


def environment() -> tuple[str | None, str]:
    """How NeoCore may update itself here (``pipx``, ``uv-tool``, ``venv``), or None and why
    not. It replaces itself only in an environment that is NeoCore's own. A host that pins its
    copy (``pinned_by``, or ``NEOCORE_PINNED_BY`` in a process it started) is never replaced,
    even where the ``hermes-agent`` package metadata cannot be seen (a source checkout)."""
    pinned = (pinned_by or os.environ.get(PINNED_BY, "")).strip().lower()
    if pinned:
        return None, HERMES if pinned == "hermes" else (
            f"{pinned} pins this copy: update it the way {pinned} updates its plugins")
    if not _has(PACKAGE):
        return None, "it is not installed as a package here"
    direct = _direct_url()
    url = str(direct.get("url") or "").lower().removesuffix(".git").rstrip("/")
    if (direct.get("dir_info") or {}).get("editable"):
        return None, "this copy is a source checkout: pull and reinstall it"
    if direct.get("vcs_info") and not url.endswith(REPO):
        return None, "this copy was installed from a git repository: reinstall it from there"
    if _has("hermes-agent"):
        return None, HERMES
    kind = _owned_environment()
    if url.startswith("file:") and not (kind and _managed_repair_origin(direct)):
        return None, "this copy was installed from a local file: reinstall it the same way"
    return (kind, "") if kind else (None,
        "it is installed in a Python environment NeoCore does not own: update it "
        "there with `pip install -U neocore-memory`")


def _owned_environment() -> str | None:
    prefix = Path(sys.prefix)
    try:
        receipt = json.loads((prefix / "pipx_metadata.json").read_text(encoding="utf-8"))
        name = str((receipt.get("main_package") or {}).get("package") or "")
        if re.sub(r"[-_.]+", "-", name).lower() == PACKAGE:
            return "pipx"
    except (OSError, ValueError, AttributeError):
        pass
    try:
        # The tool's own package is the first requirement; later ones came with `--with`, and
        # such an environment belongs to that other tool.
        found = re.search(r'requirements\s*=\s*\[\s*\{\s*name\s*=\s*"([^"]+)"',
                          (prefix / "uv-receipt.toml").read_text(encoding="utf-8"))
        if found and re.sub(r"[-_.]+", "-", found.group(1)).lower() == PACKAGE:
            return "uv-tool"
    except OSError:
        pass
    own = Path.home() / ".neocore" / "venv"
    if (prefix / OWNED).exists() or os.path.normcase(os.path.abspath(prefix)) == \
            os.path.normcase(os.path.abspath(own)):
        return "venv"
    return None


def _managed_repair_origin(direct: State) -> bool:
    """Only an exact, journal-authorized cached wheel may retain managed local provenance."""
    from neocore.assistant import memory

    roots, unknown = _served_homes(memory.HOME)
    return not unknown and any(_repair_origin_at(root, direct) for root in roots)


def _repair_origin_at(home: Path, direct: State) -> bool:
    from urllib.parse import urlsplit
    from urllib.request import url2pathname

    receipts = list((_read(home).get("authorized_wheels") or {}).values())
    receipts += [(_read(home).get("repair_origins") or {}).get(env_key()) or {},
                 _json(_journal(home)).get("repair_wheel") or {}]
    version = installed_version()
    info = direct.get("archive_info") or {}
    actual = (info.get("hashes") or {}).get("sha256") or str(info.get("hash") or "").removeprefix(
        "sha256=")
    parts = urlsplit(str(direct.get("url") or ""))
    # uv records archive_info={} for a local wheel. The exact authorized path and the
    # still-verified cached bytes remain mandatory; reject any recorded hash that disagrees.
    if parts.scheme != "file" or parts.netloc not in ("", "localhost"):
        return False
    try:
        origin = Path(url2pathname(parts.path)).resolve()
        return any(receipt.get("version") == version and
                   (not actual or actual == receipt.get("sha256")) and
                   _verified_receipt(home, receipt) == origin for receipt in receipts)
    except (OSError, ValueError):
        return False


def _verified_receipt(home: Path, receipt: State) -> Path | None:
    name, digest = str(receipt.get("file") or ""), str(receipt.get("sha256") or "")
    found = WHEEL.fullmatch(name)
    if not found or found["version"] != receipt.get("version") or not re.fullmatch(r"[0-9a-f]{64}", digest):
        return None
    try:
        path = Path(receipt.get("path") or home / FOLDER / "wheels" / name).resolve()
        roots, unknown = _served_homes(home)
        if unknown or path.name != name or not any(
                path.parent == (root / FOLDER / "wheels").resolve() for root in roots):
            return None
        return path if _sha256(path) == digest else None
    except (OSError, ValueError, TypeError):
        return None


def managed() -> str | None:
    """Why this copy must not replace itself, or None when it may (0.3.11-0.3.15 name)."""
    kind, why = environment()
    return None if kind else why


# -- the decision (local, every sync and every minute of the warm daemon) -----------------------


@_state_operation
def check(home: Path, *, force: bool = False, network: bool = True,
          fetch: Callable[[], State | None] | None = None,
          spawn: Callable[[], None] | None = None, now: float | None = None) -> dict[str, Any]:
    """Ask PyPI when a day has passed (``force``: now; ``network=False``: never), then decide
    for this environment. Never installs in this process: an update due now is handed to a
    background ``neocore update apply --auto`` (``spawn``), which waits for idle itself."""
    now = time.time() if now is None else now
    state = _read(home)
    scope = _scope_state(home, state)
    if scope["homes_reason"]:
        return {"status": "available", "current": installed(), "message": scope["homes_reason"]}
    if mode(scope) == "off":
        return {"status": "off"}
    last = float(state.get("safe_checked_at") or 0)
    # A check dated in the future (the clock was set back) is due now, not in days.
    if network and (force or now - last >= CHECK_EVERY or last > now):
        with _editing(home) as state:
            state["safe_checked_at"] = now  # separate from the legacy copy's daily clock
        found = (fetch or fetch_index)()
        if found is None:
            return {"status": "unreachable", "current": installed()}
        with _editing(home) as state:
            state.update(found, safe_checked_at=now, latest=latest(found))
    return decide(home, state, now=now, spawn=spawn)


def _transactions(home: Path) -> list[tuple[Path, State]]:
    """Discover the installation's transactions, retaining each originating home."""
    roots, unknown = _served_homes(home)
    if unknown:
        raise BlockingIOError(unknown)
    pending = []
    for root in roots:
        try:
            entry = json.loads(_journal(root).read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            raise BlockingIOError("An update journal cannot be read; nothing will be installed.") from None
        if not isinstance(entry, dict) or entry.get("env") != env_key() or not any(
                isinstance(entry.get(key), str) and parse(entry[key]) for key in ("from", "to")):
            raise BlockingIOError("An update journal cannot be established; nothing will be installed.")
        pending.append((root, entry))
    return pending


def _pending(home: Path) -> State:
    return next((entry for _, entry in _transactions(home)), {})


def decide(home: Path, state: State, *, now: float, spawn: Callable[[], None] | None = None
           ) -> dict[str, Any]:
    current = installed()
    scope = _scope_state(home, state)
    if scope["homes_reason"]:
        return {"status": "available", "current": current, "message": scope["homes_reason"]}
    if state.get("legacy_pin_conflict"):
        message = ("The legacy pin conflicts with this updater's pin. No update is installed; "
                   "resolve it with `neocore update pin VERSION` or `neocore update unpin`.")
        _say(home, message)
        return {"status": "waiting", "current": current, "reason": message, "message": message}
    if current and ((state.get("versions") or {}).get(env_key()) != current or
                    env_key() in (state.get("old_copies") or {}) and not older_than_safe(current)):
        with _editing(home) as state:
            _now_on(state, current)
    transactions = _transactions(home)
    origin, pending = transactions[0] if transactions else (home, {})
    if len(transactions) > 1:
        return {"status": "waiting", "current": current, "reason":
                "Multiple interrupted transactions need manual repair; their order cannot be established."}
    target = choose(state, current)
    if target is None and not pending:
        return {"status": "current", "current": current}
    kind, why = environment()
    if pending:
        if reason := _recovery_eligibility(origin, pending):
            return {"status": "available", "current": current, "message": reason}
        kind = kind or "recovery"  # an owned, journal-authorized repair may restore missing metadata
    if target is not None and (kind is None or mode(scope) != "auto"):
        how = why if kind is None else scope.get("homes_reason") or "`neocore update` installs it"
        message = f"NeoCore {target} is out (you have {current}): {how}."
        if (state.get("told") or {}).get(env_key()) != target:
            with _editing(home) as state:
                state.setdefault("told", {})[env_key()] = target
                _notice(state, message)
        return {"status": "available", "current": current, "latest": target, "message": message}
    held = (state.get("format_holds") or {}).get(env_key()) or {}
    if target and not pending and held.get("target") == target and \
            held.get("store_format") == _format_floor(home):
        return {"status": "available", "current": current, "latest": target,
                "message": str(held["message"])}
    if target and (state.get("format_notices") or {}).get(env_key()) == target:
        return {"status": "available", "current": current, "latest": target,
                "message": "This release changes the memory format; run `neocore update` "
                           "by hand after coordinating every reader of this store."}
    if kind is None or mode(scope) != "auto":
        return {"status": "current", "current": current}
    # A run that stopped half way is finished first: its tries are what count.
    goal = str(pending.get("to") or pending.get("from") or "") if pending else str(target)
    wait = waiting(home, state, goal, now) or (SYNC_WAIT if any(
        sync_busy(root) for root in _served_homes(home)[0]) else "") \
        or _spawns_wait(state, goal, now)
    if not wait and not pending:
        wait = _gate(home, auto=True, current=current, target=goal, now=now)
    if not wait and installing(home):
        wait = "an update is being installed"
    if wait:
        return {"status": "waiting", "current": current, "latest": goal, "reason": wait}
    with _editing(home) as state:
        before = _spawns(state)
        count = int(before.get("count") or 0) + 1 if before.get("target") == goal else 1
        state.setdefault("spawns", {})[env_key()] = {"target": goal, "count": count, "at": now}
    (spawn or spawn_apply)()
    return {"status": "applying", "current": current, "latest": goal}


def _spawns(state: State) -> dict[str, Any]:
    found = (state.get("spawns") or {}).get(env_key())
    return found if isinstance(found, dict) else {}


def _spawns_wait(state: State, target: str, now: float) -> str:
    """Background runs started for ``target`` that ended without an outcome (they stopped, or
    could not finish an earlier update) are started less and less often, then no more."""
    record = _spawns(state)
    if record.get("target") != target:
        return ""
    count = int(record.get("count") or 0)
    if count >= MAX_SPAWNS:
        return (f"{count} update runs for {target} ended without installing or failing it; "
                "`neocore update` tries now and says why")
    if now - float(record.get("at") or 0) < SPAWN_GAP * 2 ** max(0, count - 1):
        return "an update run started a short while ago"
    return ""


def _settled(home: Path) -> None:
    """A run reached an outcome (installed, failed and counted, nothing to do, or waiting for
    idle): background runs start again at the usual pace."""
    if _spawns(_read(home)):
        with _editing(home) as state:
            (state.get("spawns") or {}).pop(env_key(), None)


def sync_busy(home: Path) -> bool:
    """Read the sync gate without claiming it or changing its owner's lock. Match the sync
    lock's expiry and empty-file grace; the apply process still claims it to close the race."""
    from neocore.assistant import memory as dev

    lock = home / "sync.lock"
    try:
        age = time.time() - lock.stat().st_mtime
        text = lock.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    holder = int(text) if text.isdigit() else 0
    return age < dev.SYNC_LOCK_SECONDS and (holder == 0 or dev._alive(holder))


def busy(home: Path, state: State, now: float) -> str:
    roots, reason = _served_homes(home)
    if reason:
        return reason
    need = max(idle_minutes(state), *(idle_minutes(_read(root)) for root in roots))
    for root in roots:
        source = dict(state if root == home.resolve() else _read(root), idle_minutes=need)
        if reason := _busy_one(root, source, now):
            return reason if root == home.resolve() else f"{root}: {reason}"
    return ""


def _busy_one(home: Path, state: State, now: float) -> str:
    """Why the assistant counts as in use now ("" when it is idle): a reply in progress in any
    chat, or a prompt, reply or memory call in the last ``idle_minutes``."""
    turns = open_turns(home, now)
    if turns:
        return (f"a reply is in progress in {turns} chat{'s' if turns > 1 else ''}; it installs "
                "once your assistant is idle")
    idle, need = idle_seconds(home, now), idle_minutes(state) * 60
    if idle < need:
        return (f"your assistant was in use {int(idle // 60)} min ago; it installs after "
                f"{int(need // 60)} idle minutes")
    return ""


def waiting(home: Path, state: State, target: str, now: float) -> str:
    """Why an automatic install must wait now ("" when it may go ahead)."""
    reason = busy(home, state, now)
    if reason:
        return reason
    tried = _attempt(state)
    if tried.get("version") == target:
        if int(tried.get("count") or 0) >= MAX_TRIES:
            return f"{target} failed to install {MAX_TRIES} times; `neocore update` tries again"
        if now - float(tried.get("at") or 0) < RETRY_EVERY:
            return "the last try failed; trying again later"
    return ""


def spawn_apply() -> None:
    """``neocore update apply --auto`` in a process of its own, without a window and without
    any API key (it needs none)."""
    from neocore import llm

    exe = Path(sys.executable)
    windowless = exe.with_name("pythonw.exe")
    python = str(windowless) if os.name == "nt" and windowless.exists() else str(exe)
    flags = _NO_WINDOW | 0x00000200 if os.name == "nt" else 0  # NO_WINDOW | NEW_PROCESS_GROUP
    installer = {k: v for k, v in os.environ.items() if k.upper().startswith(("PIP_", "UV_"))}
    subprocess.Popen(  # noqa: S603
        [python, "-m", "neocore", "update", "apply", "--auto"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=flags, start_new_session=os.name != "nt",
        env=llm.child_env(**installer))


# -- apply ----------------------------------------------------------------------------------------


def _journal(home: Path, env: str | None = None) -> Path:
    """The journal of an update under way in one environment (each has its own)."""
    return home / FOLDER / f"pending-{env or env_key()}.json"


def _stale(path: Path, seconds: float = STALE_SECONDS) -> bool:
    try:
        return time.time() - path.stat().st_mtime > seconds
    except OSError:
        return True


def _running(home: Path, entry: dict[str, Any], path: Path | None = None) -> bool:
    """Whether the process a journal names is still at it: alive, and its journal written
    recently (after a restart another process may have its id)."""
    from neocore.assistant import memory as dev

    return dev._alive(int(entry.get("pid") or 0)) and not _stale(path or _journal(home))


def installing(home: Path) -> bool:
    """True while an update is being installed on this machine, in any environment that uses
    this memory folder (its journal names a live process): the warm daemon they share is not
    started, and open chats do not switch yet."""
    from neocore.assistant import memory as dev

    roots, unknown = _served_homes(home)
    if unknown:
        return True
    for root in roots:
        lock = root / FOLDER / "apply.lock"
        if (holder := _lock_holder(lock)) and dev._alive(holder) and not _stale(lock):
            return True
        for path in (root / FOLDER).glob("pending-*.json"):
            entry = dev._read_json(path)
            if entry and _running(root, entry, path):
                return True
    return False


def _progress(home: Path, entry: dict[str, Any], stage: str) -> None:
    """The journal names the step under way; writing it also shows the run is alive."""
    entry["stage"] = stage
    _dump(_journal(home), entry)
    _renew_sync_locks(home)
    if receipt := entry.get("repair_wheel"):
        if (_read(home).get("repair_origins") or {}).get(env_key()) != receipt:
            with _editing(home) as state:
                state.setdefault("repair_origins", {})[env_key()] = receipt
    for receipt in (entry.get("repair_wheel"), entry.get("target_wheel")):
        if receipt and (path := _verified_receipt(home, receipt)):
            with _editing(home) as state:
                state.setdefault("authorized_wheels", {})[str(path)] = receipt
    try:
        os.utime(home / FOLDER / "apply.lock")
    except OSError:
        pass


@contextlib.contextmanager
def _installation_locks(home: Path) -> Iterator[str]:
    """Serialize discovery, then acquire every home's updater and sync locks in path order."""
    from neocore.assistant import memory as dev

    environment_lock = _bindings().with_suffix(".lock")
    try:
        environment_lock.parent.mkdir(parents=True, exist_ok=True)
        claimed = dev._claim_daemon(environment_lock, max_age=STALE_SECONDS)
    except OSError:
        yield "The environment's update lock could not be taken; nothing was changed."
        return
    if not claimed:
        yield "Another update is running."
        return
    locks: list[Path] = []
    syncs: list[Path] = []
    ready = False
    try:
        roots, reason = _served_homes(home)
        if reason:
            yield reason
            return
        for root in roots:
            lock = root / FOLDER / "apply.lock"
            lock.parent.mkdir(parents=True, exist_ok=True)
            if not dev._claim_daemon(lock, max_age=STALE_SECONDS):
                yield "Another update is running."
                return
            locks.append(lock)
        for root in roots:
            sync = root / "sync.lock"
            if not dev._claim_sync(sync):
                yield SYNC_WAIT
                return
            syncs.append(sync)
        for root in roots:
            _binding(root)  # a restarted service can recognize an already locked, known home
        token = _LOCKED_HOMES.set(tuple(roots))
        try:
            ready = True
            yield ""
        finally:
            _LOCKED_HOMES.reset(token)
    except OSError:
        if ready:
            raise
        yield "A served home's update locks or registration could not be written; nothing was changed."
    finally:
        for sync in reversed(syncs):
            dev._release_sync(sync)
        for lock in reversed(locks):
            _unlock(lock)
        _unlock(environment_lock)


def _under_installation_locks(operation: Callable[..., Any]) -> Callable[..., Any]:
    """The low-level repair/install APIs retain the same safety scope when called directly."""
    @wraps(operation)
    def guarded(home: Path, *args: Any, **kwargs: Any) -> Any:
        if _LOCKED_HOMES.get() is not None:
            return operation(home, *args, **kwargs)
        with _installation_locks(home) as reason:
            if reason:
                return reason
            try:
                recovered = _recover_environment_locked(home)
            except BlockingIOError as error:
                return str(error)
            if recovered.get("recovery_waiting") or recovered.get("recovery_failed"):
                return recovered.get("recovery_waiting") or recovered["recovery_failed"]
            return operation(home, *args, **kwargs)
    return guarded


def _lock_holder(path: Path) -> int:
    try:
        text = path.read_text(encoding="utf-8").strip()
        return int(text) if text.isdigit() else 0
    except OSError:
        return 0


def _gate(home: Path, *, auto: bool, current: str, target: str, now: float,
          recovery: bool = False, transaction: State | None = None) -> str:
    if _disabled():
        return DISABLED
    roots, reason = _served_homes(home)
    if reason:
        return reason
    held = _LOCKED_HOMES.get()
    if held is not None and tuple(roots) != held:
        return "The served homes changed; retry with their locks before changing the installation."
    if held is not None:
        _renew_sync_locks(home)
        locks = [_bindings().with_suffix(".lock"), *(root / FOLDER / "apply.lock" for root in held),
                 *(root / "sync.lock" for root in held)]
        if any(_lock_holder(path) != os.getpid() for path in locks):
            return "An installation lock was lost; retry under every home's locks before changing the installation."
    if auto and mode(_scope_state(home)) != "auto":
        return "Automatic updates are no longer enabled."
    for root in roots:
        original = (transaction or {}).get("original_choices", {}).get(str(root))
        if original is None and root == home.resolve():
            original = transaction
        if reason := _choice_gate(_read(root), auto=auto, target=target,
                                  transaction={**transaction, **original}
                                  if transaction and original else None):
            return reason
    state = _read(home)
    if auto and not recovery and choose(state, current) != target:
        return "The selected release changed; this update is postponed."
    if auto and (reason := busy(home, state, max(now, time.time()))):
        return reason
    if held is not None and (wheel := _kept(home, target)):
        reader = data_format(wheel)
        if reader is None:
            return "The release's reader format is unknown."
        if reason := _reader_error(home, reader):
            return reason
    return ""


def _choice_gate(state: State, *, auto: bool, target: str, transaction: State | None) -> str:
    restoring = bool(transaction and transaction.get("from") == target and
                     "original_pin" in transaction)
    if restoring and transaction and (state.get("pin") != transaction["original_pin"] or
                                      mode(state) != transaction.get("original_mode")):
        return "The user's choice changed since this transaction; restoration is postponed."
    if state.get("legacy_pin_conflict") or not restoring and state.get("pin") and state["pin"] != target:
        return "The pin changed; this target is no longer permitted."
    if auto and (target in (state.get("skip") or []) or state.get("failed") == target):
        original_hold = transaction and (target in (transaction.get("original_skip") or []) or
                                         transaction.get("original_failed") == target)
        if not (restoring and original_hold):
            return "This release failed its checks and is no longer permitted automatically."
    return ""


def _original_choice(state: State) -> State:
    return {"original_pin": state.get("pin"), "original_mode": mode(state),
            "original_skip": list(state.get("skip") or []),
            "original_failed": state.get("failed")}


def _transaction_choices(home: Path, state: State) -> State:
    return {**_original_choice(state), "original_choices": {
        str(root): _original_choice(state if root == home.resolve() else _read(root))
        for root in _served_homes(home)[0]}}


def store_format(home: Path) -> int:
    """The shared store's conservative reader floor, independent of any environment."""
    state = _read(home)
    if state.get("_home_error"):
        raise RuntimeError("The store's format floor could not be established; resolve its "
                           "settings before opening memory.")
    return max(1, int(state.get("store_format") or 1))


def record_store_format(home: Path, number: int) -> None:
    """Reserve the highest format before code that may write it is allowed to run."""
    if store_format(home) < number:
        with _editing(home) as state:
            state["store_format"] = max(number, int(state.get("store_format") or 1))


def _reader_error(home: Path, reader: int) -> str:
    if reason := _served_homes(home)[1]:
        return reason
    floor = _format_floor(home)
    return (f"The shared memory store requires format {floor}; this release reads format "
            f"{reader}. It cannot be installed, even by hand, because it cannot read that "
            "memory. Use a compatible release, or restore a compatible backup separately.") \
        if reader < floor else ""


@_state_operation
def apply(home: Path, *, auto: bool = False, version: str | None = None,
          now: float | None = None) -> dict[str, Any]:
    """Install the release ``choose`` picks (or ``version``) here, check it, and put the old
    one back on any failure. ``auto``: the background run, which waits for idle."""
    # Everything this needs is imported before any file changes under it.
    from neocore.assistant import export  # noqa: F401
    if _disabled():
        return {"status": "off", "message": DISABLED}
    now = time.time() if now is None else now
    with _installation_locks(home) as reason:
        if reason:
            return {"status": "waiting" if reason == SYNC_WAIT else "busy",
                    "reason": reason, "message": f"NeoCore was not installed now: {reason}"}
        result = _apply_locked(home, auto=auto, version=version, now=now)
        if result["status"] not in ("broken", "waiting", "busy"):
            _settled(home)
        return result


def _apply_locked(home: Path, *, auto: bool, version: str | None, now: float
                  ) -> dict[str, Any]:
    if auto and mode(_scope_state(home)) != "auto":
        return {"status": "off"}
    recovered = _recover_environment_locked(home, auto=auto, now=now)
    if "recovery_waiting" in recovered:
        return {"status": "waiting", "current": installed(),
                "reason": recovered["recovery_waiting"]}
    if "recovery_failed" in recovered:
        return {"status": "broken", "current": installed(), **recovered,
                "message": recovered["recovery_failed"]}
    state = _read(home)
    if state.get("legacy_pin_conflict"):
        return {"status": "waiting", "current": installed(), "message":
                "The legacy pin conflicts with this updater's pin; resolve the pins first."}
    kind, why = environment()
    current = installed()
    target = version or choose(state, current, skip=auto)
    if not target or target == current:
        return {"status": "current", "current": current, **recovered}
    if kind is None:
        return {"status": "available", "current": current, "latest": target,
                "message": f"NeoCore {target} is out (you have {current}): {why}."}
    release = (state.get("releases") or {}).get(target)
    if release is None:
        return {"status": "unknown", "current": current, "message":
                f"{target} is not a release NeoCore can install (stable, not yanked, "
                "with a wheel); `neocore update check` reads the list again."}
    if auto and (wait := waiting(home, state, target, now)):
        return {"status": "waiting", "current": current, "latest": target, "reason": wait}
    def gate() -> str:
        return _gate(home, auto=auto, current=current, target=target, now=now)

    return _apply(home, kind, current, target, release, _wheel(state, current),
                  now=now, gate=gate, auto=auto, choice=state)


def _unlock(lock: Path) -> None:
    try:
        if lock.read_text(encoding="utf-8").strip() == str(os.getpid()):
            lock.unlink(missing_ok=True)
    except OSError:
        pass


def _apply(home: Path, kind: str, current: str, target: str, release: dict[str, str],
           old: dict[str, str] | None, *, now: float, gate: Callable[[], str], auto: bool = False,
           choice: State | None = None
           ) -> dict[str, Any]:
    original = _transaction_choices(home, _read(home) if choice is None else choice)
    backups: dict[str, str] = {}
    def renew() -> None:
        _renew_sync_locks(home)

    def deferred(reason: str) -> dict[str, Any]:
        _tried(home, target, now)
        log(home, "deferred", current=current, target=target, reason=reason)
        message = f"NeoCore {target} was not installed: {reason}."
        _say(home, message)
        return {"status": "deferred", "current": current, "latest": target,
                "message": message}

    def postponed(reason: str, backup: str = "") -> dict[str, Any]:
        if backup:  # taken for this try, which changed nothing
            for path in backups.values() or [backup]:
                if path:
                    Path(path).unlink(missing_ok=True)
        log(home, "postponed", current=current, target=target, reason=reason)
        return {"status": "waiting", "current": current, "latest": target, "reason": reason}

    wheel = keep_wheel(home, release)
    if wheel is None:
        return deferred("its wheel could not be downloaded and checked")
    stores = data_format(wheel)
    if stores is None:
        return deferred("its wheel could not be read")
    if reason := _reader_error(home, stores):
        with _editing(home) as state:
            state.setdefault("format_holds", {})[env_key()] = {
                "target": target, "store_format": _format_floor(home),
                "reader_format": stores, "message": reason}
            _notice(state, reason)
        return {"status": "available", "current": current, "latest": target, "message": reason}
    if auto and stores != DATA_FORMAT:
        message = (f"NeoCore {target} changes the memory format from {DATA_FORMAT} to {stores}. "
                   "Automatic updates never change the shared format. Coordinate every "
                   "environment that reads this memory, then run `neocore update` by hand.")
        with _editing(home) as state:
            state.setdefault("format_notices", {})[env_key()] = target
            _notice(state, message)
        return {"status": "available", "current": current, "latest": target, "message": message}
    if reason := gate():  # the downloads took a while: still idle?
        return postponed(reason)
    if old is None or keep_wheel(home, old) is None:
        return deferred(f"{current} could not be kept for rollback (it is not on PyPI, or "
                        "PyPI could not be reached), so nothing was changed")
    backup = ""
    if stores > DATA_FORMAT:
        try:
            backups = _backup_homes(home, current, target)
            backup = backups.get(str(home.resolve()), "")
        except Exception as error:  # noqa: BLE001 - no backup, no install
            return deferred(f"the memory could not be backed up first ({type(error).__name__})")
    repair = _repair_instructions(home, current)
    if reason := gate():  # last look before anything stops
        return postponed(reason, backup)
    entry = {"from": current, "to": target, "env": env_key(), "pid": os.getpid(),
             "started": _iso(now), "kind": kind, "backup": backup, "backups": backups,
             "format_from": DATA_FORMAT, "format_to": stores,
             "service_running": service_running(), **original,
             **repair}
    _progress(home, entry, "stop")
    log(home, "installing", current=current, target=target, kind=kind, backup=backup)
    if not _stop_daemons(home):
        _journal(home).unlink(missing_ok=True)
        reason = "the memory daemon did not stop, so its files could not be replaced"
        _say(home, f"NeoCore {target} is waiting: {reason}; it will try once the daemon exits.")
        return postponed(reason, backup)
    if reason := gate() or locked_launcher():
        _journal(home).unlink(missing_ok=True)
        _say(home, reason)
        return postponed(reason, backup)
    renew()
    _progress(home, entry, "install")
    stage, error = "install", install(home, target, gate=gate)
    if error is None:
        renew()
        _progress(home, entry, "check")
        stage, error = "check", verify(target)
        if error is None:
            error = entry_points_error()
    if error is None:
        _progress(home, entry, "restart")
        renew()
        _reserve_formats(home, stores)
        stage, error = "restart", _restart_recorded(home)
    if error is None:
        _done(home, current, target)
        prune_wheels(home, {current, target})
        log(home, "updated", previous=current, version=target, backup=backup)
        return {"status": "updated", "current": target, "previous": current,
                "message": f"NeoCore updated to {target} (was {current})."}
    log(home, "failed", current=current, target=target, stage=stage, error=error)
    if stage == "restart" and stores > DATA_FORMAT:
        # The memory server ran the new code, which may already have converted the memory:
        # the old code cannot read that, so it is not put back.
        _tried(home, target, now, last=True)
        message = (f"NeoCore {target} is installed but {error}. {current} was not put back by "
                   f"itself: {target} stores memory in a newer format that {current} cannot "
                   f"read. The memory from before the update is {backup or 'not kept'}. To go "
                   f"back: close your assistants and stop the memory server, run "
                   f"{manual_command(home, current)}, then `neocore restore` that file")
        _say(home, message)
        log(home, "held", version=target, reason="newer memory format")
        return {"status": "broken", "current": target, "message": message}
    back = put_back(home, current, gate=lambda: _gate(
        home, auto=auto, current=current, target=current, now=now, recovery=True, transaction=entry))
    if back is not None:
        _tried(home, target, now)
        message = (f"NeoCore {target} failed ({error}) and {current} could not be put back "
                   f"automatically ({back}). Run: {python_update_command([])}")
        _say(home, message)
        log(home, "rollback-failed", version=current, error=back)
        return {"status": "broken", "current": installed(), "message": message}
    _journal(home).unlink(missing_ok=True)
    _tried(home, target, now)  # an installer error is tried again later; a failed check is not
    if stage == "install":
        message = (f"NeoCore {target} could not be installed ({error}); {current} is still in "
                   "use and it is tried again later.")
    else:
        message = (f"NeoCore {target} did not pass its checks ({error}), so {current} was put "
                   "back. It is not installed automatically again.")
    with _editing(home) as state:
        if stage != "install":
            state["skip"] = sorted({*(state.get("skip") or []), target},
                                   key=lambda v: parse(v) or ())
        _now_on(state, current, left=target)
        _notice(state, message)
    log(home, "rolled-back", version=current, failed=target, stage=stage)
    return {"status": "failed", "current": current, "latest": target, "message": message}


def _done(home: Path, previous: str, version: str) -> None:
    """``version`` is in and checked: remember the way back and say so once."""
    with _editing(home) as state:
        state.setdefault("previous", {})[env_key()] = previous
        _set_attempt(state, None)
        (state.get("spawns") or {}).pop(env_key(), None)
        _now_on(state, version)
        _notice(state, f"NeoCore updated to {version} (was {previous}). Open chats switch to "
                       "it on their next memory call; `neocore update rollback` goes back.")
    _journal(home).unlink(missing_ok=True)


def _now_on(state: State, version: str, left: str = "") -> None:
    """This environment is on ``version`` now. On a release from before 0.4.0 its updater is
    the old one, which installs at once with no idle gate: it is kept from installing by itself
    (``_for_old_copies``), and from ever taking ``left`` again."""
    state.setdefault("versions", {})[env_key()] = version
    copies = state.setdefault("old_copies", {})
    if older_than_safe(version):
        copies[env_key()] = version
    else:
        copies.pop(env_key(), None)
    if not copies:
        state.pop("old_copies", None)


def _say(home: Path, message: str) -> None:
    with _editing(home) as state:
        _notice(state, message)


def _tried(home: Path, target: str, now: float, *, last: bool = False) -> None:
    """One more failed try at ``target`` in this environment (``last``: none by itself after
    this one)."""
    with _editing(home) as state:
        tried = _attempt(state)
        count = (int(tried.get("count") or 0) if tried.get("version") == target else 0) + 1
        _set_attempt(state, {"version": target, "at": now,
                             "count": MAX_TRIES if last else count})


@_state_operation
def recover(home: Path, *, auto: bool = False, now: float | None = None) -> dict[str, Any]:
    """Finish or repair a journal under the same updater and sync locks as apply."""
    if _disabled():
        return {"recovery_waiting": DISABLED}
    with _installation_locks(home) as reason:
        if reason:
            return {"recovery_waiting": reason}
        return _recover_environment_locked(home, auto=auto, now=now)


def _recover_environment_locked(home: Path, *, auto: bool = False,
                                now: float | None = None) -> State:
    pending = _transactions(home)
    if len(pending) > 1:
        return {"recovery_waiting": "Multiple interrupted transactions need their recorded manual "
                "repair commands reviewed; their order cannot be established safely."}
    if not pending:
        return {}
    root, entry = pending[0]
    return _recover_locked(root, auto=auto, now=now, entry=entry)


def _recovery_eligibility(home: Path, entry: State | None = None) -> str:
    kind, why = environment()
    if kind:
        return ""
    entry = _json(_journal(home)) if entry is None else entry
    # Lost distribution metadata is a repairable crash, not permission to replace a local
    # install. Require an owned environment and the original, still-verified journal wheel.
    receipt = entry.get("repair_wheel") or {}
    if not _has(PACKAGE) and not _has("hermes-agent") and _owned_environment() and \
            entry.get("env") == env_key() and receipt.get("version") == entry.get("from") and \
            _verified_receipt(home, receipt):
        return ""
    return f"NeoCore cannot repair this installation automatically: {why}. The journal was kept."


def _recover_locked(home: Path, *, auto: bool = False, now: float | None = None,
                    entry: State | None = None) -> dict[str, Any]:
    """An update that stopped half way (the machine went off) is finished or undone first.
    Where the new release stores memory in a newer format, it is finished, never undone: the
    new code may have run on the memory since. In the background run (``auto``) this waits for
    the same idle moment as an update; ``neocore update`` does it at once."""
    now = time.time() if now is None else now
    entry = _json(_journal(home)) if entry is None else entry
    if not entry:
        return {}
    if reason := _recovery_eligibility(home, entry):
        return {"recovery_waiting": reason}
    to, before = str(entry.get("to") or ""), str(entry.get("from") or "")

    def postponed(reason: str) -> dict[str, Any]:
        _dump(_journal(home), entry)  # a future run must still be able to claim this journal
        _say(home, reason)
        return {"recovery_waiting": reason}

    if auto:
        if reason := busy(home, _read(home), now):
            return {"recovery_waiting": reason}
        tried = _attempt(_read(home))
        if tried.get("version") == (to or before) and (
                int(tried.get("count") or 0) >= MAX_TRIES
                or now - float(tried.get("at") or 0) < RETRY_EVERY):
            return {"recovery_failed": f"an update to {to} stopped half way and could not be "
                                       "finished or undone; `neocore update` tries again"}
    # This run carries on the journal: while it works, an update counts as being installed.
    _progress(home, {**entry, "pid": os.getpid()}, str(entry.get("stage") or "install"))
    forward = int(entry.get("format_to") or 1) > int(entry.get("format_from") or 1)
    have = installed_version()
    restarting = False

    def gate(version: str) -> str:
        reason = _recovery_eligibility(home, entry) or _gate(
                       home, auto=auto, current=have, target=version, now=now, recovery=True,
                       transaction=entry)
        reader = int(entry.get("format_to" if version == to else "format_from") or 1)
        return reason or _reader_error(home, reader) or locked_launcher()

    def repair(version: str) -> str | None:
        return put_back(home, version, gate=lambda: gate(version))

    if reason := gate(to if have == to or forward else before):
        return postponed(reason)
    if to and have == to and verify(to) is None and entry_points_error() is None:
        restarting = True
        if reason := gate(to):
            return postponed(reason)
        _reserve_formats(home, int(entry.get("format_to") or 1))
        version, error = to, _restart_recorded(home)
    elif before and have == before and verify(before) is None and entry_points_error() is None:
        restarting = True
        if reason := gate(before):
            return postponed(reason)
        version, error = before, _restart_recorded(home)
    else:
        version = to if forward else before
        if reason := gate(version):
            return postponed(reason)
        error = repair(version) if version else \
            "no version recorded to finish or undo it with"
    if error is not None and restarting and not forward and before:
        # A successful install followed by a failed restart still needs the old code back.
        if reason := gate(before):
            return postponed(reason)
        version, error = before, repair(before)
    if error and (reason := gate(version)):
        return postponed(reason)
    if error is None:
        if version == to and before:
            if entry.get("stage") == "rollback":
                _left(home, before, now_on=to)  # what the user went back from stays held back
            else:
                _done(home, before, to)
        elif version:
            with _editing(home) as state:
                if to and to != version:
                    state["skip"] = sorted({*(state.get("skip") or []), to},
                                           key=lambda v: parse(v) or ())
                    _notice(state, f"An update to NeoCore {to} stopped half way; {version} "
                                   f"was put back and checked. {to} is not tried automatically again.")
                _now_on(state, version, left=to)
        _journal(home).unlink(missing_ok=True)
        log(home, "recovered", version=version)
        return {"recovered": version}
    _dump(_journal(home), entry)  # left for a later run, no longer this one's
    _tried(home, to or before, now)
    if forward:
        message = (f"An update to NeoCore {to} stopped half way and could not be finished "
                   f"({error}). {before} is not put back by itself: {to} stores memory in a "
                   f"newer format. Run: {python_update_command([])}")
    else:
        message = (f"An update to NeoCore {to} stopped half way and {before} could not be put "
                   f"back ({error}). Run: {python_update_command([])}")
    _say(home, message)
    log(home, "rollback-failed", version=version, error=error)
    return {"recovery_failed": message}


@_state_operation
def rollback(home: Path, version: str | None = None) -> dict[str, Any]:
    """Go back to the version this one replaced (or ``version``), now. The release left is not
    installed automatically again."""
    if _disabled():
        return {"status": "off", "message": DISABLED}
    if reason := locked_launcher():
        _say(home, reason)
        return {"status": "waiting", "reason": reason, "message": reason}
    with _installation_locks(home) as reason:
        if reason:
            return {"status": "busy", "message": reason}
        recovered = _recover_environment_locked(home)
        if recovered:
            if not recovered.get("recovered"):
                return {"status": "waiting", "message": recovered.get("recovery_waiting") or
                        recovered.get("recovery_failed")}
        kind, why = environment()
        if kind is None:
            return {"status": "not-managed", "message": f"NeoCore does not update this copy: {why}."}
        state, current = _read(home), installed()
        back = version or (state.get("previous") or {}).get(env_key())
        if not back or back == current:
            return {"status": "nothing", "message": "No earlier version is kept to go back to."}
        if _kept(home, back) is None:
            wheel = _wheel(state, back)
            if wheel is None or keep_wheel(home, wheel) is None:
                return {"status": "failed", "message": f"{back} is not kept here and could not "
                                                         "be downloaded."}
        if _kept(home, current) is None:
            previous = _wheel(state, current)
            if previous is None or keep_wheel(home, previous) is None:
                return {"status": "failed", "message": f"{current} could not be kept for repair; "
                                                      "nothing was changed."}
        stores = data_format(_kept(home, back) or Path())
        if stores is None:
            return {"status": "failed", "message": f"{back}'s kept wheel could not be read."}
        if reason := _reader_error(home, stores):
            return {"status": "failed", "message": (
                f"{reason} The copy taken before the update is in "
                f"{home / FOLDER / 'backups'} (`neocore restore FILE`).")}
        try:
            backup = ""
            backups: dict[str, str] = {}
            if stores > DATA_FORMAT:
                try:
                    backups = _backup_homes(home, current, back)
                    backup = backups.get(str(home.resolve()), "")
                except Exception as error:  # noqa: BLE001 - no backup, no change
                    return {"status": "failed", "message": f"{back} stores memory in a newer "
                            f"format and the memory could not be backed up first "
                            f"({type(error).__name__})."}
            _progress(home, {"from": current, "to": back, "env": env_key(), "pid": os.getpid(),
                             "started": _iso(), "kind": kind, "backup": backup, "backups": backups,
                             "format_from": DATA_FORMAT, "format_to": stores,
                             "service_running": service_running() or bool(
                                 _json(_journal(home)).get("service_running")),
                             **_transaction_choices(home, state),
                             **_repair_instructions(home, current)}, "rollback")
            error = put_back(home, back, gate=lambda: _gate(
                home, auto=False, current=current, target=back, now=time.time()))
        finally:
            _renew_sync_locks(home)
        if error is not None:
            if reason := locked_launcher():
                _say(home, reason)
                return {"status": "waiting", "reason": reason, "message": reason}
            log(home, "rollback-failed", version=back, error=error)
            return {"status": "failed", "message": f"Could not go back to {back}: {error}. "
                                                   f"Run: {python_update_command([])}"}
        _left(home, current, now_on=back)
        _journal(home).unlink(missing_ok=True)
        log(home, "rolled-back", version=back, left=current, by="user", backup=backup)
        old = (f" {back} is from before safe updates: it does not update itself at all."
               if older_than_safe(back) else "")
        return {"status": "rolled-back", "current": back, "message":
                f"Back on NeoCore {back}. {current} will not be installed automatically again "
                f"(`neocore update` installs the newest release when you choose).{old}"}


def _left(home: Path, version: str, *, now_on: str = "") -> None:
    """The user went back from ``version`` (to ``now_on``): it is not installed automatically
    again, by this updater or by an older one."""
    with _editing(home) as state:
        state["skip"] = sorted({*(state.get("skip") or []), version},
                               key=lambda v: parse(v) or ())
        (state.get("previous") or {}).pop(env_key(), None)
        if now_on:
            _now_on(state, now_on, left=version)


@_under_installation_locks
def put_back(home: Path, version: str, *, gate: Callable[[], str] | None = None) -> str | None:
    """Reinstall the kept ``version`` (offline first) and check it; None when it is back. The
    warm daemon must stop first: files it runs are not replaced under it."""
    if _disabled():
        return DISABLED
    if reason := _recovery_eligibility(home):
        return reason
    if reason := locked_launcher():
        return reason
    if not _stop_daemons(home):
        return "the memory daemon did not stop, so its files could not be replaced"
    if gate and (reason := gate()):
        return reason
    if reason := locked_launcher():
        return reason
    wheel = _kept(home, version)
    if wheel is None and (known := _wheel(_read(home), version)):
        wheel = keep_wheel(home, known)
    reader = data_format(wheel) if wheel else None
    if reader is None:
        return "The kept release's reader format is unknown; it cannot be reinstalled safely."
    if reason := _reader_error(home, reader):
        return reason
    error = install(home, version, offline_first=True, reinstall=True, gate=gate)
    _renew_sync_locks(home)
    if error is None:
        error = verify(version)
    if error is None:
        error = entry_points_error()
    if error is None:
        _renew_sync_locks(home)
        _reserve_formats(home, reader)
        error = _restart_recorded(home)
    return error


# -- the pieces -----------------------------------------------------------------------------------


def _quiet() -> dict[str, Any]:
    return {"creationflags": _NO_WINDOW} if os.name == "nt" else {}


def _python() -> str:
    """This environment's console Python (the background run itself uses pythonw.exe)."""
    exe = Path(sys.executable)
    console = exe.with_name("python.exe")
    if os.name == "nt" and exe.name.lower() == "pythonw.exe" and console.exists():
        return str(console)
    return str(exe)


def _download(url: str) -> bytes | None:
    import urllib.request

    request = urllib.request.Request(url, headers={"User-Agent": f"neocore/{installed()}"})
    try:
        with urllib.request.urlopen(request, timeout=DOWNLOAD_SECONDS) as response:
            return bytes(response.read(100_000_000))
    except Exception:  # noqa: BLE001
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _kept(home: Path, version: str) -> Path | None:
    state = _read(home)
    known = _wheel(state, version)
    roots, unknown = _served_homes(home)
    if unknown:
        return None
    receipts = list((state.get("wheels") or {}).values())
    receipts += list((state.get("authorized_wheels") or {}).values())
    receipts += [(_read(root).get("repair_origins") or {}).get(env_key()) or {} for root in roots]
    receipts += [_json(_journal(root)).get("repair_wheel") or {} for root in roots]
    for root in sorted(roots, key=lambda root: root != home.resolve()):
        for path in (root / FOLDER / "wheels").glob(f"neocore_memory-{version}-*.whl"):
            try:
                digest = _sha256(path)
                if known and path.name == known.get("file") and digest == known.get("sha256"):
                    return path
                if any(receipt.get("version") == version and receipt.get("sha256") == digest and
                       _verified_receipt(root, receipt) == path.resolve() for receipt in receipts):
                    return path
            except OSError:
                continue
    return None


def _remember_wheel(home: Path, path: Path, wheel: State) -> None:
    found = WHEEL.fullmatch(path.name)
    if not found:
        return
    with _editing(home) as state:
        state.setdefault("wheels", {})[str(path.resolve())] = {
            "version": found["version"], "file": path.name, "path": str(path.resolve()),
            "sha256": wheel["sha256"]}


def keep_wheel(home: Path, wheel: dict[str, str]) -> Path | None:
    """The release's wheel in ``updates/wheels``, its SHA-256 matching PyPI's; None when it
    cannot be had."""
    name = str(wheel.get("file") or "")
    if not WHEEL.fullmatch(name):
        return None
    path = home / FOLDER / "wheels" / name
    try:
        if path.exists() and _sha256(path) == wheel.get("sha256"):
            _remember_wheel(home, path, wheel)
            return path
    except OSError:
        pass
    found = WHEEL.fullmatch(name)
    cached = _kept(home, found["version"]) if found else None
    try:
        data = cached.read_bytes() if cached and _sha256(cached) == wheel.get("sha256") else None
    except OSError:
        data = None
    if data is None:
        data = _download(str(wheel.get("url") or ""))
    if data is None or hashlib.sha256(data).hexdigest() != wheel.get("sha256"):
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(data)
        os.replace(part, path)
    except OSError:
        return None
    _remember_wheel(home, path, wheel)
    return path


def prune_wheels(home: Path, keep: set[str]) -> None:
    from neocore.assistant import memory as dev

    state = _read(home)
    keep = keep | set((state.get("previous") or {}).values())
    keep.update((state.get("versions") or {}).values())
    keep.update((state.get("old_copies") or {}).values())
    # Another environment's journal can live in a home we do not serve, yet its repair
    # receipt still references a wheel cached here after its observed version changes.
    keep.update(str(receipt.get("version") or "") for receipt in
                (state.get("repair_origins") or {}).values() if isinstance(receipt, dict))
    roots, unknown = _served_homes(home)
    if unknown:
        return
    for root in roots:
        for journal in (root / FOLDER).glob("pending-*.json"):
            entry = dev._read_json(journal)
            keep.update(str(entry.get(key) or "") for key in ("from", "to"))
    for path in (home / FOLDER / "wheels").glob("*.whl"):
        found = WHEEL.fullmatch(path.name)
        if found and found["version"] not in keep:
            path.unlink(missing_ok=True)


def data_format(wheel: Path) -> int | None:
    """The ``DATA_FORMAT`` a wheel declares: 1 for an updater from before the declaration
    existed, None when it cannot be told (nothing is installed from it): the wheel
    cannot be read, or its ``update.py`` names ``DATA_FORMAT`` without setting it to one whole
    number at the top level."""
    try:
        with zipfile.ZipFile(wheel) as archive:
            try:
                text = archive.read("neocore/update.py").decode("utf-8", "replace")
            except KeyError:
                return None
    except (OSError, zipfile.BadZipFile):
        return None
    if "DATA_FORMAT" not in text:
        return 1
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    found: list[Any] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            names, value = [node.target], node.value
        else:
            continue
        if any(isinstance(name, ast.Name) and name.id == "DATA_FORMAT" for name in names):
            found.append(value.value if isinstance(value, ast.Constant) else None)
    if len(found) != 1 or type(found[0]) is not int or found[0] < 1:
        return None
    return int(found[0])


def backup_memory(home: Path, current: str, target: str) -> Path | None:
    """The memory as one file (``neocore restore`` reads it), before a release that changes
    how it is stored."""
    if not (home / "neocore.db").exists():
        return None
    from neocore.assistant import export

    out = home / FOLDER / "backups" / (
        f"memory-{current}-before-{target}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    export.backup(home, out)
    kept = sorted(out.parent.glob("memory-*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in kept[KEEP_BACKUPS:]:  # the newest few are enough to go back with
        if old != out:
            old.unlink(missing_ok=True)
    return out


def stop_daemon(home: Path) -> bool:
    """Ask the warm memory daemon to stop (it is idle: the update waited for that). The next
    prompt starts it on the new code. A daemon from before 0.4.0 cannot be asked: postpone
    until it exits on its own, without counting an install failure."""
    import socket

    from neocore.assistant import memory as dev

    daemon = dev._read_json(home / "daemon.json")
    pid = int(daemon.get("pid") or 0)
    if not pid or not dev._alive(pid):
        return True
    try:
        sock = socket.create_connection(("127.0.0.1", int(daemon["port"])), timeout=5)
    except (OSError, ValueError, KeyError):
        # Nothing listens there: no daemon is running (its id may now be another process's,
        # after a restart), or one is already closing.
        return True
    if not daemon.get("stop"):
        sock.close()
        return False
    try:
        with sock:
            sock.sendall((json.dumps({"token": daemon["token"], "action": "stop"}) + "\n")
                         .encode())
            sock.settimeout(5)
            sock.makefile("r", encoding="utf-8").readline()
    except (OSError, ValueError, KeyError):
        pass
    end = time.monotonic() + STOP_WAIT
    while time.monotonic() < end:
        if not dev._alive(pid):
            return True
        time.sleep(0.25)
    return False


def _spec(version: str) -> str:
    extras = "[embed]" if all(_has(name) for name in EMBED) else ""
    return f"{PACKAGE}{extras}=={version}"


def _installer(run: Callable[..., Any] = subprocess.run) -> list[str] | None:
    """The installer of this environment: its pip (pipx and venvs), else uv (``uv tool`` and
    environments uv made, which have no pip)."""
    python = _python()
    try:
        has_pip = run([python, "-m", "pip", "--version"], capture_output=True, timeout=60,
                      **_quiet()).returncode == 0
    except (OSError, subprocess.SubprocessError):
        has_pip = False
    if has_pip:
        return [python, "-m", "pip", "install", "-q", "--disable-pip-version-check"]
    uv = shutil.which("uv")
    return [uv, "pip", "install", "-q", "--python", python] if uv else None


@_under_installation_locks
def install(home: Path, version: str, *, offline_first: bool = False, reinstall: bool = False,
            gate: Callable[[], str] | None = None,
            run: Callable[..., Any] = subprocess.run) -> str | None:
    """Install ``version`` with this environment's installer; None when it went through."""
    if _disabled():
        return DISABLED
    if reason := _recovery_eligibility(home):
        return reason
    if reason := locked_launcher():
        return reason
    wheel = _kept(home, version)
    reader = data_format(wheel) if wheel else None
    if reader is None:
        return "The release's reader format is unknown; download and check its wheel first."
    if reason := _reader_error(home, reader):
        return reason
    base = _installer(run)
    if base is None:
        return "neither pip nor uv is available"
    if reinstall:
        # uv can leave metadata but remove a script before Windows rejects another locked
        # script. A same-version install otherwise says "already installed" and repairs none.
        uv = Path(base[0]).stem.lower() == "uv"
        base = [*base, *(["--reinstall-package", PACKAGE] if uv else
                        ["--force-reinstall", "--no-deps"])]
    links = ["--find-links", str(wheel.parent)]
    tries = [[*base, "--no-index", *links, _spec(version)]] if offline_first else []
    tries.append([*base, *links, _spec(version)])
    reason = ""
    for command in tries:
        _renew_sync_locks(home)
        if _disabled():
            return DISABLED
        if reason := _recovery_eligibility(home) or (gate() if gate else _gate(home, auto=False, current=installed(),
                                               target=version, now=time.time())) \
                or locked_launcher() or _reader_error(home, reader):
            return reason
        try:
            done = run(command, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=INSTALL_SECONDS, **_quiet())
        except (OSError, subprocess.SubprocessError) as error:
            reason = type(error).__name__
            continue
        if done.returncode == 0:
            return None
        lines = [line for line in str(done.stderr or "").splitlines() if line.strip()]
        reason = (lines[-1] if lines else f"exit code {done.returncode}")[:300]
    return f"the installer failed: {reason}"


def _shell_command(argv: list[str]) -> str:
    if os.name == "nt":
        return "& " + " ".join("'" + arg.replace("'", "''") + "'" for arg in argv)
    return shlex.join(argv)


def python_update_command(argv: list[str]) -> str:
    """The owned environment's Python, which does not map its neocore console launcher."""
    return _shell_command([_python(), "-m", "neocore", "update", *argv])


def _repair_instructions(home: Path, version: str) -> State:
    """An offline reinstall independent of NeoCore imports, recorded before files change.
    pipx environments use their own Python's pip; pip-less environments use uv with --python."""
    base = _installer() or [_python(), "-m", "pip", "install"]
    forced = ["--reinstall-package", PACKAGE] if Path(base[0]).stem.lower() == "uv" else [
        "--force-reinstall"]
    wheel = _kept(home, version)
    target = [str(wheel)] if wheel else ["--find-links", str(home / FOLDER / "wheels"),
                                      f"{PACKAGE}=={version}"]
    argv = [*base, *forced, "--no-index", "--no-deps", *target]
    result: State = {"repair_argv": argv, "repair_command": _shell_command(argv)}
    if wheel:
        result["repair_wheel"] = {"version": version, "file": wheel.name,
                                  "path": str(wheel.resolve()), "sha256": _sha256(wheel)}
    return result


def manual_command(home: Path, version: str) -> str:
    """Low-level repair for a package that cannot import; does not run NeoCore itself."""
    return str(_repair_instructions(home, version)["repair_command"])


PROBE = ("import importlib.metadata as m, neocore, neocore.cli, neocore.update, "
         "neocore.assistant.memory, neocore.shared.tools; "
         "print(m.version('neocore-memory'), neocore.__version__)")


def _launchers() -> list[Path]:
    names = {"neocore", "neocore-memory"}
    try:
        names.update(point.name for point in metadata.distribution(PACKAGE).entry_points
                     if point.group == "console_scripts")
    except metadata.PackageNotFoundError:
        pass
    folder = Path(_python()).parent
    return [folder / (name + (".exe" if os.name == "nt" else "")) for name in sorted(names)]


def entry_points_error() -> str | None:
    for path in _launchers():
        if not path.is_file():
            return f"The entry-point script {path.name} is missing; the installation needs repair."
    return None


def locked_launcher() -> str:
    """Preflight deletion access without altering any launcher. A running Windows image
    refuses it; no uninstall starts while a chat holds the executable open."""
    if os.name != "nt":
        return ""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    for path in _launchers():
        if not path.exists():
            continue  # a partial install is repaired; verify requires all scripts afterward
        # DELETE access alone can succeed for a mapped image even though unlink then fails.
        # Also request write access: Windows refuses it while the executable is mapped.
        handle = kernel.CreateFileW(str(path), 0x40010000, 7, None, 3, 0x80, None)
        if handle == ctypes.c_void_p(-1).value:
            return (f"The console launcher {path.name} is locked; close the chat using it, "
                    f"then run {python_update_command([])} to finish safely.")
        kernel.CloseHandle(handle)
    return ""


def verify(version: str, run: Callable[..., Any] = subprocess.run) -> str | None:
    """None when the installed copy is ``version``, loads, and its MCP server answers on it."""
    try:
        done = run([_python(), "-I", "-c", PROBE], capture_output=True, text=True,
                   encoding="utf-8", errors="replace", timeout=120, **_quiet())
    except (OSError, subprocess.SubprocessError) as error:
        return f"Python did not start ({type(error).__name__})"
    if done.returncode != 0:
        return "the new code does not load"
    if str(done.stdout).split() != [version, version]:
        return f"it reports {str(done.stdout).strip() or 'no version'} instead of {version}"
    if error := entry_points_error():
        return error
    return mcp_probe(version, run)


def mcp_probe(version: str, run: Callable[..., Any] = subprocess.run) -> str | None:
    """A fresh MCP server (the one a chat or the relay starts) must answer on ``version`` and
    list its tools. It touches no memory: no tool is called."""
    messages = "".join(json.dumps(message) + "\n" for message in (
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                    "clientInfo": {"name": "neocore-update", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
    env = {**os.environ, "NEOCORE_NO_UPDATE": "1", "NEOCORE_UPDATE_PROBE": "1"}
    try:
        done = run([_python(), "-m", "neocore", "mcp"], input=messages, capture_output=True,
                   text=True, encoding="utf-8", errors="replace", timeout=PROBE_SECONDS, env=env,
                   **_quiet())
    except (OSError, subprocess.SubprocessError) as error:
        return f"its MCP server did not answer ({type(error).__name__})"
    replies: dict[Any, Any] = {}
    for line in str(done.stdout or "").splitlines():
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if isinstance(message, dict) and "id" in message:
            replies[message["id"]] = message
    info = ((replies.get(1) or {}).get("result") or {}).get("serverInfo") or {}
    tools = ((replies.get(2) or {}).get("result") or {}).get("tools")
    if info.get("version") != version:
        return f"its MCP server answers as {info.get('version') or 'nothing'}"
    if not tools:
        return "its MCP server lists no tools"
    return None


def _unit(python: str) -> str | None:
    """This machine's memory server unit file, when it runs from this Python environment."""
    if not sys.platform.startswith("linux"):
        return None
    unit = Path.home() / ".config" / "systemd" / "user" / f"{UNIT}.service"
    try:
        text = unit.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError:
        raise ValueError("The memory service unit cannot be read.") from None
    found = re.search(r"^ExecStart=(.+)$", text, re.M)
    args = shlex.split(found.group(1)) if found else []
    if not args:
        raise ValueError("The memory service's environment cannot be established.")
    executable = args[0].lstrip("-+!:@")
    if not (Path(executable).is_absolute() or executable.startswith("/")) or \
            Path(executable).name in ("env", "sh", "bash"):
        raise ValueError("The memory service's wrapper environment cannot be established.")
    same = os.path.abspath(Path(executable).parent) == \
        os.path.abspath(Path(python).parent)
    return text if same else None


def _memserver(python: str) -> bool:
    """True when this machine's memory server unit runs from this Python environment."""
    return _unit(python) is not None


def healthy(port: Endpoint, wait: float = HEALTH_WAIT) -> str | None:
    """None once the memory server answers on a TCP port or Unix socket. Its unit is a simple
    one, which systemd reports active the moment it starts, before the code has even loaded."""
    import http.client
    import socket

    end = time.monotonic() + wait
    while True:
        try:
            host, number = port if isinstance(port, tuple) else ("127.0.0.1", port)
            connection = http.client.HTTPConnection(host, number if isinstance(number, int) else None,
                                                    timeout=5)
            try:
                if isinstance(port, Path):
                    connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    connection.sock.settimeout(5)
                    connection.sock.connect(str(port))
                connection.request("GET", "/v1/health", headers={"Connection": "close"})
                if connection.getresponse().status == 200:
                    return None
            finally:
                connection.close()
        except Exception:  # noqa: BLE001 - not up yet
            pass
        if time.monotonic() >= end:
            address = f"socket {port}" if isinstance(port, Path) else f"port {port}"
            return f"the memory server did not answer on {address} after a restart"
        time.sleep(1.0)


def _service_args(text: str) -> list[str]:
    found = re.search(r"^ExecStart=(.+)$", text, re.M)
    if not found:
        raise ValueError("no ExecStart")
    return shlex.split(found.group(1))


def _service_option(args: list[str], name: str, default: str) -> str:
    value = default
    for index, arg in enumerate(args):
        if arg == name:
            value = args[index + 1]
        elif arg.startswith(name + "="):
            value = arg.split("=", 1)[1]
    return value


def _service_path(text: str, value: str) -> Path:
    value = value.replace("%h", str(Path.home()))
    if "%" in value or "$" in value:
        raise ValueError("unresolved service path")
    if value == "~" or value.startswith("~/"):
        if re.search(r"^EnvironmentFile=", text, re.M):
            raise ValueError("unresolved service HOME")
        environment = {}
        for line in re.findall(r"^Environment=(.*)$", text, re.M):
            environment.update(item.split("=", 1) for item in shlex.split(line) if "=" in item)
        value = str(Path(environment.get("HOME") or Path.home()) / value[2:])
    path = Path(value)
    if not path.is_absolute():
        working = re.search(r"^WorkingDirectory=(.+)$", text, re.M)
        if not working:
            raise ValueError("relative path without a working directory")
        base = Path(working.group(1).strip('"').replace("%h", str(Path.home()))).expanduser()
        if not base.is_absolute():
            raise ValueError("unresolved working directory")
        path = base / path
    return path.resolve()


def _service_home(text: str) -> Path:
    args = _service_args(text)
    if not any(args[i:i + 2] == ["server", "serve"] for i in range(len(args) - 1)):
        raise ValueError("unknown memory service command")
    value = _service_option(args, "--home", "")
    if not value:
        if re.search(r"^EnvironmentFile=", text, re.M) or os.environ.get("NEOCORE_SERVER_HOME"):
            raise ValueError("the service home depends on an unresolved environment")
        environment = {}
        for line in re.findall(r"^Environment=(.*)$", text, re.M):
            environment.update(item.split("=", 1) for item in shlex.split(line) if "=" in item)
        default = Path(environment.get("HOME") or Path.home()) / ".neocore" / "server"
        value = environment.get("NEOCORE_SERVER_HOME") or str(default)
    return _service_path(text, value)


def _service_endpoint(text: str) -> Endpoint:
    """Resolve the bind address and port, or the configured Unix socket, without proxies."""
    from neocore.shared.server import PORT

    args = _service_args(text)
    port = int(_service_option(args, "--port", str(PORT)))
    if 0 < port < 65536:
        host = _service_option(args, "--host", "127.0.0.1")
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
        return port if host == "127.0.0.1" else (host, port)
    if port != 0 or "--no-socket" in args:
        raise ValueError("no usable listener")
    value = _service_option(args, "--socket", "")
    return _service_path(text, value) if value else _service_home(text) / "http.sock"


def service_running(run: Callable[..., Any] | None = None) -> bool:
    try:
        if _unit(_python()) is None:
            return False
        return (run or subprocess.run)(["systemctl", "--user", "is-active", "--quiet", UNIT],
                                       capture_output=True, timeout=30).returncode == 0
    except (OSError, ValueError, subprocess.SubprocessError):
        # If the prior state cannot be established, do not risk silently leaving it down.
        return True


def _restart_recorded(home: Path) -> str | None:
    required = bool(_json(_journal(home)).get("service_running"))
    return restart_services(required=True) if required else restart_services()


def restart_services(run: Callable[..., Any] = subprocess.run,
                     probe: Callable[[Endpoint], str | None] | None = None, *,
                     required: bool = False) -> str | None:
    """Restart the memory server unit if it runs from this environment and is running; it must
    answer again. Hermes gateways are not NeoCore's to restart (see ``HERMES``)."""
    try:
        text = _unit(_python())
    except (OSError, ValueError):
        return "The memory service's unit could not be established after restart."
    if text is None:
        return "The previously running memory service unit is unavailable." if required else None
    try:
        if not required and run(["systemctl", "--user", "is-active", "--quiet", UNIT],
                                timeout=30).returncode:
            return None  # stopped by its owner: left as it is
        run(["systemctl", "--user", "restart", UNIT], capture_output=True, timeout=120)
        time.sleep(SETTLE_SECONDS)
        state = str(run(["systemctl", "--user", "is-active", UNIT], capture_output=True,
                        text=True, timeout=30).stdout or "").strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"the memory server could not be restarted ({type(error).__name__})"
    if state != "active":
        return f"the memory server is {state or 'down'} after a restart"
    try:
        endpoint = _service_endpoint(text)
    except (ValueError, IndexError):
        return "The memory service's readiness endpoint could not be established after restart."
    return (probe or healthy)(endpoint)


# -- the command ----------------------------------------------------------------------------------


def _console_launcher_pid() -> int | None:
    """The Windows launcher to wait for. Trampolines run Python as a child; waiting for only
    Python would race the still-mapped parent launcher. Embedded launchers use this process."""
    # uv's trampoline removes .exe from argv[0]; pip's launcher may retain it.
    launcher_name = Path(sys.argv[0]).name.lower().removesuffix(".exe")
    if os.name != "nt" or launcher_name not in ("neocore", "neocore-memory"):
        return None
    import ctypes
    from ctypes import wintypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                    ("pid", wintypes.DWORD), ("heap", ctypes.c_void_p),
                    ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                    ("parent", wintypes.DWORD), ("priority", wintypes.LONG),
                    ("flags", wintypes.DWORD), ("exe", wintypes.WCHAR * 260)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    kernel.Process32NextW.argtypes = kernel.Process32FirstW.argtypes
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
    if snapshot == ctypes.c_void_p(-1).value:
        raise OSError("Could not identify the console launcher process.")
    found: dict[int, tuple[int, str]] = {}
    entry = ProcessEntry()
    entry.dwSize = ctypes.sizeof(entry)
    try:
        more = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            found[int(entry.pid)] = (int(entry.parent), str(entry.exe))
            more = kernel.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)
    own = os.getpid()
    parent = found.get(own, (0, ""))[0]
    if found.get(parent, (0, ""))[1].lower().removesuffix(".exe") == launcher_name:
        return parent
    return own


# Standard-library-only waiter, launched once for a manual command. No polling, package
# imports, network calls or autonomous retries; the wait is bounded at one minute.
MANUAL_WAITER = """import ctypes, subprocess, sys
from ctypes import wintypes
k = ctypes.WinDLL('kernel32', use_last_error=True)
k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k.OpenProcess.restype = wintypes.HANDLE
k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
k.CloseHandle.argtypes = [wintypes.HANDLE]
handle = k.OpenProcess(0x100000, False, int(sys.argv[1]))
if handle:
    result = k.WaitForSingleObject(handle, 60000)
    k.CloseHandle(handle)
    if result != 0:
        raise SystemExit('Launcher did not exit within one minute; no update was attempted.')
elif ctypes.get_last_error() != 87:
    raise SystemExit('Could not wait for the launcher; no update was attempted.')
code = subprocess.call(sys.argv[2:])
print('Manual updater exited with code', code, flush=True)
raise SystemExit(code)
"""


def _handoff_manual(home: Path, argv: list[str], launcher: int) -> int:
    path = home / FOLDER / f"manual-{env_key()}-{launcher}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [_python(), "-c", MANUAL_WAITER, str(launcher),
               _python(), "-m", "neocore", "update", *argv]
    try:
        with path.open("a", encoding="utf-8") as output:
            subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                             stderr=subprocess.STDOUT, close_fds=True,
                             creationflags=_NO_WINDOW | 0x8 | 0x200,
                             env={**os.environ, "NEOCORE_HOME": str(home), "PYTHONIOENCODING": "utf-8"})
    except OSError as error:
        print(f"Could not hand off the update ({type(error).__name__}). Run: "
              f"{python_update_command(argv)}")
        return 1
    log(home, "manual-queued", result=str(path), arguments=argv)
    print(f"Queued with this environment's Python after this launcher exits. Result: {path}\n"
          f"See `neocore update status`, or run: {python_update_command(['status'])}")
    return 0

USAGE = """usage: neocore update [check | status [--json] | rollback [VERSION] | auto | on | off | notify
                      | pin VERSION | unpin | idle MINUTES]

  neocore update            check now and install the newest release now
  neocore update check      check now and say what would happen
  neocore update status     version, settings, what is kept for rollback, recent updates
  neocore update rollback   go back to the version the last update replaced
  neocore update on         install once idle (default with reliable reply hooks)
  neocore update notify     only say when an update is out
  neocore update off        no update checks at all (NEOCORE_NO_UPDATE=1 does the same)
  neocore update pin X      stay on (or move to) release X; `unpin` follows releases again
  neocore update idle N     minutes without a prompt or memory call before installing (10)"""


def stopped(home: Path, state: State, now: float | None = None) -> str:
    """Why automatic updates have stopped trying here ("" when they have not): only
    ``neocore update`` goes on."""
    now = time.time() if now is None else now
    try:
        pending = _pending(home)
    except BlockingIOError as error:
        return str(error)
    goal = str(pending.get("to") or pending.get("from") or "") if pending else \
        str(choose(state, installed()) or "")
    if not goal:
        return ""
    tried = _attempt(state)
    if tried.get("version") == goal and int(tried.get("count") or 0) >= MAX_TRIES:
        return f"{goal} failed {MAX_TRIES} times here"
    record = _spawns(state)
    if record.get("target") == goal and int(record.get("count") or 0) >= MAX_SPAWNS:
        return f"{record['count']} update runs for {goal} ended without an outcome"
    return ""


def status(home: Path) -> dict[str, Any]:
    state = _read(home)
    scope = _scope_state(home, state)
    kind, why = environment()
    current = installed()
    roots, _ = _served_homes(home)
    return {
        "stopped": stopped(home, state),
        "installed": current,
        "environment": kind or f"not updated by NeoCore: {why}",
        "mode": mode(scope),
        "mode_reason": scope["homes_reason"] or _mode_reason(scope),
        "active_hosts": _active_hosts(scope),
        "served_homes": scope["served_homes"],
        "host_recent_days": HOST_RECENT // CHECK_EVERY,
        "idle_minutes": max(idle_minutes(_read(root)) for root in roots),
        "latest": latest(state),
        "checked_at": _iso(float(state["safe_checked_at"]))
        if state.get("safe_checked_at") else None,
        "next": choose(state, current),
        "pin": state.get("pin"),
        "skipped": state.get("skip") or [],
        "rollback_to": (state.get("previous") or {}).get(env_key()),
        "kept_wheels": sorted({p.name for root in roots for p in (root / FOLDER / "wheels").glob("*.whl")
                               if (found := WHEEL.fullmatch(p.name)) and _kept(home, found["version"])}),
        "in_progress": installing(home),
        "recent": history(home),
    }


def _print_status(info: dict[str, Any]) -> None:
    modes = {"auto": "on (installs once your assistant has been idle "
                     f"{int(info['idle_minutes'])} minutes)",
             "notify": "notify only", "off": "off (no checks)"}
    print(f"NeoCore {info['installed']}; environment: {info['environment']}")
    print(f"Automatic updates: {modes[info['mode']]}")
    print(info["mode_reason"])
    if info["active_hosts"]:
        hosts = [row["host"] + (" (whole-reply signals)" if row["reliable_turns"] else
                                " (no whole-reply signals)") for row in info["active_hosts"]]
        print("Hosts seen in the last 14 days: " + ", ".join(hosts))
    print(f"Latest release: {info['latest'] or 'not checked yet'}"
          + (f" (checked {info['checked_at']})" if info["checked_at"] else ""))
    if info["next"]:
        print(f"Next: {info['next']}" + (" (installing now)" if info["in_progress"] else ""))
    if info["stopped"]:
        print(f"Not trying by itself any more: {info['stopped']}; `neocore update` tries now "
              "and says why")
    if info["pin"]:
        print(f"Pinned to {info['pin']}")
    if info["skipped"]:
        print("Not installed automatically: " + ", ".join(info["skipped"]))
    print(f"Rollback to: {info['rollback_to'] or 'nothing kept'}")
    for row in info["recent"]:
        detail = " ".join(f"{k}={v}" for k, v in row.items() if k not in ("at", "event") and v)
        print(f"  {row.get('at')} {row.get('event')} {detail}".rstrip())


@_state_operation
def command(argv: list[str], home: Path) -> int:
    """``neocore update`` and its subcommands (``USAGE``)."""
    word = argv[0] if argv else ""
    if _disabled() and (not argv or word in ("rollback", "apply", "pin")):
        print(DISABLED)
        return 1
    if not argv or word == "rollback" and len(argv) <= 2:
        try:
            launcher = _console_launcher_pid()
        except OSError as error:
            print(f"{error} Run: {python_update_command(argv)}")
            return 1
        if launcher is not None:
            return _handoff_manual(home, argv, launcher)
    if word in ("-h", "--help", "help"):
        print(USAGE)
        return 0
    state = _read(home)
    if word in ("on", "auto", "off", "notify") and len(argv) == 1 or \
            word == "auto" and argv[1:] in (["on"], ["off"]):
        chosen = {"on": "auto", "off": "off", "notify": "notify"}[word] if word != "auto" \
            else ("notify" if argv[1:] == ["off"] else "auto")
        with _editing(home) as state:
            state["mode"] = chosen
            state["auto_opt_in"] = chosen == "auto"
            state.pop("auto", None)  # written again for older copies (``_for_old_copies``)
            state.pop("auto_for_old_copies", None)
        print({"auto": "Automatic updates are on: NeoCore installs a new release once your "
                       "assistant has been idle, and puts the old one back if it fails.",
               "notify": "NeoCore will only tell you when an update is out.",
               "off": "Update checks are off. `neocore update on` turns them back on."}[chosen])
        if chosen != "off" and _disabled():
            print("NEOCORE_NO_UPDATE is set, which still turns checks off.")
        elif chosen == "auto":
            print(_mode_reason(state))
        return 0
    if word == "pin" and len(argv) == 2 and parse(argv[1]):
        with _editing(home) as state:
            state["pin"] = argv[1]
            state.pop("legacy_pin_conflict", None)
        print(f"Pinned to NeoCore {argv[1]}; `neocore update unpin` follows releases again.")
        if older_than_safe(argv[1]):
            print(f"{argv[1]} is from before safe updates ({SAFE_FROM}): once there, nothing "
                  "updates by itself until you run `neocore update unpin` and `neocore update` "
                  "again.")
        return 0
    if word == "unpin" and len(argv) == 1:
        with _editing(home) as state:
            state.pop("pin", None)
            state.pop("legacy_pin_conflict", None)
        print("Following the newest stable release again.")
        return 0
    if word == "idle" and len(argv) == 2 and argv[1].isdigit():
        with _editing(home) as state:
            state["idle_minutes"] = int(argv[1])
        print(f"Updates wait for {argv[1]} idle minutes.")
        return 0
    if word == "status" and argv[1:] in ([], ["--json"]):
        info = status(home)
        if argv[1:]:
            print(json.dumps(info, indent=1))
        else:
            _print_status(info)
        return 0
    if word == "rollback" and len(argv) <= 2:
        result = rollback(home, argv[1] if len(argv) == 2 else None)
        print(result["message"])
        return 0 if result["status"] in ("rolled-back", "nothing") else 1
    if word == "apply" and argv[1:] == ["--auto"]:
        result = apply(home, auto=True)
        return 0 if result["status"] not in ("failed", "broken") else 1
    if word == "check" and len(argv) == 1:
        result = check(home, force=True, spawn=lambda: None)
        print(_describe(result))
        return 0 if result["status"] != "unreachable" else 1
    if argv:
        print(USAGE, file=sys.stderr)
        return 2
    if mode(state) == "off" and _disabled():
        print("NEOCORE_NO_UPDATE is set: unset it to update.")
        return 1
    recovered = recover(home)
    if "recovery_waiting" in recovered or "recovery_failed" in recovered:
        print("NeoCore was not installed now: " + str(
            recovered.get("recovery_waiting") or recovered["recovery_failed"]))
        return 1
    if recovered.get("recovered"):
        print(f"Recovered NeoCore {recovered['recovered']} and checked it using the kept "
              "release; no index request was needed.")
        take_notice(home)
        return 0
    found = fetch_index()
    if found is None:
        print("Could not reach PyPI; try again later.")
        return 1
    with _editing(home) as state:
        state.update(found, safe_checked_at=time.time(), latest=latest(found))
    result = apply(home)
    take_notice(home)  # said here; not again at the next prompt
    current = result.get("current") or installed()
    if result.get("message"):
        print(result["message"])
    elif result["status"] == "waiting":
        print(f"NeoCore {result.get('latest') or 'update'} was not installed now: "
              f"{result.get('reason')}.")
    else:
        print(f"NeoCore {current} is the latest version.")
    return 0 if result["status"] in ("current", "updated") else 1


def _describe(result: dict[str, Any]) -> str:
    status_ = result["status"]
    if status_ == "current":
        return f"NeoCore {result['current']} is the latest version."
    if status_ == "unreachable":
        return "Could not reach PyPI; try again later."
    if status_ == "off":
        return "Update checks are off."
    if status_ == "waiting":
        return f"NeoCore {result['latest']} is out; it installs by itself: {result['reason']}."
    if status_ == "applying":
        return f"NeoCore {result['latest']} is out; it installs by itself now that you are idle."
    return str(result.get("message") or status_)
