"""One writer of the local copies of memory text at a time.

Pending outcome checks (``pending.jsonl``) and the opt-in NeoSift share queue
(``share/queue.jsonl``, ``share/queue.sending``) copy memory text, and ``neocore forget`` scrubs
them. A writer can read memory seconds before it writes: a recall waits for its scorer, a judge
for the hosted model. Had a forget withdrawn and scrubbed meanwhile, the late write brought the
text back. So each writer checks what it writes again, with a fresh read, while it holds this
lock, and the forget's scrub holds it too: a copy lands before the scrub, which takes it out, or
is checked after the withdrawal and never written. The operating system drops the lock when the
process holding it ends, so a process that crashed blocks nobody.

``owner`` is a second lock, for a forget's own steps (``inspector.forget_for_good`` and
``finish_forget``): one process at a time runs a forget, so a sync that finds the job file of a
forget another process is still running leaves that job to it instead of running it twice.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

FILE = "copies.lock"
OWNER = "forget.lock"  # held by the process running a forget's steps
WAIT = 30.0  # a scrub, a send or a judge waits this long; writers hold it for a read and a write
RECALL_WAIT = 1.0  # a recall's own copies: never hold its answer up for long
REPLACE_WAIT = 2.0  # a reader holds a copy open for milliseconds

_GUARD = threading.Lock()
_THREADS: dict[str, threading.Lock] = {}  # the file lock is per process: threads queue here
_OWNERS: dict[str, threading.Lock] = {}
_MINE = threading.local()  # the forget owner locks this thread holds (it may nest)


@contextmanager
def held(home: Path, wait: float = WAIT) -> Iterator[None]:
    """Hold ``home``'s copies lock. Raises TimeoutError (an OSError) after ``wait`` seconds."""
    end = time.monotonic() + wait
    key = os.path.abspath(home)
    with _GUARD:
        mine = _THREADS.setdefault(key, threading.Lock())
    if not mine.acquire(timeout=max(wait, 0.0)):
        raise TimeoutError("another writer holds the local copies")
    try:
        handle = _take(Path(home) / FILE, end)
        try:
            yield
        finally:
            _release(handle)
    finally:
        mine.release()


@contextmanager
def owner(home: Path, wait: float = WAIT) -> Iterator[None]:
    """Run a forget's steps as their only runner: hold ``home``'s forget owner lock, waiting up
    to ``wait`` seconds (0: take it now or not at all). Raises TimeoutError while another
    process or thread holds it. A thread that holds it already goes straight in."""
    key = os.path.abspath(home)
    running: set[str] = _MINE.__dict__.setdefault("running", set())
    if key in running:
        yield
        return
    end = time.monotonic() + wait
    with _GUARD:
        mine = _OWNERS.setdefault(key, threading.Lock())
    if not mine.acquire(timeout=max(wait, 0.0)):
        raise TimeoutError("another NeoCore process is running a forget")
    try:
        handle = _take(Path(home) / OWNER, end, "another NeoCore process is running a forget")
        running.add(key)
        try:
            yield
        finally:
            running.discard(key)
            _release(handle)
    finally:
        mine.release()


def replace(temporary: Path, path: Path, wait: float = REPLACE_WAIT) -> None:
    """``temporary.replace(path)``. Windows refuses it while another process has ``path`` open
    (one reading a copy without this lock, or appending to a log), so it is tried again until
    ``wait`` seconds have passed: a scrub never stops part way for a reader."""
    end = time.monotonic() + wait
    while True:
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if time.monotonic() >= end:
                raise
            time.sleep(min(0.01, max(0.0, end - time.monotonic())))


@contextmanager
def file_lock(path: Path, wait: float = 0.0, busy: str = "busy") -> Iterator[None]:
    """An OS lock on ``path`` (made when missing) for the block: one holder across processes,
    dropped by the OS if the holder dies. ``TimeoutError`` after ``wait`` seconds."""
    handle = _take(path, time.monotonic() + wait, busy)
    try:
        yield
    finally:
        _release(handle)


def _take(path: Path, end: float,
          busy: str = "another process holds the local copies") -> IO[bytes]:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+b")  # noqa: SIM115 - held until _release
    while True:
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle
        except OSError:
            if time.monotonic() >= end:
                handle.close()
                raise TimeoutError(busy) from None
            time.sleep(0.01)


def _release(handle: IO[bytes]) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()
