"""One writer of the local copies of memory text at a time.

Pending outcome checks (``pending.jsonl``) and the opt-in NeoSift share queue
(``share/queue.jsonl``, ``share/queue.sending``) copy memory text, and ``neocore forget`` scrubs
them. A writer can read memory seconds before it writes: a recall waits for its scorer, a judge
for the hosted model. Had a forget withdrawn and scrubbed meanwhile, the late write brought the
text back. So each writer checks what it writes again, with a fresh read, while it holds this
lock, and the forget's scrub holds it too: a copy lands before the scrub, which takes it out, or
is checked after the withdrawal and never written. The operating system drops the lock when the
process holding it ends, so a process that crashed blocks nobody.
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
WAIT = 30.0  # a scrub, a send or a judge waits this long; writers hold it for a read and a write
RECALL_WAIT = 1.0  # a recall's own copies: never hold its answer up for long
REPLACE_WAIT = 2.0  # a reader holds a copy open for milliseconds

_GUARD = threading.Lock()
_THREADS: dict[str, threading.Lock] = {}  # the file lock is per process: threads queue here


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
            time.sleep(0.01)


def _take(path: Path, end: float) -> IO[bytes]:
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
                raise TimeoutError("another process holds the local copies") from None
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
