"""Nonblocking scope ownership for card/thread passes, including their persisted state reads."""

from __future__ import annotations

import hashlib
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from neocore.assistant import copies

_GUARD = threading.Lock()
_LOCKS: dict[tuple[str, str], threading.Lock] = {}


@contextmanager
def scope_pass(path: str | Path, scope: str) -> Iterator[None]:
    key = (os.path.normcase(os.path.realpath(path)), scope)
    if not _GUARD.acquire(blocking=False):
        raise TimeoutError("scope model pass busy")
    try:
        mine = _LOCKS.setdefault(key, threading.Lock())
    finally:
        _GUARD.release()
    if not mine.acquire(blocking=False):
        raise TimeoutError("scope model pass busy")
    try:
        if str(path) == ":memory:":
            yield
        else:
            digest = hashlib.sha256(repr(key).encode()).hexdigest()
            with copies.file_lock(Path(path).parent / ("model-pass-" + digest + ".lock")):
                yield
    finally:
        mine.release()
