"""Exact, timezone-aware instants for privacy boundaries, including legacy stored formats."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ISO = re.compile(
    r"\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d{1,6})?)?"
    r"[+-]\d{2}(?::?\d{2})?(?::?\d{2})?")


def parse(value: Any) -> datetime | None:
    """An aware ISO instant in UTC; unknown zones, invalid or finer-than-microsecond times fail.
    Never round privacy boundaries or interpret a naive wall time in this machine's zone."""
    if not isinstance(value, str):
        return None
    text = value.strip().replace("Z", "+00:00").replace("z", "+00:00")
    # Do not accept fractional hours/minutes that fromisoformat interprets as seconds,
    # or date variants accepted differently by supported Python versions.
    if not _ISO.fullmatch(text):
        return None
    # Python 3.10 only accepts three or six fractional digits.
    text = re.sub(r"[.,](\d+)", lambda m: "." + m[1].ljust(6, "0"), text)
    try:
        moment = datetime.fromisoformat(text)
        return moment.astimezone(timezone.utc) if moment.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def instant(value: Any) -> int | None:
    """Integer microseconds since the epoch, without a float's loss of precision."""
    moment = parse(value)
    if moment is None:
        return None
    delta = moment - _EPOCH
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def canonical(value: Any) -> str | None:
    moment = parse(value)
    return moment.isoformat(timespec="microseconds") if moment is not None else None


def day_start(value: str, *, following: bool = False) -> str:
    """A validated date filter as an actual UTC boundary, never the lexical 'T99' sentinel."""
    moment = datetime.fromisoformat(value[:10]).replace(tzinfo=timezone.utc)
    return (moment + timedelta(days=int(following))).isoformat()


def day_instant(value: Any) -> int | None:
    """Fact dates and date-filter boundaries have documented UTC day granularity."""
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return instant(value + "T00:00:00Z")
    return instant(value)


def erasure_instant(value: Any) -> int | None:
    """The older erasure/undo log's compact UTC format, or an aware ISO timestamp."""
    if isinstance(value, str) and (match := re.fullmatch(r"(\d{8}T\d{6})(\d{1,6})?", value)):
        try:
            moment = datetime.strptime(match[1], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            moment = moment.replace(microsecond=int((match[2] or "").ljust(6, "0")))
            return instant(moment.isoformat())
        except ValueError:
            return None
    return instant(value)


def register(db: sqlite3.Connection) -> None:
    db.create_function("neocore_instant", 1, instant, deterministic=True)
    db.create_function("neocore_day_instant", 1, day_instant, deterministic=True)


def decision_order(alias: str = "") -> str:
    prefix = alias + "." if alias else ""
    stamp = f"neocore_instant({prefix}created_at)"
    return f"({stamp} IS NULL) DESC,{stamp} DESC,{prefix}rowid DESC"
