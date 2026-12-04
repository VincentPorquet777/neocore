"""The evidence store: every captured turn, exactly as said, plus who may still read it.

One SQLite file holds:

- ``evidence``: one immutable row per message (the user's words or the assistant's reply), with
  its conversation (``thread_id``), scope (``sensitivity``), time and metadata (role, branch,
  turn and revision). Rows are never updated: a correction is a new revision of the turn.
- ``evidence_access``: an append-only log of access decisions. The latest decision wins; a row
  with no decision is active. Revoked or forgotten evidence never reaches recall again, and
  recall's own index drops it on the next refresh. A "moved" row was deleted because a later
  revision holds the same message (``Store.move``).
- ``branch_status``: an append-only log of conversation branches that were abandoned (an edited
  message forks a conversation; the old branch stops counting). No entry means current.

Recall (``neocore.recall``) adds its own index tables to the same file.

Late writers
------------
A writer can read a message, spend seconds or minutes on it (a model call, a scorer, a
background pass) and write what it made from it after a forget or a withdrawal. One rule closes
that for every writer: nothing made from a message (its text, a piece of it, a fact or briefing
built on it, its id) is committed unless, inside the same commit, every message and fact it
rests on is still live: held, and its latest access decision active. ``forget`` withdraws its
messages first (``revoke_many``), so from then on a writer's check fails, and its later passes
remove whatever was committed before. In the memory file the check (``not_live``) runs inside
the writer's own write transaction, after ``begin_write`` took the write lock. For the files
beside it the writer holds the copies lock (``neocore.assistant.copies``), which a forget's
scrub holds too, and checks with a fresh read: ``live_facts`` for facts (held, no source dead,
``dead_source``), ``Store.not_live`` for messages. It re-reads the file there too, so what a
scrub took out meanwhile stays out, and writes through ``copies.replace``. A writer that cannot
take the lock in time (TimeoutError) writes nothing and says ``busy`` in its receipt.

Every writer of message-derived text or ids, and where it commits:

- ``Store.capture``: ``evidence``; ``evidence_no_recapture`` refuses a forgotten message.
- ``recall.refresh``: ``recall_spans``, their full-text rows, ``recall_indexed``; one
  transaction, which takes the write lock and drops the messages no longer live before it
  indexes any (a full-text 'delete' would leave their words in a segment until a merge).
- ``recall._embed_missing``: vectors, only for a span or fact still there (``EXISTS``).
- ``recall.form_facts``, ``recall.add_fact`` (lessons, corrections, ``neocore_remember``),
  ``recall.put_facts`` (undo): ``recall_facts`` and ``recall_fact_sources``; ``not_live`` in
  the insert's transaction, so a fact with a source not live is never inserted.
  ``recall._mark_formed``: ids, live ones only.
- ``Store.move``: re-points facts to the row that stays (one transaction).
- Files, each under the copies lock:
  - pending outcome checks: ``outcomes.remember`` (from ``DevMemory._commit``, reading the
    items again through ``authorized_items``) and ``outcomes.judge``'s final write
    (``_write_judged`` keeps what a judged check taught only when every item it quotes is
    still readable, then ``_write_pending`` re-reads the file less the checks done);
  - the NeoSift queue: ``share.add`` from ``DevMemory._share`` (``_turn_live``: every turn id,
    stored or not yet, still live); ``share.send`` re-reads each batch under the lock;
  - briefings: ``profile._commit`` (its facts and sources read again: unchanged, or nothing
    is written);
  - lessons' list of facts seen: ``lessons._save`` (``live_facts``); ``lessons.backfill``
    reads only facts with no ``dead_source``, and ``add_fact`` checks again;
  - sleep verdicts: ``sleep._save`` (from ``sleep`` and its reopen pass, and
    ``hygiene._verdicts``), ``live_facts`` on every fact a verdict names; a change refused
    leaves the verdict the fact had (a correction's undo brings the fact back with it);
  - dates a fact holds between: ``validity.set_range`` (``live_facts``; ValueError);
  - learnt rules: ``prefs.record``, ``settle``, ``set_flag`` read, add and write under the
    lock; a quote is the caller's own text, scrubbed by wording.
- ``changes.run``: undo copies are linked when a pass starts, ``run.json`` is written when it
  ends. A forget edits the copies of passes still running too (``forget_in_undo`` on a run
  with no ``run.json``, again in its last pass under the lock), and writes the ids it erased
  to ``erased.jsonl`` first; a pass that ends later takes them out of its own record
  (``changes._settle``, from ``_end`` holding the lock).
- ``changes.undo``: holds the forget owner lock (``copies.owner``) from start to end, so no
  forget runs between its steps; its facts go back through ``put_facts``, and the state files
  are restored under the copies lock, each copy read there, with the briefings on a fact or
  message no longer live (``live_facts``, ``not_live``) taken out, and the verdicts and dates
  (ids only) on a fact gone for good (``changes._gone_for_good``: kept by no undo run; while a
  pass is still going, only one a forget erased). A fact a correction withdrew keeps them for
  that correction's undo; so does the same claim a forget kept in an undo run of its own, and
  once that run is undone the fact leaves ``erased.jsonl`` (``changes._unerase``).
- Imports go through ``Store.capture`` and ``add_fact``.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS evidence (
    evidence_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    content TEXT NOT NULL,
    speaker TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    thread_id TEXT,
    sensitivity TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS evidence_thread ON evidence(thread_id, timestamp);
CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts USING fts5(
    content, content='evidence', content_rowid='rowid', tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS evidence_fts_insert AFTER INSERT ON evidence BEGIN
    INSERT INTO evidence_fts(rowid, content) VALUES (new.rowid, new.content);
END;
CREATE TRIGGER IF NOT EXISTS evidence_fts_delete AFTER DELETE ON evidence BEGIN
    INSERT INTO evidence_fts(evidence_fts, rowid, content)
    VALUES ('delete', old.rowid, old.content);
END;
CREATE TRIGGER IF NOT EXISTS evidence_no_update BEFORE UPDATE ON evidence BEGIN
    SELECT RAISE(ABORT, 'evidence is immutable: capture a new revision instead');
END;
CREATE TABLE IF NOT EXISTS evidence_access (
    disposition_id TEXT PRIMARY KEY,
    evidence_id TEXT NOT NULL,
    state TEXT NOT NULL,
    tombstone_hash TEXT,
    reason TEXT NOT NULL,
    authorized_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS evidence_access_evidence ON evidence_access(evidence_id, created_at);
CREATE TABLE IF NOT EXISTS forgotten_revisions (
    family_key BLOB NOT NULL CHECK(typeof(family_key)='blob' AND length(family_key)=33),
    revision TEXT NOT NULL,
    PRIMARY KEY(family_key,revision)
) WITHOUT ROWID;
CREATE TRIGGER IF NOT EXISTS evidence_no_recapture BEFORE INSERT ON evidence
WHEN EXISTS (SELECT 1 FROM evidence_access WHERE evidence_id=new.evidence_id AND state='forgotten')
BEGIN
    SELECT RAISE(IGNORE);
END;
CREATE TABLE IF NOT EXISTS branch_status (
    disposition_id TEXT PRIMARY KEY,
    branch_id TEXT NOT NULL,
    disposition TEXT NOT NULL,
    replacement_branch_id TEXT,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

CONVERSATION = "conversation"
SPEAKERS = {"user": "User", "assistant": "Assistant"}
FULL_TEXT = ("evidence_fts", "recall_spans_fts", "recall_facts_fts")  # merged after a forget
ERASE_PENDING = ".erase-pending"  # beside the file while a reader holds up a forget's erasure


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _id(prefix: str, *parts: str) -> str:
    return prefix + hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:20]


def evidence_id_for(thread_id: str, *, branch_id: str, turn_id: str, revision: str,
                    role: str) -> str:
    """The id ``Store.capture`` gives a message: the same message always gets the same id, so a
    second capture of it (an import run twice) adds nothing."""
    # Same id stem for both sides of a turn, user first: a reply stored with its prompt's
    # time then reads after the prompt.
    side = str(list(SPEAKERS).index(role))
    return _id("ev_", thread_id, branch_id, turn_id, revision) + side


def revision_thread_bucket(thread: str) -> int:
    """A coarse partition lets recall skip unrelated threads after an erasure."""
    return hashlib.sha256(thread.encode()).digest()[0]


def revision_family_key(family: tuple[str, str, str, str]) -> bytes:
    """One bucket byte followed by the SHA-256 digest of the complete revision identity."""
    bucket = bytes([revision_thread_bucket(family[0])])
    return bucket + hashlib.sha256(json.dumps(family, separators=(",", ":")).encode()).digest()


def _record_access(
    db: sqlite3.Connection, evidence_id: str, state: str, reason: str, by: str
) -> None:
    at = _now()
    # Two decisions can share one clock tick: the id gets its own random part, and readers
    # take the latest by time, then by the order written (rowid).
    cursor = db.execute(
        "INSERT INTO evidence_access(disposition_id,evidence_id,state,tombstone_hash,"
        "reason,authorized_by,created_at) SELECT ?,?,?,CASE WHEN ?='forgotten' THEN "
        "(SELECT source_hash FROM evidence WHERE evidence_id=?) END,?,?,? "
        "WHERE CASE WHEN ?='forgotten' THEN (SELECT state FROM evidence_access WHERE evidence_id=? "
        "ORDER BY created_at DESC,rowid DESC LIMIT 1) IS NOT 'forgotten' "
        "ELSE NOT EXISTS (SELECT 1 FROM evidence_access WHERE evidence_id=? AND state='forgotten') END",
        (_id("access_", evidence_id, state, at, uuid.uuid4().hex), evidence_id, state, state,
         evidence_id, reason, by, at, state, evidence_id, evidence_id),
    )
    if state == "active" and not cursor.rowcount:
        raise ValueError("forgotten evidence cannot be restored")


def _forget_one(db: sqlite3.Connection, evidence_id: str, reason: str, by: str) -> None:
    _record_access(db, evidence_id, "forgotten", reason, by)
    row = db.execute(
        "SELECT thread_id,json_extract(metadata_json,'$.conversation_branch_id'),"
        "json_extract(metadata_json,'$.turn_id'),json_extract(metadata_json,'$.experience_role'),"
        "json_extract(metadata_json,'$.turn_revision_id') FROM evidence "
        "WHERE evidence_id=? AND source_type='conversation' AND json_valid(metadata_json)",
        (evidence_id,),
    ).fetchone()
    if row is not None:
        thread, branch, turn, role, revision = row
        family = (str(thread or ""), str(branch or ""), str(turn or evidence_id), str(role or ""))
        db.execute(
            "INSERT OR IGNORE INTO forgotten_revisions(family_key,revision) VALUES(?,?)",
            (revision_family_key(family), "" if revision is None else str(revision)),
        )
    db.execute("DELETE FROM evidence WHERE evidence_id=?", (evidence_id,))


NOT_ACTIVE = ("SELECT d.evidence_id FROM evidence_access d WHERE d.state<>'active' "
              "AND d.rowid=(SELECT x.rowid FROM evidence_access x "
              "WHERE x.evidence_id=d.evidence_id ORDER BY x.created_at DESC,x.rowid DESC LIMIT 1)")


def dead_source(fact: str) -> str:
    """SQL: the fact ``fact`` (a column or ``?``) rests on a message that is not live: gone
    (forgotten or moved messages are deleted) or withdrawn."""
    return ("EXISTS (SELECT 1 FROM recall_fact_sources s LEFT JOIN evidence e "
            f"ON e.evidence_id=s.evidence_id WHERE s.fact_id={fact} AND (e.evidence_id IS NULL "
            f"OR e.evidence_id IN ({NOT_ACTIVE})))")


def begin_write(db: sqlite3.Connection) -> None:
    """Take the write lock now, so no forget commits between a liveness check and the write it
    guards (a deferred transaction would read an older snapshot)."""
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")


def live_facts(rows: Any, ids: Iterable[str]) -> set[str]:
    """Of these fact ids, those still held with every source live, read fresh through ``rows``
    (``Store.rows``). For a writer of the files beside the memory (verdicts, lists of facts
    seen): call it holding the copies lock, just before the write it guards."""
    wanted = sorted({str(i) for i in ids if i})
    if not wanted:
        return set()
    return {str(r["fact_id"]) for r in rows(
        "SELECT f.fact_id FROM recall_facts f WHERE f.fact_id IN (SELECT value FROM "
        f"json_each(?)) AND NOT {dead_source('f.fact_id')}", (json.dumps(wanted),))}


def not_live(db: sqlite3.Connection, ids: Iterable[str], *, unstored: bool = False) -> set[str]:
    """Of these message ids, those that are not live: withdrawn, forgotten, moved, or not held.
    ``unstored``: an id memory never held (no row, no decision) counts as live, for a turn the
    store has not caught up with yet. Call it inside the write transaction it guards, after
    ``begin_write``: see "Late writers" above."""
    wanted = list(dict.fromkeys(str(i) for i in ids if i))
    dead: set[str] = set()
    for start in range(0, len(wanted), 500):
        part = json.dumps(wanted[start:start + 500])
        held = {str(r[0]) for r in db.execute(
            "SELECT evidence_id FROM evidence WHERE evidence_id IN (SELECT value FROM "
            "json_each(?))", (part,))}
        latest = {str(r[0]): str(r[1]) for r in db.execute(
            "SELECT d.evidence_id,d.state FROM evidence_access d WHERE d.evidence_id IN (SELECT "
            "value FROM json_each(?)) AND d.rowid=(SELECT x.rowid FROM evidence_access x WHERE "
            "x.evidence_id=d.evidence_id ORDER BY x.created_at DESC,x.rowid DESC LIMIT 1)",
            (part,))}
        for evidence_id in json.loads(part):
            if latest.get(evidence_id, "active") != "active":
                dead.add(evidence_id)
            elif evidence_id not in held and not (unstored and evidence_id not in latest):
                dead.add(evidence_id)
    return dead


def erasure_pending(path: str | Path) -> bool:
    """A forget's freed pages may still be in the write-ahead log (``Store.settle_erasure``)."""
    return Path(str(path) + ERASE_PENDING).exists()


class Store:
    """A thread-safe handle on one memory file."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._erasure_checked = 0.0  # when a pending erasure was last looked for
        self._closed = False
        self._connection = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self._connection.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA busy_timeout=30000")
        # What is deleted is overwritten, not left in the file's free space: forget means gone.
        self._connection.execute("PRAGMA secure_delete=ON")
        with self.connection() as connection:
            connection.executescript(_SCHEMA)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """One transaction: committed when the block ends, rolled back if it raises."""
        with self._lock:
            try:
                yield self._connection
                self._connection.commit()
            except BaseException:
                self._connection.rollback()
                raise
            if time.monotonic() - self._erasure_checked > 1:  # a stat a second at most
                self.finish_erasure()

    @contextmanager
    def read_snapshot(self) -> Iterator[None]:
        """One short consistent read for authority checks. Never held across a scorer call."""
        with self._lock:
            connection = self._connection
            own = not connection.in_transaction
            if own:
                connection.execute("BEGIN")
            try:
                yield
            finally:
                if own:
                    connection.rollback()

    def rows(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._connection.execute(sql, tuple(params)).fetchall())

    def read_version(self) -> tuple[int, int, int] | None:
        """Stamp for reusable index metadata on this connection only.

        SQLite's data_version observes other connections; total_changes observes this one.
        DDL need not touch rows. Never publish data read inside an unfinished transaction.
        """
        with self._lock:
            db = self._connection
            if db.in_transaction:
                return None
            return (db.total_changes, db.execute("PRAGMA main.data_version").fetchone()[0],
                    db.execute("PRAGMA main.schema_version").fetchone()[0])

    def close(self) -> None:
        """Safe to call again: a closed handle has nothing left to finish or close."""
        with self._lock:
            if self._closed:
                return
            self.finish_erasure()
            self._connection.close()
            self._closed = True

    # -- capture ---------------------------------------------------------------------------

    def capture(
        self,
        content: str,
        *,
        role: str,
        thread_id: str,
        occurred_at: str | None = None,
        turn_id: str = "",
        revision: str = "1",
        branch_id: str = "",
        scope: str = "internal",
        speaker: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> str | None:
        """Store one message. Returns its evidence id, or None when that exact message (same
        conversation, branch, turn, revision and role) was already captured."""
        if role not in SPEAKERS:
            raise ValueError(f"role must be one of {sorted(SPEAKERS)}")
        if not content.strip():
            return None
        branch = branch_id or f"{thread_id}:main"
        turn = turn_id or hashlib.sha256(content.encode()).hexdigest()[:16]
        evidence_id = evidence_id_for(thread_id, branch_id=branch, turn_id=turn,
                                      revision=revision, role=role)
        meta = {**(metadata or {}), "experience_role": role, "conversation_branch_id": branch,
                "turn_id": turn, "turn_revision_id": revision}
        with self.connection() as connection:
            cursor = connection.execute(
                "INSERT OR IGNORE INTO evidence(evidence_id,source_type,content,speaker,timestamp,"
                "thread_id,sensitivity,source_hash,metadata_json,created_utc) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (evidence_id, CONVERSATION, content, speaker or SPEAKERS[role],
                 occurred_at or _now(), thread_id, scope,
                 hashlib.sha256(content.encode()).hexdigest(),
                 json.dumps(meta, sort_keys=True, separators=(",", ":")), _now()),
            )
        return evidence_id if cursor.rowcount else None

    def capture_turn(
        self,
        *,
        thread_id: str,
        user: str,
        assistant: str = "",
        occurred_at: str | None = None,
        turn_id: str = "",
        revision: str = "1",
        branch_id: str = "",
        scope: str = "internal",
        metadata: dict[str, Any] | None = None,
    ) -> list[str]:
        """Store one exchange: the user's message and the assistant's reply."""
        turn = turn_id or hashlib.sha256(f"{occurred_at}:{user}".encode()).hexdigest()[:16]
        common = {"thread_id": thread_id, "occurred_at": occurred_at, "turn_id": turn,
                  "revision": revision, "branch_id": branch_id, "scope": scope,
                  "metadata": metadata}
        ids = [self.capture(user, role="user", **common)]
        if assistant:
            ids.append(self.capture(assistant, role="assistant", **common))
        return [i for i in ids if i]

    # -- governance ------------------------------------------------------------------------

    def revoke(self, evidence_id: str, *, reason: str, by: str = "user") -> None:
        """Stop ``evidence_id`` (and every fact formed from it) from being recalled."""
        self.revoke_many([evidence_id], reason=reason, by=by)

    def revoke_many(self, evidence_ids: Sequence[str], *, reason: str, by: str = "user") -> None:
        """``revoke`` for many messages in one transaction: recall stops serving all of them at
        once."""
        with self.connection() as db:
            for evidence_id in dict.fromkeys(evidence_ids):
                _record_access(db, evidence_id, "revoked", reason, by)

    def restore(self, evidence_id: str, *, reason: str, by: str = "user") -> None:
        """Undo a revoke. Forgotten evidence cannot be restored: its text is gone."""
        with self.connection() as db:
            _record_access(db, evidence_id, "active", reason, by)

    def move(self, evidence_ids: Sequence[str], to: str, *, reason: str, by: str) -> None:
        """``to`` holds the same message as ``evidence_ids`` (an import stored it again as the
        turn's next revision: a regenerated reply the chat switched back to). One row per
        message: the older rows go, and the facts formed from them, and whether facts are formed
        from them at all, move to ``to``. Each keeps a "moved" decision (no tombstone: its words
        are still held), so an import walks past its revision. Nothing is recalled from it."""
        with self.connection() as db:
            if not db.in_transaction:
                db.execute("BEGIN IMMEDIATE")
            tables = {str(r[0]) for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            for old in dict.fromkeys(evidence_ids):
                if old == to:
                    continue
                _record_access(db, old, "moved", reason, by)
                for table in ("recall_fact_sources", "recall_fact_formed"):
                    if table in tables:  # recall's own tables, once it has made them
                        db.execute(f"UPDATE OR IGNORE {table} SET evidence_id=? "  # noqa: S608
                                   "WHERE evidence_id=?", (to, old))
                        db.execute(f"DELETE FROM {table} WHERE evidence_id=?", (old,))  # noqa: S608
                db.execute("DELETE FROM evidence WHERE evidence_id=?", (old,))

    def forget(self, evidence_id: str, *, reason: str, by: str = "user",
               keep_undo: bool = False) -> None:
        """Delete the text for good, keeping an audit tombstone (its hash, when and why).
        ``keep_undo``: the caller takes what was forgotten out of the undo copies itself
        (``inspector.forget_for_good`` does); otherwise they all go."""
        self.forget_many([evidence_id], reason=reason, by=by, keep_undo=keep_undo)

    def forget_many(self, evidence_ids: Sequence[str], *, reason: str, by: str = "user",
                    keep_undo: bool = False, batch: int = 500) -> None:
        """``forget`` for many messages, ``batch`` to a transaction rather than one each."""
        ids = list(dict.fromkeys(evidence_ids))
        for start in range(0, len(ids), batch):
            with self.connection() as db:
                # Timestamp the terminal disposition after earlier writers have finished.
                if not db.in_transaction:
                    db.execute("BEGIN IMMEDIATE")
                for evidence_id in ids[start:start + batch]:
                    _forget_one(db, evidence_id, reason, by)
        if ids and self.path != ":memory:" and not keep_undo:
            # Undo copies (``neocore.assistant.changes``) may hold text derived from what is
            # being forgotten: they go too.
            import shutil

            shutil.rmtree(Path(self.path).parent / "undo", ignore_errors=True)

    def settle_erasure(self) -> bool:
        """After forgetting, once per batch: merge each full-text index (a deleted row's words
        otherwise stay in an old index segment until a merge happens to rewrite it) and empty
        the write-ahead log into the file, so older copies of a page are not left in the log.
        With ``secure_delete`` the freed space is overwritten. Never waits for a reader: while
        another connection still reads an older snapshot, its pages stay in the log, a marker
        beside the file says so (``erasure_pending``) and the first write or open after that
        reader is done finishes it. True when the file is clean now."""
        with self._lock:
            tables = {str(r[0]) for r in self._connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
        with self.connection() as db:
            for table in FULL_TEXT:
                if table in tables:
                    db.execute(f"INSERT INTO {table}({table}) VALUES('optimize')")
        if self.path == ":memory:":
            return True
        Path(self.path + ERASE_PENDING).touch()
        # The caller's own change-log line says whether the file is clean now.
        return self._finish_erasure(later=False)

    def finish_erasure(self) -> bool:
        """Finish an erasure a reader held up, if one is pending and no reader holds it up any
        more. Never waits. True when nothing is pending. When it finishes one, the change log
        (``changes.jsonl`` beside the file) says the file is clean now: the forget's own line
        said it was not yet."""
        return self._finish_erasure(later=True)

    def _finish_erasure(self, *, later: bool) -> bool:
        self._erasure_checked = time.monotonic()
        marker = Path(self.path + ERASE_PENDING)
        if self.path == ":memory:" or not marker.exists():
            return True
        with self._lock:
            if self._connection.in_transaction or not self._checkpoint():
                return False
        try:
            marker.unlink()
        except FileNotFoundError:
            return True  # another handle finished it, and said so
        if later:
            from neocore.assistant import changes

            home = Path(self.path).parent
            # Only where a change log is kept (a NeoCore home: the forget's own line said the
            # file was not clean yet), never beside a library's file. A log that cannot be
            # written never fails the write that finished the erasure.
            if (home / changes.LOG).exists():
                try:
                    changes.log(home, {
                        "what": "erasure finished", "by": "neocore", "file_clean": True,
                        "note": "the freed pages a reader held up after a forget are erased now"})
                except OSError:
                    pass
        return True

    def _checkpoint(self) -> bool:
        """Empty the write-ahead log into the file and truncate it, without waiting: False
        while another connection still reads from the log (or writes)."""
        db = self._connection
        db.execute("PRAGMA busy_timeout=0")
        try:
            busy, _, _ = db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        except sqlite3.OperationalError:
            return False
        finally:
            db.execute("PRAGMA busy_timeout=30000")
        return not busy

    def not_live(self, evidence_ids: Iterable[str], *, unstored: bool = False) -> set[str]:
        """``not_live`` on what is committed now, for a writer outside this file that checks
        holding the copies lock (see "Late writers")."""
        with self._lock:
            return not_live(self._connection, evidence_ids, unstored=unstored)

    def state(self, evidence_id: str) -> str:
        found = self.rows(
            "SELECT state FROM evidence_access WHERE evidence_id=? "
            "ORDER BY created_at DESC,rowid DESC LIMIT 1", (evidence_id,))
        return str(found[0]["state"]) if found else "active"

    def abandon_branch(self, branch_id: str, *, reason: str,
                       replacement: str | None = None) -> None:
        """An edited message forked the conversation: the old branch stops being recalled."""
        at = _now()
        # Two decisions can share one clock tick, as with access decisions: the id gets its
        # own random part, and readers take them by time, then by the order written (rowid).
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO branch_status(disposition_id,branch_id,disposition,"
                "replacement_branch_id,reason,created_at) VALUES(?,?,?,?,?,?)",
                (_id("branch_", branch_id, at, uuid.uuid4().hex), branch_id, "abandoned",
                 replacement, reason, at),
            )
