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
- ``chat_cards``: each chat's own summary "as of" a time (``neocore.assistant.cards``), keyed by
  the chat's ``thread_id``, in the scope of its messages. ``chat_cards_forgotten``: chats with a
  forgotten message; their cards are deleted with it and none is saved for them again.
- ``threads``, ``thread_members`` and ``thread_state``: the opt-in map of subjects followed
  across chats, the facts and cards that name each, and its nightly pass's state
  (``neocore.assistant.threads``). A forget deletes, whole, every thread that drew on the
  forgotten message (a fact of it, a card of its chat, or its chat), and the names the pass had
  asked the model about that the forgotten text held.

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
- Chat cards: ``cards.save`` checks, in its own write transaction, that the chat has no
  forgotten message (``chat_cards_forgotten``, written by the forget in the transaction that
  deletes the message and the chat's cards). A card of a chat with a withdrawn message is
  kept but not shown.
- Threads: a forget deletes, whole, every thread whose members, chats or story sources hold
  the forgotten item, and takes the names its text could give out of the asked lists
  (``forget_threads``, in the forget's transaction). So does every other deletion of a fact
  (``delete_facts`` for a fact forgotten on its own, the same claim, a correction or an undo,
  and the purge of facts on a message no longer live), in its own transaction, and a thread
  named from a sample of a deleted fact or card goes too. A pass (``threads._commit``) writes its
  map in one write transaction that first checks, inside it, every fact and card it read: a
  thread that drew on one forgotten (or on a chat forgotten) since the pass started is left
  out whole, and a story is kept only while every source is still held and live. Its state
  (asked names) is read again and merged there, so a forget's edit is never written over.
- Imports go through ``Store.capture`` and ``add_fact``.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from neocore._time import decision_order, register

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
CREATE TABLE IF NOT EXISTS chat_cards (
    card_id TEXT PRIMARY KEY,
    chat_key TEXT NOT NULL,
    host TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    sensitivity TEXT NOT NULL,
    as_of TEXT NOT NULL,
    saved_at TEXT NOT NULL,
    source TEXT NOT NULL,
    text TEXT NOT NULL,
    text_sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chat_cards_chat ON chat_cards(chat_key, as_of);
CREATE INDEX IF NOT EXISTS chat_cards_time ON chat_cards(sensitivity, as_of);
CREATE TABLE IF NOT EXISTS chat_cards_forgotten (
    chat_key TEXT PRIMARY KEY,
    at TEXT NOT NULL,
    scopes_json TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS chat_cards_policy (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    legacy_before TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_cards_legacy (
    chat_key TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS chat_cards_permissions (
    chat_key TEXT NOT NULL,
    allowed INTEGER NOT NULL CHECK(allowed IN (0,1)),
    at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_cards_starts (
    chat_key TEXT PRIMARY KEY,
    started_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_cards_forgotten_prefixes (
    prefix TEXT NOT NULL,
    sensitivity TEXT NOT NULL,
    at TEXT NOT NULL,
    PRIMARY KEY(prefix,sensitivity)
);
CREATE TABLE IF NOT EXISTS threads (
    sensitivity TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    name TEXT NOT NULL,
    aliases_json TEXT NOT NULL DEFAULT '[]',
    parents_json TEXT NOT NULL DEFAULT '[]',
    about TEXT NOT NULL DEFAULT '',
    first_at TEXT NOT NULL DEFAULT '',
    last_at TEXT NOT NULL DEFAULT '',
    mentions INTEGER NOT NULL DEFAULT 0,
    chats_json TEXT NOT NULL DEFAULT '[]',
    story TEXT NOT NULL DEFAULT '',
    story_at TEXT NOT NULL DEFAULT '',
    story_sources_json TEXT NOT NULL DEFAULT '[]',
    kind TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    named_from_json TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY(sensitivity, thread_id)
);
CREATE TABLE IF NOT EXISTS thread_members (
    sensitivity TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    PRIMARY KEY(sensitivity, thread_id, item_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS thread_members_item ON thread_members(item_id);
CREATE TABLE IF NOT EXISTS thread_state (
    sensitivity TEXT PRIMARY KEY,
    state_json TEXT NOT NULL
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
        "WHERE NOT EXISTS (SELECT 1 FROM evidence_access WHERE evidence_id=? AND state='forgotten')",
        (_id("access_", evidence_id, state, at, uuid.uuid4().hex), evidence_id, state, state,
         evidence_id, reason, by, at, evidence_id),
    )
    if state == "active" and not cursor.rowcount:
        raise ValueError("forgotten evidence cannot be restored")


def _forget_one(db: sqlite3.Connection, evidence_id: str, reason: str, by: str,
                card_scope: str = "") -> None:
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
    found = db.execute("SELECT thread_id,content,sensitivity FROM evidence WHERE evidence_id=?",
                       (evidence_id,)).fetchone()
    chat = str(found[0] or "") if found is not None else ""
    texts = [str(found[1])] if found is not None else []
    items: list[str] = []
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                  "AND name='recall_fact_sources'").fetchone():
        # The facts of this message, whichever chat each was filed under.
        for fact, text in db.execute(
                "SELECT s.fact_id,coalesce(f.text,'') FROM recall_fact_sources s LEFT JOIN "
                "recall_facts f ON f.fact_id=s.fact_id WHERE s.evidence_id=?", (evidence_id,)):
            items.append(str(fact))
            texts.append(str(text))
    if chat:
        scopes = {card_scope or str(found[2])}
        for card, title, text, scope in db.execute(
                "SELECT card_id,title,text,sensitivity FROM chat_cards WHERE chat_key=?"
                + (" AND sensitivity=?" if card_scope else ""),
                (chat, card_scope) if card_scope else (chat,)):
            items.append(str(card))
            texts += [str(title), str(text)]
            scopes.add(str(scope))
        _forget_chat_summaries(db, chat, scopes, only_scope=card_scope)
    forget_threads(db, "" if card_scope else chat, items, texts)
    db.execute("DELETE FROM evidence WHERE evidence_id=?", (evidence_id,))


def _forget_chat_summaries(db: sqlite3.Connection, chat: str, scopes: Iterable[str], *,
                           only_scope: str = "") -> None:
    """A chat's cards may quote any of its messages, and the host still holds the forgotten one
    in its own window, so a later summary could quote it again: the chat's cards go, and none is
    saved for it again. ``scopes``: those of what was forgotten, the only ones a memory server
    tells that the chat was forgotten. Unknown scopes still block cards everywhere, but are
    never disclosed remotely."""
    held = db.execute("SELECT scopes_json FROM chat_cards_forgotten WHERE chat_key=?",
                      (chat,)).fetchone()
    known = set(json.loads(held[0] or "[]")) if held is not None else set()
    scopes = set(scopes)
    every = (held is not None and not known) or not scopes
    db.execute("INSERT OR REPLACE INTO chat_cards_forgotten(chat_key,at,scopes_json) "
               "VALUES(?,?,?)", (chat, _now(), "[]" if every else json.dumps(sorted(
                   known | scopes))))
    db.execute("DELETE FROM chat_cards WHERE chat_key=?" + (
        " AND sensitivity=?" if only_scope else ""),
        (chat, only_scope) if only_scope else (chat,))


_NAME_TOKEN = re.compile(r"[^\W_]+")


def names_in(names: Iterable[str], texts: Iterable[str]) -> set[str]:
    """Of ``names`` (squashed, as the threads pass keys them: lower case, spaces and punctuation
    dropped), those written in one of ``texts`` as a run of whole words, however many."""
    wanted = {str(a) for a in names if a}
    if not wanted:
        return set()
    longest = max(len(a) for a in wanted)
    found: set[str] = set()
    for text in texts:
        words = _NAME_TOKEN.findall(str(text).casefold())
        for start in range(len(words)):
            run = ""
            for index in range(start, len(words)):
                run += words[index]
                if len(run) > longest:
                    break
                if run in wanted:
                    found.add(run)
    return found


def forget_threads(db: sqlite3.Connection, chat: str, items: list[str],
                    texts: list[str]) -> None:
    """Threads (``neocore.assistant.threads``) built on deleted material are deleted whole:
    every thread with one of ``items`` (fact or card ids) among its members, its story's sources
    or the items whose samples it was named from, every thread on ``chat`` (a chat with a
    forgotten message), and a parent left with nothing under it and no material of its own; the
    threads left name none of them as a parent. The names the pass asked the model about go from
    its state too when ``texts`` (the deleted text) held them or a deleted thread bore them, so
    nothing of it stays behind, with the model off or threads off. Every path that deletes a
    message or a fact runs this in its own transaction:
    ``_forget_one``, ``move`` and the recall engine's ``delete_facts`` and stale-fact purge."""
    if not db.execute("SELECT 1 FROM threads LIMIT 1").fetchone() and not db.execute(
            "SELECT 1 FROM thread_state LIMIT 1").fetchone():
        return
    listed = json.dumps(sorted(set(items)))
    hit = {(str(r[0]), str(r[1])) for r in db.execute(
        "SELECT sensitivity,thread_id FROM thread_members WHERE item_id IN "
        "(SELECT value FROM json_each(?)) UNION SELECT sensitivity,thread_id FROM threads t "
        "WHERE EXISTS (SELECT 1 FROM json_each(t.chats_json) WHERE value=? AND value!='') "
        "OR EXISTS (SELECT 1 FROM json_each(t.story_sources_json) j WHERE j.value IN "
        "(SELECT value FROM json_each(?))) OR EXISTS (SELECT 1 FROM "
        "json_each(t.named_from_json) j WHERE j.value IN (SELECT value FROM json_each(?)))",
        (listed, chat, listed, listed))}
    names: list[str] = []
    scopes = {scope for scope, _ in hit}
    while hit:
        for scope, thread in hit:
            for name, aliases in db.execute(
                    "SELECT name,aliases_json FROM threads WHERE sensitivity=? AND thread_id=?",
                    (scope, thread)):
                names += [str(name), *json.loads(aliases or "[]")]
            db.execute("DELETE FROM threads WHERE sensitivity=? AND thread_id=?", (scope, thread))
            db.execute("DELETE FROM thread_members WHERE sensitivity=? AND thread_id=?",
                       (scope, thread))
        hit = set()
        for scope in scopes:  # a parent with nothing left under it and nothing of its own
            rows = db.execute(
                "SELECT thread_id,name,parents_json,EXISTS (SELECT 1 FROM thread_members m "
                "WHERE m.sensitivity=t.sensitivity AND m.thread_id=t.thread_id) FROM threads t "
                "WHERE sensitivity=?", (scope,)).fetchall()
            under = {"".join(_squashed(p)) for r in rows for p in json.loads(r[2] or "[]")}
            hit |= {(scope, str(r[0])) for r in rows
                    if not r[3] and "".join(_squashed(str(r[1]))) not in under}
    bore = {"".join(_squashed(n)) for n in names}
    for scope in scopes:  # a thread left keeps no deleted one's name as its parent
        for thread, parents in db.execute("SELECT thread_id,parents_json FROM threads WHERE "
                                          "sensitivity=?", (scope,)).fetchall():
            named = json.loads(parents or "[]")
            kept = [p for p in named if "".join(_squashed(p)) not in bore]
            if kept != named:
                db.execute("UPDATE threads SET parents_json=? WHERE sensitivity=? AND "
                           "thread_id=?", (json.dumps(kept), scope, thread))
    for scope, state in db.execute("SELECT sensitivity,state_json FROM thread_state").fetchall():
        try:
            held = json.loads(state)
        except ValueError:
            continue
        asked = held.get("asked") if isinstance(held, dict) else None
        if not isinstance(asked, list):
            continue
        dropped = bore | names_in(asked, texts)
        if any(a in dropped for a in asked):
            held["asked"] = [a for a in asked if a not in dropped]
            db.execute("UPDATE thread_state SET state_json=? WHERE sensitivity=?",
                       (json.dumps(held), scope))


def _squashed(name: str) -> list[str]:
    return _NAME_TOKEN.findall(str(name).casefold())


NOT_ACTIVE = ("SELECT d.evidence_id FROM evidence_access d WHERE "
              "(d.state<>'active' OR neocore_instant(d.created_at) IS NULL) "
              "AND d.rowid=(SELECT x.rowid FROM evidence_access x "
              f"WHERE x.evidence_id=d.evidence_id ORDER BY {decision_order('x')} LIMIT 1)")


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
            "SELECT d.evidence_id,CASE WHEN d.state='active' AND neocore_instant(d.created_at) "
            "IS NULL THEN 'revoked' ELSE d.state END FROM evidence_access d WHERE d.evidence_id IN (SELECT "
            "value FROM json_each(?)) AND d.rowid=(SELECT x.rowid FROM evidence_access x WHERE "
            f"x.evidence_id=d.evidence_id ORDER BY {decision_order('x')} LIMIT 1)",
            (part,))}
        for evidence_id in json.loads(part):
            if latest.get(evidence_id, "active") != "active":
                dead.add(evidence_id)
            elif evidence_id not in held and not (unstored and evidence_id not in latest):
                dead.add(evidence_id)
    return dead


def _upgrade_card_erasures(db: sqlite3.Connection) -> None:
    """0.3.x erased the chat identity with its message. A surviving side of the same turn
    identifies it exactly; otherwise old host summaries cannot establish a clean boundary."""
    if db.execute("SELECT 1 FROM chat_cards_policy WHERE singleton=1").fetchone():
        return
    begin_write(db)
    if db.execute("SELECT 1 FROM chat_cards_policy WHERE singleton=1").fetchone():
        return
    unknown = False
    chats: dict[str, set[str]] = {}
    for (ident,) in db.execute(
            "SELECT DISTINCT evidence_id FROM evidence_access WHERE state='forgotten'"):
        found = db.execute(
            "SELECT DISTINCT thread_id,sensitivity FROM evidence WHERE evidence_id=? OR "
            "(length(evidence_id)=length(?) AND substr(evidence_id,1,length(evidence_id)-1)="
            "substr(?,1,length(?)-1))", (ident, ident, ident, ident)).fetchall()
        attributed = [(str(chat), str(scope)) for chat, scope in found if chat]
        if not attributed:
            unknown = True
        for chat, scope in attributed:
            chats.setdefault(chat, set()).add(scope)
    for chat, scopes in chats.items():
        saved = db.execute("SELECT card_id,title,text,sensitivity FROM chat_cards WHERE chat_key=?",
                           (chat,)).fetchall()
        scopes.update(str(r[3]) for r in saved)
        _forget_chat_summaries(db, chat, scopes)
        forget_threads(db, chat, [str(r[0]) for r in saved],
                       [str(v) for r in saved for v in r[1:3]])
    db.execute("INSERT INTO chat_cards_policy(singleton,legacy_before) VALUES(1,?)",
               (_now() if unknown else "",))


def erasure_pending(path: str | Path) -> bool:
    """A forget's freed pages may still be in the write-ahead log (``Store.settle_erasure``)."""
    return Path(str(path) + ERASE_PENDING).exists()


class Store:
    """A thread-safe handle on one memory file."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            from neocore import update

            home = Path(self.path).parent
            update.register_served_home(home)
            if update.store_format(home) > update.DATA_FORMAT:
                raise RuntimeError("This NeoCore reader is older than the shared memory format; "
                                   "install a compatible release before opening this store.")
            update.record_store_format(home, update.DATA_FORMAT)
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._erasure_checked = 0.0  # when a pending erasure was last looked for
        self._closed = False
        self._connection = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        register(self._connection)
        self._connection.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA busy_timeout=30000")
        # What is deleted is overwritten, not left in the file's free space: forget means gone.
        self._connection.execute("PRAGMA secure_delete=ON")
        with self.connection() as connection:
            connection.executescript(_SCHEMA)
            if "named_from_json" not in {str(r[1]) for r in connection.execute(
                    "PRAGMA table_info(threads)")}:  # a map saved before it was kept
                connection.execute("ALTER TABLE threads ADD COLUMN named_from_json TEXT NOT NULL "
                                   "DEFAULT '[]'")
                # Prototype maps did not record the samples that named them. Their prose
                # cannot be safely attributed retroactively. Drop it, without resetting the
                # idle signature, failure wait or shared budget: only new material may rebuild.
                connection.execute("DELETE FROM threads")
                connection.execute("DELETE FROM thread_members")
                for scope, raw in connection.execute(
                        "SELECT sensitivity,state_json FROM thread_state WHERE sensitivity!=''"
                        ).fetchall():
                    try:
                        state = json.loads(raw)
                    except ValueError:
                        continue
                    if not isinstance(state, dict):
                        continue
                    state["asked"] = []
                    connection.execute("UPDATE thread_state SET state_json=? WHERE sensitivity=?",
                                       (json.dumps(state), scope))
            if "scopes_json" not in {str(r[1]) for r in connection.execute(
                    "PRAGMA table_info(chat_cards_forgotten)")}:  # legacy scopes are unknown
                connection.execute("ALTER TABLE chat_cards_forgotten ADD COLUMN scopes_json TEXT "
                                   "NOT NULL DEFAULT '[]'")
            _upgrade_card_erasures(connection)
            if "chats_checked" not in {str(r[1]) for r in connection.execute(
                    "PRAGMA table_info(chat_cards_policy)")}:
                connection.execute("ALTER TABLE chat_cards_policy ADD COLUMN chats_checked "
                                   "INTEGER NOT NULL DEFAULT 0")
            boundary, checked = connection.execute(
                "SELECT legacy_before,chats_checked FROM chat_cards_policy WHERE singleton=1"
            ).fetchone()
            if not checked:
                begin_write(connection)
                if boundary:
                    connection.execute("INSERT OR IGNORE INTO chat_cards_legacy SELECT DISTINCT "
                                       "thread_id FROM evidence WHERE thread_id IS NOT NULL AND "
                                       "(neocore_instant(created_utc) IS NULL OR "
                                       "neocore_instant(timestamp) IS NULL OR "
                                       "neocore_instant(created_utc)<=neocore_instant(?) OR "
                                       "neocore_instant(timestamp)<neocore_instant(?))",
                                       (boundary, boundary))
                    connection.execute("INSERT OR IGNORE INTO chat_cards_legacy SELECT DISTINCT "
                                       "chat_key FROM chat_cards WHERE neocore_instant(saved_at) "
                                       "IS NULL OR neocore_instant(saved_at)<=neocore_instant(?)",
                                       (boundary,))
                connection.execute("UPDATE chat_cards_policy SET chats_checked=1 WHERE singleton=1")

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
        respect_chat_tombstone: bool = False,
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
            begin_write(connection)
            held = connection.execute(
                "SELECT scopes_json FROM chat_cards_forgotten WHERE chat_key=? UNION ALL "
                "SELECT CASE WHEN sensitivity='' THEN '[]' ELSE json_array(sensitivity) END "
                "FROM chat_cards_forgotten_prefixes WHERE "
                "substr(?,1,length(prefix))=prefix", (thread_id, thread_id)).fetchall()
            if respect_chat_tombstone and any(
                    not (scopes := json.loads(r[0] or "[]")) or scope in scopes for r in held):
                return None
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
        respect_chat_tombstone: bool = False,
    ) -> list[str]:
        """Store one exchange: the user's message and the assistant's reply."""
        turn = turn_id or hashlib.sha256(f"{occurred_at}:{user}".encode()).hexdigest()[:16]
        common = {"thread_id": thread_id, "occurred_at": occurred_at, "turn_id": turn,
                  "revision": revision, "branch_id": branch_id, "scope": scope,
                  "metadata": metadata, "respect_chat_tombstone": respect_chat_tombstone}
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
                row = db.execute("SELECT thread_id,content FROM evidence WHERE evidence_id=?",
                                 (old,)).fetchone()
                items = [str(r[0]) for r in db.execute(
                    "SELECT fact_id FROM recall_fact_sources WHERE evidence_id=?", (old,))
                    ] if "recall_fact_sources" in tables else []
                if row is not None:
                    items += [str(r[0]) for r in db.execute(
                        "SELECT card_id FROM chat_cards WHERE chat_key=?", (row[0],))]
                    forget_threads(db, str(row[0] or ""), items, [str(row[1])])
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
                    keep_undo: bool = False, batch: int = 500, card_scope: str = "") -> None:
        """``forget`` for many messages, ``batch`` to a transaction rather than one each."""
        ids = list(dict.fromkeys(evidence_ids))
        for start in range(0, len(ids), batch):
            with self.connection() as db:
                # Timestamp the terminal disposition after earlier writers have finished.
                if not db.in_transaction:
                    db.execute("BEGIN IMMEDIATE")
                for evidence_id in ids[start:start + batch]:
                    _forget_one(db, evidence_id, reason, by, card_scope)
        if ids and self.path != ":memory:" and not keep_undo:
            # Undo copies (``neocore.assistant.changes``) may hold text derived from what is
            # being forgotten: they go too.
            import shutil

            shutil.rmtree(Path(self.path).parent / "undo", ignore_errors=True)

    def forget_chat_cards(self, chats: Sequence[str], *, scope: str = "") -> int:
        """Delete the cards of ``chats`` for good, with the threads built on them, and save none
        for those chats again: what ``forget`` does to the cards of a chat with a forgotten
        message, for a chat with cards and no messages to forget (one run in a scratch folder,
        say, or captured before capture was on). Returns the number of cards deleted."""
        deleted = 0
        with self.connection() as db:
            if not db.in_transaction:
                db.execute("BEGIN IMMEDIATE")
            for chat in dict.fromkeys(c for c in chats if c):
                items: list[str] = []
                texts: list[str] = []
                scopes: set[str] = {scope} if scope else set()
                for card, title, text, found_scope in db.execute(
                        "SELECT card_id,title,text,sensitivity FROM chat_cards WHERE chat_key=?"
                        + (" AND sensitivity=?" if scope else ""),
                        (chat, scope) if scope else (chat,)):
                    items.append(str(card))
                    texts += [str(title), str(text)]
                    scopes.add(str(found_scope))
                _forget_chat_summaries(db, chat, scopes, only_scope=scope)
                forget_threads(db, "" if scope else chat, items, texts)
                deleted += len(items)
        return deleted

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
            "SELECT CASE WHEN state='active' AND neocore_instant(created_at) IS NULL THEN "
            "'revoked' ELSE state END state FROM evidence_access WHERE evidence_id=? "
            f"ORDER BY {decision_order()} LIMIT 1", (evidence_id,))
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
