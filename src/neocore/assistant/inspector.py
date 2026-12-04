"""Why did my assistant still say that? See what NeoCore supplied, fix it, and prove the fix holds.

No model is called anywhere in this module: not to explain, not to correct, not to forget, not to
check. Everything reads the memory file and the state files beside it.

- **Answers log** (``answers.jsonl`` in the memory folder): each recall that supplied something is
  noted by ``DevMemory.recall``: when, which host and chat, the question (redacted, cut to
  ``PROMPT_CHARACTERS``) and the ids it supplied (message ids with character ranges, fact ids,
  the briefing with a digest of what it said). Never the memory text. ``"answer_log": false`` in ``config.json`` turns it off.
  Forgetting a message also clears any logged question that quotes it.
- **Explain** (``explain``): for one answer or a question, every supplied item with where it came
  from (conversation, host, project, date, message id, state) and what was built on it: the facts
  citing that message, the facts sleep judged to say the same thing, the facts each one replaced,
  the briefings resting on them, date ranges, lessons, learnt rules from the same conversation
  and why records with similar wording.
- **Correct and forget** (``plan`` then ``apply``) cascade through everything derived:

  * every fact citing a withdrawn or forgotten message is withdrawn with it, **including facts
    that other messages also support**. That is the safest choice: a fact built from several
    messages may carry exactly the wrong part, and keeping it with one citation dropped would
    leave a claim nobody can trace. Such facts are listed for review; their other messages stay
    in memory, and ``neocore undo`` brings a correction's facts back.
  * facts sleep judged duplicates of a withdrawn fact (the same claim, formed from another
    message) are withdrawn too; their messages are listed for review, since they still say it.
  * facts a withdrawn fact had replaced point at the correction instead, so an older stale fact
    never resurfaces as current. With forget there is no correction: they are listed for review.
  * briefings resting on a withdrawn fact are removed (the next sync writes them again from what
    is left); with forget, date ranges and the local copies that may quote the text go too
    (pending outcome checks, the opt-in NeoSift share queue and an interrupted send's batch, the
    answers log, learnt-rule quotes and their log), the undo runs lose what would bring it
    back (their other contents, and every other run, stay), and the memory file's freed pages
    are overwritten: at once, or as soon as another program reading the file lets go of it
    (the receipt's ``file_clean`` says which).

  A correction withdraws (reversible: ``neocore undo RUN``); forget deletes for good, keeping only
  the audit tombstone (hash, time, reason) the store keeps for every forgotten message. The same
  claim formed in other conversations gets an undo run of its own, since only its wording
  matched. A forget is written down first (ids only): if it stops part way, the next one
  finishes it.
- **Receipt** (``apply`` with a question): the same question is recalled before the change and
  again after it from a reopened memory file whose index was brought up to date the way ``sync``
  does it. The receipt lists before and after, and ``holds`` is true only when no withdrawn or
  forgotten id comes back, the withdrawn wording is not delivered from anywhere else and no
  message a fact came from (kept in memory) is still supplied.

What NeoCore cannot verify is said so, never claimed: summaries a host keeps on its own (Hermes),
text a chat already holds in its window, exports and backups made earlier, and a shared memory
server this machine sends to.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
import uuid
from collections.abc import Callable, Collection, Iterable, Iterator
from pathlib import Path
from typing import Any

LOG = "answers.jsonl"
LOG_BYTES = 1_500_000  # then rotated to answers.jsonl.1 (one old file kept)
PROMPT_CHARACTERS = 2000
EXCERPT_CHARACTERS = 1200
REINDEX = 2048  # rows the reopened memory indexes and embeds before the after-recall, as sync does
HIDE = ("superseded", "outdated", "duplicate")

OUTSIDE = [
    {"what": "Chats that already received it",
     "status": "not verified",
     "detail": "A chat keeps what it was shown until it is compacted or closed. NeoCore will not "
               "send it again, but cannot reach into that chat's window. Start a new chat to be "
               "sure."},
    {"what": "Summaries a host keeps on its own",
     "status": "not verified",
     "detail": "Hermes (and any assistant with its own summaries or memory) keeps those outside "
               "NeoCore. NeoCore cannot edit or check them; correct it there too."},
    {"what": "Exports and backups made earlier",
     "status": "not verified",
     "detail": "Files from neocore export or neocore backup are your own copies; forget cannot "
               "reach them."},
]


# -- answers log --------------------------------------------------------------------------------

def supplied_items(emitted: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The ids (never the text) of what a recall rendered, from ``render``'s receipt."""
    out: list[dict[str, Any]] = []
    for item in emitted:
        entry: dict[str, Any] = {"kind": str(item.get("kind")), "id": str(item.get("id"))}
        if item.get("kind") == "excerpt":
            entry["spans"] = [[int(s.get("start_char", 0)), int(s.get("end_char", 0))]
                              for s in item.get("spans") or [] if isinstance(s, dict)]
        if item.get("newer"):
            entry["newer"] = [str(n) for n in item["newer"]]
        out.append(entry)
    return out


def log_answer(home: Path, *, request_id: str, at: str, host: str, session: str, prompt: str,
               scopes: Collection[str], items: list[dict[str, Any]], rendered: str) -> None:
    """Note one recall that supplied something. Fails silently: logging never blocks a recall."""
    from neocore.assistant.memory import redact

    if not rendered or not items:
        return
    record = {"id": request_id, "at": at, "host": host, "session": session,
              "prompt": redact(prompt)[:PROMPT_CHARACTERS], "scopes": sorted(scopes),
              "items": items, "bytes": len(rendered.encode())}
    path = home / LOG
    try:
        if path.exists() and path.stat().st_size > LOG_BYTES:
            path.replace(path.with_suffix(".jsonl.1"))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _log_lines(home: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name in (LOG + ".1", LOG):
        try:
            lines = (home / name).read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("id") and isinstance(row.get("items"), list):
                out.append(row)
    return out


def answers(home: Path, limit: int = 50) -> list[dict[str, Any]]:
    """Recent recalls that supplied something, newest first."""
    rows = _log_lines(home)
    rows.sort(key=lambda r: str(r.get("at") or ""), reverse=True)
    return rows[:limit]


def answer(home: Path, ref: str) -> dict[str, Any] | None:
    """``ref``: ``last``, a request id, or the start of one."""
    rows = answers(home, limit=10_000)
    if not rows:
        return None
    if ref in ("", "last"):
        return rows[0]
    exact = [r for r in rows if r["id"] == ref]
    if exact:
        return exact[0]
    found = [r for r in rows if str(r["id"]).startswith(ref)]
    return found[0] if len(found) == 1 else None


# -- reading the memory -------------------------------------------------------------------------

def _rows(memory: Any, sql: str, params: Iterable[Any] = ()) -> list[Any]:
    return memory.store.rows(sql, tuple(params))


def _json_list(values: Iterable[str]) -> str:
    return json.dumps(sorted(set(values)))


def _states(memory: Any, ids: Iterable[str]) -> dict[str, str]:
    """``active``, ``withdrawn``, ``set-aside`` (an import set it aside: the chat no longer
    shows it; the user never withdrew it), ``forgotten`` or ``missing`` for each message id."""
    from neocore.assistant.importer import IMPORT

    ids = sorted(set(ids))
    if not ids:
        return {}
    latest: dict[str, tuple[str, str]] = {}
    for r in _rows(memory, "SELECT evidence_id,CASE WHEN state='active' AND "
                           "neocore_instant(created_at) IS NULL THEN 'revoked' ELSE state END state,"
                           "authorized_by FROM evidence_access WHERE "
                           "evidence_id IN (SELECT value FROM json_each(?)) "
                           "ORDER BY neocore_instant(created_at) IS NULL,"
                           "neocore_instant(created_at),rowid", (_json_list(ids),)):
        latest[str(r["evidence_id"])] = (str(r["state"]), str(r["authorized_by"]))
    present = {str(r["evidence_id"]) for r in _rows(
        memory, "SELECT evidence_id FROM evidence WHERE evidence_id IN (SELECT value FROM "
                "json_each(?))", (_json_list(ids),))}
    out = {}
    for ident in ids:
        state, by = latest.get(ident, ("active", ""))
        if state == "moved":  # a later revision holds the same message (``Store.move``)
            out[ident] = "missing"
        elif state == "forgotten" or (ident not in present and state != "active"):
            out[ident] = "forgotten" if state == "forgotten" else "withdrawn"
        elif ident not in present:
            out[ident] = "missing"
        elif state == "active":
            out[ident] = "active"
        else:
            out[ident] = "set-aside" if state == "revoked" and by == IMPORT else "withdrawn"
    return out


def same_export(memory: Any, ids: Iterable[str]) -> list[str]:
    """``ids`` and every other stored row made from the same export messages in the same chat,
    turn and role: an imported reply switched back after a regenerate was stored twice before
    0.3.15. Forgetting or withdrawing one takes them all, so no copy of its words stays."""
    wanted = set(ids)
    if not wanted:
        return []
    # One pass over the chats involved, each row read once and grouped by what it was made
    # from: a self-join compared every row of a long chat with every other.
    groups: dict[tuple[Any, ...], list[str]] = {}
    hit: set[tuple[Any, ...]] = set()
    for r in _rows(
            memory, "SELECT evidence_id,thread_id,json_extract(metadata_json,'$.turn_id') AS turn,"
                    "json_extract(metadata_json,'$.experience_role') AS role,"
                    "json_extract(metadata_json,'$.source_message_ids') AS sources FROM evidence "
                    "WHERE thread_id IN (SELECT thread_id FROM evidence WHERE evidence_id IN "
                    "(SELECT value FROM json_each(?))) AND json_valid(metadata_json) "
                    "AND json_type(metadata_json,'$.source_message_ids')='array' "
                    "AND json_array_length(metadata_json,'$.source_message_ids')>0",
            (_json_list(wanted),)):
        if r["turn"] is None or r["role"] is None:
            continue  # no turn or role to match by
        key = (r["thread_id"], r["turn"], r["role"], r["sources"])
        groups.setdefault(key, []).append(str(r["evidence_id"]))
        if str(r["evidence_id"]) in wanted:
            hit.add(key)
    return sorted(wanted.union(*(groups[key] for key in hit)))


def _messages(memory: Any, ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    from neocore.assistant import render

    ids = sorted(set(ids))
    states = _states(memory, ids)
    out: dict[str, dict[str, Any]] = {}
    for r in _rows(memory, "SELECT evidence_id,content,speaker,timestamp,thread_id,sensitivity,"
                           "metadata_json FROM evidence WHERE evidence_id IN (SELECT value FROM "
                           "json_each(?))", (_json_list(ids),)):
        try:
            meta = json.loads(str(r["metadata_json"] or "{}"))
        except ValueError:
            meta = {}
        thread = str(r["thread_id"] or "")
        # An imported conversation keeps its source: import:chatgpt:<id> -> import:chatgpt.
        host = render.host_of(thread)
        session = thread[len(host) + 1:]
        out[str(r["evidence_id"])] = {
            "id": str(r["evidence_id"]), "state": states.get(str(r["evidence_id"]), "active"),
            "conversation": thread, "host": host, "host_label": render.HOSTS.get(host, host),
            "session": session, "project": render.metadata_project(r["metadata_json"]),
            "at": str(r["timestamp"]), "speaker": str(r["speaker"]),
            "role": str(meta.get("experience_role") or ""), "turn": str(meta.get("turn_id") or ""),
            "revision": str(meta.get("turn_revision_id") or ""), "scope": str(r["sensitivity"]),
            "content": str(r["content"]),
        }
    for ident in ids:
        if ident not in out:
            tomb = _rows(memory, "SELECT reason,created_at FROM evidence_access WHERE "
                                 "evidence_id=? AND state='forgotten' LIMIT 1", (ident,))
            out[ident] = {"id": ident, "state": states.get(ident, "missing"), "content": "",
                          **({"forgotten_at": str(tomb[0]["created_at"]),
                              "forgotten_reason": str(tomb[0]["reason"])} if tomb else {})}
    return out


def _sources(memory: Any, fact_ids: Iterable[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for r in _rows(memory, "SELECT fact_id,evidence_id FROM recall_fact_sources WHERE fact_id IN "
                           "(SELECT value FROM json_each(?)) ORDER BY evidence_id",
                   (_json_list(fact_ids),)):
        out.setdefault(str(r["fact_id"]), []).append(str(r["evidence_id"]))
    return out


def _facts_citing(memory: Any, evidence_ids: Iterable[str]) -> list[str]:
    return [str(r["fact_id"]) for r in _rows(
        memory, "SELECT DISTINCT fact_id FROM recall_fact_sources WHERE evidence_id IN "
                "(SELECT value FROM json_each(?)) ORDER BY fact_id", (_json_list(evidence_ids),))]


def _verdicts(home: Path) -> dict[str, list[str]]:
    try:
        facts = json.loads((home / "sleep.json").read_text(encoding="utf-8")).get("facts")
    except (OSError, ValueError, AttributeError):
        return {}
    return {k: [str(x) for x in v] for k, v in facts.items()
            if isinstance(v, list) and v} if isinstance(facts, dict) else {}


def _same_claim(verdicts: dict[str, list[str]], fact_ids: Collection[str]) -> list[str]:
    """Facts sleep judged duplicates of these (either way round), closed over the groups."""
    group = set(fact_ids)
    changed = True
    while changed:
        changed = False
        for fact, verdict in verdicts.items():
            if verdict[0] != "duplicate" or len(verdict) < 2 or not verdict[1]:
                continue
            if (fact in group) != (verdict[1] in group):
                group |= {fact, verdict[1]}
                changed = True
    return sorted(group - set(fact_ids))


def _replaced_by(verdicts: dict[str, list[str]], fact_ids: Collection[str]) -> list[str]:
    """Facts that one of ``fact_ids`` replaced (superseded or outdated, not duplicates)."""
    wanted = set(fact_ids)
    return sorted(f for f, v in verdicts.items()
                  if v[0] in ("superseded", "outdated") and len(v) > 1 and v[1] in wanted
                  and f not in wanted)


def _briefings(home: Path, fact_ids: Collection[str]) -> list[str]:
    from neocore.assistant import profile

    wanted = set(fact_ids)
    return sorted(key for key, entry in profile._read(home).items()
                  if isinstance(entry, dict) and wanted & {
                      str(i.get("fact_id")) for i in entry.get("inputs") or []
                      if isinstance(i, dict)})


def _words(text: str) -> frozenset[str]:
    from neocore.assistant.hygiene import _words as words

    return words(text)


def _related_why(home: Path, text: str) -> list[dict[str, Any]]:
    """Why records with similar wording. They are not built from memory, so linked by wording."""
    from neocore.assistant import why

    words = _words(text)
    if len(words) < 3:
        return []
    out = []
    for record in why.load(Path(os.environ.get("NEOCORE_WHY_HOME") or home / "why")):
        theirs = _words(" ".join(record.get(k, "") for k in why.RECORD_KEYS))
        shared = words & theirs
        if len(shared) >= 4 and len(shared) / max(len(words | theirs), 1) >= 0.2:
            out.append({"id": record["id"], "status": record["status"],
                        "change": record.get("change", ""), "anchors": record["anchors"][:4]})
    return out[:5]


def _learnt_rules(home: Path, conversations: Collection[str]) -> list[dict[str, Any]]:
    from neocore.assistant import prefs

    data = prefs.load(home)
    keys = {(s.get("scope"), s.get("key")) for s in data.get("signals", [])
            if s.get("conversation") in conversations}
    return [{"id": pid, "topic": p.get("topic", ""), "rule": p.get("rule", ""),
             "status": p.get("status", "")}
            for pid, p in data.get("prefs", {}).items()
            if (p.get("scope"), p.get("key")) in keys]


def _fact_nodes(memory: Any, fact_ids: list[str], *, depth: int = 1) -> list[dict[str, Any]]:
    from neocore.assistant import render, validity
    from neocore.assistant import sleep as dev_sleep

    if not fact_ids:
        return []
    home = memory.home
    rows = {str(r["fact_id"]): r for r in _rows(
        memory, "SELECT fact_id,occurred_at,text,former,formed_at FROM recall_facts WHERE "
                "fact_id IN (SELECT value FROM json_each(?))", (_json_list(fact_ids),))}
    sources = _sources(memory, fact_ids)
    verdicts = _verdicts(home)
    replaced = dev_sleep.replacements(home)
    dates = validity.load(home)
    states = _states(memory, [e for ids in sources.values() for e in ids])
    out = []
    for fact_id in fact_ids:
        row = rows.get(fact_id)
        if row is None:
            out.append({"kind": "fact", "id": fact_id, "state": "gone", "text": "",
                        "note": "No longer in memory (withdrawn or deleted)."})
            continue
        cited = sources.get(fact_id, [])
        verdict = verdicts.get(fact_id)
        held = {states.get(e) for e in cited} - {"active"}
        if held:
            # Resting only on messages an import set aside: the user withdrew nothing.
            state = "set-aside" if held == {"set-aside"} else "withdrawn"
        elif verdict and verdict[0] == "duplicate":
            state = "duplicate"
        elif fact_id in replaced:
            state = "replaced"
        else:
            state = "current"
        node: dict[str, Any] = {
            "kind": "fact", "id": fact_id, "state": state, "text": str(row["text"]),
            "said_on": str(row["occurred_at"]), "formed_by": str(row["former"]),
            "formed_at": str(row["formed_at"]),
            "lesson": render.is_lesson({"kind": "fact", "text": str(row["text"])}),
            "sources": [{"id": e, "state": states.get(e, "missing")} for e in cited],
        }
        if verdict:
            node["sleep"] = {"status": verdict[0], "by": verdict[1] if len(verdict) > 1 else "",
                             "at": verdict[2] if len(verdict) > 2 else ""}
        if fact_id in replaced:
            node["replaced_by"] = replaced[fact_id]
        if fact_id in dates:
            node["holds"] = dates[fact_id]
        if depth > 0:
            twins = _same_claim(verdicts, [fact_id])
            older = _replaced_by(verdicts, [fact_id])
            node["same_claim"] = _fact_nodes(memory, twins, depth=0)
            node["replaced"] = _fact_nodes(memory, older, depth=0)
            node["briefings"] = _briefings(home, [fact_id])
        out.append(node)
    return out


def _excerpt_node(memory: Any, evidence_id: str, spans: list[list[int]] | None) -> dict[str, Any]:
    info = _messages(memory, [evidence_id])[evidence_id]
    content = info.pop("content", "")
    if content and spans:
        text = "\n".join(content[s:e] for s, e in spans if 0 <= s < e)
    else:
        text = content
    node: dict[str, Any] = {"kind": "excerpt", "id": evidence_id, "state": info["state"],
                            "text": text[:EXCERPT_CHARACTERS], "source": info}
    if spans:
        node["spans"] = spans
    facts = _facts_citing(memory, [evidence_id])
    node["facts"] = _fact_nodes(memory, facts)
    node["briefings"] = _briefings(memory.home, facts)
    conversation = info.get("conversation")
    node["learnt_rules"] = _learnt_rules(memory.home, {conversation}) if conversation else []
    node["why_records"] = _related_why(memory.home, text)
    return node


def briefing_digest(text: str) -> str:
    """Names the briefing a recall delivered, for the answers log (which never keeps text)."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _briefing_node(memory: Any, scope_key: str, digest: str = "") -> dict[str, Any]:
    """The briefing as recall sends it: the profile text while it is current (withheld, it is
    not sent and not shown) and the learnt rules. ``digest``: what the logged answer received,
    to say whether it has changed since."""
    from neocore.assistant import prefs, profile, render

    scopes = scope_key.split(",")
    entry = profile._read(memory.home).get(scope_key) or {}
    inputs = [str(i.get("fact_id")) for i in entry.get("inputs") or [] if isinstance(i, dict)]
    current = profile.get(memory.home, scopes, rows=memory.store.rows,
                          fact_support=memory.recall_engine.fact_support) \
        if entry and memory.config.get("profile", True) else ""
    rules = prefs.active(memory.home, scopes)
    profile_state = "current" if current else ("withheld" if entry else "gone")
    node: dict[str, Any] = {
        "kind": "briefing", "id": "profile:" + scope_key,
        # Labelled by its written part when there is one: rules alone never make a withheld
        # profile look sent.
        "state": profile_state if entry or not rules else "current",
        "profile_state": profile_state, "profile_sent": bool(current),
        "text": current[:EXCERPT_CHARACTERS],  # only what is sent
        "learnt_rules": [{"id": p["id"], "topic": p.get("topic", ""), "rule": p.get("rule", ""),
                          "status": p.get("status", "")} for p in rules[:prefs.SHOWN]],
        "written_at": str(entry.get("at") or entry.get("built_at") or ""),
        "facts_used": len(inputs),
        "note": "Written by your own model from the facts at the last sync, with the rules "
                "learnt from your corrections. NeoCore withholds the written part as soon as any "
                "fact it used changes."}
    if profile_state == "withheld":
        node["note"] = ("The written part is withheld (a fact it used changed), so it is not "
                        "sent and not shown: " + ("only the learnt rules are sent."
                                                  if rules else "nothing of it is sent."))
    if digest:
        joined = "\n\n".join(p for p in (current, prefs.block(memory.home, scopes)) if p)
        if memory.config.get("normalize_request_text", True):
            joined = render.normalize_request(joined)[0]
        node["changed_since"] = briefing_digest(joined) != digest
    return node


def explain(memory: Any, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The derivation tree of each supplied item (see the module notes)."""
    out = []
    for item in items:
        kind, ident = item.get("kind"), str(item.get("id"))
        if kind == "excerpt":
            out.append(_excerpt_node(memory, ident, item.get("spans")))
        elif kind == "fact":
            node = _fact_nodes(memory, [ident])[0]
            info = _messages(memory, [s["id"] for s in node.get("sources", [])])
            node["sources"] = [{**{k: v for k, v in info[s["id"]].items() if k != "content"},
                                "text": info[s["id"]].get("content", "")[:EXCERPT_CHARACTERS]}
                               for s in node.get("sources", [])]
            siblings = [f for f in _facts_citing(memory, info) if f != ident]
            node["siblings"] = _fact_nodes(memory, siblings, depth=0)
            conversations = {s.get("conversation") for s in node["sources"]} - {None, ""}
            node["learnt_rules"] = _learnt_rules(memory.home, conversations)
            node["why_records"] = _related_why(memory.home, node.get("text", ""))
            out.append(node)
        elif kind == "briefing":
            out.append(_briefing_node(memory, ident.split(":", 1)[1] if ":" in ident else ident,
                                      str(item.get("sha256") or "")))
    return out


def outside(memory: Any) -> list[dict[str, Any]]:
    out = list(OUTSIDE)
    try:
        from neocore.shared import client

        remote = client.load(memory.home)
    except Exception:
        remote = None
    if remote is not None:
        out.append({"what": "Shared memory server", "status": "not verified",
                    "detail": "This machine is connected to a shared memory server. This page "
                              "inspects and changes the memory file on this machine only."})
    return out


# -- fresh recall -------------------------------------------------------------------------------

def open_memory(home: Path, embedder: Any = None) -> Any:
    """A newly opened memory (its own database connection and caches) that cannot call a model:
    relevance scoring, sharing and the answers log are off for it."""
    from neocore.assistant.filter import Gate
    from neocore.assistant.memory import DevMemory

    memory = DevMemory(home, embedder=embedder)
    memory.config = {**memory.config, "relevance": "off", "share": False, "answer_log": False,
                     "learning": "off"}
    memory.gate = Gate(home, memory.config)
    memory.gate.log = lambda record: None  # type: ignore[method-assign]
    return memory


def fresh_recall(home: Path, question: str, scopes: Collection[str], *, embedder: Any = None,
                 reindex: int | None = REINDEX) -> dict[str, Any]:
    """Recall ``question`` as a new chat would get it, from a reopened memory file whose index was
    brought up to date first (``reindex`` rows, as ``sync`` does). Zero model calls."""
    memory = open_memory(home, embedder)
    try:
        counts = memory.recall_engine.backfill(reindex) if reindex is not None else {}
        receipt: dict[str, Any] = {}
        delivered: set[str] = set()
        rendered = memory.recall(question, host="inspector", scopes=set(scopes),
                                 receipt=receipt, delivered=delivered)
        items = receipt.get("supplied") or []
        return {"rendered": rendered, "items": items, "ids": sorted({i["id"] for i in items}),
                "index": counts, "model_calls": 0}
    finally:
        memory.store.close()


def full_reindex(memory: Any) -> dict[str, int]:
    """Drop the whole recall index (spans, vectors, full-text) and build it again from the
    messages. Facts cannot be formed again without a model, so their full-text index is rebuilt
    from the stored facts."""
    with memory.store.connection() as db:
        db.execute("DELETE FROM recall_vectors")
        db.execute("DELETE FROM recall_spans")
        db.execute("DELETE FROM recall_indexed")
        db.execute("INSERT INTO recall_spans_fts(recall_spans_fts) VALUES('rebuild')")
        db.execute("INSERT INTO recall_facts_fts(recall_facts_fts) VALUES('rebuild')")
    return memory.recall_engine.backfill(None)


# -- correct and forget -------------------------------------------------------------------------

def _target(memory: Any, ident: str) -> str:
    if _rows(memory, "SELECT 1 FROM recall_facts WHERE fact_id=?", (ident,)):
        return "fact"
    if _rows(memory, "SELECT 1 FROM evidence WHERE evidence_id=?", (ident,)):
        return "message"
    raise KeyError(ident)


def plan(memory: Any, action: str, ident: str, *, sources: bool = True) -> dict[str, Any]:
    """What ``apply`` would change, read only. ``sources``: for a fact, also withdraw (correct) or
    forget the messages it came from."""
    if action not in ("correct", "forget"):
        raise ValueError("action must be correct or forget")
    kind = _target(memory, ident)
    verdicts = _verdicts(memory.home)
    if kind == "message":
        messages, direct = [ident], []
    else:
        messages = _sources(memory, [ident]).get(ident, []) if sources else []
        direct = [ident]
    messages = same_export(memory, messages)
    states = _states(memory, messages)
    messages = [m for m in messages if states.get(m) in ("active", "withdrawn", "set-aside")]
    resting = _facts_citing(memory, messages)
    retired = sorted(set(resting) | set(direct))
    cited = _sources(memory, retired)
    other_sources = {f: sorted(set(ids) - set(messages)) for f, ids in cited.items()
                     if set(ids) - set(messages)}
    twins = _same_claim(verdicts, retired)
    twin_sources = _sources(memory, twins)
    still_saying = sorted({e for ids in twin_sources.values() for e in ids} - set(messages))
    older = _replaced_by(verdicts, set(retired) | set(twins))
    all_retired = sorted(set(retired) | set(twins))
    info = _messages(memory, messages)
    texts = {f["id"]: f["text"] for f in _fact_nodes(memory, all_retired, depth=0)}
    out = {
        "action": action, "target": {"kind": kind, "id": ident},
        "messages": [{**{k: v for k, v in info[m].items() if k != "content"},
                      "text": info[m].get("content", "")[:EXCERPT_CHARACTERS]}
                     for m in messages],
        "facts": [{"id": f, "text": texts.get(f, ""),
                   **({"other_sources": other_sources[f]} if f in other_sources else {})}
                  for f in retired],
        "same_claim": [{"id": f, "text": texts.get(f, ""), "sources": twin_sources.get(f, [])}
                       for f in twins],
        "replaced_facts": older,
        "briefings": _briefings(memory.home, all_retired),
        "review": [],
        "permanent": action == "forget",
        "model_calls": 0,
    }
    review = out["review"]
    for fact, others in other_sources.items():
        review.append({"id": fact, "why": "withdrawn although other messages also support it; "
                                          "those messages stay in memory",
                       "messages": others})
    if still_saying:
        review.append({"ids": still_saying, "why": "messages that said the same thing (their "
                                                   "facts are withdrawn; the messages stay)"})
    if older:
        review.append({"ids": older, "why": "facts a withdrawn fact had replaced: "
                       + ("they now point at the correction" if action == "correct"
                          else "with nothing replacing them, check they are still true")})
    partners = sorted({str(r["evidence_id"]) for m in messages if info[m].get("turn")
                       for r in _rows(memory, "SELECT evidence_id FROM evidence WHERE thread_id=? "
                                              "AND json_extract(metadata_json,'$.turn_id')=?",
                                      (info[m]["conversation"], info[m]["turn"]))}
                      - set(messages))
    partners = [p for p, state in _states(memory, partners).items() if state == "active"]
    if partners:
        review.append({"ids": partners, "why": "the other side of the same turn stays in memory; "
                                               "correct or forget it too if it repeats the claim"})
    if kind == "fact" and not sources:
        kept = _sources(memory, [ident]).get(ident, [])
        out["kept_sources"] = kept  # the receipt checks they are not still supplied
        review.append({"ids": kept,
                       "why": "the messages this fact came from stay in memory and can still "
                              "be recalled word for word"})
    return out


def _drop_briefings(home: Path, keys: Collection[str]) -> None:
    from neocore.assistant import profile

    if not keys:
        return
    state = profile._read(home)
    for key in keys:
        state.pop(key, None)
    profile._write(home, state)


def _repoint(memory: Any, facts: Collection[str], to: str) -> None:
    from neocore.assistant.hygiene import _verdicts as write_verdicts

    if facts:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_verdicts(memory, {f: ["superseded", to, now] for f in facts})


def cascade(memory: Any, retired: Collection[str], *, scope: str = "", to: str = "") -> dict[str, Any]:
    """After messages were withdrawn or forgotten (and ``refresh`` purged the facts citing them):
    withdraw the facts sleep judged the same claim, point the facts they replaced at ``to`` (the
    correction) and remove the briefings resting on any of them. ``retired``: the facts already
    withdrawn. Returns what it did; the caller keeps ``facts_back`` for undo."""
    verdicts = _verdicts(memory.home)
    twins = _same_claim(verdicts, retired)
    kept = memory.recall_engine.fact_records(twins)
    memory.recall_engine.delete_facts(twins)
    everything = set(retired) | set(twins)
    older = _replaced_by(verdicts, everything)
    if to:
        _repoint(memory, older, to)
    keys = _briefings(memory.home, everything)
    _drop_briefings(memory.home, keys)
    return {"same_claim": twins, "facts_back": kept, "replaced": older, "briefings": keys}


def _normal(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


WORDING = 6  # words a shared wording needs to count as a quote outside the forgotten chats
_NOTE = re.compile(r" \[= [^\]\n]*\]")  # the date notes recall adds to excerpts: " [= 1 May 2026]"


class Forgotten:
    """The forgotten texts, each normalised once (ignoring spacing, case, punctuation and
    recall's date notes), with an index of their first words and a filter of every run of
    ``WORDING`` words in them, so checking a copy costs about as much as reading the copy,
    however many texts were forgotten.

    A copy (at least 12 characters) quotes them when it holds a whole forgotten text, or when
    it, or one of its lines, is a piece of one: a quote taken from it, a copy kept cut (even
    mid-word), an excerpt (recall's excerpts are lines, often reordered). Sharing a line with
    one is no proof (a copy holding a common line is not a copy of the text). Outside the
    forgotten messages' own conversations a piece needs ``WORDING`` words, so a common phrase
    never blanks an unrelated row. ``kept(words)``: whether memory that stays holds the same
    words in a row; such wording is no proof either (the copy may quote what stays), so it
    never counts. Memory keeps a message redacted, so a copy is also read redacted: a copy
    written raw (a token or password in it) still quotes the message it came from."""

    def __init__(self, texts: Iterable[str], *, threads: Iterable[str] = (),
                 kept: Callable[[str], bool] | None = None) -> None:
        from neocore.assistant.memory import redact

        self.redact = redact
        self.threads = set(threads)
        self.kept = kept
        normals = {_normal(variant) for text in {t for t in texts if t}
                   for variant in {text, redact(text)}}  # a word never crosses a line
        normals = sorted(n for n in normals if len(n) >= 12)
        # Each text with a space at either end, one per line: a piece never spans two.
        self.blob = "\n".join(f" {n} " for n in normals)
        self.heads: dict[str, list[tuple[int, int, int]]] = {}  # first words -> (start, size,
        start = 1                                                 # word count) in the blob
        # A one-hash Bloom filter of every run of WORDING words in a row, 16 to 32 bits each
        # (a few percent of false hits per run, far fewer per piece of several runs).
        runs = sum(max(0, n.count(" ") + 2 - WORDING) for n in normals)
        mask = self._mask = (1 << max(16, (16 * runs).bit_length())) - 1
        bits = self._bits = bytearray((mask + 1) >> 3)
        for normal in normals:
            words = normal.split()
            self.heads.setdefault(" ".join(words[:3]), []).append((start, len(normal), len(words)))
            start += len(normal) + 3
            for run in zip(*(words[k:] for k in range(WORDING))):
                bit = hash(run) & mask
                bits[bit >> 3] |= 1 << (bit & 7)
        self._seen: dict[tuple[str, bool, bool], bool] = {}
        self._distinct: dict[str, bool] = {}

    def _marked(self, run: list[str]) -> bool:
        bit = hash(tuple(run)) & self._mask
        return bool(self._bits[bit >> 3] & (1 << (bit & 7)))

    def quotes(self, copy: str, *, conversation: str = "", unlabelled: bool = False) -> bool:
        """``copy`` quotes forgotten text. ``conversation``: where the copy was written (its own
        chat lowers the bar). ``unlabelled``: a copy with no ids to find it by (share rows
        queued before rows carried them): a whole forgotten text counts at any length."""
        own = bool(conversation) and conversation in self.threads
        key = (copy, own, unlabelled)
        if key not in self._seen:
            text = _NOTE.sub("", copy) if " [= " in copy else copy
            hidden = self.redact(text)  # as memory keeps it: a raw secret never matches
            self._seen[key] = (self._check(text, own, unlabelled)
                               or (hidden != text and self._check(hidden, own, unlabelled)))
        return self._seen[key]

    def _check(self, copy: str, own: bool, unlabelled: bool) -> bool:
        lines = [line for line in map(_normal, copy.splitlines()) if line]
        mine = " ".join(lines)  # the whole copy normalised: a word never crosses a line
        if len(mine) < 12 or not self.blob:
            return False
        if any(self._proof(text) for text in self._held(mine, own or unlabelled)):
            return True
        for piece in {mine, *lines}:
            wording = self._inside(piece, own) if len(piece) >= 12 else ""
            if wording and self._proof(wording):
                return True
        return False

    def _held(self, mine: str, short: bool) -> Iterator[str]:
        """The forgotten texts ``mine`` holds whole, word for word. ``short``: also those under
        ``WORDING`` words."""
        words = mine.split()
        start = 0
        for i in range(len(words)):
            for size in (1, 2, 3) if short else (3,):
                for at, length, count in self.heads.get(" ".join(words[i:i + size]), ()):
                    end = start + length
                    if ((short or count >= WORDING) and end <= len(mine)
                            and (end == len(mine) or mine[end] == " ")
                            and self.blob.startswith(mine[start:end], at)):
                        yield mine[start:end]
            start += len(words[i]) + 1

    def _inside(self, piece: str, own: bool) -> str:
        """The wording that makes ``piece`` part of a forgotten text, or "". Whole words: the
        piece itself. A copy kept cut (logs cut long text by characters, mid-word) may start or
        end with part of a word: then its inner words, ``WORDING`` at least, are the wording,
        and only they are put to the proof. Outside the forgotten chats a piece needs
        ``WORDING`` words, and the filter rules out nearly every other piece without reading
        the texts."""
        words = piece.split()
        if len(words) < WORDING and not own:
            return ""
        if self._runs(words) and f" {piece} " in self.blob:
            return piece
        inner = words[1:-1]
        if len(inner) >= WORDING and self._runs(inner) and piece in self.blob:
            return " ".join(inner)
        return ""

    def _runs(self, words: list[str]) -> bool:
        """Every run of ``WORDING`` words in ``words`` may be in a forgotten text."""
        return all(self._marked(words[i:i + WORDING]) for i in range(len(words) - WORDING + 1))

    def _proof(self, wording: str) -> bool:
        """Wording memory keeps elsewhere proves nothing."""
        if self.kept is None:
            return True
        if wording not in self._distinct:
            self._distinct[wording] = not self.kept(wording)
        return self._distinct[wording]


def _kept_wording(memory: Any, messages: Collection[str]) -> Callable[[str], bool]:
    """Whether a message that stays (any but ``messages``) holds these words in a row."""
    gone = {int(r[0]) for r in _rows(
        memory, "SELECT rowid FROM evidence WHERE evidence_id IN (SELECT value FROM json_each(?))",
        (_json_list(messages),))}

    def kept(words: str) -> bool:
        try:
            found = _rows(memory, "SELECT rowid FROM evidence_fts WHERE evidence_fts MATCH ? "
                                  "LIMIT ?", ('"' + words + '"', len(gone) + 1))
        except sqlite3.Error:
            return False  # no index to ask: the wording counts
        return any(int(r[0]) not in gone for r in found)

    return kept


def _rewrite_lines(path: Path, keep: Any) -> int:
    """Rewrite a JSON-lines file through ``keep(row) -> row | None``; returns lines changed.
    Lines it keeps unchanged stay byte for byte, a byte that is not UTF-8 (a write cut off)
    included: such a byte never stops a forget."""
    try:
        text = path.read_bytes().decode("utf-8", "surrogateescape")
    except OSError:
        return 0
    lines = text.split("\n")  # only "\n": a quote may hold another line break (U+2028)
    if lines[-1] == "":
        lines.pop()
    out, changed = [], 0
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            out.append(line)
            continue
        new = keep(row)
        if new is None:
            changed += 1
            continue
        if new != row:
            changed += 1
            line = json.dumps(new, ensure_ascii=False)
            try:
                line.encode("utf-8", "surrogateescape")
            except UnicodeEncodeError:  # a lone surrogate it read from an escape
                line = json.dumps(new)
        out.append(line)
    if changed:
        from neocore.assistant import copies

        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes("".join(line + "\n" for line in out).encode(
            "utf-8", "surrogateescape"))
        copies.replace(temporary, path)  # a reader may have it open for a moment (Windows)
    return changed


def _chat(row: dict[str, Any]) -> str:
    host, session = str(row.get("host") or ""), str(row.get("session") or "")
    return f"{host}:{session}" if host and session else ""


def scrub_copies(home: Path, ids: Collection[str], texts: Collection[str], *,
                 threads: Collection[str] = (), conversations: Collection[str] = (),
                 kept: Callable[[str], bool] | None = None) -> dict[str, int]:
    """Remove local copies that may hold forgotten text: pending outcome checks, NeoSift
    share-queue rows (``queue.jsonl`` and an interrupted send's ``queue.sending``), logged
    questions and learnt-rule quotes. A copy is matched by the ids and the conversation it
    carries first (``conversations``: forgotten whole), by its wording (``Forgotten``)
    otherwise. ``threads``: the forgotten messages' conversations; ``kept``: see
    ``Forgotten``. Ids alone stay in logs."""
    whole = set(conversations)
    forgotten = Forgotten(texts, threads=set(threads) | whole, kept=kept)
    return _scrub(home, set(ids), whole, forgotten)


def _scrub(home: Path, ids: set[str], whole: set[str], forgotten: Forgotten) -> dict[str, int]:
    from neocore.assistant import copies

    # Writers check what they copy again holding the same lock (``copies``): one that read the
    # text before the withdrawal writes before this scrub, which takes it out, or not at all.
    with copies.held(home):
        return _scrub_held(home, ids, whole, forgotten)


def _scrub_held(home: Path, ids: set[str], whole: set[str],
                forgotten: Forgotten) -> dict[str, int]:
    from neocore.assistant import share

    counts: dict[str, int] = {}

    def pending(row: dict[str, Any]) -> dict[str, Any] | None:
        chat = _chat(row)
        if chat in whole or ids & {str(i) for i in row.get("ids") or []}:
            return None
        if forgotten.quotes(str(row.get("prompt") or ""), conversation=chat):
            return None
        if any(forgotten.quotes(str(t)) for t in row.get("texts") or []):
            return None
        return row

    counts["pending_checks"] = _rewrite_lines(home / "pending.jsonl", pending)

    def queued(row: dict[str, Any]) -> dict[str, Any] | None:
        said = [str(row.get(k) or "") for k in ("prompt", "user_before", "reply_before_end")]
        local = row.get("local")
        if not isinstance(local, dict):  # queued before rows carried their ids: wording only
            items = [str(i.get("text") or "") for i in row.get("items") or []
                     if isinstance(i, dict)]
            return None if any(forgotten.quotes(p, unlabelled=True)
                               for p in said + items) else row
        chat = str(local.get("conversation") or "")
        if chat in whole or ids & {str(i) for i in local.get("ids") or []}:
            return None
        return None if any(forgotten.quotes(p, conversation=chat) for p in said) else row

    counts["share_queue"] = sum(_rewrite_lines(share.folder(home) / name, queued)
                                for name in ("queue.jsonl", "queue.sending"))

    def logged(row: dict[str, Any]) -> dict[str, Any]:
        chat = _chat(row)
        prompt = str(row.get("prompt") or "")
        if prompt and (chat in whole or forgotten.quotes(prompt, conversation=chat)):
            return {**row, "prompt": "", "prompt_forgotten": True}
        return row

    counts["answers_log"] = sum(_rewrite_lines(home / name, logged)
                                for name in (LOG, LOG + ".1"))
    from neocore.assistant import cards

    # Cards held for a memory server that did not take them yet (remote mode).
    dropped = cards.drop_held(home, lambda chat, text: chat in whole
                              or forgotten.quotes(text, conversation=chat))
    if dropped:
        counts["held_cards"] = dropped
    counts.update(_scrub_quotes(home, forgotten, whole))
    return counts


def _quoted(row: dict[str, Any], forgotten: Forgotten, whole: Collection[str]) -> bool:
    """A learnt-rule signal or log row quoting forgotten text."""
    quote, chat = str(row.get("quote") or ""), str(row.get("conversation") or "")
    return bool(quote) and (chat in whole or forgotten.quotes(quote, conversation=chat))


def _blank_quotes(data: Any, forgotten: Forgotten, whole: Collection[str]) -> int:
    """In learnt rules' data (``preferences.json``, or an undo copy of it): each signal's quote
    and the copy a rule keeps of its latest one. Returns the quotes blanked."""
    if not isinstance(data, dict):
        return 0
    gone: set[str] = set()
    blanked = 0
    for signal in data.get("signals") or []:
        if isinstance(signal, dict) and _quoted(signal, forgotten, whole):
            gone.add(str(signal["quote"]))
            signal["quote"] = ""
            blanked += 1
    kept = {str(s.get("quote")) for s in data.get("signals") or []
            if isinstance(s, dict) and s.get("quote")}
    for pref in (data.get("prefs") or {}).values():
        quote = str(pref.get("quote") or "") if isinstance(pref, dict) else ""
        if quote and quote not in kept and (quote in gone or forgotten.quotes(quote)):
            pref["quote"] = ""
            blanked += 1
    return blanked


def _scrub_quotes(home: Path, forgotten: Forgotten, whole: Collection[str]) -> dict[str, int]:
    """Learnt-rule quotes, and the rules' log (``preferences.log.jsonl``)."""
    from neocore.assistant import prefs

    data = prefs.load(home)
    blanked = _blank_quotes(data, forgotten, whole)
    if blanked:
        prefs._save(home, data)
    log = _rewrite_lines(home / prefs.LOG, lambda row: {**row, "quote": ""}
                         if _quoted(row, forgotten, whole) else row)
    return {"learnt_rule_quotes": blanked, "learnt_rule_log": log}


def _drop_profiles(data: Any, gone: set[str], forgotten: Forgotten) -> bool:
    """In briefings' data (an undo copy of ``profile.json``): those resting on a forgotten
    message or fact, or quoting one, go (the next sync writes them again)."""
    if not isinstance(data, dict):
        return False
    drop = [key for key, entry in data.items() if isinstance(entry, dict) and (
        gone & {str(v) for i in entry.get("inputs") or [] if isinstance(i, dict)
                for v in [i.get("fact_id"), *(i.get("sources") or [])]}
        or forgotten.quotes(str(entry.get("text") or "")))]
    for key in drop:
        data.pop(key)
    return bool(drop)


def _drop_live_briefings(home: Path, gone: set[str], forgotten: Forgotten) -> None:
    """Briefings resting on a forgotten message or fact, or quoting one, as for undo copies."""
    from neocore.assistant import profile

    state = profile._read(home)
    if _drop_profiles(state, gone, forgotten):
        profile._write(home, state)


def _forget_in_undo(home: Path, gone: set[str], whole: set[str],
                    forgotten: Forgotten, skip: Collection[str] = ()) -> list[str]:
    """Undo runs keep only what cannot bring the forgotten text back (``changes``), runs still
    going included. ``skip``: the forget's own undo of the same claim."""
    from neocore.assistant import changes

    return changes.forget_in_undo(home, gone, forgotten.quotes, {
        "profile.json": lambda data, ids: _drop_profiles(data, ids, forgotten),
        "preferences.json": lambda data, ids: _blank_quotes(data, forgotten, whole) > 0},
        skip=skip)


def _drop_dates(home: Path, facts: Collection[str]) -> None:
    from neocore.assistant import validity

    dates = validity.load(home)
    if not set(facts) & set(dates):
        return
    temporary = home / (validity.FILE + ".tmp")
    temporary.write_text(json.dumps({"facts": {k: v for k, v in dates.items()
                                               if k not in set(facts)}}, indent=1),
                         encoding="utf-8")
    temporary.replace(home / validity.FILE)


def _drop_verdicts(home: Path, facts: Collection[str]) -> None:
    """Sleep's verdicts on deleted facts go: a fact an undo brings back is then current, not a
    duplicate of something that no longer exists."""
    path = home / "sleep.json"
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    verdicts = state.get("facts") if isinstance(state, dict) else None
    if not isinstance(verdicts, dict) or not set(facts) & set(verdicts):
        return
    state["facts"] = {k: v for k, v in verdicts.items() if k not in set(facts)}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state), encoding="utf-8")
    temporary.replace(path)


def _fact_texts(memory: Any, fact_ids: Iterable[str]) -> dict[str, str]:
    return {str(r["fact_id"]): str(r["text"]) for r in _rows(
        memory, "SELECT fact_id,text FROM recall_facts WHERE fact_id IN (SELECT value FROM "
                "json_each(?))", (_json_list(fact_ids),))}


def _conversations_of(memory: Any, fact_ids: Iterable[str]) -> dict[str, list[str]]:
    """Each fact's source conversations."""
    sources = _sources(memory, fact_ids)
    threads = {str(r["evidence_id"]): str(r["thread_id"]) for r in _rows(
        memory, "SELECT evidence_id,thread_id FROM evidence WHERE evidence_id IN (SELECT value "
                "FROM json_each(?))", (_json_list(e for ids in sources.values() for e in ids),))}
    return {f: sorted({threads[e] for e in ids if e in threads}) for f, ids in sources.items()}


# -- forget for good ----------------------------------------------------------------------------

JOB = "forget.pending.json"  # a forget that has not finished (ids only, never text)


def _save_job(home: Path, job: dict[str, Any]) -> None:
    from neocore.assistant import copies

    temporary = home / f"{JOB}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    temporary.write_text(json.dumps(job), encoding="utf-8")
    try:
        copies.replace(temporary, home / JOB)  # a sync may be reading it (Windows)
    finally:
        temporary.unlink(missing_ok=True)


def forget_plan(memory: Any, messages: Collection[str]) -> dict[str, Any]:
    """What ``forget_for_good`` would delete with ``messages``, read only (``neocore forget
    --dry-run``): the facts built on them and the same claim formed in other conversations."""
    messages = same_export(memory, messages)
    facts = _facts_citing(memory, messages)
    verdicts = _verdicts(memory.home)
    twins = _same_claim(verdicts, facts)
    texts = _fact_texts(memory, [*facts, *twins])
    elsewhere = _conversations_of(memory, twins)
    return {"messages": len(set(messages)),
            "facts": [{"id": f, "text": texts.get(f, "")} for f in facts],
            "same_claim": [{"id": t, "text": texts.get(t, ""),
                            "conversations": elsewhere.get(t, [])} for t in twins],
            "replaced": _replaced_by(verdicts, {*facts, *twins}),
            "briefings": _briefings(memory.home, {*facts, *twins})}


def _card_wording(text: str) -> str:
    # The card's stamp/recipe is display metadata shared by unrelated chats, not quoted prose.
    from neocore.assistant import cards

    lines = cards.card_text(text).splitlines()
    if lines and cards.stated_as_of(text):
        lines = lines[1:]
    return "\n".join(lines)


def withdraw_messages(memory: Any, messages: Collection[str], *, why: str,
                      by: str = "user", _change: Callable[[], Any] | None = None) -> None:
    """Reversible withdrawal through the shared copy scrub, without permanent chat bans."""
    from neocore.assistant import copies

    change = _change or (lambda: memory.store.revoke_many(list(messages), reason=why, by=by))
    if not getattr(memory, "home", None):  # single-file SDK: no host copies or outbox exist
        change()
        return
    with copies.held(memory.home):
        info = _messages(memory, messages)
        chats = {str(m["conversation"]) for m in info.values() if m.get("conversation")}
        facts = _facts_citing(memory, messages)
        wording = [str(m.get("content") or "") for m in info.values()]
        wording += [str(r[0]) for r in _rows(memory, "SELECT text FROM recall_facts WHERE fact_id "
                                            "IN (SELECT value FROM json_each(?))", (_json_list(facts),))]
        card_rows = _rows(memory, "SELECT card_id,text FROM chat_cards WHERE chat_key "
                          "IN (SELECT value FROM json_each(?))", (_json_list(chats),))
        wording += [_card_wording(str(r[1])) for r in card_rows]
        change()
        forgotten = Forgotten(wording, threads=chats, kept=_kept_wording(memory, messages))
        gone = set(messages) | set(facts) | {str(r[0]) for r in card_rows}
        _scrub_held(memory.home, gone, chats, forgotten)
        _drop_live_briefings(memory.home, set(messages) | set(facts), forgotten)


def move_messages(memory: Any, messages: Collection[str], to: str, *, why: str, by: str) -> None:
    """Revision transfer retires old ids and copies, preserving the identical live destination."""
    withdraw_messages(memory, messages, why=why, by=by,
                      _change=lambda: memory.store.move(list(messages), to, reason=why, by=by))


def abandon_branch(memory: Any, branch: str, *, why: str) -> None:
    messages = [str(r[0]) for r in memory.store.rows(
        "SELECT evidence_id FROM evidence WHERE "
        "json_extract(metadata_json,'$.conversation_branch_id')=?", (branch,))]
    withdraw_messages(memory, messages, why=why,
                      _change=lambda: memory.store.abandon_branch(branch, reason=why))


def erase_messages(memory: Any, messages: Collection[str], *, why: str) -> None:
    """SDK erasure uses the same entry point; its single-file transaction has no host sidecars."""
    if getattr(memory, "home", None):
        forget_for_good(memory, messages, why=why, what="forget", by="sdk")
    else:
        memory.store.forget_many(list(messages), reason=why)
        memory.engine.refresh()


def clear_threads(memory: Any) -> int:
    """Clear derived maps/copies without erasing sources or resetting model failure/cap state."""
    from contextlib import ExitStack

    from neocore.assistant import copies, model_gate

    scopes = sorted({str(r[0]) for r in _rows(memory, "SELECT sensitivity FROM threads UNION "
                                           "SELECT sensitivity FROM thread_state WHERE sensitivity<>''")})
    with ExitStack() as stack:
        for scope in scopes:
            stack.enter_context(model_gate.scope_pass(memory.store.path, scope))
        with copies.held(memory.home):
            rows = _rows(memory, "SELECT thread_id,name,about,story FROM threads WHERE sensitivity "
                         "IN (SELECT value FROM json_each(?))", (_json_list(scopes),))
            _scrub_held(memory.home, {str(r[0]) for r in rows}, set(),
                        Forgotten([str(t) for r in rows for t in r[1:]]))
            with memory.store.connection() as db:
                for table in ("threads", "thread_members"):
                    db.execute(f"DELETE FROM {table} WHERE sensitivity IN "
                               "(SELECT value FROM json_each(?))", (_json_list(scopes),))
                for scope in scopes:
                    row = db.execute("SELECT state_json FROM thread_state WHERE sensitivity=?",
                                     (scope,)).fetchone()
                    if row:
                        state = json.loads(row[0])
                        state["asked"] = []
                        if not state.get("failures"):
                            state.pop("signature", None)
                        db.execute("UPDATE thread_state SET state_json=? WHERE sensitivity=?",
                                   (json.dumps(state), scope))
    return len(rows)


def forget_for_good(memory: Any, messages: Collection[str], facts: Collection[str] = (), *,
                    why: str, what: str, by: str, threads: Collection[str] = (),
                    conversations: Collection[str] = (), log: dict[str, Any] | None = None,
                    card_scope: str = "", card_chats: Collection[str] = ()
                    ) -> dict[str, Any]:
    """Delete ``messages`` and ``facts`` for good with everything built on them: the facts
    citing the messages, the same claim formed elsewhere, briefings, date ranges, what undo
    runs would bring back, local copies of the text and the freed pages of the memory file
    (``file_clean``: false while another reader holds them up). ``conversations``: forgotten
    whole. Written down first (ids only), so a forget that stops part way is finished by the
    next one (``finish_forget``). The same claim formed from messages that stay is kept in an
    undo run of its own: ``neocore undo RUN`` brings it back."""
    from neocore.assistant import copies

    # One process runs a forget at a time (``copies.owner``): a sync that finds this job file
    # meanwhile leaves it to this one. Raises TimeoutError while another forget runs.
    with copies.owner(memory.home):
        # The facts and the same claim are written down before anything goes: once the
        # messages are forgotten, nothing cites them any more to find them by. So are the
        # other rows of the same export messages.
        messages = same_export(memory, messages)
        if card_scope:  # a device key may erase only its write scope's message copies
            messages = [str(r[0]) for r in _rows(memory,
                "SELECT evidence_id FROM evidence WHERE sensitivity=? AND evidence_id IN "
                "(SELECT value FROM json_each(?))", (card_scope, _json_list(messages)))]
        facts = sorted(set(facts) | set(_facts_citing(memory, messages)))
        remote_targets: dict[str, list[str] | None] = {}
        for ident, message in _messages(memory, messages).items():
            if message.get("conversation"):
                remote_targets.setdefault(str(message["conversation"]), []).append(ident)
        for chat in card_chats:
            remote_targets.setdefault(chat, None)  # card-only chats have no message ids
        for chat in conversations:
            remote_targets[chat] = None
        job = {"what": what, "by": by, "why": why, "messages": sorted(set(messages)),
               "facts": facts, "same_claim": _same_claim(_verdicts(memory.home), facts),
               "threads": sorted(set(threads) | set(conversations)),
               "conversations": sorted(set(conversations)), "log": log or {},
               "pid": os.getpid(), "card_scope": card_scope,
               "card_chats": sorted(set(card_chats)), "remote_targets": remote_targets}
        _save_job(memory.home, job)
        return _finish(memory, job)


def finish_forget(memory: Any, *, wait: float | None = None) -> dict[str, Any] | None:
    """Finish a forget that stopped part way, or None when there is none. Only a job no
    process is running: a forget still running in another process holds its owner lock, and
    this waits ``wait`` seconds for it (default ``copies.WAIT``; 0 for a sync, which leaves it to
    that process), then raises TimeoutError. A job its owner finished meanwhile is gone."""
    from neocore.assistant import copies

    if not (memory.home / JOB).exists():
        return None
    with copies.owner(memory.home, copies.WAIT if wait is None else wait):
        try:
            job = json.loads((memory.home / JOB).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return _finish(memory, {**job, "pid": os.getpid()}) if isinstance(job, dict) else None


def _register_erasure(home: Path, targets: dict[str, Any], why: str) -> None:
    """Register before any local mutation; reuse a CLI's existing whole-chat/prefix request."""
    from neocore.assistant import card_queue as queue
    from neocore.assistant import cards

    for chat, messages in targets.items():
        with queue.locked(home):
            state, _, _ = queue.refresh(home)
            covered = (not state["authority"] and queue.erased(state, chat)) or any(
                entry["authority"] == state["authority"]
                and queue.matches(entry["conversation"], chat)
                and (entry.get("messages") is None or (messages is not None
                     and set(messages) <= set(entry["messages"])))
                for entry in state["pending"].values())
            if not covered:
                cards.forget_remote(home, chat, why, messages=messages, defer=True)


def _finish(memory: Any, job: dict[str, Any]) -> dict[str, Any]:
    from neocore.assistant import cards, changes
    from neocore.assistant import copies as local

    home, engine = memory.home, memory.recall_engine
    messages = [str(m) for m in job.get("messages") or []]
    why = str(job.get("why") or "")
    _register_erasure(home, job.get("remote_targets") or {}, why)
    card_chats = list(job.get("card_chats") or [])
    card_scope = str(job.get("card_scope") or "")
    states = _states(memory, messages)
    # Recall stops serving them first, all at once: from here on a recall in another process
    # (a hook, the serve daemon) offers none of them, so it writes no new copy of them, and a
    # forget that stops part way leaves them withdrawn (no import or undo brings them back)
    # until the next one finishes it. Every writer checks its sources are live as it commits
    # (store.py, "Late writers"): from here on none adds anything resting on them.
    memory.store.revoke_many([m for m in messages if states.get(m) in ("active", "set-aside")],
                             reason=why, by="user")
    # Read after the withdrawal: a fact a background pass wrote just before it is found too.
    facts = sorted(set(job.get("facts") or []) | set(_facts_citing(memory, messages)))
    twins = sorted(set(job.get("same_claim") or []) | set(_same_claim(_verdicts(home), facts)))
    elsewhere = _conversations_of(memory, twins)
    texts = _fact_texts(memory, [*facts, *twins])
    # The copies go next, while the text they may quote can still be read: a stop after this
    # loses nothing, since running it again redoes every step.
    said = [m.get("content", "") for m in _messages(memory, messages).values()]
    card_ids = set(job.get("card_ids") or [])
    if card_chats:
        from neocore.assistant import card_queue as queue

        with queue.locked(home):
            said += [str(card.get("title") or "") + "\n" + _card_wording(str(card.get("text") or ""))
                     for _, _, queued in cards._held_cards(home)
                     if isinstance(card := queued.get("card"), dict)
                     and f"{card.get('host')}:{card.get('session_id')}" in card_chats]
        card_rows = _rows(memory,
            "SELECT card_id,title,text FROM chat_cards WHERE chat_key IN (SELECT value FROM json_each(?))"
            + (" AND sensitivity=?" if card_scope else ""),
            (_json_list(card_chats), card_scope) if card_scope else (_json_list(card_chats),))
        said += [str(title) + "\n" + _card_wording(str(text)) for _, title, text in card_rows]
        card_ids.update(str(r[0]) for r in card_rows)
        job["card_ids"] = sorted(card_ids)
        _save_job(home, job)  # ids survive a stop after the card rows themselves were deleted
    whole = set(job.get("conversations") or []) | set(card_chats)
    forgotten = Forgotten(said + list(texts.values()), threads=set(job.get("threads") or [])
                          | whole, kept=_kept_wording(memory, messages))
    gone = {*messages, *facts, *twins, *card_ids}
    copies = _scrub(home, gone, whole, forgotten)
    if "undo" not in job:
        # Undo runs lose only what would bring the forgotten text back; the others stay. A pass
        # still running finds the ids written down when it ends (``changes.note_erased``). The
        # same claim formed elsewhere gets an undo of its own before it is deleted.
        with local.held(home):
            changes.note_erased(home, gone)
            job["undo_runs_changed"] = _forget_in_undo(home, gone, whole, forgotten)
        job["undo"] = changes.keep_facts(home, engine.fact_records(twins))
        _save_job(home, job)
    # Deleted a few hundred to a transaction, not one each.
    if card_chats:
        memory.store.forget_chat_cards(card_chats, scope=card_scope)
    remaining = [m for m in messages if states.get(m) != "forgotten"]
    if remaining:
        memory.store.forget_many(remaining, reason=why, by="user", keep_undo=True,
                                 card_scope=str(job.get("card_scope") or ""))
    engine.refresh()
    engine.delete_facts(facts)
    extra = cascade(memory, facts)
    everything = set(facts) | set(extra["same_claim"]) | set(twins)
    _drop_dates(home, everything)
    _drop_verdicts(home, everything)
    # Once more, now nothing is left to recall, holding the copies lock every late writer
    # checks under: a copy, briefing or verdict written while the steps above ran (by a writer
    # that read before the withdrawal) goes too, and so do the copies of an undo run that
    # started meanwhile.
    with local.held(home):
        for name, count in _scrub_held(home, gone, whole, forgotten).items():
            copies[name] = copies.get(name, 0) + count
        _drop_live_briefings(home, gone | everything, forgotten)
        _drop_dates(home, everything)
        _drop_verdicts(home, everything)
        changes.note_erased(home, everything)
        late = _forget_in_undo(home, gone | everything, whole, forgotten,
                               skip=[job["undo"]] if job["undo"] else [])
    job["undo_runs_changed"] = sorted(set(job.get("undo_runs_changed") or []) | set(late))
    # Never waits for another reader: what it still holds is erased once it lets go.
    clean = memory.store.settle_erasure()
    same = [{"id": t, "conversations": elsewhere.get(t, [])} for t in twins]
    undone = job.get("undo_runs_changed") or []
    changes.log(home, {"what": job.get("what") or "forget", "by": job.get("by") or "",
                       "messages": len(messages), "facts": len(everything), **job.get("log", {}),
                       "same_claim": same,
                       **({"same_claim_undo": job["undo"]} if job["undo"] else {}),
                       **({"undo_runs_changed": undone} if undone else {}),
                       "file_clean": clean,
                       "note": "permanent; taken out of the undo runs that held it"})
    (home / JOB).unlink(missing_ok=True)
    cards.send_pending(home, None)
    return {"messages": messages, "facts": facts,
            "same_claim": [{**s, "text": texts.get(s["id"], "")} for s in same],
            "replaced": extra["replaced"], "briefings": extra["briefings"],
            "copies_scrubbed": copies, "undo": job["undo"], "undo_runs_changed": undone,
            "file_clean": clean}


# -- correct ------------------------------------------------------------------------------------

def _store_correction(memory: Any, text: str, scope: str) -> tuple[str, list[str]]:
    """The correction as a note (only the user's words: the wrong text is never quoted back, or
    recall would deliver it again) and a fact citing it."""
    from neocore.assistant.memory import Turn

    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    turn = Turn("note", "corrections", uuid.uuid4().hex, "", now, f"Correction: {text}", "")
    if not memory.capture(turn, scope):
        raise ValueError("the correction could not be stored")
    stored = [str(r["evidence_id"]) for r in _rows(
        memory, "SELECT evidence_id FROM evidence WHERE thread_id='note:corrections' AND "
                "json_extract(metadata_json,'$.turn_id')=?", (turn.turn_id,))]
    fact = memory.recall_engine.add_fact(text, stored, former="correction")
    if not fact:
        withdraw_messages(memory, stored, why="correction not stored")
        raise ValueError("the correction could not be stored as a fact")
    memory.recall_engine._mark_formed(stored, "formed")  # it is its fact already
    memory.recall_engine.refresh()
    return fact, stored


def change(memory: Any, action: str, ident: str, *, to: str = "", reason: str = "",
           sources: bool = True, scope: str = "internal") -> dict[str, Any]:
    """Make the correction or forget ``plan`` describes. Zero model calls. A correction is
    checked before anything changes, so one that cannot be stored withdraws nothing."""
    from neocore.assistant import changes
    from neocore.recall import FACT_CHARACTERS

    text = " ".join(to.split())
    if action == "correct" and not text:
        raise ValueError("a correction needs the text that is true instead")
    if action == "correct" and len(text) > FACT_CHARACTERS:
        raise ValueError(f"a correction is at most {FACT_CHARACTERS} characters (this one has "
                         f"{len(text)}): say it shorter")
    finish_forget(memory)  # a forget that stopped part way finishes first
    planned = plan(memory, action, ident, sources=sources)
    engine = memory.recall_engine
    messages = [m["id"] for m in planned["messages"]]
    retired = [f["id"] for f in planned["facts"]]  # the target fact and every fact citing them
    why = reason.strip() or ("corrected" if action == "correct" else "forgotten") + " by the user"
    done: dict[str, Any] = {"action": action, "target": planned["target"]}
    if action == "correct":
        with changes.run(memory, "inspector: correction", by="inspector") as record:
            kept = engine.fact_records(retired)  # for undo, before refresh purges them
            fact, note = _store_correction(memory, text, scope)
            record.update(_withdraw_on_undo=note)
            # Only what this run withdraws is restored by its undo: a message an earlier run
            # withdrew stays withdrawn until that run is undone.
            revoked = [m for m in messages if memory.store.state(m) == "active"]
            briefing_keys = _briefings(memory.home, retired)
            withdraw_messages(memory, revoked, why=why)
            engine.refresh()
            engine.delete_facts(retired)  # a fact corrected on its own keeps its messages
            extra = cascade(memory, retired, to=fact)
            extra["briefings"] = sorted(set(extra["briefings"]) | set(briefing_keys))
            record.update(_withdrawn=revoked, _facts_back=kept + extra["facts_back"],
                          facts_withdrawn=len(retired),
                          same_claim_withdrawn=len(extra["same_claim"]))
        done.update(withdrawn_messages=messages, withdrawn_facts=retired,
                    same_claim=extra["same_claim"], repointed=extra["replaced"],
                    briefings_removed=extra["briefings"], correction={"fact": fact,
                                                                      "messages": note},
                    undo=_last_run(memory.home))
    else:
        info = _messages(memory, messages)
        threads = {str(m.get("conversation")) for m in info.values() if m.get("conversation")}
        result = forget_for_good(memory, messages, retired, why=why, what="inspector: forget",
                                 by="inspector", threads=threads)
        done.update(forgotten_messages=messages, withdrawn_facts=retired,
                    same_claim=[s["id"] for s in result["same_claim"]],
                    review_replaced=result["replaced"], briefings_removed=result["briefings"],
                    copies_scrubbed=result["copies_scrubbed"], tombstones=len(messages),
                    undo="permanent: cannot be undone", file_clean=result["file_clean"],
                    undo_runs_changed=result["undo_runs_changed"])
        if result["undo"]:
            done["same_claim_undo"] = result["undo"]
    done["review"] = planned["review"]
    done["model_calls"] = 0
    return done


def _last_run(home: Path) -> str:
    from neocore.assistant import changes

    pending = changes.runs(home)
    return str(pending[0]["run"]) if pending else ""


def _check(before: dict[str, Any] | None, after: dict[str, Any], gone_ids: Collection[str],
           texts: Collection[str], kept: Collection[str] = ()) -> dict[str, Any]:
    """``kept``: the messages a fact came from, left in memory: a fact is usually their
    paraphrase, so while one is still supplied the claim is too and the change does not hold."""
    gone = set(gone_ids)
    back = sorted(gone & set(after["ids"]))
    sources = sorted(set(kept) & set(after["ids"]))
    rendered = _normal(after["rendered"])
    # Whole facts, and each longer line of a withdrawn message: a line pasted elsewhere too.
    from neocore.assistant.render import _LEADING_DATE

    pieces = [variant for text in texts for line in [text, *text.splitlines()]
              for variant in (line, _LEADING_DATE.sub("", line, count=1))
              if len(_normal(variant).split()) >= 6]
    still = sorted({p.strip() for p in pieces if _normal(p) in rendered})
    out: dict[str, Any] = {
        "came_back": back,
        "wording_still_delivered": still,
        "sources_still_supplied": sources,
        "holds": not back and not still and not sources,
    }
    if before is not None:
        out["removed"] = sorted(set(before["ids"]) - set(after["ids"]))
        out["added"] = sorted(set(after["ids"]) - set(before["ids"]))
    return out


# A change that could not take the local copies or a forget's owner lock (another NeoCore
# process held them too long, or Windows kept a file open) stops with what it says here. A
# forget stops with its messages withdrawn and its job written down: the next forget,
# correction, undo or background sync finishes it.
BUSY = {
    "forget": "another NeoCore process is busy with the local copies, so the forget stopped part "
              "way: run the same command again in a moment to finish it",
    "correct": "another NeoCore process is busy with the local copies or a forget, so the "
               "correction did not finish: `neocore undo --list` shows whether it changed "
               "anything; run the same command again in a moment",
    "undo": "another NeoCore process is busy with the local copies or a forget, so the undo did "
            "not finish: run the same command again in a moment",
}


def busy(action: str) -> str:
    """What a forget, correction or undo that met a busy lock or file tells the user."""
    return BUSY.get(action, BUSY["forget"])


def apply(home: Path, action: str, ident: str, *, to: str = "", reason: str = "",
          sources: bool = True, question: str = "", scopes: Collection[str] = ("internal",),
          embedder: Any = None, memory: Any = None) -> dict[str, Any]:
    """Correct or forget, with a receipt: recall ``question`` before, make the change, reopen the
    memory, bring its index up to date, recall again, and check nothing withdrawn came back."""
    scopes = sorted(set(scopes))
    before = fresh_recall(home, question, scopes, embedder=embedder) if question else None
    own = memory is None
    memory = memory or open_memory(home, embedder)
    try:
        finish_forget(memory)  # a forget that stopped part way finishes first
        planned = plan(memory, action, ident, sources=sources)
        done = change(memory, action, ident, to=to, reason=reason, sources=sources,
                      scope=scopes[0] if len(scopes) == 1 else "internal")
    finally:
        if own:
            memory.store.close()
    gone = set(done.get("withdrawn_messages") or done.get("forgotten_messages") or [])
    gone |= set(done.get("withdrawn_facts") or []) | set(done.get("same_claim") or [])
    gone |= {f["id"] for f in planned["facts"]} | {f["id"] for f in planned["same_claim"]}
    texts = [m.get("text", "") for m in planned["messages"]]
    texts += [f["text"] for f in planned["facts"]] + [f["text"] for f in planned["same_claim"]]
    receipt: dict[str, Any] = {"change": done, "question": question, "outside": OUTSIDE,
                               "model_calls": 0}
    if question:
        after = fresh_recall(home, question, scopes, embedder=embedder)
        check = _check(before, after, gone, texts, kept=planned.get("kept_sources") or ())
        receipt.update(before=before, after=after,
                       check={**check, "reopened": True, "index": after["index"]})
    return receipt


# -- one call for the CLI and the page ---------------------------------------------------------

def inspect(memory: Any, *, question: str = "", ref: str = "",
            scopes: Collection[str] = ("internal",), embedder: Any = None) -> dict[str, Any]:
    """What was supplied for a logged answer (``ref``) or what a fresh recall of ``question``
    supplies now, with each item's derivation tree."""
    if ref:
        found = answer(memory.home, ref)
        if found is None:
            raise KeyError(ref)
        items = found["items"]
        head = {k: found.get(k) for k in ("id", "at", "host", "session", "prompt", "scopes",
                                         "bytes", "prompt_forgotten") if k in found}
        question = str(found.get("prompt") or "")
        source = "logged"
    else:
        if not question.strip():
            raise ValueError("give a question or an answer id")
        now = fresh_recall(memory.home, question, scopes, embedder=embedder)
        items = now["items"]
        head = {"prompt": question, "scopes": sorted(set(scopes)),
                "bytes": len(now["rendered"].encode())}
        source = "fresh"
    return {"answer": head, "question": question, "source": source,
            "supplied": explain(memory, items), "outside": outside(memory), "model_calls": 0}
