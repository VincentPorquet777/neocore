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
    answers log, learnt-rule quotes and their log), and the memory file's freed pages are
    overwritten.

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
import time
import uuid
from collections.abc import Collection, Iterable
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
    """``active``, ``withdrawn``, ``forgotten`` or ``missing`` for each message id."""
    ids = sorted(set(ids))
    if not ids:
        return {}
    latest: dict[str, str] = {}
    for r in _rows(memory, "SELECT evidence_id,state FROM evidence_access WHERE evidence_id IN "
                           "(SELECT value FROM json_each(?)) ORDER BY created_at,disposition_id",
                   (_json_list(ids),)):
        latest[str(r["evidence_id"])] = str(r["state"])
    present = {str(r["evidence_id"]) for r in _rows(
        memory, "SELECT evidence_id FROM evidence WHERE evidence_id IN (SELECT value FROM "
                "json_each(?))", (_json_list(ids),))}
    out = {}
    for ident in ids:
        state = latest.get(ident, "active")
        if state == "forgotten" or (ident not in present and state != "active"):
            out[ident] = "forgotten" if state == "forgotten" else "withdrawn"
        elif ident not in present:
            out[ident] = "missing"
        else:
            out[ident] = "active" if state == "active" else "withdrawn"
    return out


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
        host, _, session = thread.partition(":")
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
        if cited and any(states.get(e) != "active" for e in cited):
            state = "withdrawn"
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
    """The briefing as recall sends it: the profile text and the learnt rules. ``digest``: what
    the logged answer received, to say whether it has changed since."""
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
        "state": "current" if current or rules else profile_state,
        "profile_state": profile_state,
        "text": str(entry.get("text") or "")[:EXCERPT_CHARACTERS],
        "learnt_rules": [{"id": p["id"], "topic": p.get("topic", ""), "rule": p.get("rule", ""),
                          "status": p.get("status", "")} for p in rules[:prefs.SHOWN]],
        "written_at": str(entry.get("at") or entry.get("built_at") or ""),
        "facts_used": len(inputs),
        "note": "Written by your own model from the facts at the last sync, with the rules "
                "learnt from your corrections. NeoCore withholds the written part as soon as any "
                "fact it used changes."}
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
    states = _states(memory, messages)
    messages = [m for m in messages if states.get(m) in ("active", "withdrawn")]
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


def _repoint(home: Path, facts: Collection[str], to: str) -> None:
    from neocore.assistant.hygiene import _verdicts as write_verdicts

    if facts:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_verdicts(home, {f: ["superseded", to, now] for f in facts})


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
        _repoint(memory.home, older, to)
    keys = _briefings(memory.home, everything)
    _drop_briefings(memory.home, keys)
    return {"same_claim": twins, "facts_back": kept, "replaced": older, "briefings": keys}


def _normal(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


WORDING = 6  # words a shared wording needs to count as a quote outside the forgotten chats
_NOTE = re.compile(r" \[= [^\]\n]*\]")  # the date notes recall adds to excerpts: " [= 1 May 2026]"


class Forgotten:
    """The forgotten texts, each normalised once (ignoring spacing, case, punctuation and
    recall's date notes) and indexed by its first and last words and by its lines, so checking
    a copy costs about as much as reading the copy, however many texts were forgotten.

    A copy (at least 12 characters) quotes them when it holds a whole forgotten text or is one,
    when it is the cut start or cut end of one (copies are kept cut), or when one of its lines
    is a whole line of one (recall's excerpts are lines, often reordered). Outside the forgotten
    messages' own conversations a wording needs ``WORDING`` words, so a common phrase never
    blanks an unrelated row. Copies are redacted when kept: the redacted wording counts too."""

    def __init__(self, texts: Iterable[str], *, threads: Iterable[str] = ()) -> None:
        from neocore.assistant.memory import redact

        self.threads = set(threads)
        self.heads: dict[str, list[tuple[str, int]]] = {}
        self.tails: dict[str, list[tuple[str, int]]] = {}
        self.lines: set[str] = set()
        self.normals: list[str] = []
        self._headed: set[str] = set()
        self._blob = ""
        self._seen: dict[tuple[str, bool, bool], bool] = {}
        for text in {t for t in texts if t}:
            for variant in {text, redact(text)}:
                self._add(variant)

    def _add(self, text: str) -> None:
        """Each line is normalised once; the whole text is their words in order (a word never
        crosses a line). Recall cuts long lines into spans: those count as lines too."""
        from neocore.recall import SPAN_CHARACTERS, split_spans

        normals = []
        for line in text.splitlines():
            normal = _normal(line)
            normals.append(normal)
            pieces = [normal] if len(line) <= SPAN_CHARACTERS else [normal] + [
                _normal(line[s:e]) for s, e in split_spans(line)]
            for piece in pieces:
                if len(piece) >= 12:
                    self.lines.add(piece)
                    if piece.count(" ") + 1 >= WORDING:  # a copy holding a whole line quotes it
                        self._head(piece)
        whole = " ".join(n for n in normals if n)
        if len(whole) < 12:
            return
        self._head(whole)
        words = whole.split()
        self.tails.setdefault(" ".join(words[-3:]), []).append((whole, len(words)))
        self.normals.append(whole)

    def _head(self, text: str) -> None:
        if text not in self._headed:
            self._headed.add(text)
            words = text.split()
            self.heads.setdefault(" ".join(words[:3]), []).append((text, len(words)))

    def quotes(self, copy: str, *, conversation: str = "", inside: bool = False) -> bool:
        """``copy`` quotes forgotten text. ``conversation``: where the copy was written (its own
        chat lowers the bar). ``inside``: also when the copy appears inside a forgotten text
        (a quote someone took from it); slower, for the few learnt-rule quotes."""
        own = bool(conversation) and conversation in self.threads
        key = (copy, own, inside)
        if key not in self._seen:
            self._seen[key] = self._check(copy, own, inside)
        return self._seen[key]

    def _check(self, copy: str, own: bool, inside: bool) -> bool:
        mine = _normal(_NOTE.sub("", copy))
        if len(mine) < 12 or not self.normals:
            return False
        words = mine.split()
        enough = own or len(words) >= WORDING
        if self._holds(mine, words, own):
            return True
        if enough and len(words) >= 3:
            if any(text.startswith(mine) for text, _ in self.heads.get(" ".join(words[:3]), ())):
                return True
            if any(text.endswith(mine) for text, _ in self.tails.get(" ".join(words[-3:]), ())):
                return True
        for line in _NOTE.sub("", copy).splitlines():
            line = _normal(line)
            if line in self.lines and (own or len(line.split()) >= WORDING):
                return True
        if inside and enough:
            if not self._blob:
                self._blob = "\n".join(self.normals)
            return mine in self._blob
        return False

    def _holds(self, mine: str, words: list[str], own: bool) -> bool:
        """``mine`` holds a whole forgotten text, word for word."""
        start = 0
        for i in range(len(words)):
            for size in (1, 2, 3) if own else (3,):
                for text, count in self.heads.get(" ".join(words[i:i + size]), ()):
                    end = start + len(text)
                    if ((own or count >= WORDING) and mine.startswith(text, start)
                            and (end == len(mine) or mine[end] == " ")):
                        return True
            start += len(words[i]) + 1
        return False


def _rewrite_lines(path: Path, keep: Any) -> int:
    """Rewrite a JSON-lines file through ``keep(row) -> row | None``; returns lines changed.
    Lines it keeps unchanged stay byte for byte."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0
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
        out.append(line)
    if changed:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text("".join(line + "\n" for line in out), encoding="utf-8")
        temporary.replace(path)
    return changed


def _chat(row: dict[str, Any]) -> str:
    host, session = str(row.get("host") or ""), str(row.get("session") or "")
    return f"{host}:{session}" if host and session else ""


def scrub_copies(home: Path, ids: Collection[str], texts: Collection[str], *,
                 threads: Collection[str] = (), conversations: Collection[str] = ()
                 ) -> dict[str, int]:
    """Remove local copies that may hold forgotten text: pending outcome checks, NeoSift
    share-queue rows (``queue.jsonl`` and an interrupted send's ``queue.sending``), logged
    questions and learnt-rule quotes. A copy is matched by the ids and the conversation it
    carries first (``conversations``: forgotten whole), by its wording (``Forgotten``)
    otherwise. ``threads``: the forgotten messages' conversations. Ids alone stay in logs."""
    from neocore.assistant import share

    ids = set(ids)
    whole = set(conversations)
    forgotten = Forgotten(texts, threads=set(threads) | whole)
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
            return None if any(forgotten.quotes(p) for p in said + items) else row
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
    counts.update(_scrub_quotes(home, forgotten, whole))
    return counts


def _scrub_quotes(home: Path, forgotten: Forgotten, whole: Collection[str]) -> dict[str, int]:
    """Learnt-rule quotes: each signal's, the copy a rule keeps of its latest one, and the
    rules' log (``preferences.log.jsonl``)."""
    from neocore.assistant import prefs

    def quoted(row: dict[str, Any]) -> bool:
        quote, chat = str(row.get("quote") or ""), str(row.get("conversation") or "")
        return bool(quote) and (chat in whole or forgotten.quotes(quote, conversation=chat,
                                                                   inside=True))

    data = prefs.load(home)
    gone: set[str] = set()
    blanked = 0
    for signal in data.get("signals", []):
        if quoted(signal):
            gone.add(str(signal["quote"]))
            signal["quote"] = ""
            blanked += 1
    kept = {str(s.get("quote")) for s in data.get("signals", []) if s.get("quote")}
    for pref in data.get("prefs", {}).values():
        quote = str(pref.get("quote") or "") if isinstance(pref, dict) else ""
        if quote and quote not in kept and (quote in gone or forgotten.quotes(quote, inside=True)):
            pref["quote"] = ""
            blanked += 1
    if blanked:
        prefs._save(home, data)
    log = _rewrite_lines(home / prefs.LOG, lambda row: {**row, "quote": ""} if quoted(row)
                         else row)
    return {"learnt_rule_quotes": blanked, "learnt_rule_log": log}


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
    temporary = home / (JOB + ".tmp")
    temporary.write_text(json.dumps(job), encoding="utf-8")
    temporary.replace(home / JOB)


def forget_plan(memory: Any, messages: Collection[str]) -> dict[str, Any]:
    """What ``forget_for_good`` would delete with ``messages``, read only (``neocore forget
    --dry-run``): the facts built on them and the same claim formed in other conversations."""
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


def forget_for_good(memory: Any, messages: Collection[str], facts: Collection[str] = (), *,
                    why: str, what: str, by: str, threads: Collection[str] = (),
                    conversations: Collection[str] = (), log: dict[str, Any] | None = None
                    ) -> dict[str, Any]:
    """Delete ``messages`` and ``facts`` for good with everything built on them: the facts
    citing the messages, the same claim formed elsewhere, briefings, date ranges, undo copies,
    local copies of the text and the freed pages of the memory file. ``conversations``: forgotten
    whole. Written down first (ids only), so a forget that stops part way is finished by the
    next one (``finish_forget``). The same claim formed from messages that stay is kept in an
    undo run of its own: ``neocore undo RUN`` brings it back."""
    # The facts and the same claim are written down before anything goes: once the messages are
    # forgotten, nothing cites them any more to find them by.
    facts = sorted(set(facts) | set(_facts_citing(memory, messages)))
    job = {"what": what, "by": by, "why": why, "messages": sorted(set(messages)),
           "facts": facts, "same_claim": _same_claim(_verdicts(memory.home), facts),
           "threads": sorted(set(threads) | set(conversations)),
           "conversations": sorted(set(conversations)), "log": log or {}}
    _save_job(memory.home, job)
    return _finish(memory, job)


def finish_forget(memory: Any) -> dict[str, Any] | None:
    """Finish a forget that stopped part way, or None when there is none."""
    try:
        job = json.loads((memory.home / JOB).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return _finish(memory, job) if isinstance(job, dict) else None


def _finish(memory: Any, job: dict[str, Any]) -> dict[str, Any]:
    from neocore.assistant import changes

    home, engine = memory.home, memory.recall_engine
    messages = [str(m) for m in job.get("messages") or []]
    facts = sorted(set(job.get("facts") or []) | set(_facts_citing(memory, messages)))
    twins = sorted(set(job.get("same_claim") or []) | set(_same_claim(_verdicts(home), facts)))
    elsewhere = _conversations_of(memory, twins)
    texts = _fact_texts(memory, [*facts, *twins])
    # The copies go first, while the text they may quote can still be read: a stop after this
    # loses nothing, since running it again redoes every step.
    said = [m.get("content", "") for m in _messages(memory, messages).values()]
    copies = scrub_copies(home, {*messages, *facts, *twins}, said + list(texts.values()),
                          threads=job.get("threads") or [],
                          conversations=job.get("conversations") or [])
    states = _states(memory, messages)
    for evidence_id in messages:
        if states.get(evidence_id) != "forgotten":
            memory.store.forget(evidence_id, reason=str(job.get("why") or ""), by="user")
    if "undo" not in job:
        # Undo copies may hold what is forgotten (Store.forget deletes them too). The same
        # claim formed elsewhere gets an undo of its own before it is deleted.
        changes.drop_undo(home)
        job["undo"] = changes.keep_facts(home, engine.fact_records(twins))
        _save_job(home, job)
    engine.refresh()
    engine.delete_facts(facts)
    extra = cascade(memory, facts)
    everything = set(facts) | set(extra["same_claim"]) | set(twins)
    _drop_dates(home, everything)
    _drop_verdicts(home, everything)
    memory.store.settle_erasure()
    same = [{"id": t, "conversations": elsewhere.get(t, [])} for t in twins]
    changes.log(home, {"what": job.get("what") or "forget", "by": job.get("by") or "",
                       "messages": len(messages), "facts": len(everything), **job.get("log", {}),
                       "same_claim": same,
                       **({"same_claim_undo": job["undo"]} if job["undo"] else {}),
                       "note": "permanent; undo copies deleted with it"})
    (home / JOB).unlink(missing_ok=True)
    return {"messages": messages, "facts": facts,
            "same_claim": [{**s, "text": texts.get(s["id"], "")} for s in same],
            "replaced": extra["replaced"], "briefings": extra["briefings"],
            "copies_scrubbed": copies, "undo": job["undo"]}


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
        for evidence_id in stored:  # no note left behind without its fact
            memory.store.revoke(evidence_id, reason="correction not stored", by="user")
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
            for evidence_id in revoked:
                memory.store.revoke(evidence_id, reason=why, by="user")
            engine.refresh()
            engine.delete_facts(retired)  # a fact corrected on its own keeps its messages
            extra = cascade(memory, retired, to=fact)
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
                    undo="permanent: cannot be undone")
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
