"""Why did my assistant still say that? See what NeoCore supplied, fix it, and prove the fix holds.

No model is called anywhere in this module: not to explain, not to correct, not to forget, not to
check. Everything reads the memory file and the state files beside it.

- **Answers log** (``answers.jsonl`` in the memory folder): each recall that supplied something is
  noted by ``DevMemory.recall``: when, which host and chat, the question (redacted, cut to
  ``PROMPT_CHARACTERS``) and the ids it supplied (message ids with character ranges, fact ids,
  the briefing). Never the memory text. ``"answer_log": false`` in ``config.json`` turns it off.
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
    (pending outcome checks, the opt-in NeoSift share queue, the answers log, learnt-rule quotes).

  A correction withdraws (reversible: ``neocore undo RUN``); forget deletes for good, keeping only
  the audit tombstone (hash, time, reason) the store keeps for every forgotten message.
- **Receipt** (``apply`` with a question): the same question is recalled before the change and
  again after it from a reopened memory file whose index was brought up to date the way ``sync``
  does it. The receipt lists before and after, and ``holds`` is true only when no withdrawn or
  forgotten id comes back and the withdrawn wording is not delivered from anywhere else.

What NeoCore cannot verify is said so, never claimed: summaries a host keeps on its own (Hermes),
text a chat already holds in its window, exports and backups made earlier, and a shared memory
server this machine sends to.
"""

from __future__ import annotations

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


def _briefing_node(memory: Any, scope_key: str) -> dict[str, Any]:
    from neocore.assistant import profile

    entry = profile._read(memory.home).get(scope_key) or {}
    inputs = [str(i.get("fact_id")) for i in entry.get("inputs") or [] if isinstance(i, dict)]
    current = profile.get(memory.home, scope_key.split(","), rows=memory.store.rows,
                          fact_support=memory.recall_engine.fact_support) if entry else ""
    return {"kind": "briefing", "id": "profile:" + scope_key,
            "state": "current" if current else ("withheld" if entry else "gone"),
            "text": str(entry.get("text") or "")[:EXCERPT_CHARACTERS],
            "written_at": str(entry.get("at") or entry.get("built_at") or ""),
            "facts_used": len(inputs),
            "note": "Written by your own model from the facts at the last sync. NeoCore withholds "
                    "it as soon as any fact it used changes."}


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
            out.append(_briefing_node(memory, ident.split(":", 1)[1] if ":" in ident else ident))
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
        review.append({"ids": _sources(memory, [ident]).get(ident, []),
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


def _quotes(copy: str, texts: Collection[str]) -> bool:
    """``copy`` holds (part of) one of ``texts``: one contains the other, ignoring spacing,
    case and punctuation; at least 12 characters."""
    mine = _normal(copy)
    if len(mine) < 12:
        return False
    for text in texts:
        theirs = _normal(text)
        if len(theirs) >= 12 and (theirs in mine or mine in theirs):
            return True
    return False


def _rewrite_lines(path: Path, keep: Any) -> int:
    """Rewrite a JSON-lines file through ``keep(row) -> row | None``; returns lines changed."""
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
        out.append(json.dumps(new, ensure_ascii=False))
    if changed:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text("".join(line + "\n" for line in out), encoding="utf-8")
        temporary.replace(path)
    return changed


def scrub_copies(home: Path, ids: Collection[str], texts: Collection[str]) -> dict[str, int]:
    """Remove local copies that may quote forgotten text: pending outcome checks naming these
    ids, NeoSift share-queue rows quoting the text, logged questions quoting it, learnt-rule
    quotes quoting it. Ids alone (no text) stay in logs."""
    from neocore.assistant import prefs, share

    ids = set(ids)
    texts = [t for t in texts if t]
    counts: dict[str, int] = {}

    def pending(row: dict[str, Any]) -> dict[str, Any] | None:
        if ids & {str(i) for i in row.get("ids") or []}:
            return None
        if any(_quotes(str(t), texts) for t in row.get("texts") or []):
            return None
        return row

    counts["pending_checks"] = _rewrite_lines(home / "pending.jsonl", pending)

    def queued(row: dict[str, Any]) -> dict[str, Any] | None:
        parts = [str(row.get("prompt") or ""), str(row.get("user_before") or ""),
                 str(row.get("reply_before_end") or ""),
                 *(str(i.get("text") or "") for i in row.get("items") or [] if isinstance(i, dict))]
        return None if any(_quotes(p, texts) for p in parts) else row

    counts["share_queue"] = _rewrite_lines(share.folder(home) / "queue.jsonl", queued)

    def logged(row: dict[str, Any]) -> dict[str, Any]:
        if _quotes(str(row.get("prompt") or ""), texts):
            return {**row, "prompt": "", "prompt_forgotten": True}
        return row

    counts["answers_log"] = sum(_rewrite_lines(home / name, logged)
                                for name in (LOG, LOG + ".1"))
    data = prefs.load(home)
    quoted = 0
    for signal in data.get("signals", []):
        if signal.get("quote") and _quotes(str(signal["quote"]), texts):
            signal["quote"] = ""
            quoted += 1
    if quoted:
        prefs._save(home, data)
    counts["learnt_rule_quotes"] = quoted
    return counts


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
        raise ValueError("the correction could not be stored as a fact")
    memory.recall_engine._mark_formed(stored, "formed")  # it is its fact already
    memory.recall_engine.refresh()
    return fact, stored


def change(memory: Any, action: str, ident: str, *, to: str = "", reason: str = "",
           sources: bool = True, scope: str = "internal") -> dict[str, Any]:
    """Make the correction or forget ``plan`` describes. Zero model calls."""
    from neocore.assistant import changes

    planned = plan(memory, action, ident, sources=sources)
    engine = memory.recall_engine
    messages = [m["id"] for m in planned["messages"]]
    retired = [f["id"] for f in planned["facts"]]  # the target fact and every fact citing them
    why = reason.strip() or ("corrected" if action == "correct" else "forgotten") + " by the user"
    done: dict[str, Any] = {"action": action, "target": planned["target"]}
    if action == "correct":
        text = " ".join(to.split())
        if not text:
            raise ValueError("a correction needs the text that is true instead")
        with changes.run(memory, "inspector: correction", by="inspector") as record:
            kept = engine.fact_records(retired)  # for undo, before refresh purges them
            for evidence_id in messages:
                if memory.store.state(evidence_id) == "active":
                    memory.store.revoke(evidence_id, reason=why, by="user")
            engine.refresh()
            engine.delete_facts(retired)  # a fact corrected on its own keeps its messages
            fact, note = _store_correction(memory, text, scope)
            extra = cascade(memory, retired, to=fact)
            record.update(_withdrawn=messages, _facts_back=kept + extra["facts_back"],
                          _withdraw_on_undo=note, facts_withdrawn=len(retired),
                          same_claim_withdrawn=len(extra["same_claim"]))
        done.update(withdrawn_messages=messages, withdrawn_facts=retired,
                    same_claim=extra["same_claim"], repointed=extra["replaced"],
                    briefings_removed=extra["briefings"], correction={"fact": fact,
                                                                      "messages": note},
                    undo=_last_run(memory.home))
    else:
        full = _messages(memory, messages)
        texts = [full[m].get("content", "") for m in messages]
        texts += [f["text"] for f in planned["facts"]] + [f["text"] for f in planned["same_claim"]]
        for evidence_id in messages:
            memory.store.forget(evidence_id, reason=why, by="user")
        engine.refresh()
        engine.delete_facts(retired)
        extra = cascade(memory, retired)
        everything = set(retired) | set(extra["same_claim"])
        _drop_dates(memory.home, everything)
        copies = scrub_copies(memory.home, set(messages) | everything, texts)
        changes.log(memory.home, {"what": "inspector: forget", "by": "inspector",
                                  "messages": len(messages), "facts": len(everything),
                                  "note": "permanent; undo copies deleted with it"})
        done.update(forgotten_messages=messages, withdrawn_facts=retired,
                    same_claim=extra["same_claim"], review_replaced=extra["replaced"],
                    briefings_removed=extra["briefings"], copies_scrubbed=copies,
                    tombstones=len(messages), undo="permanent: cannot be undone")
    done["review"] = planned["review"]
    done["model_calls"] = 0
    return done


def _last_run(home: Path) -> str:
    from neocore.assistant import changes

    pending = changes.runs(home)
    return str(pending[0]["run"]) if pending else ""


def _check(before: dict[str, Any] | None, after: dict[str, Any], gone_ids: Collection[str],
           texts: Collection[str]) -> dict[str, Any]:
    gone = set(gone_ids)
    back = sorted(gone & set(after["ids"]))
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
        "holds": not back and not still,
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
        receipt.update(before=before, after=after,
                       check={**_check(before, after, gone, texts), "reopened": True,
                              "index": after["index"]})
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
