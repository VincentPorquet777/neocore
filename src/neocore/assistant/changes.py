"""What changed the memory, and undoing it.

``changes.jsonl`` in the memory folder lists every change to what the memory knows, newest last:
each background pass that formed facts, slept, wrote lessons or a briefing (with the ids of the
facts it added and the state files it changed), each ``neocore_remember``, each ``forget``, and
each undo. Learnt-rule changes have their own log (``preferences.log.jsonl``);
``neocore changes`` shows both.

``neocore undo RUN`` takes one run back: the facts it added are deleted and the state files it
changed (``sleep.json``, ``profile.json``, ``lessons.json``, ``preferences.json``) return to how
they were before it, from the copies kept in ``undo/RUN/``. A message a correction withdrew
(``neocore correct``) is restored, with the facts that rested on it. What you said to your AIs
(the turns) is never deleted by an undo: ``neocore forget`` deletes those for good, and takes out
of the undo copies whatever would bring the forgotten text back (``forget_in_undo``): the facts
an undo would put back, a forgotten message to restore, briefings resting on it and learnt-rule
quotes of it. Every other undo stays. Runs are undone newest first: a run whose files a later
run also changed waits for that later run's undo. An undo and a forget never run at once (the
undo holds the forget's owner lock). A restored file keeps no briefing resting on a fact or
message no longer live, and no verdict or date on a fact gone for good; a fact a correction
withdrew keeps its verdict and dates, so undoing that correction brings it back with them.

A pass can still be running while a forget runs: its copies are kept from its start, its
``run.json`` is written when it ends. The forget edits the copies of such a run too, and first
writes the ids it erased (never text) to ``erased.jsonl``; the run, when it ends, takes them out of
what it records (``_settle``), so its undo never brings back what was forgotten meanwhile. The
same claim formed from messages that stay is written there too, and kept in the forget's own
undo run: undoing that run puts it back and takes it out of ``erased.jsonl`` (``_unerase``), so
from then on it keeps its verdicts and dates like any other fact.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

LOG = "changes.jsonl"
UNDO = "undo"  # Store.forget deletes this folder unless told the caller cleans it
ERASED = "erased.jsonl"  # ids forgets erased and no undo put back (passes running meanwhile)
ERASED_DAYS = 7  # no pass runs this long
STATE_FILES = ("sleep.json", "profile.json", "lessons.json", "preferences.json",
               "validity.json")
KEEP_RUNS = 30


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(home: Path, row: dict[str, Any]) -> None:
    home.mkdir(parents=True, exist_ok=True)
    with (home / LOG).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"at": _now(), **row}, ensure_ascii=False) + "\n")


def entries(home: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in (home / LOG, home / "preferences.log.jsonl"):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                if path.name != LOG:
                    row = {"what": "learnt rule: " + str(row.pop("do", "")), **row}
                rows.append(row)
    return sorted(rows, key=lambda r: str(r.get("at") or ""))


def _digest(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def _keep(source: Path, copy: Path) -> None:
    """A hard link: free, and it keeps the old content, since every state file is replaced
    whole (written to a temporary file, then renamed over), never edited in place."""
    try:
        os.link(source, copy)
    except OSError:
        shutil.copy2(source, copy)


def note_erased(home: Path, ids: Collection[str]) -> None:
    """A forget erased ``ids`` (messages and facts): written down before it edits the undo
    runs, so a run that ends after that takes them out of its record. Ids only, never text.
    Called holding the copies lock."""
    from neocore._time import erasure_instant, instant
    from neocore.assistant import copies

    path = home / ERASED
    cutoff = instant((datetime.now(timezone.utc) - timedelta(days=ERASED_DAYS)).isoformat())
    kept = [line for line in _erased_lines(path)
            if (stamp := erasure_instant(line.get("at"))) is None or stamp >= cutoff]
    kept.append({"at": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"),
                 "ids": sorted(set(ids))})
    temporary = path.with_name(f"{ERASED}.{os.getpid()}.tmp")
    temporary.write_text("".join(json.dumps(line) + "\n" for line in kept), encoding="utf-8")
    copies.replace(temporary, path)


def _erased_lines(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


def erased(home: Path, since: str = "") -> set[str]:
    """Every id a forget erased since ``since`` (a run id's start: ``%Y%m%dT%H%M%S%f``)."""
    from neocore._time import erasure_instant

    boundary = erasure_instant(since)
    return {str(i) for line in _erased_lines(home / ERASED)
            if boundary is None or (stamp := erasure_instant(line.get("at"))) is None
            or stamp >= boundary for i in line.get("ids") or []}


def _unerase(memory: Any, facts_back: list[dict[str, Any]]) -> None:
    """An undo put ``facts_back`` back: those now in the memory leave ``erased.jsonl``. A forget
    writes there the same claim formed from messages that stay, and keeps it in an undo run of
    its own; once that run is undone the fact is live again, like any other, so a pass that
    withdraws it later keeps it for its undo (``_settle``), with its verdicts and dates
    (``_gone_for_good``). A forgotten fact never comes back (its messages are gone), so it
    stays. Called holding the copies lock, as ``note_erased`` is."""
    from neocore.assistant import copies

    path = memory.home / ERASED
    lines = _erased_lines(path)
    named = {str(f.get("fact_id")) for f in facts_back if isinstance(f, dict)}
    named &= {str(i) for line in lines for i in line.get("ids") or []}
    if not named:
        return
    back = {str(r["fact_id"]) for r in memory.store.rows(
        "SELECT fact_id FROM recall_facts WHERE fact_id IN (SELECT value FROM json_each(?))",
        (json.dumps(sorted(named)),))}
    if not back:
        return
    kept = [{**line, "ids": [i for i in line.get("ids") or [] if str(i) not in back]}
            for line in lines]
    temporary = path.with_name(f"{ERASED}.{os.getpid()}.tmp")
    temporary.write_text("".join(json.dumps(line) + "\n" for line in kept if line["ids"]),
                         encoding="utf-8")
    copies.replace(temporary, path)


def _settle(memory: Any, run_id: str, private: dict[str, Any]) -> dict[str, Any]:
    """What a run ending now may record for its undo: nothing a forget erased while it ran
    (``erased``), and no message memory no longer holds (forgotten or moved), nor a fact
    resting on one. Read fresh when the run ends."""
    gone = erased(memory.home, since=run_id.split("-")[0])
    named = {str(e) for key in ("withdrawn", "withdraw_on_undo") for e in private.get(key) or []}
    named |= {str(e) for fact in private.get("facts_back") or [] if isinstance(fact, dict)
              for e in fact.get("sources") or []}
    held = {str(r["evidence_id"]) for r in memory.store.rows(
        "SELECT evidence_id FROM evidence WHERE evidence_id IN (SELECT value FROM json_each(?))",
        (json.dumps(sorted(named)),))} if named else set()
    gone |= named - held

    def keep(fact: Any) -> bool:
        return isinstance(fact, dict) and str(fact.get("fact_id")) not in gone and not (
            {str(e) for e in fact.get("sources") or []} & gone)

    return {"withdrawn": [e for e in private.get("withdrawn") or [] if e not in gone],
            "facts_back": [f for f in private.get("facts_back") or [] if keep(f)],
            "withdraw_on_undo": [e for e in private.get("withdraw_on_undo") or []
                                 if e not in gone]}


def _facts_since(store: Any, since: str) -> list[str]:
    return [str(r["fact_id"]) for r in store.rows(
        "SELECT fact_id FROM recall_facts WHERE "
        "neocore_instant(formed_at)>=neocore_instant(?) ORDER BY neocore_instant(formed_at)",
        (since,))]


@contextmanager
def run(memory: Any, what: str, by: str = "neocore") -> Iterator[dict[str, Any]]:
    """Record one pass over ``memory`` (a ``DevMemory``): copies of the state files first, then
    what it added and changed. Passes that change nothing leave no entry and no copies."""
    from neocore.assistant import copies

    home: Path = memory.home
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + "-" + uuid.uuid4().hex[:6]
    folder = home / UNDO / run_id
    before = {name: _digest(home / name) for name in STATE_FILES}
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in before.items():
        if digest:
            _keep(home / name, folder / name)
    started = datetime.now().astimezone().isoformat()  # the clock facts' formed_at uses
    record: dict[str, Any] = {}
    try:
        yield record
    finally:
        # Keys starting "_" go to the undo copy only, never the log (they may hold fact text):
        # "_withdrawn" messages this run withdrew, "_facts_back" the facts that purged,
        # "_withdraw_on_undo" messages this run stored that an undo withdraws again.
        private = {key[1:]: record.pop(key) for key in list(record) if key.startswith("_")}
        ending = (memory, folder, run_id, before, started, private)
        try:
            with copies.held(home):  # a forget's pass over the undo runs holds it too
                _end(*ending, what=what, by=by, record=record)
        except TimeoutError:  # the forget holding it edits this run's copies itself
            _end(*ending, what=what, by=by, record=record)


def _end(memory: Any, folder: Path, run_id: str, before: dict[str, str], started: str,
         private: dict[str, Any], *, what: str, by: str, record: dict[str, Any]) -> None:
    home: Path = memory.home
    private = _settle(memory, run_id, private)
    withdrawn = private["withdrawn"]
    facts = _facts_since(memory.store, started)
    changed = [name for name in STATE_FILES if _digest(home / name) != before[name]]
    if not facts and not changed and not withdrawn:
        shutil.rmtree(folder, ignore_errors=True)
        return
    (folder / "run.json").write_text(json.dumps(
        {"run": run_id, "facts": facts, "files": changed,
         "absent": [n for n in changed if not before[n]], "withdrawn": withdrawn,
         "facts_back": private["facts_back"],
         "withdraw_on_undo": private["withdraw_on_undo"]}), encoding="utf-8")
    extra = {"messages_withdrawn": len(withdrawn)} if withdrawn else {}
    log(home, {"what": what, "run": run_id, "by": by, "facts_added": len(facts),
               "files_changed": changed, **extra, **record})
    _prune(home)


def keep_facts(home: Path, facts_back: list[dict[str, Any]]) -> str:
    """An undo for facts deleted outside a run: forget's cascade to the same claim formed from
    messages that stay. ``undo`` puts them back; nothing else. Returns the run id, or ""."""
    if not facts_back:
        return ""
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + "-" + uuid.uuid4().hex[:6]
    folder = home / UNDO / run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(json.dumps(
        {"run": run_id, "facts": [], "files": [], "absent": [], "withdrawn": [],
         "facts_back": facts_back, "withdraw_on_undo": []}), encoding="utf-8")
    _prune(home)
    return run_id


def forget_in_undo(home: Path, gone: Collection[str], quotes: Callable[[str], bool],
                   edits: dict[str, Callable[[Any, set[str]], bool]],
                   skip: Collection[str] = ()) -> list[str]:
    """After a forget, take out of every undo run what would bring the forgotten text back,
    and nothing else. ``gone``: the forgotten message and fact ids; ``quotes(text)``: a text
    quotes what was forgotten; ``edits``: for a state file's copy, a function that takes out of
    its data what rests on ``gone`` or quotes it, and says whether it changed anything. Facts
    an undo would put back go when they are forgotten, cite a forgotten message or quote one
    (and what rests on them goes too); a forgotten message is never restored or withdrawn
    again. A run left with nothing to undo goes. A run still going (no ``run.json`` yet) has
    its copies edited and is never removed: it takes the erased ids out of its own record when
    it ends (``_settle``). ``skip``: runs left as they are (the forget's own undo of the same
    claim). Returns the runs changed."""
    folder = home / UNDO
    records = {}
    going = []
    for path in sorted(folder.iterdir()) if folder.is_dir() else []:
        if not path.is_dir() or path.name in skip:
            continue
        try:
            records[path] = json.loads((path / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            going.append(path)
    for path in going:
        for name, edit in edits.items():
            _edit_copy(path / name, edit, set(gone))
    gone = set(gone)
    gone |= {str(fact.get("fact_id")) for record in records.values()
             for fact in record.get("facts_back") or [] if _brings_back(fact, gone, quotes)}
    changed = []
    for path, record in records.items():
        before = json.dumps(record, sort_keys=True)
        record["facts_back"] = [fact for fact in record.get("facts_back") or []
                                if not _brings_back(fact, gone, quotes)]
        for key in ("withdrawn", "withdraw_on_undo"):
            record[key] = [e for e in record.get(key) or [] if e not in gone]
        # Every copy kept: also those of files the run left alone (links, but still on disk).
        edited = [name for name, edit in edits.items() if _edit_copy(path / name, edit, gone)]
        if json.dumps(record, sort_keys=True) == before and not edited:
            continue
        changed.append(str(record.get("run") or path.name))
        if any(record.get(k) for k in ("facts", "files", "withdrawn", "facts_back",
                                       "withdraw_on_undo")):
            (path / "run.json").write_text(json.dumps(record), encoding="utf-8")
        else:
            shutil.rmtree(path, ignore_errors=True)
    return changed


def _brings_back(fact: Any, gone: set[str], quotes: Callable[[str], bool]) -> bool:
    if not isinstance(fact, dict):
        return False
    cited = {str(s) for s in fact.get("sources") or []}
    return str(fact.get("fact_id")) in gone or bool(cited & gone) or quotes(
        str(fact.get("text") or ""))


def _edit_copy(copy: Path, edit: Callable[[Any, set[str]], bool], gone: set[str]) -> bool:
    """Edit one kept copy. It is written anew, never in place: it may be a hard link to the
    live file or to another run's copy."""
    try:
        data = json.loads(copy.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not edit(data, gone):
        return False
    from neocore.assistant import copies

    temporary = copy.with_name(copy.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
    copies.replace(temporary, copy)  # a reader may have it open for a moment (Windows)
    return True


def _prune(home: Path) -> None:
    runs = sorted(p for p in (home / UNDO).iterdir() if p.is_dir()) if (home / UNDO).is_dir() \
        else []
    for old in runs[:-KEEP_RUNS]:
        shutil.rmtree(old, ignore_errors=True)


def runs(home: Path) -> list[dict[str, Any]]:
    """Runs that can still be undone, newest first."""
    out = []
    folder = home / UNDO
    for path in sorted(folder.iterdir(), reverse=True) if folder.is_dir() else []:
        try:
            out.append(json.loads((path / "run.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


def undo(memory: Any, run_id: str) -> dict[str, Any]:
    """Take ``run_id`` back. Raises ``KeyError`` (no such run), ``ValueError`` (a later run
    changed the same files; undo that first) or ``TimeoutError`` (a forget is running)."""
    from neocore.assistant import copies, inspector

    home: Path = memory.home
    # A forget's owner lock, held to the end: a forget never runs between an undo's steps (it
    # would take out of the live files and the undo copies what the undo then puts back).
    with copies.owner(home):
        # A forget that stopped part way finishes first: an undo never restores what it
        # withdrew. This thread holds the owner lock already, so it goes straight in.
        inspector.finish_forget(memory)
        return _undo(memory, run_id)


def _undo(memory: Any, run_id: str) -> dict[str, Any]:
    home: Path = memory.home
    pending = runs(home)
    target = next((r for r in pending if r["run"] == run_id), None)
    if target is None:
        raise KeyError(run_id)
    later = [r["run"] for r in pending if r["run"] > run_id
             and set(r["files"]) & set(target["files"])]
    if later:
        raise ValueError("undo these later runs first: " + ", ".join(later))
    folder = home / UNDO / run_id
    deleted = memory.recall_engine.delete_facts(target["facts"])
    if target.get("withdraw_on_undo"):
        from neocore.assistant import inspector

        inspector.withdraw_messages(memory, target["withdraw_on_undo"], why="undo " + run_id)
    withdrawn = target.get("withdrawn") or []
    for evidence_id in withdrawn:
        memory.store.restore(evidence_id, reason="undo " + run_id, by="user")
    back = memory.recall_engine.put_facts(target.get("facts_back") or [])
    if withdrawn or target.get("withdraw_on_undo"):
        memory.recall_engine.refresh()
        # Its facts are back already: no background pass forms them again.
        cited = {s for fact in target.get("facts_back") or [] for s in fact["sources"]}
        memory.recall_engine._mark_formed([e for e in withdrawn if e in cited], "formed")
    _restore_files(memory, folder, target)
    shutil.rmtree(folder, ignore_errors=True)
    result = {"what": "undo", "run": run_id, "facts_deleted": deleted,
              "files_restored": target["files"]}
    if withdrawn:
        result.update(messages_restored=len(withdrawn))
    if withdrawn or back:
        result.update(facts_restored=back)
    log(home, result)
    return result


def _restore_files(memory: Any, folder: Path, target: dict[str, Any]) -> None:
    """Put the run's state files back from its copies, holding the copies lock every writer of
    them holds (store.py, "Late writers"): each copy is read there, so what a forget's pass took
    out of it stays out, and what must not come back is taken out (``_drop_stale``). The facts
    the undo put back leave ``erased.jsonl`` first (``_unerase``)."""
    from neocore.assistant import copies

    home: Path = memory.home
    with copies.held(home):
        _unerase(memory, target.get("facts_back") or [])
        for name in target["files"]:
            if name in target.get("absent", []):
                (home / name).unlink(missing_ok=True)
            elif (folder / name).exists():
                data = (folder / name).read_bytes()
                try:
                    state = json.loads(data)
                except ValueError:
                    state = None
                if isinstance(state, dict) and _drop_stale(memory, name, state,
                                                           str(target["run"])):
                    data = json.dumps(state, indent=1).encode("utf-8")
                # Replaced whole, like every writer does: a later run's link keeps its own copy.
                temporary = home / (name + ".undo-tmp")
                try:
                    temporary.write_bytes(data)
                    copies.replace(temporary, home / name)
                finally:
                    temporary.unlink(missing_ok=True)


def _drop_stale(memory: Any, name: str, state: dict[str, Any], run_id: str) -> bool:
    """Take out of a state file's data, read from ``run_id``'s undo copy, what must not come
    back. A briefing (``profile.json``) is text made from messages: one resting on a fact or
    message no longer live goes (the next sync writes it again). Sleep's verdicts and a fact's
    dates (``sleep.json``, ``validity.json``) hold ids only, and a date is the user's own: they
    go only with a fact gone for good (``_gone_for_good``), never with one merely withdrawn (by
    a correction, whose undo puts the fact back). Says whether it changed anything."""
    from neocore.store import live_facts

    if name == "profile.json":
        inputs = {key: [i for i in entry.get("inputs") or [] if isinstance(i, dict)]
                  for key, entry in state.items() if isinstance(entry, dict)}
        facts = {str(i.get("fact_id")) for each in inputs.values() for i in each}
        sources = {str(s) for each in inputs.values() for i in each
                   for s in i.get("sources") or []}
        live = live_facts(memory.store.rows, facts)
        dead = memory.store.not_live(sources) if sources else set()
        drop = [key for key, each in inputs.items() if any(
            str(i.get("fact_id")) not in live or dead & {str(s) for s in i.get("sources") or []}
            for i in each)]
        entries: Any = state
    elif name in ("sleep.json", "validity.json"):
        entries = state.get("facts")
        if not isinstance(entries, dict):
            return False
        # A verdict names its fact and maybe the one replacing it; a date names its fact.
        named = {key: {key} | ({str(v[1])} if name == "sleep.json" and isinstance(v, list)
                               and len(v) > 1 and v[1] else set())
                 for key, v in entries.items()}
        gone = _gone_for_good(memory, {f for each in named.values() for f in each}, run_id)
        drop = [key for key, each in named.items() if each & gone]
    else:
        return False
    for key in drop:
        entries.pop(key)
    return bool(drop)


def _gone_for_good(memory: Any, ids: Collection[str], run_id: str) -> set[str]:
    """Of these fact ids, those no undo can bring back. Read while the undo holds the forget
    owner lock (no forget runs meanwhile) and the copies lock: facts not in the memory that no
    undo run other than ``run_id`` (the one being undone, whose folder goes) keeps in its
    ``facts_back``. A fact a correction withdrew is in that correction's ``facts_back``, so it
    is not gone; nor is the same claim a forget erased but kept in an undo run of its own, nor,
    once that run is undone, the fact it put back (``_unerase``), whatever withdraws it later.
    While a pass is still going (a folder with no ``run.json`` yet: a correction in another
    process) what it withdrew is not written down yet: then, of the facts no run keeps, only
    what a forget erased is gone (the pass takes that out of its record when it ends,
    ``_settle``, and cannot have withdrawn one erased before it started)."""
    wanted = sorted({str(i) for i in ids if i})
    if not wanted:
        return set()
    home: Path = memory.home
    held = {str(r["fact_id"]) for r in memory.store.rows(
        "SELECT fact_id FROM recall_facts WHERE fact_id IN (SELECT value FROM json_each(?))",
        (json.dumps(wanted),))}
    missing = set(wanted) - held
    if not missing:
        return set()
    kept: set[str] = set()
    going = False
    folder = home / UNDO
    for path in folder.iterdir() if folder.is_dir() else []:
        if not path.is_dir() or path.name == run_id:
            continue
        try:
            record = json.loads((path / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            going = True  # every other run is still read: any of them may keep the fact
            continue
        kept |= {str(fact.get("fact_id")) for fact in record.get("facts_back") or []
                 if isinstance(fact, dict)}
    gone = missing - kept
    return gone & erased(home) if going else gone
