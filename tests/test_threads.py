"""Threads (opt-in): one subject across chats, within the night's shared caps, with no model call
on a night when nothing is new and a wait after a failure; a thread shows only while one of its
sources is readable, its story only while all are, and a forget deletes every thread that drew
on the forgotten item whole. The model is a fake asker: no real model call."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from neocore.assistant import threads
from neocore.assistant.memory import DevMemory
from neocore.assistant.threads import Thread

NOTES = [
    ("2026-11-01", "claude-code:s1", "We set up Blue Harbour invoices today with Dana Fox."),
    ("2026-11-02", "claude-code:s2", "Blue Harbour wants a new logo; Dana Fox agreed."),
    ("2026-11-03", "codex:s3", "Shipped the BlueHarbour site; Dana approved the copy."),
    ("2026-11-04", "claude-code:s1", "Blue Harbour paid the first invoice."),
    ("2026-11-05", "codex:s3", "Next: Blue Harbour newsletter. Yesterday we tested it."),
]
MAP = {"threads": [
    {"name": "Blue Harbour", "aliases": ["BlueHarbour", "Harbour"], "parents": ["Business"],
     "kind": "customer"},
    {"name": "Dana Fox", "aliases": ["Dana"], "parents": ["Blue Harbour"], "kind": "person"},
    {"name": "Dana", "aliases": [], "parents": [], "kind": "person"},
], "rejected": ["Yesterday"]}


class Asker:
    def __init__(self, fail: bool = False) -> None:
        self.prompts: list[str] = []
        self.fail = fail

    def __call__(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("model away")
        if "story" in schema["properties"]:
            return {"story": "What it is: a customer. Where it stands: invoiced and paid.",
                    "about": "A customer."}
        return MAP


@pytest.fixture
def world(tmp_path: Path) -> Iterator[tuple[DevMemory, list[str]]]:
    dev = DevMemory(tmp_path, embedder=None)
    ids = []
    for day, chat, text in NOTES:
        said = dev.store.capture(text, role="user", thread_id=chat,
                                 occurred_at=day + "T10:00:00+00:00")
        assert said
        ids.append(said)
        dev.recall_engine.add_fact(text, [said], former="test")
    yield dev, ids
    dev.store.close()


def _night(day: int, hour: int = 4) -> datetime:
    return datetime(2026, 11, day, hour).astimezone()


def _threads(dev: DevMemory) -> dict[str, Thread]:
    return {t.name: t for t in threads.load(dev.store.rows, {"internal"})}


def test_a_pass_maps_and_tells_and_a_night_with_nothing_new_costs_nothing(
    world: tuple[DevMemory, list[str]],
) -> None:
    dev, _ = world
    ask = Asker()
    first = threads.form(dev.store, "internal", ask, now=_night(6))
    assert first["calls"] == 2 and first["stories"] == 1  # one map call, one story
    assert "Yesterday" not in ask.prompts[0]  # capitalised only to start a sentence
    found = _threads(dev)
    assert set(found) == {"Blue Harbour", "Dana Fox"}
    harbour = found["Blue Harbour"]
    # "Harbour" alone would match too much (a word of its own name); "BlueHarbour" is the
    # same name squashed, matched without an alias: all 5 notes count.
    assert harbour.aliases == [] and harbour.mentions == 5
    # "Dana" merged into "Dana Fox" (one thread), but a bare first name never matches alone
    assert found["Dana Fox"].aliases == []
    assert harbour.kind == "customer" and len(harbour.chats) == 3
    shown = threads.map_text(dev.store.rows, {"internal"})
    assert shown.index("Blue Harbour") < shown.index("  - Dana Fox")  # nested under it
    opened = threads.open_text(dev.store.rows, {"internal"}, "blueharbour")
    assert "invoiced and paid" in opened and "Latest facts:" in opened

    assert threads.form(dev.store, "internal", ask, now=_night(6))["skipped"] == "ran tonight"
    idle = threads.form(dev.store, "internal", ask, now=_night(7))
    assert idle.get("idle") is True and idle["calls"] == 0 and len(ask.prompts) == 2
    forced = threads.form(dev.store, "internal", ask, now=_night(7), force=True)
    assert forced.get("idle") is True and len(ask.prompts) == 2  # `threads --run`: still none


@pytest.mark.parametrize("day", ["2026-10-01", "2026-11-05"])
def test_backdated_new_members_update_the_story(
    world: tuple[DevMemory, list[str]], day: str,
) -> None:
    dev, _ = world
    threads.form(dev.store, "internal", Asker(), now=_night(6))
    before = _threads(dev)["Blue Harbour"]
    text = "Blue Harbour approved the archive migration."
    said = dev.store.capture(text, role="user", thread_id="codex:imported",
                             occurred_at=day + "T10:00:00+00:00")
    assert said
    fact = dev.recall_engine.add_fact(text, [said], former="test")
    assert fact and fact not in before.story_sources
    ask = Asker()
    updated = threads.form(dev.store, "internal", ask, now=_night(7))
    assert updated["calls"] == 1 and updated["stories"] == 1
    assert text in ask.prompts[0]
    after = _threads(dev)["Blue Harbour"]
    assert fact in after.story_sources and after.story_at == before.story_at
    assert threads.form(dev.store, "internal", ask, now=_night(8))["calls"] == 0
    assert len(ask.prompts) == 1


def test_the_night_is_claimed_before_any_call_and_unfinished_work_retries(
    world: tuple[DevMemory, list[str]],
) -> None:
    dev, _ = world
    away = Asker(fail=True)
    failed = threads.form(dev.store, "internal", away, now=_night(6))
    assert failed["errors"] == ["RuntimeError"] and len(away.prompts) == 1
    assert threads.form(dev.store, "internal", away, now=_night(6))["skipped"] == "ran tonight"
    assert len(away.prompts) == 1  # never twice in a night
    ask = Asker()
    again = threads.form(dev.store, "internal", ask, now=_night(7))
    assert again.get("idle") is None and again["calls"] == 2  # the work was left, not lost


def test_the_caps_hold_and_config_can_only_lower_them(
    world: tuple[DevMemory, list[str]],
) -> None:
    assert threads.caps({"thread_map_calls": 9, "thread_story_calls": 0,
                         "thread_tokens": 10**9}) == {"map_calls": 1, "story_calls": 0,
                                                      "tokens": 120_000}
    assert threads.caps({"thread_map_calls": True}) == threads.CAPS
    dev, _ = world
    ask = Asker()
    night = threads.form(dev.store, "internal", ask, config={"thread_story_calls": 0},
                         now=_night(6))
    assert night["calls"] == 1 and "stories" not in night
    nothing = threads.form(dev.store, "internal", ask, config={"thread_tokens": 10},
                           now=_night(7))
    assert nothing["calls"] == 0  # the story does not fit in the tokens left
    later = threads.form(dev.store, "internal", ask, now=_night(8))
    assert later["calls"] == 1 and later["stories"] == 1  # the map is not asked again
    shared = {"map_calls": 0, "story_calls": 0, "tokens": 0}
    threads.form(dev.store, "work", ask, budget=shared, now=_night(8))
    assert len(ask.prompts) == 2


def test_names_of_one_subject_merge_and_loose_aliases_go() -> None:
    def thread(name: str, kind: str = "", aliases: list[str] | None = None) -> Thread:
        return Thread("internal", threads.thread_id_for("internal", name), name,
                      aliases or [], kind=kind)

    merged = threads.merge_same([thread("Dana", "person"), thread("Dana Fox", "person"),
                                 thread("Copper Kite"), thread("CopperKite"),
                                 thread("Sam Lee", "person"), thread("Samuel Lee", "person")])
    names = {t.name: t.aliases for t in merged}
    assert names == {"Dana Fox": ["Dana"], "Copper Kite": [],  # squashed: matched as it is
                     "Samuel Lee": ["Sam Lee"]}
    assert not threads.keep_alias("Harbour", "Blue Harbour")  # a word of its own name
    assert not threads.keep_alias("Neo", "NeoCore")  # the start of a squashed name
    assert not threads.keep_alias("Project", "Atlas")  # a common word
    assert not threads.keep_alias("Atlas", "Atlas Two", claimed=2)
    assert threads.keep_alias("BlueHarbour", "Blue Harbour")
    assert threads.keep_alias("Blue Harbour Ltd", "Blue Harbour")
    match = threads.Matcher([("t1", ["Harbour"]), ("t2", ["Copper Kite"])])
    assert match.find("the harbour wall") == {}  # an ordinary word unless written as a name
    assert set(match.find("Harbour wall; CopperKite shipped")) == {"t1", "t2"}


def test_scopes_keep_their_own_maps(tmp_path: Path) -> None:
    dev = DevMemory(tmp_path, embedder=None)
    try:
        for day, chat, text in NOTES:
            said = dev.store.capture(text, role="user", thread_id=chat, scope="work",
                                     occurred_at=day + "T10:00:00+00:00")
            assert said
            dev.recall_engine.add_fact(text, [said], former="test")
        ask = Asker()
        assert threads.form(dev.store, "internal", ask, now=_night(6))["calls"] == 0
        assert threads.form(dev.store, "work", ask, now=_night(6))["calls"] == 2
        assert threads.load(dev.store.rows, {"internal"}) == []
        assert "No threads yet" in threads.map_text(dev.store.rows, {"internal"})
        assert "No thread named" in threads.open_text(dev.store.rows, {"internal"}, "Dana Fox")
        assert "Blue Harbour" in threads.map_text(dev.store.rows, {"work"})
    finally:
        dev.store.close()


def test_a_story_hides_while_a_source_is_withdrawn(world: tuple[DevMemory, list[str]]) -> None:
    dev, ids = world
    threads.form(dev.store, "internal", Asker(), now=_night(6))
    dev.store.revoke(ids[1], reason="test")
    opened = threads.open_text(dev.store.rows, {"internal"}, "Blue Harbour")
    assert "invoiced and paid" not in opened and "story is hidden" in opened
    dev.store.restore(ids[1], reason="test")
    assert "invoiced and paid" in threads.open_text(dev.store.rows, {"internal"}, "Blue Harbour")


def test_a_forget_deletes_every_thread_that_drew_on_it_whole(
    world: tuple[DevMemory, list[str]],
) -> None:
    dev, ids = world
    ask = Asker()
    threads.form(dev.store, "internal", ask, now=_night(6))
    assert "blueharbour" in threads._state(dev.store.rows, "internal")["asked"]
    dev.store.forget(ids[0], reason="test")
    assert _threads(dev) == {}  # name, summary, story and members: nothing is left of them
    assert dev.store.rows("SELECT count(*) n FROM thread_members")[0]["n"] == 0
    assert "No threads yet" in threads.map_text(dev.store.rows, {"internal"})
    assert "No thread named" in threads.open_text(dev.store.rows, {"internal"}, "Dana Fox")
    asked = threads._state(dev.store.rows, "internal")["asked"]
    assert "blueharbour" not in asked and "danafox" not in asked
    third = threads.form(dev.store, "internal", ask, now=_night(7))
    # The rest of the material is new to the map: its names are asked again (one call); 4
    # mentions left is below the story minimum, so no story call.
    assert third["calls"] == 1 and "stories" not in third
    assert set(_threads(dev)) == {"Blue Harbour", "Dana Fox"}


def test_a_forget_while_a_pass_runs_leaves_out_every_thread_it_touched(
    world: tuple[DevMemory, list[str]],
) -> None:
    dev, ids = world

    class Forgetting(Asker):
        def __call__(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
            if "story" in schema["properties"] and dev.store.rows(
                    "SELECT 1 FROM evidence WHERE evidence_id=?", (ids[0],)):
                dev.store.forget(ids[0], reason="test")  # while the pass holds its material
            return super().__call__(prompt, schema)

    receipt = threads.form(dev.store, "internal", Forgetting(), now=_night(6))
    assert receipt["left_out"] == 2 and receipt["threads"] == 0
    assert _threads(dev) == {}
    assert dev.store.rows("SELECT count(*) n FROM thread_members")[0]["n"] == 0
    asked = threads._state(dev.store.rows, "internal")["asked"]
    assert "blueharbour" not in asked and "danafox" not in asked


def test_a_forget_deletes_a_thread_whose_story_drew_on_a_fact_of_another_chat(
    world: tuple[DevMemory, list[str]],
) -> None:
    dev, ids = world
    [fact] = [str(r["fact_id"]) for r in dev.store.rows(
        "SELECT fact_id FROM recall_fact_sources WHERE evidence_id=?", (ids[2],))]
    with dev.store.connection() as db:
        db.execute("INSERT INTO threads(sensitivity,thread_id,name,chats_json,story,story_at,"
                   "story_sources_json,updated_at) VALUES('internal','thr_x','Elsewhere','[]',"
                   "'A story.','2026-11-05',?,'2026-11-06')", (json.dumps([fact]),))
    dev.store.forget(ids[2], reason="test")
    assert dev.store.rows("SELECT 1 FROM threads WHERE thread_id='thr_x'") == []


class Echo(Asker):
    """A model that repeats its material in the story, as a real one would."""

    def __call__(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        answer = super().__call__(prompt, schema)
        if "story" in schema["properties"]:
            return {"story": "Where it stands: " + prompt[prompt.index("Material"):],
                    "about": "A customer."}
        return answer


def _stories(dev: DevMemory) -> list[str]:
    return [str(r["story"]) + str(r["about"])
            for r in dev.store.rows("SELECT story,about FROM threads")]


def _facts_of(dev: DevMemory, said: str) -> list[str]:
    return [str(r["fact_id"]) for r in dev.store.rows(
        "SELECT fact_id FROM recall_fact_sources WHERE evidence_id=?", (said,))]


@pytest.mark.parametrize("how", ["forget the fact alone", "correct the fact",
                                 "withdraw its message", "undo the fact", "move its message"])
def test_every_deletion_of_a_fact_deletes_the_threads_built_on_it(
    world: tuple[DevMemory, list[str]], how: str,
) -> None:
    from neocore.assistant import inspector

    dev, ids = world
    threads.form(dev.store, "internal", Echo(), now=_night(6))
    assert any("newsletter" in s for s in _stories(dev))  # the story repeats note 5
    [fact] = _facts_of(dev, ids[4])
    if how == "forget the fact alone":  # `neocore inspect forget FACT --keep-sources`
        inspector.change(dev, "forget", fact, sources=False)
        assert dev.store.rows("SELECT 1 FROM evidence WHERE evidence_id=?", (ids[4],))
    elif how == "correct the fact":
        inspector.change(dev, "correct", fact, to="The newsletter waits for spring.")
    elif how == "withdraw its message":  # the purge of facts whose message is no longer live
        dev.store.revoke(ids[4], reason="test")
        dev.recall_engine.refresh()
    elif how == "move its message":
        replacement = dev.store.capture("Next: Blue Harbour newsletter. Yesterday we tested it.",
                                         role="user", thread_id="codex:s3", turn_id="new")
        assert replacement
        dev.store.move([ids[4]], replacement, reason="test", by="test")
        assert not dev.store.rows("SELECT 1 FROM evidence WHERE evidence_id=?", (ids[4],))
    else:
        from neocore.assistant import changes

        # Record a synthetic run that owns this fact; the real undo path must invalidate it.
        folder = dev.home / changes.UNDO / "test-run"
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps(
            {"run": "test-run", "facts": [fact], "files": [], "absent": []}), encoding="utf-8")
        assert changes.undo(dev, "test-run")["facts_deleted"] == 1
    if how != "move its message":
        assert not dev.store.rows("SELECT 1 FROM recall_facts WHERE fact_id=?", (fact,))
    assert not any("newsletter" in s for s in _stories(dev))
    left = _threads(dev)
    assert "Blue Harbour" not in left
    assert left["Dana Fox"].parents == []  # drew nothing from it; no deleted name kept
    assert "blueharbour" not in threads._state(dev.store.rows, "internal")["asked"]


def test_a_fact_forgotten_while_a_story_is_written_cannot_return_in_the_commit(
    world: tuple[DevMemory, list[str]],
) -> None:
    from neocore.assistant import inspector

    dev, ids = world
    [fact] = _facts_of(dev, ids[4])

    class Forgetting(Echo):
        def __call__(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
            if "story" in schema["properties"]:
                inspector.change(dev, "forget", fact, sources=False)
            return super().__call__(prompt, schema)

    receipt = threads.form(dev.store, "internal", Forgetting(), now=_night(6))
    assert receipt["left_out"] >= 1
    assert not any("newsletter" in s for s in _stories(dev))


def test_a_rewritten_story_keeps_the_sources_of_the_story_it_updates(
    world: tuple[DevMemory, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev, ids = world
    threads.form(dev.store, "internal", Echo(), now=_night(6))
    original = _threads(dev)["Blue Harbour"].story_sources
    # A later prompt fits only the newest fact, plus the previous story.
    said = dev.store.capture("Blue Harbour shipped the new site.", role="user",
                             thread_id="codex:new", occurred_at="2026-11-07T10:00:00+00:00")
    assert said
    dev.recall_engine.add_fact("Blue Harbour shipped the new site.", [said], former="test")
    monkeypatch.setattr(threads, "STORY_CHARS", 140)
    threads.form(dev.store, "internal", Echo(), now=_night(8))
    rewritten = _threads(dev)["Blue Harbour"]
    assert "shipped the new site" in rewritten.story
    assert set(original) <= set(rewritten.story_sources)
    [forgotten] = _facts_of(dev, ids[4])
    dev.recall_engine.delete_facts([forgotten])
    assert "Blue Harbour" not in _threads(dev)


def test_forgetting_a_message_deletes_a_thread_built_on_the_same_claim_in_another_chat(
    world: tuple[DevMemory, list[str]],
) -> None:
    from neocore.assistant import inspector

    dev, _ = world
    private = dev.store.capture("the launch moved to the fourteenth", role="user",
                                thread_id="claude-code:s7", occurred_at="2026-11-05T09:00:00+00:00")
    assert private
    own = dev.recall_engine.add_fact("the launch moved to the fourteenth", [private],
                                     former="test")
    said = dev.store.capture("Blue Harbour moved the launch to the fourteenth.", role="user",
                             thread_id="codex:s3", occurred_at="2026-11-05T11:00:00+00:00")
    assert said
    twin = dev.recall_engine.add_fact("Blue Harbour moved the launch to the fourteenth.", [said],
                                      former="test")
    (dev.home / "sleep.json").write_text(json.dumps(
        {"facts": {twin: ["duplicate", own, "now"]}}), encoding="utf-8")
    threads.form(dev.store, "internal", Echo(), now=_night(6))
    [row] = dev.store.rows("SELECT story,story_sources_json FROM threads WHERE name=?",
                           ("Blue Harbour",))
    assert "fourteenth" in row["story"] and twin in row["story_sources_json"]
    inspector.change(dev, "forget", private)  # its fact and the same claim formed elsewhere go
    assert not dev.store.rows("SELECT 1 FROM recall_facts WHERE fact_id IN (?,?)", (own, twin))
    assert not any("fourteenth" in s for s in _stories(dev))
    assert "Blue Harbour" not in _threads(dev)


KITE = [
    ("2026-11-01", "claude-code:s1", "We met Kite about the logo."),
    ("2026-11-02", "claude-code:s2", "Then Kite paid the deposit."),
    ("2026-11-03", "codex:s3", "We emailed Kite the invoice."),
    *[(f"2026-11-0{d}", f"claude-code:s{d}", f"Copper Kite shipped part {d} of the site.")
      for d in range(4, 9)],
]
KITE_MAP = {"threads": [
    {"name": "Copper Kite", "aliases": ["Kite", "Ward Nine Clinic"],
     "parents": ["Ward Nine", "Business"], "kind": "customer"},
], "rejected": []}


def test_a_thread_keeps_only_words_it_is_tracked_by_and_goes_with_a_sample_it_was_named_from(
    tmp_path: Path,
) -> None:
    """The map call shows the model one sample per name: a thread's name may come from the
    sample of a fact that is not one of its members ("Kite" alone matches nothing: a word of
    its own name). Its about comes from the story (members only); aliases and parents the
    model took from elsewhere go."""
    dev = DevMemory(tmp_path, embedder=None)
    try:
        said = []
        for day, chat, text in KITE:
            evidence = dev.store.capture(text, role="user", thread_id=chat,
                                         occurred_at=day + "T10:00:00+00:00")
            assert evidence
            said.append(evidence)
            dev.recall_engine.add_fact(text, [evidence], former="test")

        class Kite(Echo):
            def __call__(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
                answer = super().__call__(prompt, schema)
                return KITE_MAP if "threads" in schema["properties"] else answer

        threads.form(dev.store, "internal", Kite(), now=_night(9))
        kite = _threads(dev)["Copper Kite"]
        assert kite.aliases == [] and kite.parents == ["Business"]
        assert kite.about == "A customer." and "Ward Nine" not in json.dumps(
            [tuple(r) for r in dev.store.rows("SELECT * FROM threads")])
        [first] = _facts_of(dev, said[0])
        assert first not in {str(r["item_id"]) for r in dev.store.rows(
            "SELECT item_id FROM thread_members")}  # not a member: its sample named it
        assert first in kite.named_from
        dev.store.forget(said[0], reason="test")
        assert _threads(dev) == {}
    finally:
        dev.store.close()


def test_a_forget_takes_a_long_name_out_of_the_asked_list(tmp_path: Path) -> None:
    dev = DevMemory(tmp_path, embedder=None)
    try:
        said = dev.store.capture("Booked through my-big-blue-site.co.uk today.", role="user",
                                 thread_id="claude-code:s1")
        assert said
        with dev.store.connection() as db:
            db.execute("INSERT INTO thread_state(sensitivity,state_json) VALUES('internal',?)",
                       (json.dumps({"asked": ["mybigbluesitecouk", "other"]}),))
        dev.store.forget(said, reason="test")
        assert threads._state(dev.store.rows, "internal")["asked"] == ["other"]
    finally:
        dev.store.close()


def test_legacy_maps_without_name_sources_are_dropped_without_idle_model_calls(
    world: tuple[DevMemory, list[str]],
) -> None:
    from neocore.store import Store

    dev, _ = world
    threads.form(dev.store, "internal", Echo(), now=_night(6))
    with dev.store.connection() as db:
        db.execute("ALTER TABLE threads DROP COLUMN named_from_json")
    # Open the prototype file using the new schema migration, without another DevMemory.
    store = Store(dev.store.path)
    try:
        assert store.rows("SELECT * FROM threads") == []
        assert store.rows("SELECT * FROM thread_members") == []
        assert threads._state(store.rows, "internal")["asked"] == []
        ask = Echo()
        assert threads.form(store, "internal", ask, now=_night(7))["idle"]
        assert ask.prompts == []
    finally:
        store.close()


def test_a_thread_whose_every_source_is_withdrawn_is_hidden(
    world: tuple[DevMemory, list[str]],
) -> None:
    dev, ids = world
    threads.form(dev.store, "internal", Asker(), now=_night(6))
    for said in ids[1:]:
        dev.store.revoke(said, reason="test")
    # Dana Fox is named in notes 1-3; note 1 is still readable, so it shows.
    shown = threads.map_text(dev.store.rows, {"internal"})
    assert "Blue Harbour" in shown and "Dana Fox" in shown
    dev.store.revoke(ids[0], reason="test")
    assert threads.map_text(dev.store.rows, {"internal"}) == "No thread you may read now."
    assert "No thread named" in threads.open_text(dev.store.rows, {"internal"}, "Dana Fox")
    dev.store.restore(ids[2], reason="test")
    assert "Blue Harbour" not in threads.map_text(dev.store.rows, {"internal"})
    dev.store.restore(ids[0], reason="test")  # its naming sample must be readable too
    assert "Blue Harbour" in threads.map_text(dev.store.rows, {"internal"})


def test_a_failing_model_waits_and_is_not_called_every_night_on_the_same_material(
    world: tuple[DevMemory, list[str]],
) -> None:
    dev, _ = world
    away = Asker(fail=True)
    called = []
    for day in range(6, 16):
        before = len(away.prompts)
        threads.form(dev.store, "internal", away, now=_night(day))
        if len(away.prompts) > before:
            called.append(day)
    assert called == [6, 7, 9, 13]  # after 1, 2, then 4 nights; then not on the same material
    waiting = threads.form(dev.store, "internal", away, now=_night(20))
    assert waiting["idle"] and waiting["waiting"] == "for new material" and len(away.prompts) == 4
    said = dev.store.capture("Blue Harbour renewed for a year.", role="user",
                             thread_id="claude-code:s4", occurred_at="2026-11-21T10:00:00+00:00")
    assert said
    dev.recall_engine.add_fact("Blue Harbour renewed for a year.", [said], former="test")
    ask = Asker()
    fresh = threads.form(dev.store, "internal", ask, now=_night(22))
    assert fresh["calls"] == 2 and "Blue Harbour" in _threads(dev)


def test_new_material_every_night_does_not_start_a_failing_models_wait_again(
    world: tuple[DevMemory, list[str]],
) -> None:
    dev, _ = world
    away = Asker(fail=True)
    called = []
    for day in range(6, 31):
        said = dev.store.capture(f"Blue Harbour order {day} shipped.", role="user",
                                 thread_id=f"claude-code:n{day}",
                                 occurred_at=f"2026-11-{day:02d}T01:00:00+00:00")
        assert said
        dev.recall_engine.add_fact(f"Blue Harbour order {day} shipped.", [said], former="test")
        before = len(away.prompts)
        receipt = threads.form(dev.store, "internal", away, now=_night(day))
        if len(away.prompts) > before:
            called.append(day)
        else:
            assert receipt["waiting"].startswith("until")
    assert called == [6, 7, 9, 13, 20, 27]  # one failed call at most a week once it keeps failing
    assert len(away.prompts) == 6
    said = dev.store.capture("Blue Harbour paid.", role="user", thread_id="claude-code:paid",
                             occurred_at="2026-11-30T12:00:00+00:00")
    assert said
    dev.recall_engine.add_fact("Blue Harbour paid.", [said], former="test")
    ask = Asker()  # --run cannot bypass the failure deadline, even with new material.
    held = threads.form(dev.store, "internal", ask, now=_night(30, 23), force=True)
    assert held["calls"] == 0 and held["waiting"] == "until 2026-12-04"
    assert threads.form(dev.store, "internal", ask,
                        now=_night(30, 23).replace(month=12, day=4), force=True)["calls"]
    assert threads._state(dev.store.rows, "internal")["failures"] == 0


def test_the_nights_budget_is_shared_by_every_pass_that_day(
    world: tuple[DevMemory, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev, _ = world
    dev.config["chat_threads"] = True
    threads.nightly(dev, Asker(), {"internal"}, now=_night(6))
    left = threads.Budget.night(dev.store, dev.config, "2026-11-06").remaining()
    assert left["map_calls"] == 0 and left["story_calls"] == threads.CAPS["story_calls"] - 1
    assert left["tokens"] < threads.CAPS["tokens"]
    assert not threads.Budget.night(dev.store, dev.config, "2026-11-06").take("map", 10)
    assert threads.Budget.night(dev.store, dev.config, "2026-11-07").take("map", 10)
    # `neocore threads --run` spends from the same budget.
    from neocore.assistant import memory

    got: list[Any] = []
    monkeypatch.setattr(memory, "HOME", dev.home)
    monkeypatch.setattr(memory, "_ask", lambda config: Asker())
    monkeypatch.setattr(threads, "enabled", lambda config: True)
    monkeypatch.setattr(threads, "form", lambda *a, **k: got.append(k["budget"]) or {})
    memory._cards_command(argparse.Namespace(command="threads", name="", run=True, clear=False))
    assert isinstance(got[0], threads.Budget) and got[0].store is not None


def test_the_nightly_pass_is_off_by_default_and_waits_for_its_hour(
    world: tuple[DevMemory, list[str]],
) -> None:
    dev, _ = world
    ask = Asker()
    assert threads.nightly(dev, ask, {"internal"}, now=_night(6)) == {"skipped": "off"}
    dev.config["chat_threads"] = True
    dev.config["thread_hour"] = 5
    assert threads.nightly(dev, ask, {"internal"}, now=_night(6, 4))["skipped"] == (
        "waiting for the night")
    assert ask.prompts == []
    done = threads.nightly(dev, ask, {"internal"}, now=_night(6, 5))
    assert done["passes"][0]["calls"] == 2
