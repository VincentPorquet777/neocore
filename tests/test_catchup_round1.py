"""Uncapped catch-up, parallel writer safety, clean answers and authenticated historical cards."""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

import pytest

from neocore.assistant import card_queue, cards, catchup, memory, thread_writer, threads
from neocore.shared import client
from tests.test_first_install_catchup import _transcript
from tests.test_threads import Asker

pytest_plugins = ["tests.test_threads", "tests.test_cards"]


def populate(dev, count=8):
    names = [f"Copper Wing {number}" for number in range(count)]
    facts = []
    for number, name in enumerate(names):
        for note in range(5):
            text = f"{name} approved milestone {note}."
            said = dev.store.capture(text, role="user", thread_id=f"codex:batch-{number}",
                                     occurred_at=f"2026-11-0{note+1}T10:00:00Z")
            facts.append((said, dev.recall_engine.add_fact(text, [said], former="test")))
    dev.config.update(chat_threads=True, facts_enabled=False, thread_hour=23)
    return names, facts


def writer(names, story=None):
    def ask(prompt, schema):
        if "story" not in schema["properties"]:
            return {"threads": [{"name": n, "aliases": [], "parents": [], "kind": "project"}
                                for n in names], "rejected": []}
        return story(prompt) if callable(story) else (story or {"story": "Ready to ship.", "about": "A project."})
    return ask


def test_default_six_writers_really_overlap_and_all_results_are_saved(world):
    dev, _ = world
    names, _ = populate(dev)
    lock, barrier = threading.Lock(), threading.Barrier(6)
    active = maximum = begun = 0

    def story(prompt):
        nonlocal active, maximum, begun
        with lock:
            active += 1
            begun += 1
            number = begun
            maximum = max(maximum, active)
        try:
            if number <= 6:
                barrier.wait(timeout=5)
            return {"story": "Ready to ship.", "about": "A project."}
        finally:
            with lock:
                active -= 1

    result = threads.background(dev, writer(names, story), {"internal"})
    assert thread_writer.concurrency({}) == maximum == 6
    assert result["passes"][0]["stories"] == 8
    assert sum(bool(t.story) for t in threads.load(dev.store.rows, {"internal"})) == 8
    assert threads._state(dev.store.rows, "internal")["catchup_complete"]


def test_one_worker_is_serial_and_restarts_do_not_repeat_successful_stories(world):
    dev, _ = world
    names, _ = populate(dev, 3)
    dev.config["thread_workers"] = 1
    calls = []
    coordinator = threading.get_ident()

    def story(prompt):
        calls.append(threading.get_ident())
        return {"story": "Done.", "about": "A project."}

    def checkpoint(*args, **kwargs):
        assert threading.get_ident() == coordinator
        return real_commit(*args, **kwargs)

    real_commit = threads._commit
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(threads, "_commit", checkpoint)
        threads.background(dev, writer(names, story), {"internal"}, now=datetime(2026, 11, 6, 9))
    assert len(set(calls)) == 1 and len(calls) == 3
    threads.background(dev, writer(names, story), {"internal"}, now=datetime(2026, 11, 6, 10))
    assert len(calls) == 3


def test_parallel_nightly_writers_share_the_original_hard_caps(world):
    dev, _ = world
    names, _ = populate(dev)
    calls = []

    def story(prompt):
        calls.append(prompt)
        return {"story": "Done.", "about": "A project."}

    result = threads.nightly(dev, writer(names, story), {"internal"}, now=datetime(2026, 11, 6, 23))
    assert len(calls) == result["passes"][0]["stories"] == 6
    assert result["passes"][0]["calls"] == 7  # one map plus six stories
    budget = threads.Budget.night(dev.store, dev.config, "2026-11-06")
    assert budget.remaining()["story_calls"] == 0
    threads.form(dev.store, "internal", writer(names, story), budget=budget, force=True)
    assert len(calls) == 6


def test_material_arriving_during_a_story_is_caught_up_before_finishing(world):
    dev, _ = world
    names, _ = populate(dev, 1)
    calls = []

    def story(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            text = "Copper Wing 0 approved the late migration."
            said = dev.store.capture(text, role="user", thread_id="codex:late",
                                     occurred_at="2026-11-06T10:00:00Z")
            dev.recall_engine.add_fact(text, [said], former="test")
        return {"story": "Done.", "about": "A project."}

    threads.background(dev, writer(names, story), {"internal"})
    assert len(calls) == 2 and "late migration" in calls[1]
    assert threads._state(dev.store.rows, "internal")["catchup_complete"]


def test_more_than_twenty_map_batches_complete_without_a_call_or_token_cap(world, monkeypatch):
    dev, _ = world
    dev.config.update(chat_threads=True, facts_enabled=False)
    fact = dev.store.rows("SELECT fact_id FROM recall_facts LIMIT 1")[0][0]
    monkeypatch.setattr(threads, "CANDIDATES_FIRST", 1)
    monkeypatch.setattr(threads, "CANDIDATES_LATER", 1)
    monkeypatch.setattr(threads, "ASKED_KEPT", 2)
    pool = [threads.Candidate(f"Copper {i}", 5, 2, "sample", fact) for i in range(22)]
    monkeypatch.setattr(threads, "candidates", lambda *args, **kwargs: pool)
    calls = []

    def ask(prompt, schema):
        calls.append(prompt)
        return {"threads": [], "rejected": []}

    result = threads.background(dev, ask, {"internal"})
    assert len(calls) == 22 and len(result["passes"]) == 23
    assert threads._state(dev.store.rows, "internal")["catchup_complete"]


def test_failed_thread_does_not_block_healthy_parallel_writers_or_retry_forever(world):
    dev, _ = world
    names, _ = populate(dev)
    failed = []

    def story(prompt):
        if "Subject: Copper Wing 0\n" in prompt:
            failed.append(prompt)
            return {"wrong": "bad answer"}
        return {"story": "Done.", "about": "A project."}

    result = threads.background(dev, writer(names, story), {"internal"}, now=datetime(2026, 11, 6, 9))
    assert len(failed) == 3 and result["passes"][0]["stories"] == 7
    assert "finished with skips" in result["catchup"] and "1 skipped inputs" in result["catchup"]
    threads.background(dev, writer(names, story), {"internal"}, now=datetime(2026, 11, 6, 10))
    assert len(failed) == 3


@pytest.mark.parametrize("nightly", [False, True])
def test_transient_story_failures_wait_and_retry_for_all_writers(world, monkeypatch, nightly):
    dev, _ = world
    names, _ = populate(dev, 1)
    monkeypatch.setattr(thread_writer, "BACKOFF", (0, 0))
    calls = []

    def story(prompt):
        calls.append(prompt)
        if len(calls) < 3:
            raise RuntimeError("429 rate limit; try again")
        return {"story": "Done.", "about": "A project."}

    if nightly:
        result = threads.nightly(dev, writer(names, story), {"internal"}, now=datetime(2026, 11, 6, 23))
    else:
        result = threads.background(dev, writer(names, story), {"internal"})
    assert len(calls) == 3 and result["passes"][0]["stories"] == 1
    assert result["passes"][0]["calls"] == 4  # map plus three physical story attempts


def test_withdrawal_during_rate_limit_wait_prevents_retry_and_save(world, monkeypatch):
    dev, _ = world
    names, facts = populate(dev, 1)
    monkeypatch.setattr(thread_writer, "BACKOFF", (0, 0))
    calls = []

    def story(prompt):
        calls.append(prompt)
        dev.store.revoke(facts[0][0], reason="test")
        raise RuntimeError("rate limit")

    result = threads.form(dev.store, "internal", writer(names, story),
                          budget=threads.Budget.catchup(dev.store, dev.config), force=True)
    assert len(calls) == 1 and not result["complete"]
    assert not any(t.story for t in threads.load(dev.store.rows, {"internal"}))


def test_parallel_forget_cannot_resurrect_a_completed_inflight_story(world):
    dev, _ = world
    names, facts = populate(dev, 2)
    barrier = threading.Barrier(2)

    def story(prompt):
        barrier.wait(timeout=5)
        if "Subject: Copper Wing 0\n" in prompt:
            dev.store.forget(facts[0][0], reason="test")
        return {"story": "This old material must not return.", "about": "A project."}

    threads.form(dev.store, "internal", writer(names, story),
                 budget=threads.Budget.catchup(dev.store, dev.config), force=True)
    assert not any(t.story for t in threads.load(dev.store.rows, {"internal"}))


def test_checkpoints_cannot_erase_worker_provenance_for_an_old_story(world, monkeypatch):
    dev, _ = world
    threads.form(dev.store, "internal", Asker())
    evidence = dev.store.capture("A detail from another chat.", role="user", thread_id="codex:old")
    fact = dev.recall_engine.add_fact("A detail from another chat.", [evidence], former="test")
    with dev.store.connection() as db:
        db.execute("UPDATE threads SET story='Old private detail.',story_sources_json=? "
                   "WHERE name='Blue Harbour'", (json.dumps([fact]),))
    captured = []
    commit, parallel = threads._commit, thread_writer.parallel

    def checkpoint(*args, **kwargs):
        captured[:] = args[2]  # the coordinator's mutable rows
        return commit(*args, **kwargs)

    def race(jobs, *args):
        dev.store.revoke(evidence, reason="test")
        for row in captured:
            row.story_sources.clear()  # as another result's checkpoint can do
        return parallel(jobs, *args)

    monkeypatch.setattr(threads, "_commit", checkpoint)
    monkeypatch.setattr(thread_writer, "parallel", race)
    ask = Asker()
    threads.form(dev.store, "internal", ask,
                 budget=threads.Budget.catchup(dev.store, {}), force=True)
    assert not any("Old private detail." in prompt for prompt in ask.prompts)


@pytest.mark.parametrize("depth", [1, 2, 5])
@pytest.mark.parametrize("backend", ["claude", "codex", "hermes", "openai"])
def test_double_encoded_story_is_clean_for_every_writer(world, depth, backend):
    dev, _ = world
    answer = {"story": "The current next step is to ship."}
    for _ in range(depth):
        answer = {"story": json.dumps(answer)}  # exact live failure shape, including absent about
    ask = Asker()

    def wrapped(prompt, schema):
        return answer if "story" in schema["properties"] else ask(prompt, schema)

    threads.form(dev.store, "internal", wrapped, config={"llm": backend})
    [saved] = [t for t in threads.load(dev.store.rows, {"internal"}) if t.story]
    assert saved.story == "The current next step is to ship."


def test_structured_output_wrapper_and_nested_story_objects_are_unwrapped():
    exact = {"story": '{"story": "A clean story."}'}
    assert thread_writer.normalize({"structured_output": exact, "usage": {}}) == {
        "story": "A clean story.", "about": ""}


def test_rate_limit_wait_honors_provider_guidance_but_is_bounded():
    import http.client
    import urllib.error

    error = RuntimeError("429: retry after 10 seconds")
    assert thread_writer.transient(error) and thread_writer.retry_delay(error, 0) == 10
    error.retry_after = 600
    assert thread_writer.retry_delay(error, 0) == 60
    for error in (RuntimeError("API Error: Connection error."),
                  RuntimeError("HTTP 500"),
                  urllib.error.URLError(ConnectionRefusedError("refused")),
                  http.client.IncompleteRead(b"partial")):
        assert thread_writer.transient(error)
        assert thread_writer.retry_delay(error, 0) == thread_writer.BACKOFF[0]


@pytest.mark.parametrize("second", ["Keep it short. Ship it.", "A complete sentence. " + "x" * 7000])
def test_long_story_is_shortened_once_then_only_cut_at_a_sentence_end(world, second):
    dev, _ = world
    names, _ = populate(dev, 1)
    prompts = []

    def story(prompt):
        prompts.append(prompt)
        return {"story": "Initial sentence. " + "a" * 7000 if len(prompts) == 1 else second,
                "about": "A project."}

    threads.background(dev, writer(names, story), {"internal"})
    [saved] = [t for t in threads.load(dev.store.rows, {"internal"}) if t.story]
    assert len(prompts) == 2 and "Shorten this story" in prompts[1]
    assert len(saved.story) <= 6000 and saved.story.endswith(".")
    assert saved.story == (second if len(second) <= 6000 else "A complete sentence.")


def test_no_sentence_fits_is_reported_instead_of_saving_a_character_fragment(world):
    dev, _ = world
    names, _ = populate(dev, 1)
    calls = []

    def story(prompt):
        calls.append(prompt)
        return {"story": "x" * 7000, "about": "A project."}

    result = threads.background(dev, writer(names, story), {"internal"})
    assert len(calls) == 2 and "finished with skips" in result["catchup"]
    assert not any(t.story for t in threads.load(dev.store.rows, {"internal"}))
    attempts = threads._state(dev.store.rows, "internal")["catchup_attempts"]
    skipped = [value for value in attempts.values() if value.get("skipped")]
    assert skipped == [{"failures": 0, "skipped": True, "error": "NoSentence", "pending": False}]


def connection(home: Path, rig, *, upload=True, scope="work"):
    home.mkdir(parents=True, exist_ok=True)
    key = home / "test-key"
    key.write_text(rig.key("device", scope), encoding="utf-8")
    remote = client.Remote(f"http://127.0.0.1:{rig.port}", str(key), upload=upload)
    (home / client.REMOTE).write_text(json.dumps(remote.__dict__), encoding="utf-8")
    return remote


def summary_file(tmp_path, host="claude-code"):
    header = {"sessionId": "old-chat"} if host == "claude-code" else {
        "type": "session_meta", "payload": {"id": "old-chat", "source": "cli"}}
    entry = {"timestamp": "2026-11-01T12:00:00Z", "isCompactSummary": True,
             "message": {"content": "Goal: restore the old garden plan."}} if host == "claude-code" else {
        "type": "compacted", "timestamp": "2026-11-01T12:00:00Z",
        "payload": {"message": "Goal: restore the old garden plan."}}
    return _transcript(tmp_path, host, [header, entry])


@pytest.mark.parametrize("host", ["claude-code", "codex"])
def test_connected_backfill_checks_then_uploads_under_server_scope(world, rig, tmp_path, monkeypatch, host):
    dev, _ = world
    remote = connection(dev.home, rig)
    root, _ = summary_file(tmp_path, host)
    monkeypatch.setattr(memory, "transcript_sources", lambda: [(host, root, None)])
    requests = []
    actual = rig.service.card

    def record(key, body):
        requests.append(body.copy())
        return actual(key, body)

    monkeypatch.setattr(rig.service, "card", record)
    result = catchup.connected(dev.home, remote)
    assert result["cards"] == 1 and not result["pending"]
    assert requests[0]["check"] and requests[0]["historical"]
    assert next(b for b in requests if not b.get("check"))["historical"]
    [card] = cards.readable(rig.service.writer.store.rows, {"work"})
    assert card.chat_key == f"{host}:old-chat" and "old garden plan" in card.text
    assert cards.readable(rig.service.writer.store.rows, {"internal"}) == []
    assert catchup.connected(dev.home, remote)["bytes"] == 0


@pytest.mark.parametrize("entry", ["upload", "sync"])
def test_connected_hook_entry_points_actually_run_backfill(world, rig, tmp_path, monkeypatch, entry):
    dev, _ = world
    connection(dev.home, rig)
    root, _ = summary_file(tmp_path)
    monkeypatch.setattr(memory, "HOME", dev.home)
    monkeypatch.setattr(memory, "transcript_sources", lambda: [("claude-code", root, None)])
    monkeypatch.setattr(client, "upload_new", lambda *args, **kwargs: {"captured": 0})
    monkeypatch.setattr(memory, "_maybe_update", lambda *args, **kwargs: {})
    result = memory._upload() if entry == "upload" else memory._sync(dev.home)
    assert result["card_catchup"]["cards"] == 1
    assert len(cards.readable(rig.service.writer.store.rows, {"work"})) == 1


@pytest.mark.parametrize("boundary", ["withdrawn", "foreign", "forgotten", "forgotten_foreign", "audience"])
def test_connected_backfill_obeys_server_privacy_before_upload(world, rig, tmp_path, monkeypatch, boundary):
    dev, _ = world
    remote = connection(dev.home, rig)
    store = rig.service.writer.store
    said = store.capture("Old private material.", role="user", thread_id="claude-code:old-chat",
                         scope="foreign" if boundary in ("foreign", "forgotten_foreign") else "work")
    if boundary == "withdrawn":
        store.revoke(said, reason="test")
    elif boundary.startswith("forgotten"):
        store.forget(said, reason="test")
    elif boundary == "audience":
        cards.permission(store, "claude-code:old-chat", allow=False)
    root, _ = summary_file(tmp_path)
    monkeypatch.setattr(memory, "transcript_sources", lambda: [("claude-code", root, None)])
    requests = []
    actual = rig.service.card

    def record(key, body):
        requests.append(body.copy())
        return actual(key, body)

    monkeypatch.setattr(rig.service, "card", record)
    result = catchup.connected(dev.home, remote)
    assert result["cards"] == 0 and not result["pending"]
    assert not store.rows("SELECT 1 FROM chat_cards")
    assert requests and all(b.get("check") and "text" not in b for b in requests)


def test_disconnected_check_leaves_checkpoint_pending_and_later_resumes(world, rig, tmp_path, monkeypatch):
    dev, _ = world
    remote = connection(dev.home, rig)
    root, path = summary_file(tmp_path)
    monkeypatch.setattr(memory, "transcript_sources", lambda: [("claude-code", root, None)])
    original = client.card_status
    monkeypatch.setattr(client, "card_status", lambda *args, **kwargs: ("unchecked", ""))
    result = catchup.connected(dev.home, remote)
    assert result["pending"] and result["waiting"] == "unchecked"
    state = json.loads((dev.home / "card-catchup.json").read_text())
    assert state[str(path)]["offset"] < path.stat().st_size
    monkeypatch.setattr(client, "card_status", original)
    assert catchup.connected(dev.home, remote)["cards"] == 1


def test_tools_only_connection_never_scans_or_uploads_cards(world, rig):
    dev, _ = world
    remote = connection(dev.home, rig, upload=False)
    assert catchup.connected(dev.home, remote) == {"skipped": "tools-only"}


def test_old_server_cannot_authorize_historical_card_upload(monkeypatch, tmp_path):
    monkeypatch.setattr(client, "_post", lambda *args, **kwargs: {"status": "ok", "previous": ""})
    assert client.card_status(None, tmp_path, host="codex", session_id="old-chat",
                              historical=True) == ("unchecked", "")


def test_connection_changed_after_check_cannot_send_to_new_audience(world, rig, tmp_path, monkeypatch):
    dev, _ = world
    remote = connection(dev.home, rig)
    root, _ = summary_file(tmp_path)
    monkeypatch.setattr(memory, "transcript_sources", lambda: [("claude-code", root, None)])
    original = cards.chat_status

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        with card_queue.locked(dev.home):
            connection(dev.home, rig, scope="internal")
            card_queue.refresh(dev.home)
        return result

    monkeypatch.setattr(cards, "chat_status", changed)
    catchup.connected(dev.home, remote)
    assert not rig.service.writer.store.rows("SELECT 1 FROM chat_cards")
    monkeypatch.setattr(cards, "chat_status", original)
    assert catchup.connected(dev.home, client.load(dev.home))["cards"] == 1
    assert len(cards.readable(rig.service.writer.store.rows, {"internal"})) == 1
