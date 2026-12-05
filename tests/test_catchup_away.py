"""Model outages defer catch-up; only answered bad inputs and crashes consume its guard."""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.error
from datetime import datetime, timedelta, timezone

import pytest

from neocore import llm
from neocore.assistant import thread_writer, threads
from tests.test_catchup_round1 import populate, writer

pytest_plugins = ["tests.test_threads"]
NOW = datetime(2026, 11, 6, 9, tzinfo=timezone.utc)


def fail(kind):
    if kind == "no-json":
        return llm._json_in("The service is unavailable. Please sign in.")
    if kind == "no-model":
        return llm.refuse_if_off()
    if kind == "backend-config":
        raise ValueError("unknown url type")
    if kind == "network":
        raise ConnectionError("connection refused")
    if kind == "timeout":
        raise TimeoutError("timeout")
    if kind == "rate-limit":
        raise RuntimeError("429 rate limit")
    if kind == "http":
        raise urllib.error.HTTPError("http://example.invalid", 401, "Unauthorized", {}, None)
    raise subprocess.CalledProcessError(1, ["synthetic-writer"], stderr=kind)


def assert_unskipped(dev):
    attempts = threads._state(dev.store.rows, "internal").get("catchup_attempts", {})
    assert not any(v.get("skipped") or v.get("failures", 0) >= 3 for v in attempts.values())
    return attempts


@pytest.mark.parametrize("kind,tries", [
    ("usage limit reached", 1), ("not logged in", 1), ("credit too low", 1),
    ("no-model", 1), ("no-json", 1), ("backend-config", 1), ("network", 3), ("timeout", 3),
    ("rate-limit", 3), ("http", 1),
])
def test_away_stops_without_skipping_any_input(world, monkeypatch, kind, tries):
    dev, _ = world
    names, _ = populate(dev)
    dev.config["thread_workers"] = 1
    waits = []
    monkeypatch.setattr(thread_writer, "retry_delay", lambda error, attempt: waits.append(attempt) or 0)
    monkeypatch.setattr(threads, "_now", lambda: NOW.isoformat(timespec="microseconds"))
    calls = []

    def story(prompt):
        calls.append(prompt)
        return fail(kind)

    result = threads.background(dev, writer(names, story), {"internal", "public"}, now=NOW)
    assert len(calls) == tries and len(result["passes"]) == 1
    assert waits == list(range(tries - 1))
    receipt = result["passes"][0]
    assert receipt["away"] and not receipt["complete"]
    assert receipt["calls"] == tries + 1  # initial map and the bounded story attempts
    assert not receipt.get("skipped_inputs")
    assert all(v.get("failures", 0) == 0 for v in assert_unskipped(dev).values())
    assert len(threads.load(dev.store.rows, {"internal"})) == 8
    assert not threads._state(dev.store.rows, "internal").get("catchup_complete")
    until = (NOW + timedelta(minutes=15)).isoformat(timespec="microseconds")
    assert receipt["retry_on"] == until
    assert "waiting" in result["catchup"] and until in result["catchup"]
    waiting = threads.background(dev, writer(names, story), {"internal"}, now=NOW)
    assert waiting["passes"][0]["calls"] == 0 and len(calls) == tries
    stored = threads._state(dev.store.rows, "internal")["ledger"][-1]
    assert stored["away"] == receipt["away"]


def test_no_json_remains_a_value_error_but_malformed_json_is_an_answer_failure():
    with pytest.raises(ValueError) as absent:
        llm._json_in("No answer available.")
    assert isinstance(absent.value, llm.NoJSON)
    assert not thread_writer.answer_failure(absent.value)
    with pytest.raises(json.JSONDecodeError) as malformed:
        llm._json_in('{"story": broken}')
    assert thread_writer.answer_failure(malformed.value)
    assert thread_writer.answer_failure(ValueError("BadAnswer"), answered=True)
    assert thread_writer.answer_failure(TypeError("wrong shape"), answered=True)
    assert not thread_writer.answer_failure(ValueError("unknown url type"))


def test_map_away_leaves_names_unasked_and_inputs_unskipped(world):
    dev, _ = world
    populate(dev)
    calls = []

    def ask(prompt, schema):
        calls.append(prompt)
        return fail("usage limit reached")

    result = threads.background(dev, ask, {"internal"}, now=NOW)
    assert len(calls) == 1 and result["passes"][0]["away"] == "CalledProcessError"
    assert not threads._state(dev.store.rows, "internal").get("asked")
    assert not assert_unskipped(dev)
    assert not threads.load(dev.store.rows, {"internal"})


@pytest.mark.parametrize("kind", ["malformed-json", "shape", "empty"])
def test_bad_answers_still_skip_only_the_bad_input_after_three(world, kind):
    dev, _ = world
    names, _ = populate(dev, 2)
    dev.config["thread_workers"] = 1
    calls = []

    def story(prompt):
        if "Subject: Copper Wing 0\n" in prompt:
            calls.append(prompt)
            if kind == "malformed-json":
                return llm._json_in('{"story": broken}')
            return {"story": "", "about": "A project."} if kind == "empty" else {"wrong": []}
        return {"story": "A complete story.", "about": "A project."}

    result = threads.background(dev, writer(names, story), {"internal"}, now=NOW)
    receipt = result["passes"][0]
    assert len(calls) == 3 and receipt["stories"] == 1 and not receipt.get("away")
    assert len(receipt["skipped_inputs"]) == 1
    key = "story:" + threads.thread_id_for("internal", names[0])
    assert threads._state(dev.store.rows, "internal")["catchup_attempts"][key]["failures"] == 3


@pytest.mark.parametrize("kind", ["usage limit reached", "rate-limit"])
def test_away_restores_prior_bad_answer_and_crash_counts(world, monkeypatch, kind):
    dev, _ = world
    names, _ = populate(dev, 1)
    threads.form(dev.store, "internal", writer(names), config={"thread_story_calls": 0})
    key = "story:" + threads.thread_id_for("internal", names[0])
    threads._update_state(dev.store, "internal", lambda held: held.update(
        catchup_attempts={key: {"failures": 2, "pending": True}}))
    monkeypatch.setattr(thread_writer, "BACKOFF", (0, 0))
    result = threads.background(dev, writer(names, lambda _: fail(kind)),
                                {"internal"}, now=NOW)
    assert result["passes"][0]["away"] and not result["passes"][0].get("skipped_inputs")
    assert assert_unskipped(dev)[key] == {"failures": 2, "pending": False}


def test_cooldown_starts_after_a_long_failed_call(world, monkeypatch):
    dev, _ = world
    names, _ = populate(dev, 1)

    class Clock(datetime):
        current = NOW

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz)

    def story(prompt):
        Clock.current += timedelta(minutes=30)
        return fail("usage limit reached")

    monkeypatch.setattr(threads, "datetime", Clock)
    result = threads.background(dev, writer(names, story), {"internal"})
    assert result["passes"][0]["retry_on"] == (NOW + timedelta(minutes=45)).isoformat(
        timespec="microseconds")


def test_pending_crashes_still_skip_after_three(world):
    dev, _ = world
    names, _ = populate(dev, 1)

    def crash(prompt):
        raise KeyboardInterrupt

    for _ in range(3):
        with pytest.raises(KeyboardInterrupt):
            threads.background(dev, writer(names, crash), {"internal"}, now=NOW)
    result = threads.background(dev, writer(names), {"internal"}, now=NOW)
    assert result["passes"][0]["calls"] == 0 and result["passes"][0]["skipped_inputs"]


def test_away_drains_successes_but_starts_no_more_jobs_or_scopes(world, monkeypatch):
    dev, _ = world
    names, _ = populate(dev)
    barrier, calls = threading.Barrier(6), []
    real_parallel = thread_writer.parallel
    cancellation = None

    def parallel(jobs, worker, accept, workers, cancel):
        nonlocal cancellation
        cancellation = cancel
        return real_parallel(jobs, worker, accept, workers, cancel)

    def story(prompt):
        calls.append(prompt)
        barrier.wait(timeout=5)
        if "Subject: Copper Wing 0\n" in prompt:
            return fail("usage limit reached")
        assert cancellation.wait(timeout=5)
        return {"story": "Saved in flight.", "about": "A project."}

    monkeypatch.setattr(thread_writer, "parallel", parallel)
    result = threads.background(dev, writer(names, story), {"internal", "public"}, now=NOW)
    assert len(calls) == 6 and len(result["passes"]) == 1
    assert result["passes"][0]["stories"] == 5
    assert sum(bool(t.story) for t in threads.load(dev.store.rows, {"internal"})) == 5
    assert_unskipped(dev)
    state = threads._state(dev.store.rows, threads.CATCHUP)
    assert state["away_failures"] == 0  # the first in-flight success resets the streak
    assert state["away_until"] > NOW.isoformat(timespec="microseconds")  # this stop still waits
    again = threads.background(dev, writer(names, story), {"internal"}, now=NOW)
    assert again["passes"][0]["calls"] == 0 and len(calls) == 6


def test_shortening_away_cannot_skip_a_story_that_needs_the_shortener(world):
    dev, _ = world
    names, _ = populate(dev, 1)

    def story(prompt):
        if prompt.startswith("Shorten"):
            return fail("usage limit reached")
        return {"story": "x" * 7000, "about": "A project."}

    result = threads.background(dev, writer(names, story), {"internal"}, now=NOW)
    assert result["passes"][0]["away"] and not result["passes"][0].get("skipped_inputs")
    assert_unskipped(dev)
    assert not any(t.story for t in threads.load(dev.store.rows, {"internal"}))


def test_wait_doubles_to_six_hours_then_success_resets_it(world):
    dev, _ = world
    names, _ = populate(dev, 1)
    calls = []

    def story(prompt):
        calls.append(prompt)
        return fail("usage limit reached")

    ask, moment = writer(names, story), NOW
    for minutes in (15, 30, 60, 120, 240, 360, 360):
        result = threads.background(dev, ask, {"internal"}, now=moment, sources_pending=True)
        until = moment + timedelta(minutes=minutes)
        assert result["passes"][0]["retry_on"] == until.isoformat(timespec="microseconds")
        before = len(calls)
        # A new pass/budget, new sync and even force cannot bypass the durable wait.
        waiting = threads.form(dev.store, "internal", ask, now=until - timedelta(seconds=1),
                               force=True, budget=threads.Budget.catchup(dev.store, {}))
        assert waiting["calls"] == 0 and waiting["waiting"]
        assert len(calls) == before
        moment = until
    resumed = threads.background(dev, writer(names), {"internal"}, now=moment, sources_pending=True)
    assert resumed["passes"][0]["stories"] == 1
    state = threads._state(dev.store.rows, threads.CATCHUP)
    assert state["away_failures"] == 0 and not state.get("away_until")
    said = dev.store.capture("Copper Wing 0 approved a new step.", role="user", thread_id="codex:later")
    dev.recall_engine.add_fact("Copper Wing 0 approved a new step.", [said], former="test")
    again = threads.background(dev, ask, {"internal"}, now=moment, sources_pending=True)
    assert again["passes"][0]["retry_on"] == (moment + timedelta(minutes=15)).isoformat(
        timespec="microseconds")
    assert_unskipped(dev)


@pytest.mark.parametrize("claim", ["stories", "asked", "skipped_inputs"])
def test_calls_without_actual_stored_progress_end_the_whole_sync(world, monkeypatch, claim):
    dev, _ = world
    populate(dev, 1)
    threads._update_state(dev.store, "internal", lambda held: held.update(
        catchup_attempts={"old": {"failures": 3}}))
    calls = []

    def no_progress(*args, **kwargs):
        calls.append(args[1])
        return {"calls": 1, "complete": False,
                claim: {"old": "three failed attempts"} if claim == "skipped_inputs" else 1}

    monkeypatch.setattr(threads, "form", no_progress)
    result = threads.background(dev, None, {"internal", "public"}, now=NOW)
    assert calls == ["internal"] and result["passes"][0]["stopped"] == "no progress"


@pytest.mark.parametrize("progress", ["name", "skip"])
def test_new_stored_names_or_skips_allow_another_pass(world, monkeypatch, progress):
    dev, _ = world
    populate(dev, 1)
    calls = []

    def made_progress(*args, **kwargs):
        calls.append(args[1])
        if len(calls) == 1:
            change = {"asked": ["a new name"]} if progress == "name" else {
                "catchup_attempts": {"new": {"failures": 3}}}
            threads._update_state(dev.store, "internal", lambda held: held.update(change))
            return {"calls": 1, "complete": False}
        return {"calls": 0, "complete": True}

    monkeypatch.setattr(threads, "form", made_progress)
    result = threads.background(dev, None, {"internal"}, now=NOW)
    assert len(calls) == 2 and not result["passes"][0].get("stopped")
