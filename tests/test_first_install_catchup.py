"""First-install work uses synthetic homes and fake writers only."""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from neocore import llm
from neocore.assistant import cards, catchup, memory, threads
from tests.test_threads import Asker, _threads

pytest_plugins = ["tests.test_threads"]


def test_daytime_catchup_then_nightly_caps(world):
    dev, _ = world
    dev.config.update(chat_threads=True, thread_hour=23, facts_enabled=False)
    ask = Asker()
    now = datetime(2026, 11, 6, 9)
    result = threads.background(dev, ask, {"internal"}, now=now)
    assert result["passes"][0]["stories"] == 1
    assert "1 of 1 stories" in result["catchup"]
    assert threads._state(dev.store.rows, "internal")["catchup_complete"]
    assert threads.Budget.night(dev.store, dev.config, "2026-11-06").remaining() == threads.CAPS
    spent = threads.Budget.catchup(dev.store, dev.config).remaining()
    assert spent["tokens_used"] > 0
    assert threads.background(dev, ask, {"internal"}, now=now)["skipped"] == "waiting for the night"
    assert threads.Budget.catchup(dev.store, dev.config).remaining() == spent
    assert len(ask.prompts) == 2


def test_cli_status_reports_catchup_progress_without_a_model(world, monkeypatch, capsys):
    dev, _ = world
    monkeypatch.setattr(memory, "DevMemory", lambda: dev)
    monkeypatch.setattr(memory, "_remote_status", lambda: None)
    memory.main(["status"])
    status = json.loads(capsys.readouterr().out)
    assert status["first-install catch-up"] == "catching up: 0 of 0 stories, about 0 tokens used"


def test_uncaught_existing_map_finishes_and_optout_waits(world):
    dev, _ = world
    threads.form(dev.store, "internal", Asker(), config={"thread_story_calls": 0})
    dev.config.update(chat_threads=True, thread_hour=23, first_install_catchup=False)
    ask = Asker()
    now = datetime(2026, 11, 6, 9)
    assert threads.background(dev, ask, {"internal"}, now=now)["skipped"] == "waiting for the night"
    dev.config["first_install_catchup"] = True
    threads.background(dev, ask, {"internal"}, now=now)
    assert len(ask.prompts) == 1 and "Subject:" in ask.prompts[0]


def test_lifetime_usage_survives_without_any_stopping_budget(world):
    dev, _ = world
    budget = threads.Budget.catchup(dev.store, {"catchup_tokens": 1})
    assert budget.take("story", 3_000_000)
    other = threads.Budget.catchup(dev.store, {})
    assert other.take("story", 3_000_000)
    assert other.remaining()["tokens_used"] == 6_000_000
    other.settle(3_000_000, 40)
    assert budget.remaining()["tokens_used"] == 3_000_040


def test_interrupted_story_keeps_the_map_and_resumes_same_day(world):
    dev, _ = world
    dev.config["chat_threads"] = True

    class Interrupted(Asker):
        def __call__(self, prompt, schema):
            if "story" in schema["properties"]:
                raise KeyboardInterrupt
            return super().__call__(prompt, schema)

    with pytest.raises(KeyboardInterrupt):
        threads.background(dev, Interrupted(), {"internal"})
    assert set(_threads(dev)) == {"Blue Harbour", "Dana Fox"}
    budget = threads.Budget.catchup(dev.store, dev.config).remaining()
    ask = Asker()
    threads.background(dev, ask, {"internal"})
    assert len(ask.prompts) == 1 and "Subject:" in ask.prompts[0]
    assert threads.Budget.catchup(dev.store, dev.config).remaining()["map_calls"] == budget["map_calls"]


def test_successful_story_is_checkpointed_before_a_later_interruption(world):
    dev, _ = world
    dev.config.update(chat_threads=True, facts_enabled=False)
    for number in range(3):
        text = f"Dana Fox confirmed extra item {number}."
        said = dev.store.capture(text, role="user", thread_id="codex:extra",
                                 occurred_at="2026-11-06T10:00:00Z")
        dev.recall_engine.add_fact(text, [said], former="test")

    class Interrupted(Asker):
        def __call__(self, prompt, schema):
            if "Subject: Dana Fox" in prompt:
                raise KeyboardInterrupt
            return super().__call__(prompt, schema)

    with pytest.raises(KeyboardInterrupt):
        threads.background(dev, Interrupted(), {"internal"})
    assert _threads(dev)["Blue Harbour"].story
    assert not _threads(dev)["Dana Fox"].story
    ask = Asker()
    threads.background(dev, ask, {"internal"})
    assert len(ask.prompts) == 1 and "Subject: Dana Fox" in ask.prompts[0]


def test_clipped_story_input_does_not_cause_endless_rewrites(world, monkeypatch):
    dev, _ = world
    monkeypatch.setattr(threads, "STORY_CHARS", 400)
    ask = Asker()
    first = datetime(2026, 11, 6, 9)
    threads.form(dev.store, "internal", ask, now=first)
    assert len(ask.prompts) == 2
    result = threads.form(dev.store, "internal", ask, now=first.replace(day=7))
    assert result["calls"] == 0 and len(ask.prompts) == 2


def test_empty_catchup_and_failures_make_no_empty_calls(world, monkeypatch):
    dev, _ = world
    dev.config["chat_threads"] = True
    monkeypatch.setattr(threads, "material", lambda *args: [])
    ask = Asker()
    for hour in (9, 10):
        threads.background(dev, ask, {"internal"}, now=datetime(2026, 11, 6, hour))
    assert ask.prompts == []


def test_legacy_exhausted_budget_does_not_stop_catchup(world):
    dev, _ = world
    dev.config.update(chat_threads=True, catchup_tokens=1, thread_hour=23, facts_enabled=False)
    threads._update_state(dev.store, threads.CATCHUP, lambda held: held.update(
        exhausted=True, day="once", left={"tokens": 0, "map_calls": 0, "story_calls": 0}))
    ask = Asker()
    result = threads.background(dev, ask, {"internal"}, now=datetime(2026, 11, 6, 9))
    assert result["passes"][0]["stories"] == 1 and len(ask.prompts) == 2
    assert threads._state(dev.store.rows, "internal")["catchup_complete"]


def test_source_import_pending_does_not_close_the_catchup_window(world):
    dev, _ = world
    dev.config.update(chat_threads=True, facts_enabled=False)
    ask = Asker()
    threads.background(dev, ask, {"internal"}, sources_pending=True)
    assert not threads._state(dev.store.rows, "internal").get("catchup_complete")
    threads.background(dev, ask, {"internal"})
    assert threads._state(dev.store.rows, "internal")["catchup_complete"]
    assert len(ask.prompts) == 2  # no repeat map/story while waiting for source ingestion


def test_bad_answer_is_skipped_after_three_attempts_during_catchup(world):
    dev, _ = world
    dev.config["chat_threads"] = True
    class BadAnswer(Asker):
        def __call__(self, prompt, schema):
            self.prompts.append(prompt)
            return {"wrong": "malformed answer"}

    bad = BadAnswer()
    first = datetime(2026, 11, 6, 9)
    threads.background(dev, bad, {"internal"}, now=first)
    threads.background(dev, bad, {"internal"}, now=first.replace(hour=10))
    assert len(bad.prompts) == 3


def test_story_order_and_oversized_story_does_not_block_smaller(world):
    dev, _ = world
    threads.form(dev.store, "internal", Asker(), config={"thread_story_calls": 0})
    with dev.store.connection() as db:
        db.execute("UPDATE threads SET mentions=5 WHERE name='Dana Fox'")
    # Both qualify after these synthetic extra facts; the largest queue entry cannot fit.
    for number in range(3):
        text = f"Dana Fox and Blue Harbour confirmed item {number}."
        said = dev.store.capture(text, role="user", thread_id="codex:extra",
                                 occurred_at="2026-11-06T10:00:00Z")
        dev.recall_engine.add_fact(text, [said], former="test")
    asked = []

    class SelectiveBudget(threads.Budget):
        def take(self, kind, tokens):
            asked.append(tokens)
            return len(asked) > 1

    ask = Asker()
    result = threads.form(dev.store, "internal", ask, force=True,
                          budget=SelectiveBudget(dict(threads.CAPS)), config={"thread_workers": 1})
    assert result["stories"] == 1 and len(asked) == 2
    assert "Subject: Dana Fox" in ask.prompts[0]  # Harbour has 8 new items, Dana 6


@pytest.mark.parametrize("backend,expected", [("claude", "sonnet"), ("codex", "original"),
                                                ("hermes", "original"), ("openai", "original")])
def test_thread_writer_model_is_isolated(monkeypatch, backend, expected):
    got = []
    monkeypatch.setattr(llm, "backend", lambda config: backend)
    monkeypatch.setattr(llm, "asker", lambda config: got.append(config) or object())
    config = {"llm": backend, "llm_model": "original"}
    threads.asker(config)
    assert got[-1]["llm_model"] == expected and config["llm_model"] == "original"
    threads.asker({**config, "thread_model": "custom"})
    assert got[-1]["llm_model"] == ("custom" if backend == "claude" else "original")


def test_prompt_block_new_facts_win_and_obey_scope_withdrawal_and_byte_limit(world):
    dev, _ = world
    threads.form(dev.store, "internal", Asker())
    text = "Blue Harbour cancelled the newsletter; next: archive it."
    said = dev.store.capture(text, role="user", thread_id="codex:later",
                             occurred_at="2026-11-06T10:00:00Z")
    dev.recall_engine.add_fact(text, [said], former="test")
    block = threads.prompt_block(dev.store.rows, {"internal"}, "Blue Harbour", budget=800)
    assert text in block and block.index(text) < block.index("Story as of")
    assert len(block.encode()) <= 800
    assert threads.prompt_block(dev.store.rows, {"other"}, "Blue Harbour") == ""
    dev.store.revoke(said, reason="test")
    assert text not in threads.prompt_block(dev.store.rows, {"internal"}, "Blue Harbour")


@pytest.mark.parametrize("budget", [700, 1000, 1800, 8000])
def test_prompt_thread_block_is_delivered_on_subsequent_prompts_within_total_budget(world, budget):
    dev, _ = world
    dev.config.update(profile=False, budget_bytes=budget)
    threads.form(dev.store, "internal", Asker())
    text = "Blue Harbour cancelled the newsletter; archive it."
    said = dev.store.capture(text, role="user", thread_id="codex:later",
                             occurred_at="2026-11-06T10:00:00Z")
    dev.recall_engine.add_fact(text, [said], former="test")
    for _ in range(2):
        reply = dev.recall("Blue Harbour", host="codex", exclude_session="new-chat")
        if budget >= 1000:
            assert "New material beyond the story" in reply and "archive it" in reply
        assert len(reply.encode()) <= budget


def _transcript(tmp_path, host, records):
    root = tmp_path / host
    root.mkdir(exist_ok=True)
    path = root / "session.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return root, path


@pytest.mark.parametrize("host", ["claude-code", "codex"])
def test_historical_host_summaries_become_cards_without_a_model(world, tmp_path, monkeypatch, host):
    dev, _ = world
    header = ({"type": "session_meta", "payload": {"id": "old-chat", "source": "cli"}}
              if host == "codex" else {"sessionId": "old-chat", "cwd": "C:/work/public"})
    def summary(text, stamp):
        return ({"type": "compacted", "timestamp": stamp, "payload": {"message": text}}
                if host == "codex" else {"type": "user", "isCompactSummary": True,
                    "timestamp": stamp, "message": {"content": text}})
    root, path = _transcript(tmp_path, host, [header,
        summary("Goal: early plan", "2026-10-01T12:00:00Z"),
        summary("Goal: later plan", "2026-10-02T12:00:00Z")])
    monkeypatch.setattr(memory, "transcript_sources", lambda: [(host, root, None)])
    assert catchup.cards(dev)["cards"] == 2
    [card] = cards.readable(dev.store.rows, {"internal"}, chat_key=f"{host}:old-chat", newest=True)
    assert card.text == "Goal: later plan" and card.source == "host_summary"
    assert catchup.cards(dev) == {"cards": 0, "bytes": 0, "pending": False}
    assert "later plan" not in (dev.home / "card-catchup.json").read_text()
    dev.config["first_install_catchup"] = False
    assert catchup.cards(dev) == {"skipped": "off"}


@pytest.mark.parametrize("boundary", ["withdrawn", "scope", "forgotten", "audience"])
def test_historical_summary_cannot_cross_privacy_boundaries(world, tmp_path, monkeypatch, boundary):
    dev, _ = world
    said = dev.store.capture("A private statement.", role="user", thread_id="claude-code:old-chat",
                             scope="other" if boundary == "scope" else "internal")
    if boundary == "withdrawn":
        dev.store.revoke(said, reason="test")
    elif boundary == "forgotten":
        dev.store.forget(said, reason="test")
    elif boundary == "audience":
        cards.permission(dev.store, "claude-code:old-chat", allow=False)
    root, _ = _transcript(tmp_path, "claude-code", [
        {"sessionId": "old-chat"}, {"isCompactSummary": True,
        "timestamp": "2026-11-01T12:00:00Z", "message": {"content": "Goal: private plan"}}])
    monkeypatch.setattr(memory, "transcript_sources", lambda: [("claude-code", root, None)])
    assert catchup.cards(dev)["cards"] == 0
    assert not cards.readable(dev.store.rows, {"internal"}, chat_key="claude-code:old-chat")


def test_card_backfill_resumes_bounded_reads_and_ignores_partial_lines(world, tmp_path, monkeypatch):
    dev, _ = world
    root, path = _transcript(tmp_path, "claude-code", [
        {"sessionId": "old-chat"}, {"isCompactSummary": True,
        "timestamp": "2026-11-01T12:00:00Z", "message": {"content": "Goal: restored"}}])
    monkeypatch.setattr(memory, "transcript_sources", lambda: [("claude-code", root, None)])
    monkeypatch.setattr(catchup, "READ_BYTES", 1)
    assert catchup.cards(dev)["pending"]
    assert catchup.cards(dev)["cards"] == 1
    assert catchup.cards(dev)["cards"] == 0
    with path.open("ab") as handle:
        handle.write(b'{"isCompactSummary":true')
    catchup.cards(dev)
    state = json.loads((dev.home / "card-catchup.json").read_text())
    assert state[str(path)]["offset"] < path.stat().st_size
