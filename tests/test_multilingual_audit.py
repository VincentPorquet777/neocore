"""Fixes from the 0.3.13 audits: prompts in any script reach recall, hooks read UTF-8 on every
platform, a long-lived memory follows `neocore embedder`, and a forget during embedding wins."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from neocore.assistant import memory
from neocore.recall import GovernedRecall, prompt_words, query_terms, word_count
from neocore.store import Store

ARABIC = "ما هي قاعدة البيانات التي نستخدمها في الإنتاج؟"
CHINESE = "我们生产环境用的是什么数据库？"


def test_prompts_in_other_scripts_have_words() -> None:
    assert len(query_terms(ARABIC)) >= 5
    assert prompt_words(ARABIC) >= memory.MIN_PROMPT_TERMS
    assert prompt_words(CHINESE) >= memory.MIN_PROMPT_TERMS
    assert query_terms("la base de données") == ["la", "base", "de", "donnees"]
    assert prompt_words("fix the failing test") == len(query_terms("fix the failing test"))
    assert word_count(CHINESE) >= 3 and word_count("```") == 0


@pytest.mark.parametrize("prompt", [ARABIC, CHINESE])
def test_the_prompt_hook_asks_for_a_prompt_in_another_script(
        prompt: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from neocore.shared import client

    monkeypatch.setattr(memory, "HOME", tmp_path)
    asked: list[str] = []
    monkeypatch.setattr(client, "load", lambda home: object())

    def ask(remote: Any, home: Path, text: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        asked.append(text)
        return {"text": "", "notice": "", "error": "offline"}

    monkeypatch.setattr(client, "ask", ask)
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(json.dumps({"type": "user", "message": {"content": "earlier"}}) + "\n",
                          encoding="utf-8")
    import time

    memory.recall_for_prompt("claude-code", prompt, "s", str(transcript), started=time.monotonic(),
                             deadline=time.time() + 5, request_id="r")
    assert asked == [prompt]


def test_a_hook_reads_its_event_as_utf8_whatever_the_code_page(
        monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.dumps({"prompt": ARABIC + " " + CHINESE + " données"}, ensure_ascii=False)
    # What Windows gives a hook: a UTF-8 pipe wrapped in the system code page.
    stdin = io.TextIOWrapper(io.BytesIO(b"\xef\xbb\xbf" + payload.encode("utf-8")),
                             encoding="cp1252", errors="replace")
    monkeypatch.setattr(sys, "stdin", stdin)
    assert memory.read_event()["prompt"] == ARABIC + " " + CHINESE + " données"


class _Model:
    def __init__(self, model_id: str, same_topic: float) -> None:
        self.model_id, self.same_topic = model_id, same_topic

    def __call__(self, texts: Any) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


def test_a_long_lived_memory_follows_an_embedder_switch(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[str] = []

    def load(self: Any, model_dir: str) -> Any:
        loaded.append(model_dir)
        return _Model("onnx:" + Path(model_dir).name, 0.92 if "e5" in model_dir else 0.80) \
            if model_dir else None

    monkeypatch.setattr(memory.DevMemory, "_load_embedder", load)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"embedder_dir": "models/bge", "threads": 2}), encoding="utf-8")
    dev = memory.DevMemory(tmp_path)
    assert dev.recall_engine.embedding_model == "onnx:bge"
    assert not dev.follow_embedder()  # unchanged: one stat, nothing loaded
    config.write_text(json.dumps({"embedder_dir": "models/e5", "threads": 2}), encoding="utf-8")
    later = dev._config_seen + 2_000_000_000
    os.utime(config, ns=(later, later))
    assert dev.follow_embedder()
    assert dev.recall_engine.embedding_model == "onnx:e5"
    assert dev._topic_space() == {"model": "onnx:e5", "tau": 0.92}
    assert loaded == ["models/bge", "models/e5"]
    assert not dev.follow_embedder()
    # A memory server's instances share one embedder and restart instead of following.
    shared = memory.DevMemory(tmp_path, embedder=_Model("onnx:shared", 0.80))
    os.utime(config, ns=(later + 10**9, later + 10**9))
    assert not shared.follow_embedder()


def test_sleep_is_skipped_without_an_embedder(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"facts_enabled": False}), encoding="utf-8")
    dev = memory.DevMemory(tmp_path)
    assert dev._topic_space()["model"] == ""
    receipt = dev.maintain()
    assert receipt.get("sleep") in (None, {"skipped": "no embedder loaded"},
                                    {"skipped": "numpy is not installed"})


class _Forgetting:
    """Embeds while the user forgets everything, as a long batch on a big memory can."""

    model_id = "forgetting"

    def __init__(self, store: Store) -> None:
        self.store = store

    def __call__(self, texts: Any) -> list[list[float]]:
        with self.store.connection() as connection:
            connection.execute("DELETE FROM recall_spans")
        return [[1.0, 0.0] for _ in texts]


def test_a_span_forgotten_while_its_batch_embeds_gets_no_vector(tmp_path: Path) -> None:
    store = Store(tmp_path / "m.db")
    store.capture_turn(thread_id="t", turn_id="1", user="Deploy build 7 to Atlas tonight.",
                       assistant="Build 7 is live on Atlas.", occurred_at="2026-12-01T10:00:00Z")
    engine = GovernedRecall(store, embedder=_Forgetting(store), embedding_model="forgetting")
    engine.backfill(None)
    assert store.rows("SELECT COUNT(*) AS n FROM recall_vectors")[0]["n"] == 0
