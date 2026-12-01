"""The multilingual embedder: download, recipe, query side, model switch, and sleep's model filter."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from neocore import cli
from neocore.assistant import memory
from neocore.recall import GovernedRecall
from neocore.store import Store


def test_multilingual_download_is_pinned_and_writes_its_recipe(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    served = {"onnx/model_quantized.onnx": b"weights", "tokenizer.json": b"{}"}
    monkeypatch.setattr(cli, "MULTILINGUAL_FILES", {
        "model.onnx": ("onnx/model_quantized.onnx", hashlib.sha256(b"weights").hexdigest()),
        "tokenizer.json": ("tokenizer.json", hashlib.sha256(b"{}").hexdigest())})
    asked: list[str] = []

    def opener(url: str, timeout: float) -> Any:
        path = url.removeprefix(cli.MULTILINGUAL_URL)
        asked.append(path)
        return io.BytesIO(served[path])

    cli._download_embedder(tmp_path / "m", opener, language="multilingual")
    assert asked == ["onnx/model_quantized.onnx", "tokenizer.json"]
    assert (tmp_path / "m" / "model.onnx").read_bytes() == b"weights"  # stored under its local name
    recipe = json.loads((tmp_path / "m" / "neocore-embedder.json").read_text(encoding="utf-8"))
    assert recipe == cli.MULTILINGUAL_RECIPE
    served["tokenizer.json"] = b"tampered"
    with pytest.raises(OSError, match="pinned hash"):
        cli._download_embedder(tmp_path / "other", opener, language="multilingual")


def test_the_multilingual_pins_are_full_sha256_digests() -> None:
    assert all(len(sha) == 64 and int(sha, 16) >= 0
               for _, sha in cli.MULTILINGUAL_FILES.values())
    assert cli.MULTILINGUAL_RECIPE["pooling"] == "mean"


class _TwoSided:
    """An embedder that tells a question from a memory, like e5."""

    model_id = "two-sided"
    same_topic = 0.92

    def __init__(self) -> None:
        self.sides: list[str] = []

    def __call__(self, texts: Any) -> list[list[float]]:
        self.sides += ["passage"] * len(texts)
        return [[1.0, 0.0] for _ in texts]

    def query(self, texts: Any) -> list[list[float]]:
        self.sides += ["query"] * len(texts)
        return [[1.0, 0.0] for _ in texts]


def test_recall_embeds_the_question_with_the_query_side(tmp_path: Path) -> None:
    embedder = _TwoSided()
    engine = GovernedRecall(Store(tmp_path / "m.db"), embedder=embedder,
                            embedding_model=embedder.model_id)
    assert engine.query_embedder == embedder.query
    plain = GovernedRecall(Store(tmp_path / "p.db"), embedder=lambda texts: [[1.0]] * len(texts),
                           embedding_model="plain")
    assert plain.query_embedder is plain.embedder  # a one-sided embedder serves both


def test_sleep_compares_only_one_models_vectors(tmp_path: Path) -> None:
    import numpy as np

    from neocore.assistant import sleep as dev_sleep

    def vector(*values: float) -> bytes:
        return np.array(values, dtype=np.float32).tobytes()

    facts = [
        {"fact_id": "a", "occurred_at": "2026-11-01", "text": "Atlas is on b117.",
         "vector": vector(1, 0.1, 0), "model": "new"},
        {"fact_id": "a", "occurred_at": "2026-11-01", "text": "Atlas is on b117.",
         "vector": vector(0, 0, 1), "model": "old"},
        {"fact_id": "b", "occurred_at": "2026-11-02", "text": "Atlas is on b118.",
         "vector": vector(1, 0.12, 0), "model": "new"},
    ]
    seen: list[tuple[str, tuple[Any, ...]]] = []

    def rows(sql: str, *args: Any) -> list[dict[str, Any]]:
        if "recall_fact_sources" in sql:
            return [{"fact_id": f["fact_id"], "evidence_id": "e-" + f["fact_id"],
                     "sensitivity": "internal"} for f in facts]
        seen.append((sql, args))
        wanted = args[0][0] if args else None
        return [f for f in facts if wanted is None or f["model"] == wanted]

    listed, matrix = dev_sleep._facts(rows, set(), "new")
    assert [f["id"] for f in listed] == ["a", "b"] and matrix.shape == (2, 3)
    assert "v.model=?" in seen[-1][0]
    # The topic line moves with the model: at 0.9999 the two facts are no longer one topic.
    judged: list[str] = []

    def judge(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        judged.append(prompt)
        return {"facts": []}

    dev_sleep.sleep(rows, set(), tmp_path, judge, model="new", tau=0.9999)
    assert judged == []
    again = tmp_path / "again"
    again.mkdir()
    dev_sleep.sleep(rows, set(), again, judge, model="new", tau=0.92)
    assert len(judged) == 1


def test_switching_embedder_drops_the_old_models_vectors(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory, "HOME", tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(
        {"embedder_dir": (tmp_path / "models" / cli.EMBEDDER).as_posix()}), encoding="utf-8")
    store = Store(tmp_path / "neocore.db")
    GovernedRecall(store)  # creates the recall tables
    with store.connection() as connection:
        connection.executemany("INSERT INTO recall_vectors(span_id,model,vector) VALUES(?,?,?)",
                               [("s1", "onnx:old", b"x"), ("s2", "onnx:new", b"x")])
        connection.execute("INSERT INTO recall_fact_vectors(fact_id,model,vector) VALUES(?,?,?)",
                           ("f1", "onnx:old", b"x"))
    monkeypatch.setattr(cli, "_download_embedder", lambda target, language: "")

    class Loaded:
        def __init__(self, folder: Path) -> None:
            self.model_id = "onnx:new"

    import neocore.embedder

    monkeypatch.setattr(neocore.embedder, "LocalEmbedder", Loaded)
    cli.embedder_command(argparse.Namespace(language="multilingual"))
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert config["embedder_dir"].endswith(cli.MULTILINGUAL)
    assert cli._language(config) == "multilingual"
    connection = sqlite3.connect(tmp_path / "neocore.db")
    assert connection.execute("SELECT span_id FROM recall_vectors").fetchall() == [("s2",)]
    assert connection.execute("SELECT COUNT(*) FROM recall_fact_vectors").fetchone() == (0,)


def test_neosift_reads_english_only() -> None:
    from neocore.assistant.neosift import english

    for text in ("fix the failing test in src/neocore/recall.py", "git push origin main", "ok",
                 "def foo(x): return x + 1", "what did we decide about la base de données",
                 "Mon, Wed, Fri", "its someone@example.com",
                 # words other languages share with English or code
                 "the process will die if per user limits are hit",
                 "pour the data into del and con files, et al.",
                 "MIT license, non commercial use, see den/em/su folders",
                 "var x = 1; read the ini file"):
        assert english(text), text
    for text in ("Quelle bibliothèque d'état a-t-on choisie pour l'application ?",
                 "¿Dónde está el servidor?", "Wie ist der Stand?",
                 "ما هي قاعدة البيانات التي نستخدمها؟", "我们生产环境用的是什么数据库？",
                 "Warum ist der Server noch nicht online?",
                 "Che database usiamo per questo progetto?",
                 "Waarom werkt de server niet meer?",
                 "Varför fungerar inte servern och vad ska jag göra?",
                 "Dlaczego serwer nie jest online?",
                 "Sunucu neden çalışmıyor ve bu nasıl düzelir?",
                 "Kenapa server ini tidak bisa dengan database itu?"):
        assert not english(text), text


def test_a_prompt_in_another_language_skips_neosift(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from neocore.assistant import filter as dev_filter
    from neocore.assistant import neosift

    asked: list[str] = []
    monkeypatch.setattr(neosift, "scores", lambda prompt, *a, **k: asked.append(prompt) or [0.9])
    relevance = dev_filter.Gate(tmp_path, {"relevance": "filter", "learning": "off",
                                                "relevance_scorer": "neosift"})
    items = [{"id": "1", "kind": "excerpt", "text": "La base de données est PostgreSQL 16."}]
    kept, record = relevance.select("Quelle base de données utilise-t-on ?", [], items, "claude")
    assert kept is None and record["status"] == "skipped:language" and asked == []
    kept, record = relevance.select("Which database do we use?", [], items, "claude")
    assert asked == ["Which database do we use?"] and kept == items


def test_doctor_suggests_the_multilingual_embedder(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from neocore.store import Store as _Store

    store = _Store(tmp_path / "neocore.db")
    for i, text in enumerate(["ما هي قاعدة البيانات التي نستخدمها في الإنتاج؟"] * 15
                             + ["Which database do we use in production?"] * 10):
        store.capture_turn(thread_id="claude-code:s", turn_id=f"t{i}", user=text,
                           assistant="The production database is Postgres 16.",
                           occurred_at=f"2026-12-01T00:{i:02d}:00Z")
    assert cli._other_language_share(tmp_path / "neocore.db") == 0.6
    monkeypatch.setattr(memory, "HOME", tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(
        {"embedder_dir": (tmp_path / "models" / cli.EMBEDDER).as_posix()}), encoding="utf-8")
    cli.doctor(argparse.Namespace())
    assert "neocore embedder multilingual" in json.loads(capsys.readouterr().out)["language"]


def test_memory_uses_the_embedder_the_config_names(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import neocore

    monkeypatch.setenv("NEOCORE_HOME", str(tmp_path))
    assert neocore.default_embedder_dir() is None
    chosen = tmp_path / "models" / cli.MULTILINGUAL
    chosen.mkdir(parents=True)
    (chosen / "model.onnx").write_bytes(b"x")
    (tmp_path / "config.json").write_text(json.dumps({"embedder_dir": chosen.as_posix()}),
                                          encoding="utf-8")
    assert neocore.default_embedder_dir() == chosen
