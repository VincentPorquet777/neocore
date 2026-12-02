"""``neocore import``: ChatGPT and Claude.ai exports and a claude-mem store, brought into memory
without model or network calls; and ``neocore doctor --network``."""

from __future__ import annotations

import hashlib
import io
import json
import socket
import sqlite3
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pytest

from neocore import cli
from neocore.assistant import importer, memory, netcheck


def _node(node_id: str, parent: str | None, children: list[str], role: str, text: Any,
          at: float, **extra: Any) -> dict[str, Any]:
    content = (text if isinstance(text, dict)
               else {"content_type": "text", "parts": [text]})
    return {"id": node_id, "parent": parent, "children": children, "message": {
        "id": node_id, "author": {"role": role}, "create_time": at, "content": content,
        "recipient": extra.pop("recipient", "all"), "metadata": extra.pop("metadata", {}),
        **extra}}


MAY_1_2024 = 1714557600  # 2024-05-01 10:00 UTC


def chatgpt_export() -> list[dict[str, Any]]:
    """One conversation whose second prompt was edited (two branches; the shown one is B), with
    a tool call, an image and hidden reasoning; and one plain conversation."""
    t = MAY_1_2024
    mapping = {
        "root": {"id": "root", "parent": None, "children": ["sys"], "message": None},
        "sys": _node("sys", "root", ["u1"], "system", "You are ChatGPT.", t,
                     metadata={"is_visually_hidden_from_conversation": True}),
        "u1": _node("u1", "sys", ["a1"], "user", "We signed the lease on the flat in Porto today.",
                    t + 10),
        "a1": _node("a1", "u1", ["u2a", "u2b"], "assistant", "Congratulations on Porto!", t + 20),
        # Branch A (abandoned by an edit):
        "u2a": _node("u2a", "a1", ["a2a"], "user", "The rent is 900 euros a month.", t + 30),
        "a2a": _node("a2a", "u2a", [], "assistant", "Noted: 900 euros.", t + 40),
        # Branch B (shown): a prompt with an image, a tool call, reasoning, then the answer.
        "u2b": _node("u2b", "a1", ["think"], "user",
                     {"content_type": "multimodal_text",
                      "parts": [{"content_type": "image_asset_pointer", "asset_pointer": "x"},
                                "The rent is 950 euros a month, see the photo."]},
                     t + 50, metadata={"attachments": [{"name": "lease.pdf"}]}),
        "think": _node("think", "u2b", ["call"], "assistant",
                       {"content_type": "thoughts", "thoughts": []}, t + 55),
        "call": _node("call", "think", ["out"], "assistant",
                      {"content_type": "code", "text": "print(950*12)"}, t + 56,
                      recipient="python"),
        "out": _node("out", "call", ["a2b"], "tool",
                     {"content_type": "execution_output", "text": "11400"}, t + 57),
        "a2b": _node("a2b", "out", [], "assistant",
                     "That is 11,400 euros a yearciteturn0search0.", t + 60),
    }
    return [
        {"id": "c-porto-1234", "conversation_id": "c-porto-1234", "title": "Moving to Porto",
         "create_time": t, "update_time": t + 60, "current_node": "a2b", "mapping": mapping},
        {"id": "c-garden-5678", "conversation_id": "c-garden-5678", "title": "Garden plans",
         "create_time": t + 86400 * 40, "current_node": "g2", "mapping": {
             "g1": _node("g1", None, ["g2"], "user", "Plant the tomatoes by the south wall.",
                         t + 86400 * 40),
             "g2": _node("g2", "g1", [], "assistant", "South wall it is.", t + 86400 * 40 + 5)}},
    ]


def write_chatgpt_zip(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("conversations.json", json.dumps(chatgpt_export()))
        archive.writestr("file-abc-photo.jpg", b"\xff\xd8" + b"0" * 4096)  # never opened
        archive.writestr("chat.html", "<html></html>")
    return path


def claude_export(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    conversations = [{
        "uuid": "cl-1111-aaaa", "name": "Bike repair", "created_at": "2025-03-02T08:00:00Z",
        "project_uuid": "proj-1",
        "chat_messages": [
            {"uuid": "m1", "sender": "human", "created_at": "2025-03-02T08:00:00Z",
             "text": "My bike chain keeps slipping on the 11-tooth cog.", "content": [
                 {"type": "text", "text": "My bike chain keeps slipping on the 11-tooth cog."}],
             "attachments": [{"file_name": "notes.txt", "extracted_content": "secret notes"}],
             "files": []},
            {"uuid": "m2", "sender": "assistant", "created_at": "2025-03-02T08:00:30Z",
             "text": "", "content": [
                 {"type": "thinking", "thinking": "hmm"},
                 {"type": "tool_use", "name": "web_search", "input": {}},
                 {"type": "tool_result", "content": []},
                 {"type": "text", "text": "Replace the cassette; the 11-tooth cog is worn."}],
             "attachments": [], "files": []},
        ]}, {
        "uuid": "cl-2222-bbbb", "name": "Tax question", "created_at": "2025-04-10T12:00:00Z",
        "chat_messages": [
            {"uuid": "t1", "sender": "human", "created_at": "2025-04-10T12:00:00Z",
             "text": "Is the filing deadline 31 January?", "content": []},
            {"uuid": "t2", "sender": "assistant", "created_at": "2025-04-10T12:00:09Z",
             "text": "Yes, 31 January for online returns.", "content": []}]}]
    (folder / "conversations.json").write_text(json.dumps(conversations), encoding="utf-8")
    (folder / "projects.json").write_text(json.dumps([
        {"uuid": "proj-1", "name": "Workshop", "created_at": "2025-01-01T00:00:00Z",
         "docs": [{"filename": "manual.md", "content": "..."}]}]), encoding="utf-8")
    return folder


def claude_mem_store(path: Path, *, legacy: bool = False) -> Path:
    """A store laid out like claude-mem's SessionStore (or its older column names)."""
    chat, own = (("claude_session_id", "sdk_session_id") if legacy
                 else ("content_session_id", "memory_session_id"))
    db = sqlite3.connect(path)
    db.executescript(f"""
        CREATE TABLE sdk_sessions (id INTEGER PRIMARY KEY AUTOINCREMENT, {chat} TEXT NOT NULL,
            {own} TEXT UNIQUE, project TEXT NOT NULL, user_prompt TEXT, started_at TEXT NOT NULL,
            started_at_epoch INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'active');
        CREATE TABLE user_prompts (id INTEGER PRIMARY KEY AUTOINCREMENT, {chat} TEXT NOT NULL,
            prompt_number INTEGER NOT NULL, prompt_text TEXT NOT NULL, created_at TEXT NOT NULL,
            created_at_epoch INTEGER NOT NULL);
        CREATE TABLE observations (id INTEGER PRIMARY KEY AUTOINCREMENT, {own} TEXT NOT NULL,
            project TEXT NOT NULL, text TEXT, type TEXT NOT NULL, title TEXT, subtitle TEXT,
            facts TEXT, narrative TEXT, concepts TEXT, files_read TEXT, files_modified TEXT,
            prompt_number INTEGER, created_at TEXT NOT NULL, created_at_epoch INTEGER NOT NULL);
        CREATE TABLE session_summaries (id INTEGER PRIMARY KEY AUTOINCREMENT, {own} TEXT NOT NULL,
            project TEXT NOT NULL, request TEXT, investigated TEXT, learned TEXT, completed TEXT,
            next_steps TEXT, files_read TEXT, files_edited TEXT, notes TEXT,
            prompt_number INTEGER, created_at TEXT NOT NULL, created_at_epoch INTEGER NOT NULL);
    """)
    ms = 1735725600000  # 2025-01-01 10:00 UTC, milliseconds as claude-mem stores them
    db.execute(f"INSERT INTO sdk_sessions({chat},{own},project,user_prompt,started_at,"
               "started_at_epoch) VALUES('chat-1','mem-1','webshop','Fix the checkout bug',"
               "'2025-01-01T10:00:00Z',?)", (ms,))
    db.execute(f"INSERT INTO user_prompts({chat},prompt_number,prompt_text,created_at,"
               "created_at_epoch) VALUES('chat-1',1,'Fix the checkout rounding bug in cart.py',"
               "'2025-01-01T10:00:00Z',?)", (ms,))
    db.execute(f"INSERT INTO observations({own},project,text,type,title,subtitle,facts,narrative,"
               "prompt_number,created_at,created_at_epoch) VALUES('mem-1','webshop',NULL,'bugfix',"
               "'Checkout rounding fixed','cart totals','[\"Totals now use Decimal\"]',"
               "'Floats rounded 0.1+0.2 wrong; cart.py now uses Decimal.',1,'x',?)", (ms + 60000,))
    db.execute(f"INSERT INTO session_summaries({own},project,request,learned,completed,"
               "created_at,created_at_epoch) VALUES('mem-1','webshop','Fix checkout rounding',"
               "'Money must never be a float','Decimal totals shipped','x',?)", (ms + 120000,))
    db.commit()
    db.close()
    return path


def _quiet() -> tuple[list[str], Any]:
    lines: list[str] = []
    return lines, lines.append


def _rows(home: Path, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    db = sqlite3.connect(home / "neocore.db")
    db.row_factory = sqlite3.Row
    try:
        return db.execute(sql, params).fetchall()
    finally:
        db.close()


def _recall(home: Path, query: str) -> str:
    dev = memory.DevMemory(home, embedder=None)
    try:
        dev.recall_engine.refresh()
        return dev.recall(query)
    finally:
        dev.store.close()


# -- reading -------------------------------------------------------------------------------


def test_json_list_is_read_one_item_at_a_time_even_in_tiny_chunks() -> None:
    items = [{"a": "x" * 50, "b": [1, {"c": "]},["}]}, {"d": "é ü ☃"}, {}]
    text = "﻿  [\n" + ",\n".join(json.dumps(i) for i in items) + "\n]\n"
    assert list(importer.iter_json_array(io.StringIO(text), chunk=3)) == items
    assert list(importer.iter_json_array(io.StringIO("[]"))) == []
    with pytest.raises(ValueError):
        list(importer.iter_json_array(io.StringIO('[{"a": 1}, {"b"')))


def test_chatgpt_follows_only_the_shown_branch_and_skips_what_is_not_text(tmp_path: Path) -> None:
    found = list(importer.conversations("chatgpt", write_chatgpt_zip(tmp_path / "export.zip")))
    porto = found[0]
    assert porto.thread_id == "import:chatgpt:c-porto-1234"
    assert [m.id for m in porto.messages] == ["u1", "a1", "u2b", "a2b"]
    assert porto.messages[2].text == "The rent is 950 euros a month, see the photo."
    assert porto.messages[3].text == "That is 11,400 euros a year."  # citation marker gone
    assert porto.messages[0].at == "2024-05-01T10:00:10+00:00"
    assert porto.skipped == {"messages on other branches": 2, "attachments": 1,
                             "images and files": 1, "reasoning": 1, "tool calls and output": 2}


def test_preview_writes_nothing_then_yes_imports_and_recall_quotes_the_date(
        tmp_path: Path) -> None:
    home, export = tmp_path / "mem", write_chatgpt_zip(tmp_path / "export.zip")
    lines, out = _quiet()
    preview = importer.run("chatgpt", export, home, out=out)
    assert preview["new"] == 6 and preview["conversations"] == 2
    assert not (home / "neocore.db").exists()  # a preview does not even create the memory
    assert any("Nothing was written" in line for line in lines)
    assert any("Porto" in line for line in lines)  # a sample line
    done = importer.run("chatgpt", export, home, apply=True, out=_quiet()[1])
    assert done["new"] == 6
    stored = _rows(home, "SELECT thread_id,speaker,timestamp,content,sensitivity,metadata_json "
                         "FROM evidence ORDER BY timestamp")
    assert {r["thread_id"] for r in stored} == {"import:chatgpt:c-porto-1234",
                                                "import:chatgpt:c-garden-5678"}
    assert [r["speaker"] for r in stored][:4] == ["User", "ChatGPT", "User", "ChatGPT"]
    assert stored[0]["timestamp"] == "2024-05-01T10:00:10+00:00"
    assert all(r["sensitivity"] == "internal" for r in stored)
    assert not any("900 euros" in r["content"] for r in stored)  # the abandoned branch
    meta = json.loads(stored[0]["metadata_json"])
    assert meta["imported_from"] == "chatgpt" and meta["source_conversation_id"] == "c-porto-1234"
    answer = _recall(home, "When did we sign the lease on the flat in Porto?")
    assert "signed the lease on the flat in Porto" in answer
    assert "1 May 2024" in answer and "ChatGPT" in answer


def test_running_the_same_import_again_adds_nothing(tmp_path: Path) -> None:
    home, export = tmp_path / "mem", write_chatgpt_zip(tmp_path / "export.zip")
    importer.run("chatgpt", export, home, apply=True, out=_quiet()[1])
    before = _rows(home, "SELECT count(*) n FROM evidence")[0]["n"]
    again = importer.run("chatgpt", export, home, apply=True, out=_quiet()[1])
    assert again["new"] == 0 and again["already in memory"] == before
    assert _rows(home, "SELECT count(*) n FROM evidence")[0]["n"] == before
    preview = importer.run("chatgpt", export, home, out=_quiet()[1])
    assert preview["new"] == 0 and preview["already in memory"] == before


def test_only_and_dates_choose_conversations(tmp_path: Path) -> None:
    home, export = tmp_path / "mem", write_chatgpt_zip(tmp_path / "export.zip")
    by_title = importer.run("chatgpt", export, home, only=["garden"], apply=True, out=_quiet()[1])
    assert by_title["conversations"] == 1 and by_title["new"] == 2
    assert {r["thread_id"] for r in _rows(home, "SELECT DISTINCT thread_id FROM evidence")} == {
        "import:chatgpt:c-garden-5678"}
    by_id = importer.run("chatgpt", export, home, only=["c-porto-1234"], out=_quiet()[1])
    assert by_id["conversations"] == 1 and by_id["new"] == 4
    by_date = importer.run("chatgpt", export, home, since="2024-06-01", out=_quiet()[1])
    assert by_date["conversations"] == 1 and by_date["already in memory"] == 2
    assert importer.run("chatgpt", export, home, until="2024-04-30",
                        out=_quiet()[1])["conversations"] == 0


def test_list_shows_conversations_with_dates_and_counts(tmp_path: Path) -> None:
    lines, out = _quiet()
    totals = importer.listing("chatgpt", write_chatgpt_zip(tmp_path / "e.zip"), out=out)
    assert totals == {"conversations": 2, "messages": 6}
    porto = next(line for line in lines if line.startswith("c-porto-1234"))
    assert "2024-05-01" in porto and " 4  Moving to Porto" in porto


def test_forget_wildcard_removes_a_whole_import_and_it_stays_forgotten(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, export = tmp_path / "mem", write_chatgpt_zip(tmp_path / "export.zip")
    monkeypatch.setattr(memory, "HOME", home)
    importer.run("chatgpt", export, home, apply=True, out=_quiet()[1])
    dev = memory.DevMemory(home, embedder=None)
    dev.capture(memory.Turn("codex", "s1", "t1", "", "2026-01-01T00:00:00Z", "keep me", "kept"))
    dev.store.close()
    cli.main(["forget", "import:chatgpt:*"])
    assert [r["thread_id"] for r in _rows(home, "SELECT DISTINCT thread_id FROM evidence")] == [
        "codex:s1"]
    again = importer.run("chatgpt", export, home, apply=True, out=_quiet()[1])
    assert again["new"] == 0 and again["forgotten earlier (stay forgotten)"] == 6
    with pytest.raises(SystemExit):
        cli.main(["forget", "imp*"])


def test_claude_ai_export_keeps_speakers_and_skips_tools_and_attachments(tmp_path: Path) -> None:
    home, folder = tmp_path / "mem", claude_export(tmp_path / "claude-export")
    lines, out = _quiet()
    importer.listing("claude-ai", folder, out=out)
    assert any("Workshop" in line and "1 documents" in line for line in lines)
    done = importer.run("claude-ai", folder, home, apply=True, out=_quiet()[1])
    assert done["new"] == 4
    assert done["skipped"] == {"attachments": 1, "reasoning": 1, "tool calls and output": 2}
    rows = _rows(home, "SELECT thread_id,speaker,content,metadata_json FROM evidence "
                       "WHERE thread_id='import:claude-ai:cl-1111-aaaa' ORDER BY timestamp")
    assert [r["speaker"] for r in rows] == ["User", "Claude"]
    assert rows[1]["content"] == "Replace the cassette; the 11-tooth cog is worn."
    assert "secret notes" not in " ".join(r["content"] for r in rows)
    assert json.loads(rows[0]["metadata_json"])["source_project"] == "Workshop"
    assert "11-tooth cog" in _recall(home, "Why does my bike chain slip?")


def test_claude_ai_branches_follow_the_current_leaf(tmp_path: Path) -> None:
    item = {"uuid": "c", "name": "x", "current_leaf_message_uuid": "b2", "chat_messages": [
        {"uuid": "q", "sender": "human", "text": "Pick a colour",
         "parent_message_uuid": "00000000-0000-4000-8000-000000000000"},
        {"uuid": "b1", "sender": "assistant", "text": "Red", "parent_message_uuid": "q"},
        {"uuid": "b2", "sender": "assistant", "text": "Blue", "parent_message_uuid": "q"}]}
    found = importer.claude_conversation(item, {})
    assert [m.text for m in found.messages] == ["Pick a colour", "Blue"]
    assert found.skipped["messages on other branches"] == 1


@pytest.mark.parametrize("legacy", [False, True])
def test_claude_mem_store_is_read_only_and_labelled(tmp_path: Path, legacy: bool) -> None:
    home, store = tmp_path / "mem", claude_mem_store(tmp_path / "claude-mem.db", legacy=legacy)
    digest = hashlib.sha256(store.read_bytes()).hexdigest()
    done = importer.run("claude-mem", tmp_path, home, apply=True, out=_quiet()[1])
    assert done["new"] == 3 and done["conversations"] == 1
    assert hashlib.sha256(store.read_bytes()).hexdigest() == digest  # untouched
    rows = _rows(home, "SELECT thread_id,speaker,content,timestamp,metadata_json FROM evidence "
                       "ORDER BY timestamp")
    assert {r["thread_id"] for r in rows} == {"import:claude-mem:chat-1"}
    assert [r["speaker"] for r in rows] == ["User", "claude-mem", "claude-mem"]
    assert rows[0]["timestamp"] == "2025-01-01T10:00:00+00:00"
    assert rows[1]["content"].startswith("[claude-mem observation · bugfix] Checkout rounding")
    assert "- Totals now use Decimal" in rows[1]["content"]
    assert rows[2]["content"].startswith("[claude-mem session summary]\nRequest: Fix checkout")
    assert json.loads(rows[0]["metadata_json"])["project"] == "webshop"
    assert "Decimal" in _recall(home, "How did we fix the checkout rounding?")
    assert importer.run("claude-mem", store, home, apply=True, out=_quiet()[1])["new"] == 0


def test_claude_mem_prompts_already_captured_from_claude_code_are_not_doubled(
        tmp_path: Path) -> None:
    home, store = tmp_path / "mem", claude_mem_store(tmp_path / "claude-mem.db")
    dev = memory.DevMemory(home, embedder=None)
    dev.capture(memory.Turn("claude-code", "chat-1", "t1", "", "2025-01-01T10:00:00Z",
                            "Fix the checkout rounding bug in cart.py", "On it."))
    dev.store.close()
    done = importer.run("claude-mem", store, home, apply=True, out=_quiet()[1])
    assert done["already captured from Claude Code"] == 1 and done["new"] == 2


def test_no_facts_keeps_imported_messages_out_of_fact_formation(tmp_path: Path) -> None:
    home, export = tmp_path / "mem", write_chatgpt_zip(tmp_path / "export.zip")
    importer.run("chatgpt", export, home, apply=True, facts=False, out=_quiet()[1])
    dev = memory.DevMemory(home, embedder=None)
    asked: list[Any] = []
    try:
        counts = dev.recall_engine.form_facts(lambda request: asked.append(request) or [],
                                              former="test", roles=("user", "assistant"))
    finally:
        dev.store.close()
    assert asked == [] and counts["batches"] == 0


def test_import_makes_no_network_calls_or_program_starts(tmp_path: Path) -> None:
    home = tmp_path / "mem"
    with netcheck.blocked() as tally:
        importer.run("chatgpt", write_chatgpt_zip(tmp_path / "e.zip"), home, apply=True,
                     out=_quiet()[1])
        importer.run("claude-ai", claude_export(tmp_path / "c"), home, apply=True,
                     out=_quiet()[1])
        importer.run("claude-mem", claude_mem_store(tmp_path / "m.db"), home, apply=True,
                     out=_quiet()[1])
        _recall(home, "Porto lease")
    assert tally.outbound == [] and tally.loopback == [] and tally.programs == []


# -- doctor --network ----------------------------------------------------------------------


def test_the_block_catches_and_counts_real_attempts() -> None:
    with netcheck.blocked() as tally:
        with pytest.raises(OSError):
            urllib.request.urlopen("http://example.invalid/", timeout=1)  # noqa: S310
        with pytest.raises(OSError):  # loopback is let through: refused by the closed port
            socket.create_connection(("127.0.0.1", 9), timeout=1)
        with pytest.raises(OSError):
            import subprocess

            subprocess.run(["codex", "exec", "hi"], check=False)
    assert tally.outbound and set(tally.loopback) == {"127.0.0.1"} and tally.programs == ["codex"]
    socket.getaddrinfo("localhost", None)  # restored afterwards


def test_doctor_network_reports_zero_outbound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              capsys: pytest.CaptureFixture[str]) -> None:
    home = tmp_path / "mem"
    home.mkdir()
    monkeypatch.setattr(memory, "HOME", home)
    result = netcheck.check(home, scratch=tmp_path / "scratch")
    assert result["outbound"] == 0 and result["programs"] == 0 and result["recalled_quote"]
    assert set(result["steps"]) == {"open memory", "capture", "import", "index", "recall"}
    cli.main(["doctor", "--network"])
    printed = capsys.readouterr().out
    assert "0 outbound connections" in printed and "not an audit of the machine" in printed
    assert not (home / "neocore.db").exists()  # the real memory was not touched


def test_doctor_network_names_the_hosted_relevance_scorer(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "mem"
    home.mkdir()
    key = tmp_path / "key.txt"
    key.write_text("sk-or-test", encoding="utf-8")
    (home / "config.json").write_text(json.dumps(
        {"relevance": "filter", "relevance_scorer": "jev", "relevance_key_file": str(key)}),
        encoding="utf-8")
    result = netcheck.check(home, scratch=tmp_path / "scratch")
    assert result["outbound"] > 0 and "openrouter.ai" in result["outbound_hosts"]
    assert any("hosted scorer" in line for line in netcheck.report(result))
