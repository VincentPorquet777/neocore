"""``neocore import``: ChatGPT and Claude.ai exports and a claude-mem store, brought into memory
without model or network calls; and ``neocore doctor --network``."""

from __future__ import annotations

import hashlib
import io
import json
import socket
import sqlite3
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pytest

from neocore import cli, llm
from neocore.assistant import importer, inspector, memory, netcheck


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
    # The scorer must try to reach its host to be counted; the check blocks every connection
    # itself, so nothing leaves.
    monkeypatch.delenv(llm.NO_MODEL)
    result = netcheck.check(home, scratch=tmp_path / "scratch")
    assert result["outbound"] > 0 and "openrouter.ai" in result["outbound_hosts"]
    assert any("hosted scorer" in line for line in netcheck.report(result))


def _connect(home: Path, url: str = "https://memory.example.net") -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "remote.json").write_text(json.dumps({"url": url, "key_file": "x"}),
                                      encoding="utf-8")


def test_doctor_network_reports_a_memory_server_connection(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    home = tmp_path / "mem"
    _connect(home)
    monkeypatch.setattr(memory, "HOME", home)
    result = netcheck.check(home, scratch=tmp_path / "scratch")
    assert result["remote"] == {"url": "https://memory.example.net", "valid": True,
                                "upload": True}
    with pytest.raises(SystemExit) as stopped:
        cli.main(["doctor", "--network"])
    assert stopped.value.code == 1
    printed = capsys.readouterr().out
    assert "memory server https://memory.example.net" in printed
    assert "uploaded to it" in printed and "stay on this machine" not in printed
    _connect(home, url="not a url")
    lines = netcheck.report(netcheck.check(home, scratch=tmp_path / "scratch2"))
    assert any("without a usable server address" in line for line in lines)


# -- review fixes before 0.3.15 ------------------------------------------------------------


def _chat(conversation_id: str, nodes: list[tuple[str, str | None, str, Any, float]],
          current: str, title: str = "") -> dict[str, Any]:
    """A ChatGPT conversation from (id, parent, role, text or content, time) nodes."""
    children: dict[str, list[str]] = {}
    for node_id, parent, *_ in nodes:
        if parent:
            children.setdefault(parent, []).append(node_id)
    mapping = {n[0]: _node(n[0], n[1], children.get(n[0], []), n[2], n[3], n[4]) for n in nodes}
    return {"id": conversation_id, "conversation_id": conversation_id,
            "title": title or conversation_id, "create_time": nodes[0][4],
            "current_node": current, "mapping": mapping}


def _export(path: Path, *chats: dict[str, Any]) -> Path:
    path.write_text(json.dumps(list(chats)), encoding="utf-8")  # a lone surrogate as \\ud83d
    return path


def test_a_reply_to_an_image_only_prompt_is_its_own_turn_and_a_later_export_adds_it(
        tmp_path: Path) -> None:
    t, home = MAY_1_2024, tmp_path / "mem"
    golf = [("u1", None, "user", "My car is a 2015 Golf.", t),
            ("a1", "u1", "assistant", "Noted.", t + 20)]
    first = _export(tmp_path / "one.json", _chat("c-car", golf, "a1"))
    assert importer.run("chatgpt", first, home, apply=True, out=_quiet()[1])["new"] == 2
    screenshot = {"content_type": "multimodal_text",
                  "parts": [{"content_type": "image_asset_pointer", "asset_pointer": "x"}, ""]}
    later = golf + [("u2", "a1", "user", screenshot, t + 86400),
                    ("a2", "u2", "assistant", "That dashboard light is the oil pressure warning.",
                     t + 86400 + 30)]
    second = _export(tmp_path / "two.json", _chat("c-car", later, "a2"))
    done = importer.run("chatgpt", second, home, apply=True, out=_quiet()[1])
    assert done["new"] == 1 and done["already in memory"] == 2
    rows = _rows(home, "SELECT speaker,content,timestamp FROM evidence ORDER BY timestamp")
    assert [(r["speaker"], r["content"]) for r in rows] == [
        ("User", "My car is a 2015 Golf."), ("ChatGPT", "Noted."),
        ("ChatGPT", "That dashboard light is the oil pressure warning.")]
    assert rows[2]["timestamp"] == "2024-05-02T10:00:30+00:00"  # its own date
    # Claude.ai: a prompt that is only a photo opens its own turn the same way.
    found = importer.claude_conversation({"uuid": "c", "name": "x", "chat_messages": [
        {"uuid": "h1", "sender": "human", "text": "Hi"},
        {"uuid": "r1", "sender": "assistant", "text": "Hello"},
        {"uuid": "h2", "sender": "human", "text": "", "files": [{"file_name": "dash.png"}]},
        {"uuid": "r2", "sender": "assistant", "text": "That light is the oil pressure."}]}, {})
    assert [turn.id for turn in importer.turns(found)] == ["h1", "h2"]
    assert found.messages[2].text == ""


def test_a_regenerated_reply_replaces_the_old_one(tmp_path: Path) -> None:
    t, home = MAY_1_2024, tmp_path / "mem"
    question = "What rent did we agree for the Porto flat?"
    asked = [("u", None, "user", question, t),
             ("a1", "u", "assistant", "You agreed 900 euros a month.", t + 10)]
    first = _export(tmp_path / "one.json", _chat("c-rent", asked, "a1"))
    importer.run("chatgpt", first, home, apply=True, out=_quiet()[1])
    regenerated = asked + [("a2", "u", "assistant", "You agreed 1,050 euros a month.", t + 60)]
    second = _export(tmp_path / "two.json", _chat("c-rent", regenerated, "a2"))
    assert importer.run("chatgpt", second, home, out=_quiet()[1])["new"] == 1  # the preview
    assert importer.run("chatgpt", second, home, apply=True, out=_quiet()[1])["new"] == 1
    answer = _recall(home, question)
    assert "1,050 euros" in answer and "900 euros" not in answer
    assert importer.run("chatgpt", second, home, apply=True, out=_quiet()[1])["new"] == 0
    # The chat shown with the first reply again: that one is current again.
    assert importer.run("chatgpt", first, home, apply=True, out=_quiet()[1])["new"] == 1
    assert "900 euros" in _recall(home, question)
    # The current reply forgotten: it stays forgotten, and no older reply takes its place.
    latest = _rows(home, "SELECT evidence_id FROM evidence WHERE json_extract(metadata_json,"
                         "'$.turn_revision_id')='3'")[0]["evidence_id"]
    dev = memory.DevMemory(home, embedder=None)
    dev.store.forget(latest, reason="test")
    dev.store.close()
    again = importer.run("chatgpt", second, home, apply=True, out=_quiet()[1])
    assert again["new"] == 0 and again["forgotten earlier (stay forgotten)"] == 1
    answer = _recall(home, question)
    assert "900 euros" not in answer and "1,050 euros" not in answer


def test_dates_keep_a_turn_whole_so_its_ids_match_a_full_import(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    late = 1714607970  # 2024-05-01 23:59:30 UTC; the reply comes after midnight
    chat = _chat("c-bank", [
        ("u", None, "user", "Which bank is the mortgage with?", late),
        ("a", "u", "assistant", "Your mortgage is with Atlantic Savings, account ending 4411.",
         late + 50)], "a")
    export = _export(tmp_path / "e.json", chat)
    home = tmp_path / "mem"
    monkeypatch.setattr(memory, "HOME", home)
    assert importer.run("chatgpt", export, home, apply=True, out=_quiet()[1])["new"] == 2
    cli.main(["forget", "import:chatgpt:*"])
    for window in ({"since": "2024-05-02"}, {"until": "2024-05-01"}):
        again = importer.run("chatgpt", export, home, apply=True, out=_quiet()[1], **window)
        assert again["new"] == 0 and again["forgotten earlier (stay forgotten)"] == 2
    assert not _rows(home, "SELECT 1 FROM evidence WHERE content LIKE '%Atlantic%'")
    other = tmp_path / "other"
    assert importer.run("chatgpt", export, other, since="2024-05-02", apply=True,
                        out=_quiet()[1])["new"] == 2  # the whole turn, its prompt included
    assert importer.run("chatgpt", export, other, apply=True, out=_quiet()[1])["new"] == 0
    assert _rows(other, "SELECT count(*) n FROM evidence")[0]["n"] == 2


def test_a_broken_character_is_repaired_and_never_stops_the_import(tmp_path: Path) -> None:
    t, home = MAY_1_2024, tmp_path / "mem"
    chats = [_chat(name, [("u", None, "user", text, t), ("a", "u", "assistant", "Noted.", t + 5)],
                   "a", title=title)
             for name, text, title in (
                 ("c1", "The boiler was serviced in May.", "Boiler"),
                 ("c2", "hello \ud83d there", "trunc \ud83d"),  # half of an emoji
                 ("c3", "The gate code is 4471.", "Gate"))]
    export = _export(tmp_path / "e.json", *chats)
    lines: list[bytes] = []
    importer.listing("chatgpt", export, out=lambda line: lines.append(line.encode("utf-8")))
    assert any("trunc �".encode() in line for line in lines)
    assert importer.run("chatgpt", export, home, out=_quiet()[1])["new"] == 6
    assert importer.run("chatgpt", export, home, apply=True, out=_quiet()[1])["new"] == 6
    assert _rows(home, "SELECT content FROM evidence WHERE thread_id='import:chatgpt:c2' "
                       "AND speaker='User'")[0]["content"] == "hello � there"
    # A message whose shape cannot be read is skipped and counted; the rest come in.
    found = importer.claude_conversation({"uuid": "c", "name": "x", "chat_messages": [
        {"uuid": "h1", "sender": "human", "content": ["not a block"]},
        {"uuid": "h2", "sender": "human", "text": "Still here"}]}, {})
    assert [m.text for m in found.messages] == ["Still here"]
    assert found.skipped["unreadable messages"] == 1
    # claude-mem: bytes that are not UTF-8 are read with a replacement character.
    store = claude_mem_store(tmp_path / "claude-mem.db")
    db = sqlite3.connect(store)
    db.execute("UPDATE user_prompts SET prompt_text=CAST(? AS TEXT)", (b"fix caf\xe9 bug",))
    db.commit()
    db.close()
    other = tmp_path / "mem2"
    assert importer.run("claude-mem", store, other, apply=True, out=_quiet()[1])["new"] == 3
    assert _rows(other, "SELECT content FROM evidence WHERE speaker='User'")[0][
        "content"] == "fix caf� bug"


def test_chatgpt_voice_transcripts_are_imported_as_text(tmp_path: Path) -> None:
    t = MAY_1_2024

    def spoken(text: str, direction: str) -> dict[str, Any]:
        return {"content_type": "multimodal_text", "parts": [
            {"content_type": "audio_transcription", "text": text, "direction": direction},
            {"content_type": "audio_asset_pointer", "asset_pointer": "sediment://x"}]}

    voice = _chat("c-voice", [
        ("u", None, "user", spoken("Remind me the gate code is 4471", "in"), t),
        ("a", "u", "assistant", spoken("Got it, the gate code is 4471.", "out"), t + 5),
        ("u2", "a", "user", {"content_type": "multimodal_text", "parts": [
            {"content_type": "real_time_user_audio_video_asset_pointer"}]}, t + 9),
        ("a2", "u2", "assistant", "Sorry, I did not catch that.", t + 12)], "a2")
    found = importer.chatgpt_conversation(voice)
    assert [m.text for m in found.messages] == [
        "Remind me the gate code is 4471", "Got it, the gate code is 4471.", "",
        "Sorry, I did not catch that."]
    assert dict(+found.skipped) == {"voice recordings": 3}
    home = tmp_path / "mem"
    importer.run("chatgpt", _export(tmp_path / "e.json", voice), home, apply=True,
                 out=_quiet()[1])
    assert "4471" in _recall(home, "What is the gate code?")


def test_import_refuses_on_a_device_connected_to_a_memory_server(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    home, export = tmp_path / "mem", write_chatgpt_zip(tmp_path / "export.zip")
    _connect(home)
    monkeypatch.setattr(memory, "HOME", home)
    for extra in (["--yes"], []):
        with pytest.raises(SystemExit) as stopped:
            cli.main(["import", "chatgpt", str(export), *extra])
        assert "memory server" in str(stopped.value.code)
        assert "on the server" in str(stopped.value.code)
    assert not (home / "neocore.db").exists()
    cli.main(["import", "chatgpt", str(export), "--list"])  # reading the export still works
    assert "c-porto-1234" in capsys.readouterr().out


# -- review fixes before 0.3.15, round 2 ---------------------------------------------------

ASIDE = "no longer shown in the chat (set aside)"
BACK = "shown in the chat again (back in recall)"


def _forget(home: Path, evidence_id: str) -> None:
    dev = memory.DevMemory(home, embedder=None)
    dev.store.forget(evidence_id, reason="test")
    dev.store.close()


def test_a_forgotten_older_reply_never_comes_back_from_any_export_branch_or_window(
        tmp_path: Path) -> None:
    t, home = MAY_1_2024, tmp_path / "mem"
    question = "What rent did we agree for the Porto flat?"
    asked = [("u", None, "user", question, t),
             ("a1", "u", "assistant", "You agreed 900 euros a month.", t + 10)]
    first = _export(tmp_path / "one.json", _chat("c-rent", asked, "a1"))
    importer.run("chatgpt", first, home, apply=True, out=_quiet()[1])
    both = asked + [("a2", "u", "assistant", "You agreed 1,050 euros a month.", t + 60)]
    second = _export(tmp_path / "two.json", _chat("c-rent", both, "a2"))
    assert importer.run("chatgpt", second, home, apply=True, out=_quiet()[1])["new"] == 1
    # The superseded first reply is forgotten; then the chat is switched back to it.
    _forget(home, _rows(home, "SELECT evidence_id FROM evidence WHERE content LIKE '%900%'")[0][
        "evidence_id"])
    switched = _export(tmp_path / "three.json", _chat("c-rent", both, "a1"))
    for export in (first, switched):
        for window in ({}, {"since": "2024-05-01"}, {"until": "2024-05-01"}):
            assert importer.run("chatgpt", export, home, out=_quiet()[1], **window)["new"] == 0
            again = importer.run("chatgpt", export, home, apply=True, out=_quiet()[1], **window)
            assert again["new"] == 0 and again["forgotten earlier (stay forgotten)"] == 1
    assert not _rows(home, "SELECT 1 FROM evidence WHERE content LIKE '%900%'")
    # The chat shows neither reply now: the forgotten one stays out, the other is set aside.
    answer = _recall(home, question)
    assert "900 euros" not in answer and "1,050 euros" not in answer


def test_a_prompt_with_no_words_opens_its_turn_but_stores_nothing_to_recall(
        tmp_path: Path) -> None:
    t, home = MAY_1_2024, tmp_path / "mem"
    image = {"content_type": "multimodal_text",
             "parts": [{"content_type": "image_asset_pointer", "asset_pointer": "x"}]}
    voice = {"content_type": "multimodal_text",
             "parts": [{"content_type": "audio_asset_pointer", "asset_pointer": "y"}]}
    chat = _chat("c-shots", [
        ("u1", None, "user", "My car is a 2015 Golf.", t),
        ("a1", "u1", "assistant", "Noted.", t + 5),
        ("u2", "a1", "user", image, t + 60),
        ("a2", "u2", "assistant", "That light is the oil pressure warning.", t + 65),
        ("u3", "a2", "user", {"content_type": "text", "parts": [""]}, t + 120),
        ("a3", "u3", "assistant", "That is the service invoice for the Golf.", t + 125),
        ("u4", "a3", "user", voice, t + 180),
        ("a4", "u4", "assistant", "Sorry, I did not catch that.", t + 185),
        ("u5", "a4", "user", image, t + 240)], "u5")  # a lone screenshot ends the chat
    chat["mapping"]["u3"]["message"]["metadata"] = {"attachments": [{"name": "invoice.pdf"}]}
    done = importer.run("chatgpt", _export(tmp_path / "e.json", chat), home, apply=True,
                        out=_quiet()[1])
    assert done["new"] == 5
    rows = _rows(home, "SELECT speaker,content,metadata_json FROM evidence ORDER BY timestamp")
    assert [(r["speaker"], json.loads(r["metadata_json"])["turn_id"]) for r in rows] == [
        ("User", "u1"), ("ChatGPT", "u1"), ("ChatGPT", "u2"), ("ChatGPT", "u3"),
        ("ChatGPT", "u4")]  # each reply keeps its own turn; no row stands in for a prompt
    assert not any(r["content"].startswith("[") for r in rows)
    # Claude.ai: a prompt that is only a file is not stored either.
    folder = tmp_path / "claude"
    folder.mkdir()
    (folder / "conversations.json").write_text(json.dumps([{
        "uuid": "c", "name": "x", "chat_messages": [
            {"uuid": "h1", "sender": "human", "text": "", "files": [{"file_name": "dash.png"}]},
            {"uuid": "r1", "sender": "assistant", "text": "That light is the oil pressure."}]}]),
        encoding="utf-8")
    assert importer.run("claude-ai", folder, home, apply=True, out=_quiet()[1])["new"] == 1
    # Only real words reach recall and the facts background syncs form (from user rows).
    assert [r["content"] for r in _rows(home, "SELECT content FROM evidence "
                                              "WHERE speaker='User'")] == ["My car is a 2015 Golf."]
    assert "[image]" not in _recall(home, "image screenshot photo file voice")


def test_an_edited_prompt_sets_the_old_branch_aside_and_showing_it_again_brings_it_back(
        tmp_path: Path) -> None:
    t, home = MAY_1_2024, tmp_path / "mem"
    old = [("u1", None, "user", "We signed the lease on the flat in Porto today.", t),
           ("a1", "u1", "assistant", "Congratulations on Porto!", t + 10),
           ("u2a", "a1", "user", "The rent is 900 euros a month.", t + 20),
           ("a2a", "u2a", "assistant", "Noted: 900 euros.", t + 30),
           ("u3a", "a2a", "user", "The deposit is two months of rent.", t + 40),
           ("a3a", "u3a", "assistant", "So the deposit is 1,800 euros.", t + 50)]
    both = old + [("u2b", "a1", "user", "The rent is 950 euros a month.", t + 86400 * 3),
                  ("a2b", "u2b", "assistant", "Noted: 950 euros.", t + 86400 * 3 + 10)]
    question = "How much is the rent for the Porto flat, and the deposit?"
    assert importer.run("chatgpt", _export(tmp_path / "one.json", _chat("c-porto", old, "a3a")),
                        home, apply=True, out=_quiet()[1])["new"] == 6
    edited = _export(tmp_path / "two.json", _chat("c-porto", both, "a2b"))
    preview = importer.run("chatgpt", edited, home, out=_quiet()[1])
    assert preview["new"] == 2 and preview[ASIDE] == 4
    done = importer.run("chatgpt", edited, home, apply=True, out=_quiet()[1])
    assert done["new"] == 2 and done[ASIDE] == 4
    answer = _recall(home, question)
    assert "950 euros" in answer and "900 euros" not in answer and "1,800" not in answer
    assert _rows(home, "SELECT count(*) n FROM evidence")[0]["n"] == 8  # kept, not deleted
    again = importer.run("chatgpt", edited, home, apply=True, out=_quiet()[1])
    assert again["new"] == 0 and ASIDE not in again and BACK not in again
    # Dates that leave turns out never set aside what the chat still shows.
    for window in ({"since": "2024-05-04"}, {"until": "2024-05-01"}):
        dated = importer.run("chatgpt", edited, home, apply=True, out=_quiet()[1], **window)
        assert ASIDE not in dated and BACK not in dated
    assert "950 euros" in _recall(home, question)
    assert "signed the lease" in _recall(home, "When did we sign the lease?")
    # A message the user withdrew is theirs: no import brings it back.
    withdrawn = _rows(home, "SELECT evidence_id FROM evidence WHERE content LIKE 'Noted: 950%'")
    dev = memory.DevMemory(home, embedder=None)
    dev.store.revoke(withdrawn[0]["evidence_id"], reason="test")
    dev.store.close()
    # The chat switched back to the first branch: it comes back, the edit is set aside.
    switched = _export(tmp_path / "three.json", _chat("c-porto", both, "a3a"))
    back = importer.run("chatgpt", switched, home, apply=True, out=_quiet()[1])
    assert back["new"] == 0 and back[BACK] == 4 and back[ASIDE] == 1
    answer = _recall(home, question)
    assert "900 euros" in answer and "1,800" in answer and "950 euros" not in answer
    importer.run("chatgpt", edited, home, apply=True, out=_quiet()[1])
    assert "Noted: 950" not in _recall(home, question)
    # Claude.ai edits fork the same way.
    folder = tmp_path / "claude"
    folder.mkdir()
    root = "00000000-0000-4000-8000-000000000000"

    def claude(leaf: str) -> Path:
        (folder / "conversations.json").write_text(json.dumps([{
            "uuid": "cl-boiler", "name": "Boiler", "current_leaf_message_uuid": leaf,
            "chat_messages": [
                {"uuid": "q1", "sender": "human", "text": "The boiler is a Vaillant ecoTEC.",
                 "parent_message_uuid": root, "created_at": "2025-03-02T08:00:00Z"},
                {"uuid": "r1", "sender": "assistant", "text": "Noted, a Vaillant.",
                 "parent_message_uuid": "q1", "created_at": "2025-03-02T08:00:05Z"},
                {"uuid": "q2", "sender": "human", "text": "The boiler is a Worcester Bosch.",
                 "parent_message_uuid": root, "created_at": "2025-03-03T08:00:00Z"},
                {"uuid": "r2", "sender": "assistant", "text": "Noted, a Worcester Bosch.",
                 "parent_message_uuid": "q2", "created_at": "2025-03-03T08:00:05Z"}]}]),
            encoding="utf-8")
        return folder

    other = tmp_path / "mem-claude"
    assert importer.run("claude-ai", claude("r1"), other, apply=True, out=_quiet()[1])["new"] == 2
    forked = importer.run("claude-ai", claude("r2"), other, apply=True, out=_quiet()[1])
    assert forked["new"] == 2 and forked[ASIDE] == 2
    answer = _recall(other, "Which boiler do I have?")
    assert "Worcester" in answer and "Vaillant" not in answer


def test_a_shown_turn_left_out_by_the_dates_is_never_set_aside(tmp_path: Path) -> None:
    t, home = MAY_1_2024, tmp_path / "mem"
    asked = [("u", None, "user", "What rent did we agree for the Porto flat?", t),
             ("a1", "u", "assistant", "You agreed 900 euros a month.", t + 10)]
    importer.run("chatgpt", _export(tmp_path / "one.json", _chat("c-rent", asked, "a1")), home,
                 apply=True, out=_quiet()[1])
    regenerated = asked + [("a2", "u", "assistant", "You agreed 1,050 euros a month.", t + 60)]
    export = _export(tmp_path / "two.json", _chat("c-rent", regenerated, "a2"))
    # The turn is on the shown branch but outside the dates: this import leaves it alone.
    dated = importer.run("chatgpt", export, home, since="2024-06-01", apply=True,
                         out=_quiet()[1])
    assert dated["conversations"] == 0 and ASIDE not in dated
    assert "900 euros" in _recall(home, "What rent did we agree?")
    assert importer.run("chatgpt", export, home, apply=True, out=_quiet()[1])["new"] == 1
    assert "1,050 euros" in _recall(home, "What rent did we agree?")


# -- review fixes before 0.3.15, round 3 ---------------------------------------------------

WITHDRAWN = "withdrawn earlier (stay withdrawn)"


def _porto(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A chat imported three times: its first branch, after the rent prompt was edited, and
    switched back to the first branch."""
    t = MAY_1_2024
    first = [("u1", None, "user", "We signed the lease on the flat in Porto today.", t),
             ("a1", "u1", "assistant", "Congratulations on Porto!", t + 10),
             ("u2a", "a1", "user", "The rent is 900 euros a month.", t + 20),
             ("a2a", "u2a", "assistant", "Noted: 900 euros.", t + 30)]
    both = first + [("u2b", "a1", "user", "The rent is 950 euros a month.", t + 86400),
                    ("a2b", "u2b", "assistant", "Noted: 950 euros.", t + 86400 + 10)]
    return (_export(tmp_path / "one.json", _chat("c-porto", first, "a2a")),
            _export(tmp_path / "two.json", _chat("c-porto", both, "a2b")),
            _export(tmp_path / "three.json", _chat("c-porto", both, "a2a")))


def _with_model(home: Path) -> Path:
    home.mkdir()
    (home / "config.json").write_text(json.dumps({"llm": "claude"}), encoding="utf-8")
    return home


def _offered(home: Path) -> list[str]:
    """What the next background sync would send to the model to form facts from."""
    dev = memory.DevMemory(home, embedder=None)
    asked: list[str] = []
    try:
        dev.recall_engine.refresh()
        dev.recall_engine.form_facts(
            lambda request: asked.extend(e["text"] for e in request["evidence"]) or [],
            former="test", roles=("user", "assistant"))
    finally:
        dev.store.close()
    return sorted(asked)


@pytest.mark.parametrize("edit_facts", [True, False])
def test_no_facts_stays_with_a_turn_that_is_set_aside_and_comes_back(
        tmp_path: Path, edit_facts: bool) -> None:
    home = _with_model(tmp_path / "mem")
    one, edited, switched = _porto(tmp_path)
    importer.run("chatgpt", one, home, apply=True, facts=False, out=_quiet()[1])
    importer.run("chatgpt", edited, home, apply=True, facts=edit_facts, out=_quiet()[1])
    for apply in (False, True):  # the chat switched back, previewed then imported, facts on
        lines, out = _quiet()
        done = importer.run("chatgpt", switched, home, apply=apply, out=out)
        assert done["new"] == 0 and done[BACK] == 2 and done[ASIDE] == 2
        assert not any(line.startswith("Facts:") for line in lines)
    assert "900 euros" in _recall(home, "How much is the rent?")
    assert _offered(home) == []  # no model call for anything imported with --no-facts
    # Withdrawn by hand, a --no-facts message keeps its mark for when it is restored.
    kept = _rows(home, "SELECT evidence_id FROM evidence WHERE content LIKE 'We signed%'")
    dev = memory.DevMemory(home, embedder=None)
    dev.store.revoke(kept[0]["evidence_id"], reason="test")
    dev.recall_engine.refresh()
    dev.store.close()
    assert _rows(home, "SELECT status FROM recall_fact_formed WHERE evidence_id=?",
                 (kept[0]["evidence_id"],))[0]["status"] == "skipped"


def test_facts_of_a_turn_that_comes_back_are_formed_again_and_the_import_says_so(
        tmp_path: Path) -> None:
    home = _with_model(tmp_path / "mem")
    one, edited, switched = _porto(tmp_path)
    importer.run("chatgpt", one, home, apply=True, out=_quiet()[1])
    assert len(_offered(home)) == 4  # a background sync formed its facts
    importer.run("chatgpt", edited, home, apply=True, out=_quiet()[1])
    assert _offered(home) == ["Noted: 950 euros.", "The rent is 950 euros a month."]
    lines, out = _quiet()
    done = importer.run("chatgpt", switched, home, apply=True, out=out)
    assert done["new"] == 0 and done[BACK] == 2
    facts = [line for line in lines if line.startswith("Facts:")]
    assert len(facts) == 1 and "messages back in recall with claude" in facts[0]
    # Its facts went when it was set aside: the next sync forms them again, as it said.
    assert _offered(home) == ["Noted: 900 euros.", "The rent is 900 euros a month."]


def test_a_withdrawn_reply_stays_withdrawn_when_the_chat_shows_it_again(tmp_path: Path) -> None:
    t, home = MAY_1_2024, tmp_path / "mem"
    question = "What rent did we agree for the Porto flat?"
    asked = [("u", None, "user", question, t),
             ("a1", "u", "assistant", "You agreed 900 euros a month.", t + 10)]
    importer.run("chatgpt", _export(tmp_path / "one.json", _chat("c-rent", asked, "a1")), home,
                 apply=True, out=_quiet()[1])
    both = asked + [("a2", "u", "assistant", "You agreed 1,050 euros a month.", t + 60)]
    regenerated = _export(tmp_path / "two.json", _chat("c-rent", both, "a2"))
    assert importer.run("chatgpt", regenerated, home, apply=True, out=_quiet()[1])["new"] == 1
    # The user withdraws the first reply; then the chat is switched back to it.
    first = _rows(home, "SELECT evidence_id FROM evidence WHERE content LIKE '%900%'")
    dev = memory.DevMemory(home, embedder=None)
    dev.store.revoke(first[0]["evidence_id"], reason="test", by="user")
    dev.store.close()
    switched = _export(tmp_path / "three.json", _chat("c-rent", both, "a1"))
    for apply in (False, True):
        done = importer.run("chatgpt", switched, home, apply=apply, out=_quiet()[1])
        assert done["new"] == 0 and done[WITHDRAWN] == 1 and done[ASIDE] == 1
        assert done["already in memory"] == 1  # the question
    assert _rows(home, "SELECT count(*) n FROM evidence")[0]["n"] == 3  # no copy of it
    answer = _recall(home, question)
    assert "900 euros" not in answer and "1,050 euros" not in answer
    again = importer.run("chatgpt", switched, home, apply=True, out=_quiet()[1])
    assert again["new"] == 0 and ASIDE not in again and BACK not in again
    # The regenerated reply shown again comes back; the withdrawn one stays out.
    back = importer.run("chatgpt", regenerated, home, apply=True, out=_quiet()[1])
    assert back["new"] == 0 and back[BACK] == 1
    answer = _recall(home, question)
    assert "1,050 euros" in answer and "900 euros" not in answer


def _switched_back(tmp_path: Path) -> tuple[str, Path, Path, Path]:
    """A reply, regenerated, then the chat switched back to the first reply."""
    t = MAY_1_2024
    question = "What rent did we agree for the Porto flat?"
    asked = [("u", None, "user", question, t),
             ("a1", "u", "assistant", "You agreed 900 euros a month.", t + 10)]
    both = asked + [("a2", "u", "assistant", "You agreed 1,050 euros a month.", t + 60)]
    return (question, _export(tmp_path / "one.json", _chat("c-rent", asked, "a1")),
            _export(tmp_path / "two.json", _chat("c-rent", both, "a2")),
            _export(tmp_path / "three.json", _chat("c-rent", both, "a1")))


def _held_900(home: Path) -> list[str]:
    return [str(r["revision"]) for r in _rows(
        home, "SELECT json_extract(metadata_json,'$.turn_revision_id') AS revision FROM evidence "
              "WHERE content LIKE '%900%' ORDER BY revision")]


def test_a_reply_switched_back_to_is_stored_once_and_forgetting_it_forgets_it_all(
        tmp_path: Path) -> None:
    """e1, e2, e3: the first reply, regenerated, then switched back to. The switch stored the
    first reply again as revision 3 beside revision 1, two rows of one message; forgetting the
    one shown left the other. Revision 3 replaces revision 1 now, with its fact and its formed
    mark, and the forget takes every row made from that export message."""
    from neocore.assistant import inspector

    home = _with_model(tmp_path / "mem")
    question, first, second, third = _switched_back(tmp_path)
    importer.run("chatgpt", first, home, apply=True, out=_quiet()[1])
    assert len(_offered(home)) == 2  # a background sync formed facts from both messages
    old = _rows(home, "SELECT evidence_id FROM evidence WHERE content LIKE '%900%'")[0][0]
    dev = memory.DevMemory(home, embedder=None)
    fact = dev.recall_engine.add_fact("The Porto flat rent is 900 euros a month.", [old],
                                      former="test")
    dev.store.close()
    importer.run("chatgpt", second, home, apply=True, out=_quiet()[1])
    assert _offered(home) == ["You agreed 1,050 euros a month."]
    assert importer.run("chatgpt", third, home, apply=True, out=_quiet()[1])["new"] == 1
    assert _held_900(home) == ["3"]  # one row: the newest revision
    now = _rows(home, "SELECT evidence_id FROM evidence WHERE content LIKE '%900%'")[0][0]
    assert [r[0] for r in _rows(home, "SELECT evidence_id FROM recall_fact_sources WHERE "
                                      "fact_id=?", (fact,))] == [now]
    assert _offered(home) == []  # its facts were formed already: no second model call
    answer = _recall(home, question)
    assert "900 euros" in answer and "1,050 euros" not in answer
    assert importer.run("chatgpt", third, home, apply=True, out=_quiet()[1])["new"] == 0
    assert _held_900(home) == ["3"]

    inspector.apply(home, "forget", now, reason="private")
    assert _held_900(home) == [] and not _rows(home, "SELECT 1 FROM recall_facts WHERE "
                                                     "fact_id=?", (fact,))
    for export in (first, third):
        again = importer.run("chatgpt", export, home, apply=True, out=_quiet()[1])
        assert again["new"] == 0 and again["forgotten earlier (stay forgotten)"] == 1
    assert _held_900(home) == [] and "900 euros" not in _recall(home, question)


@pytest.mark.parametrize("forgotten", ["1", "3"])
def test_rows_an_older_version_stored_twice_are_all_forgotten(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forgotten: str) -> None:
    """A memory imported with 0.3.14 holds both rows of a reply switched back to (revisions 1
    and 3, from the same export message). Forgetting either one forgets both."""
    home = tmp_path / "mem"
    question, first, second, third = _switched_back(tmp_path)
    with monkeypatch.context() as patch:  # not monkeypatch.undo(): the conftest guard stays
        patch.setattr(importer, "_replace_older", lambda *args: None)  # 0.3.14
        for export in (first, second, third):
            importer.run("chatgpt", export, home, apply=True, out=_quiet()[1])
    assert _held_900(home) == ["1", "3"]
    which = _rows(home, "SELECT evidence_id FROM evidence WHERE content LIKE '%900%' AND "
                        "json_extract(metadata_json,'$.turn_revision_id')=?", (forgotten,))[0][0]
    dev = inspector.open_memory(home)
    try:
        assert len(inspector.plan(dev, "forget", which)["messages"]) == 2  # the plan says so
    finally:
        dev.store.close()
    inspector.apply(home, "forget", which, reason="private")
    assert _held_900(home) == []
    assert _rows(home, "SELECT count(*) FROM evidence WHERE content LIKE '%1,050%'")[0][0] == 1
    assert "900 euros" not in _recall(home, question)


# -- review fixes before 0.3.15, round 5 ---------------------------------------------------


def test_finding_the_copies_of_a_long_imported_chat_reads_it_once(tmp_path: Path) -> None:
    """Forget, its plan and its dry run look for other rows made from the same export message.
    That compared every row of a chat with every other: 5,000 messages took 57 s, these
    3,000 about 14 s."""
    t, nodes, parent = MAY_1_2024, [], None
    for k in range(1500):
        for role in ("user", "assistant"):
            node = f"{role[0]}{k}"
            nodes.append((node, parent, role, f"{role} line {k} about topic {k % 97}",
                          t + 2 * k + (role == "assistant")))
            parent = node
    home = tmp_path / "mem"
    importer.run("chatgpt", _export(tmp_path / "long.json", _chat("c-long", nodes, str(parent))),
                 home, apply=True, facts=False, out=_quiet()[1])
    dev = memory.DevMemory(home, embedder=None)
    try:
        ids = [str(r["evidence_id"]) for r in dev.store.rows("SELECT evidence_id FROM evidence")]
        started = time.perf_counter()
        assert inspector.same_export(dev, ids) == sorted(ids) and len(ids) == 3000
        assert time.perf_counter() - started < 2.0
    finally:
        dev.store.close()


def test_a_reply_switched_back_to_keeps_its_no_facts_mark_and_the_import_says_so(
        tmp_path: Path) -> None:
    """Imported with --no-facts, regenerated, then switched back to: the reply stored again is
    the same message and keeps its mark. Only the regenerated reply is new text, counted by the
    import's Facts line and offered to the model."""
    home = _with_model(tmp_path / "mem")
    _, one, regenerated, switched = _switched_back(tmp_path)
    importer.run("chatgpt", one, home, apply=True, facts=False, out=_quiet()[1])
    lines, out = _quiet()
    assert importer.run("chatgpt", regenerated, home, apply=True, out=out)["new"] == 1
    assert [line for line in lines if line.startswith("Facts:")] == [
        "Facts: later background syncs form facts from new messages with claude, a few "
        "batches per sync (model calls, none during the import). --no-facts keeps these out "
        "of that."]
    for apply in (False, True):  # previewed, then imported, facts on
        lines, out = _quiet()
        assert importer.run("chatgpt", switched, home, apply=apply, out=out)["new"] == 1
        assert [line for line in lines if line.startswith("Facts:")] == [
            "Facts: 1 messages the chat shows again keep the --no-facts mark an earlier import "
            "gave them; no facts are formed from them."]
    assert {r["status"] for r in _rows(
        home, "SELECT f.status FROM evidence e JOIN recall_fact_formed f USING(evidence_id) "
              "WHERE e.content LIKE '%900%'")} == {"skipped"}
    assert _offered(home) == ["You agreed 1,050 euros a month."]
