"""``neocore inspect`` / ``neocore viewer``: why the assistant said it, the derived cascade on
correct and forget, the receipt after reopening, and the local page's guard. No model call."""

from __future__ import annotations

import http.client
import json
import os
import re
import subprocess
import sys
import threading
from argparse import Namespace
from pathlib import Path

import pytest

from neocore import cli
from neocore.assistant import changes, hygiene, inspector, memory, profile, validity, viewer
from neocore.assistant import filter as dev_filter
from neocore.assistant import sleep as dev_sleep

QUESTION = "which port does the memory server listen on"
WRONG = "The memory server listens on port 8793."
RIGHT = "The memory server listens on port 8795."
_PORT = re.compile(r"(?<![\w-])8793(?![\w-])")


def says_port(text: str) -> bool:
    """The forgotten port as a number of its own: ids and timestamps such as
    ``...T150242087938-982bbd`` contain the digits by chance."""
    return bool(_PORT.search(text))


def _ids(dev: memory.DevMemory, thread: str) -> dict[str, str]:
    return {str(r["role"]): str(r["evidence_id"]) for r in dev.store.rows(
        "SELECT evidence_id,json_extract(metadata_json,'$.experience_role') AS role FROM "
        "evidence WHERE thread_id=?", (thread,))}


def _world(home: Path) -> dict[str, str]:
    """One wrong message with several facts formed from it, the same claim formed again from
    another chat (sleep judged the first one its duplicate), an older fact the wrong one had
    replaced, a briefing built on it, a date range and local copies quoting it."""
    dev = memory.DevMemory(home, embedder=None)
    dev.capture(memory.Turn("codex", "s1", "t1", "/work/app", "2026-11-10T09:00:00Z",
                            "Which port does the memory server listen on?",
                            "The memory server listens on port 8793. Restart it after deploys."))
    dev.capture(memory.Turn("claude-code", "s2", "t2", "/work/app", "2026-11-12T09:00:00Z",
                            "Remind me about the memory server",
                            "Earlier notes put the memory server on the old port."))
    dev.capture(memory.Turn("codex", "s0", "t0", "/work/app", "2026-11-01T09:00:00Z",
                            "Old setup notes", "The memory server used port 8700 back then."))
    s1, s2, s0 = _ids(dev, "codex:s1"), _ids(dev, "claude-code:s2"), _ids(dev, "codex:s0")
    engine = dev.recall_engine
    a = engine.add_fact(WRONG, [s1["assistant"]], former="test")
    b = engine.add_fact("Restart the memory server on port 8793 after every deploy.",
                        [s1["assistant"]], former="test")
    c = engine.add_fact("Memory server port: 8793 (from the setup notes).", [s2["assistant"]],
                        former="test")
    old = engine.add_fact("The memory server used port 8700.", [s0["assistant"]], former="test")
    assert a and b and c and old
    now = "2026-11-13T00:00:00Z"
    (home / "sleep.json").write_text(json.dumps({"facts": {
        a: ["duplicate", c, now],        # sleep kept C as the one copy of this claim
        old: ["superseded", c, now],     # and C replaced the 8700 fact
    }}), encoding="utf-8")
    profile._write(home, {"internal": {"text": "the owner's memory server is on 8793.",
                                       "inputs": [{"fact_id": c}, {"fact_id": b}]}})
    validity.set_range(home, b, start="2026-11-10")
    (home / "pending.jsonl").write_text(json.dumps({
        "prompt": "x", "ids": [s1["assistant"]], "kinds": ["excerpt"],
        "texts": ["The memory server listens on port 8793. Restart it after deploys."]}) + "\n"
        + json.dumps({"prompt": "y", "ids": ["other"], "kinds": ["fact"],
                      "texts": ["Something else entirely, unrelated to ports."]}) + "\n",
        encoding="utf-8")
    engine.backfill(None)
    dev.store.close()
    return {"wrong": s1["assistant"], "user1": s1["user"], "twin_message": s2["assistant"],
            "a": a, "b": b, "c": c, "old": old}


def _recall(home: Path, question: str = QUESTION) -> dict[str, object]:
    return inspector.fresh_recall(home, question, ["internal"])


def test_recall_logs_ids_and_the_question_never_the_memory(tmp_path: Path) -> None:
    w = _world(tmp_path)
    dev = memory.DevMemory(tmp_path, embedder=None)
    text = dev.recall(QUESTION, host="codex", exclude_session="s9")
    assert "8793" in text
    [logged] = inspector.answers(tmp_path)
    assert logged["host"] == "codex" and logged["prompt"] == QUESTION
    assert {i["id"] for i in logged["items"]} & {w["wrong"], w["a"], w["b"], w["c"]}
    assert not says_port((tmp_path / inspector.LOG).read_text(encoding="utf-8"))
    assert inspector.answer(tmp_path, "last")["id"] == logged["id"]
    assert inspector.answer(tmp_path, logged["id"][:10])["id"] == logged["id"]

    dev.config["answer_log"] = False
    dev.recall(QUESTION + " again", host="codex", exclude_session="s8")
    assert len(inspector.answers(tmp_path)) == 1
    dev.store.close()


def test_imported_messages_are_labelled_by_their_source(tmp_path: Path) -> None:
    dev = memory.DevMemory(tmp_path, embedder=None)
    try:
        imported = dev.store.capture("We signed the lease in Porto.", role="user",
                                     thread_id="import:chatgpt:abc123", turn_id="u1")
        live = dev.store.capture("Deploy on Friday.", role="user", thread_id="claude-code:s1",
                                 turn_id="t1")
        assert imported and live
        found = inspector._messages(dev, [imported, live])
    finally:
        dev.store.close()
    assert (found[imported]["host"], found[imported]["host_label"],
            found[imported]["session"]) == ("import:chatgpt", "ChatGPT (imported)", "abc123")
    assert (found[live]["host"], found[live]["host_label"], found[live]["session"]) == (
        "claude-code", "Claude Code", "s1")


def test_the_derivation_tree_shows_source_facts_twins_replaced_and_briefing(
        tmp_path: Path) -> None:
    w = _world(tmp_path)
    dev = inspector.open_memory(tmp_path)
    [message] = inspector.explain(dev, [{"kind": "excerpt", "id": w["wrong"],
                                         "spans": [[0, 39]]}])
    assert message["text"] == WRONG and message["state"] == "active"
    src = message["source"]
    assert (src["conversation"], src["host"], src["project"], src["role"]) == (
        "codex:s1", "codex", "app", "assistant")
    facts = {f["id"]: f for f in message["facts"]}
    assert set(facts) == {w["a"], w["b"]}
    assert facts[w["a"]]["state"] == "duplicate"
    assert [t["id"] for t in facts[w["a"]]["same_claim"]] == [w["c"]]
    assert facts[w["b"]]["holds"]["from"] == "2026-11-10"
    assert message["briefings"] == ["internal"]

    [fact] = inspector.explain(dev, [{"kind": "fact", "id": w["c"]}])
    assert fact["state"] == "current"
    assert [s["id"] for s in fact["sources"]] == [w["twin_message"]]
    assert "old port" in fact["sources"][0]["text"]
    assert [o["id"] for o in fact["replaced"]] == [w["old"]]
    assert fact["briefings"] == ["internal"]
    [brief] = inspector.explain(dev, [{"kind": "briefing", "id": "profile:internal"}])
    assert brief["facts_used"] == 2

    shown = inspector.inspect(dev, question=QUESTION)
    assert shown["source"] == "fresh" and shown["model_calls"] == 0
    assert {i["id"] for i in shown["supplied"]} & {w["wrong"], w["c"], w["a"], w["b"]}
    assert any(o["status"] == "not verified" and "Hermes" in o["detail"]
               for o in shown["outside"])
    dev.store.close()


def test_hindsight_one_source_several_facts_corrected_none_come_back(tmp_path: Path) -> None:
    """The failure Hindsight reported: correct the source, and facts derived from it (and the
    same claim formed again elsewhere) keep being recalled. Here none come back: not right
    after, not from a reopened memory, not after the whole index is rebuilt."""
    w = _world(tmp_path)
    stale = {w["wrong"], w["a"], w["b"], w["c"]}
    before = _recall(tmp_path)
    assert stale & set(before["ids"])

    dev = inspector.open_memory(tmp_path)
    planned = inspector.plan(dev, "correct", w["wrong"])
    assert {f["id"] for f in planned["facts"]} == {w["a"], w["b"]}
    assert [f["id"] for f in planned["same_claim"]] == [w["c"]]
    assert planned["replaced_facts"] == [w["old"]] and planned["briefings"] == ["internal"]
    review = " ".join(r["why"] for r in planned["review"])
    assert "said the same thing" in review and "other side of the same turn" in review
    dev.store.close()

    receipt = inspector.apply(tmp_path, "correct", w["wrong"], to=RIGHT, reason="moved",
                              question=QUESTION)
    check = receipt["check"]
    assert check["holds"] and check["reopened"] and not check["came_back"]
    assert not stale & set(receipt["after"]["ids"])
    assert "8795" in receipt["after"]["rendered"]
    change = receipt["change"]
    assert change["same_claim"] == [w["c"]] and change["briefings_removed"] == ["internal"]
    assert dev_sleep.replacements(tmp_path)[w["old"]] == change["correction"]["fact"]

    # A new process, the whole index thrown away and built again: still none of them.
    again = inspector.open_memory(tmp_path)
    inspector.full_reindex(again)
    rendered = again.recall(QUESTION, host="claude-code", exclude_session="new")
    again.store.close()
    for text in (WRONG, "Restart the memory server on port 8793 after every deploy.",
                 "Memory server port: 8793 (from the setup notes)."):
        assert text not in rendered
    assert "8700" not in rendered  # the older fact did not resurface as current either
    assert "8795" in rendered
    assert not stale & set(_recall(tmp_path)["ids"])

    # A correction withdraws; undo brings everything back.
    dev = memory.DevMemory(tmp_path, embedder=None)
    result = changes.undo(dev, change["undo"])
    assert result["messages_restored"] == 1 and result["facts_restored"] == 3
    assert dev.store.state(w["wrong"]) == "active"
    assert profile._read(tmp_path)["internal"]["inputs"][0]["fact_id"] == w["c"]
    dev.store.close()


def test_forget_cascades_scrubs_copies_and_is_permanent(tmp_path: Path) -> None:
    w = _world(tmp_path)
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.recall("The memory server listens on port 8793, right?", host="codex",
               exclude_session="s9")
    dev.store.close()
    receipt = inspector.apply(tmp_path, "forget", w["wrong"], reason="wrong port",
                              question=QUESTION)
    assert receipt["check"]["holds"]
    dev = inspector.open_memory(tmp_path)
    assert not dev.store.rows("SELECT 1 FROM evidence WHERE evidence_id=?", (w["wrong"],))
    assert inspector._states(dev, [w["wrong"]]) == {w["wrong"]: "forgotten"}
    gone = dev.store.rows("SELECT fact_id FROM recall_facts WHERE fact_id IN (?,?,?)",
                          (w["a"], w["b"], w["c"]))
    assert not gone
    assert receipt["change"]["review_replaced"] == [w["old"]]  # nothing replaces it: review
    assert profile._read(tmp_path) == {} and validity.load(tmp_path) == {}
    pending = (tmp_path / "pending.jsonl").read_text(encoding="utf-8")
    assert not says_port(pending) and "unrelated" in pending
    [logged] = inspector.answers(tmp_path)
    assert logged["prompt"] == "" and logged["prompt_forgotten"]
    assert receipt["change"]["undo"].startswith("permanent")
    assert not any(r.get("what") == "inspector: forget" for r in changes.runs(tmp_path))
    dev.store.close()


def test_correcting_a_fact_alone_keeps_its_messages_and_lists_them(tmp_path: Path) -> None:
    w = _world(tmp_path)
    receipt = inspector.apply(tmp_path, "correct", w["a"], to=RIGHT, sources=False,
                              question=QUESTION)
    change = receipt["change"]
    assert change["withdrawn_messages"] == [] and change["withdrawn_facts"] == [w["a"]]
    assert change["same_claim"] == [w["c"]]
    assert any(w["wrong"] in (r.get("ids") or []) for r in change["review"])
    dev = inspector.open_memory(tmp_path)
    assert dev.store.state(w["wrong"]) == "active"
    assert dev.store.rows("SELECT 1 FROM recall_facts WHERE fact_id=?", (w["b"],))
    dev.store.close()
    # Its message still says it word for word, and the receipt says so instead of "holds".
    assert not {w["a"], w["c"]} & set(receipt["after"]["ids"])


def test_the_existing_correct_and_forget_commands_cascade_too(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = _world(tmp_path / "one")
    dev = memory.DevMemory(tmp_path / "one", embedder=None)
    done = hygiene.correct(dev, w["wrong"], reason="wrong port")
    assert done["same_claim_withdrawn"] == [w["c"]]
    assert not dev.store.rows("SELECT 1 FROM recall_facts WHERE fact_id=?", (w["c"],))
    [run] = changes.runs(tmp_path / "one")
    assert changes.undo(dev, run["run"])["facts_restored"] == 3
    # A fact correction: the surviving copy of the claim and the fact it replaced point at
    # the correction, and the note never quotes the wrong words.
    done = hygiene.correct(dev, w["a"], to=RIGHT)
    replaced = dev_sleep.replacements(tmp_path / "one")
    assert replaced[w["c"]] == replaced[w["a"]] == replaced[w["old"]] == done["new_fact"]
    notes = dev.store.rows("SELECT content FROM evidence WHERE thread_id='note:corrections'")
    assert notes and not any(says_port(str(r["content"])) for r in notes)
    dev.store.close()

    w = _world(tmp_path / "two")
    monkeypatch.setattr(memory, "HOME", tmp_path / "two")
    cli.forget(Namespace(conversation="codex:s1", reason="wrong"))
    dev = inspector.open_memory(tmp_path / "two")
    assert not dev.store.rows("SELECT 1 FROM recall_facts WHERE fact_id IN (?,?,?)",
                              (w["a"], w["b"], w["c"]))
    assert profile._read(tmp_path / "two") == {}
    dev.store.close()


def test_inspect_correct_and_forget_make_no_model_call(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = _world(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"relevance": "filter", "share": True}),
                                          encoding="utf-8")

    def no_model(*args: object, **kwargs: object) -> object:
        raise AssertionError("a model was called")

    monkeypatch.setattr(dev_filter.Gate, "_score", no_model)
    monkeypatch.setattr(memory, "_ask", no_model)
    monkeypatch.setattr(cli.llm, "asker", no_model)
    dev = inspector.open_memory(tmp_path)
    assert dev.gate.mode == "off"
    inspector.inspect(dev, question=QUESTION)
    dev.store.close()
    inspector.apply(tmp_path, "correct", w["b"], to="Restart it after deploys.",
                    question=QUESTION)
    inspector.apply(tmp_path, "forget", w["twin_message"], reason="r", question=QUESTION)
    assert not (tmp_path / "neosift").exists() or not any((tmp_path / "neosift").iterdir())


def test_cli_inspect_json_and_plan(tmp_path: Path) -> None:
    w = _world(tmp_path)
    env = {**os.environ, "NEOCORE_HOME": str(tmp_path), "PYTHONPATH": str(
        Path(__file__).resolve().parents[1] / "src")}

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-m", "neocore.cli", "inspect", *args],
                              env=env, capture_output=True, text=True, encoding="utf-8",
                              timeout=120)

    shown = run(QUESTION, "--json")
    assert shown.returncode == 0, shown.stderr
    data = json.loads(shown.stdout)
    assert data["source"] == "fresh" and data["model_calls"] == 0 and data["supplied"]
    planned = run("--correct", w["wrong"])
    assert planned.returncode == 0 and "nothing changed yet" in planned.stdout
    assert w["c"] in planned.stdout
    applied = run("--forget", w["wrong"], "--reason", "wrong", "--apply", QUESTION)
    assert applied.returncode == 0, applied.stderr
    assert "it holds" in applied.stdout and "Not verified" in applied.stdout


def _get(port: int, path: str, *, host: str | None = None,
         headers: dict[str, str] | None = None, body: dict[str, object] | None = None
         ) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    all_headers = {"Host": host or f"127.0.0.1:{port}", **(headers or {})}
    if body is None:
        connection.request("GET", path, headers=all_headers)
    else:
        connection.request("POST", path, body=json.dumps(body),
                           headers={**all_headers, "Content-Type": "application/json"})
    response = connection.getresponse()
    out = response.status, dict(response.getheaders()), response.read()
    connection.close()
    return out


def test_viewer_binds_loopback_and_needs_the_token(tmp_path: Path) -> None:
    w = _world(tmp_path)
    page = viewer.Viewer(tmp_path, embedder=None)
    thread = threading.Thread(target=page.run, kwargs={"idle": 120}, daemon=True)
    thread.start()
    try:
        assert page.server.server_address[0] == "127.0.0.1" and page.port > 0
        token = page.app.token
        assert page.url == f"http://127.0.0.1:{page.port}/?t={token}"
        assert _get(page.port, "/")[0] == 403
        assert _get(page.port, "/?t=wrong")[0] == 403
        assert _get(page.port, "/api/answers")[0] == 403
        assert _get(page.port, f"/?t={token}", host=f"evil.example:{page.port}")[0] == 403
        status, headers, html = _get(page.port, f"/?t={token}")
        assert status == 200 and b"Why did my assistant say that?" in html
        assert "default-src 'none'" in headers["Content-Security-Policy"]
        assert b"http://" not in html and b"https://" not in html  # nothing external
        auth = {"X-NeoCore-Token": token}
        status, _, body = _get(page.port, "/api/inspect?q=" + QUESTION.replace(" ", "+"),
                               headers=auth)
        assert status == 200 and json.loads(body)["supplied"]
        status, _, body = _get(page.port, "/api/plan", headers=auth,
                               body={"action": "forget", "id": w["wrong"]})
        assert status == 200 and json.loads(body)["permanent"]
        status, _, _ = _get(page.port, "/api/apply", headers=auth,
                            body={"action": "forget", "id": w["wrong"]})
        assert status == 400  # not confirmed
        status, _, body = _get(page.port, "/api/apply", headers=auth,
                               body={"action": "correct", "id": w["wrong"], "to": RIGHT,
                                     "question": QUESTION, "confirm": True})
        receipt = json.loads(body)
        assert status == 200 and receipt["check"]["holds"]
        assert _get(page.port, "/api/plan", body={"action": "forget", "id": w["b"]})[0] == 403
    finally:
        page.stop()
        thread.join(timeout=10)
    assert not thread.is_alive()


def test_the_viewer_reads_a_body_it_refuses_before_answering(tmp_path: Path) -> None:
    """The guard test failed now and then: a POST refused (no token, or not JSON) was answered
    with its body unread, and a socket closed over unread bytes is reset, so the client could
    lose the answer. The handler reads the body first. Run on in-memory streams: no socket, no
    timing. A body over the limit: the limit is read, then a 413 that closes the connection; a
    Content-Length that is not a number: a 400 that closes it, never a traceback."""
    import io

    w = _world(tmp_path)
    page = viewer.Viewer(tmp_path, embedder=None)

    class Streams(page.server.RequestHandlerClass):  # type: ignore[name-defined,misc]
        def setup(self) -> None:
            self.rfile, self.wfile = self.request, io.BytesIO()

        def finish(self) -> None:
            return

    answers: list[bytes] = []

    def post(headers: dict[str, str], body: bytes) -> tuple[int, bytes]:
        head = {"Host": f"127.0.0.1:{page.port}", "Content-Length": str(len(body)), **headers}
        stream = io.BytesIO(b"POST /api/plan HTTP/1.1\r\n" + "".join(
            f"{k}: {v}\r\n" for k, v in head.items()).encode() + b"\r\n" + body)
        handler = Streams(stream, ("127.0.0.1", 0), page.server)
        answers.append(handler.wfile.getvalue())
        return int(answers[-1].split(b" ", 2)[1]), stream.read()

    body = json.dumps({"action": "forget", "id": w["b"]}).encode()
    token = {"X-NeoCore-Token": page.app.token}
    try:
        assert post({"Content-Type": "application/json"}, body) == (403, b"")
        assert post({**token, "Content-Type": "text/plain"}, body) == (400, b"")
        assert post({**token, "Content-Type": "application/json"}, body) == (200, b"")
        assert b"Connection: close" not in answers[-1]
        big = b"x" * (viewer.BODY_BYTES + 100)
        json_type = {"Content-Type": "application/json"}
        assert post({**token, **json_type}, big) == (413, b"x" * 100)
        assert b"Connection: close" in answers[-1]
        assert post(json_type, big) == (403, b"x" * 100)  # refused, the limit read first
        assert b"Connection: close" in answers[-1]
        for length in ("ten", "-5", "1e3", "+9"):
            assert post({**token, **json_type, "Content-Length": length}, body) == (400, body)
            assert b"Connection: close" in answers[-1]
    finally:
        page.server.server_close()
        page.app.close()


def test_the_viewer_says_once_that_a_briefing_is_withheld() -> None:
    """The page added its own "written part is withheld" line under the briefing's note, which
    says the same (``inspector._briefing_node``): the viewer showed it twice. The note is the
    one place now."""
    page = viewer.PAGE.lower()
    assert "written part is withheld" not in page and "profile_state" not in page
    assert 'h("div",{class:"note"}, item.note + " built from' in page


def test_a_message_an_import_set_aside_reads_set_aside_not_withdrawn(tmp_path: Path) -> None:
    """A message a later import set aside (its chat no longer shows it) read "withdrawn", as if
    the user had withdrawn it. The inspector, its text tree and the viewer say set aside; a
    fact resting on it too. What the user withdrew still reads withdrawn."""
    from neocore.assistant.importer import IMPORT

    w = _world(tmp_path)
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.store.revoke(w["wrong"], reason="no longer in the chat", by=IMPORT)
    dev.store.revoke(w["twin_message"], reason="wrong", by="user")
    try:
        assert inspector._states(dev, [w["wrong"], w["twin_message"], w["user1"]]) == {
            w["wrong"]: "set-aside", w["twin_message"]: "withdrawn", w["user1"]: "active"}
        aside, withdrawn = inspector.explain(dev, [{"kind": "fact", "id": w["b"]},
                                                   {"kind": "fact", "id": w["c"]}])
    finally:
        dev.store.close()
    assert aside["state"] == "set-aside" and aside["sources"][0]["state"] == "set-aside"
    assert withdrawn["state"] == "withdrawn"
    lines = "\n".join(cli._tree_lines(aside))
    # The fact, its message and the other fact formed from that message.
    assert lines.count("[set aside: no longer shown in the chat]") == 3
    assert "withdrawn" not in lines
    assert '"set-aside":"Set aside (no longer shown in the chat)"' in viewer.PAGE
