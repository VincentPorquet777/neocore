"""Forget really forgets: learnt-rule quotes, the NeoSift share queue, pending checks and the
memory file's freed pages; a forget that stops part way is finished by the next one; the same
claim formed elsewhere is listed, can be previewed and undone; a correction that cannot be
stored changes nothing; and a receipt never says "it holds" while the claim is still supplied.
Round 2: a failed send keeps its rows findable, fragments go but shared wording stays, undo
runs lose only what would bring the text back, and a reader never stalls a forget.
Round 3: copies cut mid-word from a long one-paragraph message go too. Round 4: a copy
holding a token or password goes too, and new copies never hold one. Round 5: a recall or a
judge that read a message before a forget and writes after it never brings it back. Round 6:
a row quoting the chat's turn before goes when that turn is forgotten, and a forget that
stops before its scrub never lets a judge send the text. No model call."""

from __future__ import annotations

import json
import os
import threading
import time
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import pytest

from neocore import cli, store
from neocore.assistant import changes, hygiene, inspector, memory, outcomes, prefs, profile, share
from tests.test_inspector import QUESTION, RIGHT, _ids, _world, says_port
from tests.test_share import _Server


def _cli_forget(home: Path, monkeypatch: pytest.MonkeyPatch, conversation: str, *,
                dry_run: bool = False) -> None:
    monkeypatch.setattr(memory, "HOME", home)
    cli.forget(Namespace(conversation=conversation, reason="wrong", dry_run=dry_run))


def _fact_ids(home: Path, ids: list[str]) -> set[str]:
    dev = inspector.open_memory(home)
    try:
        return {str(r["fact_id"]) for r in dev.store.rows(
            "SELECT fact_id FROM recall_facts WHERE fact_id IN (SELECT value FROM json_each(?))",
            (json.dumps(ids),))}
    finally:
        dev.store.close()


def test_learnt_rule_quotes_and_their_log_forget_the_words(tmp_path: Path) -> None:
    """Finding 1: a rule's quote taken from the middle of a forgotten message, in other chats."""
    w = _world(tmp_path)
    for chat in ("claude-code:c1", "claude-code:c2"):
        prefs.record(tmp_path, "correction", "memory server port", rule="Check the port first.",
                     quote="listens on port 8793. Restart it", conversation=chat)
        prefs.record(tmp_path, "correction", "package manager", rule="Use pnpm.",
                     quote="always use pnpm instead of npm in this repo", conversation=chat)
    receipt = inspector.apply(tmp_path, "forget", w["wrong"], reason="wrong port")
    for name in (prefs.FILE, prefs.LOG):
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert not says_port(text) and "always use pnpm instead of npm" in text
    assert receipt["change"]["copies_scrubbed"]["learnt_rule_quotes"] == 3  # 2 signals, 1 rule
    assert receipt["change"]["copies_scrubbed"]["learnt_rule_log"] == 2
    assert {p["rule"] for p in prefs.active(tmp_path, ["internal"])} == {
        "Use pnpm.", "Check the port first."}  # the rules stay; only the quoted words go


def _share_world(home: Path) -> dict[str, str]:
    dev = memory.DevMemory(home, embedder=None)
    dev.capture(memory.Turn("codex", "s5", "t5", "/work/app", "2026-11-14T09:00:00Z",
                            "Where is the staging database now?",
                            "Yesterday I moved the staging database to host db-7.\n"
                            "The old host db-3 is retired.\n"
                            "Backups now run from db-7 every night at 3am."))
    ids = _ids(dev, "codex:s5")
    dev.store.close()
    return ids


def _other_turn(home: Path) -> str:
    """An unrelated message, in another chat: the id a kept row quotes."""
    dev = memory.DevMemory(home, embedder=None)
    dev.capture(memory.Turn("codex", "s9", "t9", "/work/app", "2026-11-14T09:30:00Z",
                            "How often do the web server logs rotate?",
                            "Logs rotate weekly on the web server."))
    other = _ids(dev, "codex:s9")["assistant"]
    dev.store.close()
    return other


def _row(prompt: str, item: str, local: dict[str, object] | None = None) -> dict[str, object]:
    row: dict[str, object] = {"at": "2026-11-14T10:00:00Z", "prompt": prompt, "user_before": "",
                              "reply_before_end": "", "scorer": "none",
                              "items": [{"kind": "excerpt", "text": item}]}
    return {**row, "local": local} if local is not None else row


def test_share_queue_rows_go_by_ids_or_wording_and_unrelated_rows_stay(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding 2: both queue files; ids first, wording (date notes, reordered lines) for rows
    queued before rows carried ids; an unrelated row stays byte for byte; send strips ``local``.
    """
    ids = _share_world(tmp_path)
    other = _other_turn(tmp_path)  # a send drops a row quoting what recall cannot read
    folder = share.folder(tmp_path)
    folder.mkdir()
    reordered = ("The old host db-3 is retired. [= 13 Nov 2026]\n"
                 "Yesterday I moved the staging database to host db-7. [= 13 Nov 2026]")
    unrelated = json.dumps(_row("how do I rotate the API logs on the web server",
                                "Logs rotate weekly on the web server."), separators=(",", ":"))
    (folder / "queue.sending").write_text(
        json.dumps(_row("which host is staging on these days", reordered)) + "\n"
        + unrelated + "\n", encoding="utf-8")
    kept_local = json.dumps(_row("how often do the web server logs rotate again",
                                 "Logs rotate weekly on the web server.",
                                 {"conversation": "codex:s9", "ids": [other]}))
    (folder / "queue.jsonl").write_text(
        json.dumps(_row("what changed on staging this week", "db notes",
                        {"conversation": "codex:s8", "ids": [ids["assistant"]]})) + "\n"
        + json.dumps(_row("tell me about staging", "notes",
                          {"conversation": "codex:s5", "ids": []})) + "\n"
        + kept_local + "\n", encoding="utf-8")

    _cli_forget(tmp_path, monkeypatch, "codex:s5")
    sending = (folder / "queue.sending").read_text(encoding="utf-8")
    queued = (folder / "queue.jsonl").read_text(encoding="utf-8")
    assert "db-7" not in sending and "db-7" not in queued and "db notes" not in queued
    assert sending.splitlines() == [unrelated] and queued.splitlines() == [kept_local]

    server = _Server()
    assert share.send(tmp_path, force=True, opener=server) == {"sent": 1}
    assert share.send(tmp_path, force=True, opener=server) == {"sent": 1}
    sent = server.rows()
    assert len(sent) == 2 and not any("local" in row for row in sent)


def test_a_pending_prompt_goes_only_from_its_own_conversation(tmp_path: Path) -> None:
    """Finding 5: a short forgotten message quoted by a prompt in its own chat goes; the same
    five words asked in another chat are not a quote of it."""
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.capture(memory.Turn("codex", "s7", "t7", "/work/app", "2026-11-14T09:00:00Z",
                            "Deploy the billing worker now", "Deploying the billing worker."))
    user = _ids(dev, "codex:s7")["user"]
    dev.store.close()
    rows = [{"at": "2026-11-14T09:00:01Z", "host": "codex", "session": session,
             "prompt": "Deploy the billing worker now", "ids": ["other"], "kinds": ["fact"],
             "texts": ["Workers deploy from the main branch."]} for session in ("s7", "s8")]
    (tmp_path / "pending.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                            encoding="utf-8")
    inspector.apply(tmp_path, "forget", user, reason="typo")
    left = [json.loads(line) for line in
            (tmp_path / "pending.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["session"] for r in left] == ["s8"]


def _build(k: int) -> str:
    return (f"Build {k} on runner r{k % 97} finished with exit code {k % 5} after {k % 60} "
            "minutes of tests.")


def test_the_scrub_is_indexed_and_never_blanks_a_short_common_phrase(tmp_path: Path) -> None:
    """Findings 3, 12, 19: 20,000 forgotten texts against 2,000 logged questions in seconds; a
    common phrase (under ``WORDING`` words) stays, a whole quoted line goes."""
    texts = [_build(k) for k in range(20_000)]
    prompts = [f"why did build {k} on runner r{k % 97} take so long yesterday afternoon"
               for k in range(2_000)]
    prompts += ["finished with exit code", "after 7 minutes of tests", "Build 12 on runner r12",
                _build(1234), "as I said: " + _build(1234) + " ok?"]
    (tmp_path / inspector.LOG).write_text("".join(json.dumps(
        {"id": str(k), "host": "codex", "session": "other", "prompt": p, "items": []}) + "\n"
        for k, p in enumerate(prompts)), encoding="utf-8")
    started = time.perf_counter()
    counts = inspector.scrub_copies(tmp_path, set(), texts, threads={"codex:gone"})
    took = time.perf_counter() - started
    assert took < 10, took  # comparing every text with every row took minutes
    logged = inspector._log_lines(tmp_path)
    blanked = [r["id"] for r in logged if r.get("prompt_forgotten")]
    assert blanked == [str(len(prompts) - 2), str(len(prompts) - 1)]
    assert counts["answers_log"] == 2


def test_a_forget_that_stops_part_way_is_finished_by_the_next(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Resumable: copies are scrubbed first and the job (ids only) is written down; the next
    forget finishes it, including the same claim formed elsewhere."""
    w = _world(tmp_path)
    real = inspector.cascade
    calls = []

    def stop_once(*args: object, **kwargs: object) -> dict[str, object]:
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(inspector, "cascade", stop_once)
    with pytest.raises(KeyboardInterrupt):
        _cli_forget(tmp_path, monkeypatch, "codex:s1")
    job = json.loads((tmp_path / inspector.JOB).read_text(encoding="utf-8"))
    assert not says_port(json.dumps(job)) and job["same_claim"] == [w["c"]]
    assert not says_port((tmp_path / "pending.jsonl").read_text(encoding="utf-8"))

    _cli_forget(tmp_path, monkeypatch, "codex:s1")
    assert "finished an earlier forget" in capsys.readouterr().out
    assert not (tmp_path / inspector.JOB).exists()
    assert not _fact_ids(tmp_path, [w["a"], w["b"], w["c"]])
    logged = [r for r in changes.entries(tmp_path) if r.get("what") == "forget"]
    assert logged and logged[-1]["same_claim"][0]["id"] == w["c"]


def test_undoing_a_correction_leaves_an_earlier_withdrawal_alone(tmp_path: Path) -> None:
    """Finding 4: run A withdrew the message; run B (a correction of it) withdrew nothing, so
    undoing B must not restore it."""
    w = _world(tmp_path)
    dev = memory.DevMemory(tmp_path, embedder=None)
    hygiene.correct(dev, w["wrong"], reason="wrong port")
    dev.store.close()
    run = inspector.apply(tmp_path, "correct", w["wrong"], to=RIGHT)["change"]["undo"]
    dev = memory.DevMemory(tmp_path, embedder=None)
    result = changes.undo(dev, run)
    assert "messages_restored" not in result
    assert inspector._states(dev, [w["wrong"]]) == {w["wrong"]: "withdrawn"}  # run A's still
    dev.store.close()


def test_a_correction_that_cannot_be_stored_changes_nothing(tmp_path: Path) -> None:
    """Finding 14: checked before anything is withdrawn."""
    w = _world(tmp_path)
    for to in ("word " * 120, "   "):
        with pytest.raises(ValueError):
            inspector.apply(tmp_path, "correct", w["wrong"], to=to)
    dev = inspector.open_memory(tmp_path)
    assert dev.store.state(w["wrong"]) == "active"
    assert not dev.store.rows("SELECT 1 FROM evidence WHERE thread_id='note:corrections'")
    dev.store.close()
    assert _fact_ids(tmp_path, [w["a"], w["b"], w["c"]]) == {w["a"], w["b"], w["c"]}
    assert changes.runs(tmp_path) == []


def test_a_receipt_never_holds_while_the_facts_message_is_still_supplied(tmp_path: Path
                                                                          ) -> None:
    """Finding 15: forgetting a fact alone leaves its message, which still says it."""
    w = _world(tmp_path)
    question = "when do I restart the memory server on port 8793"
    receipt = inspector.apply(tmp_path, "forget", w["b"], sources=False, question=question)
    check = receipt["check"]
    assert w["wrong"] in receipt["after"]["ids"]
    assert check["sources_still_supplied"] == [w["wrong"]] and check["holds"] is False


def test_forget_frees_the_words_from_the_memory_file(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding 16: the deleted rows' bytes, and the full-text index's copy of each word, are
    gone from the database and its write-ahead log, by SQLite's own means."""
    token = "ZQXSECRETPASSPORT998877"
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.capture(memory.Turn("codex", "s6", "t6", "/work/app", "2026-11-14T09:00:00Z",
                            f"My passport reference is {token} for the visa form",
                            f"Noted the reference {token} for the visa form."))
    dev.store.close()

    def held() -> bool:
        data = b"".join(path.read_bytes() for path in tmp_path.glob("neocore.db*")
                        if path.is_file())
        return token.encode() in data or token.lower().encode() in data

    assert held()
    _cli_forget(tmp_path, monkeypatch, "codex:s6")
    assert not held()


def test_the_briefing_node_shows_its_rules_and_whether_it_changed(tmp_path: Path) -> None:
    """Finding 17: a logged briefing is shown as it was sent (rules too) and flagged when it no
    longer matches."""
    _world(tmp_path)
    for chat in ("codex:c1", "codex:c2"):
        prefs.record(tmp_path, "correction", "port checks", rule="Say which port you checked.",
                     conversation=chat)
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.recall(QUESTION, host="codex", exclude_session="s9")
    dev.store.close()

    def node() -> dict[str, object]:
        dev = inspector.open_memory(tmp_path)
        try:
            shown = inspector.inspect(dev, ref="last")
        finally:
            dev.store.close()
        return next(n for n in shown["supplied"] if n["kind"] == "briefing")

    first = node()
    assert [r["rule"] for r in first["learnt_rules"]] == ["Say which port you checked."]
    # The world's briefing rests on a fact sleep set aside: withheld, so only the rules went.
    assert first["state"] == "withheld" and first["text"] == ""
    assert first["changed_since"] is False
    for chat in ("codex:c3", "codex:c4"):
        prefs.record(tmp_path, "correction", "deploys", rule="Restart after deploys.",
                     conversation=chat)
    assert node()["changed_since"] is True


def test_the_cli_cascade_to_the_same_claim_is_listed_previewed_and_undoable(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Finding 18: the same claim formed in another chat is never deleted silently."""
    w = _world(tmp_path)
    pending = (tmp_path / "pending.jsonl").read_bytes()
    _cli_forget(tmp_path, monkeypatch, "codex:s1", dry_run=True)
    out = capsys.readouterr().out
    assert "dry run, nothing changed" in out and w["c"] in out and "claude-code:s2" in out
    assert _fact_ids(tmp_path, [w["a"], w["b"], w["c"]]) == {w["a"], w["b"], w["c"]}
    assert (tmp_path / "pending.jsonl").read_bytes() == pending
    assert not (tmp_path / inspector.JOB).exists()

    _cli_forget(tmp_path, monkeypatch, "codex:s1")
    out = capsys.readouterr().out
    [logged] = [r for r in changes.entries(tmp_path) if r.get("what") == "forget"]
    run = logged["same_claim_undo"]
    assert logged["same_claim"] == [{"id": w["c"], "conversations": ["claude-code:s2"]}]
    assert w["c"] in out and f"neocore undo {run}" in out
    assert not _fact_ids(tmp_path, [w["c"]])

    dev = memory.DevMemory(tmp_path, embedder=None)
    assert changes.undo(dev, run)["facts_restored"] == 1
    dev.store.close()
    assert _fact_ids(tmp_path, [w["a"], w["b"], w["c"]]) == {w["c"]}


def test_a_failed_send_keeps_the_ids_so_forget_still_finds_the_row(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 2, finding 2: rows a failed send parks keep ``local`` (only the upload loses it);
    a row with no ids that holds a short forgotten message whole goes as well."""
    secret = "Visa ref ZQX998877, keep it."
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.capture(memory.Turn("codex", "s1", "t1", "/w", "2026-11-14T09:00:00Z", secret, "Noted."))
    user = _ids(dev, "codex:s1")["user"]
    dev.store.close()
    assert share.add(tmp_path, prompt="what is my visa ref number again please", context=[],
                     items=[{"kind": "excerpt", "text": secret, "id": user}], scores=None,
                     model="none", conversation="codex:s9")
    failed = _Server({1: "down"})
    with pytest.raises(OSError):
        share.send(tmp_path, force=True, opener=failed)
    folder = share.folder(tmp_path)
    [parked] = (folder / "queue.sending").read_text(encoding="utf-8").splitlines()
    assert json.loads(parked)["local"]["ids"] == [user]
    assert failed.rows() and not any("local" in row for row in failed.rows())
    unrelated = json.dumps(_row("how often do the web server logs rotate again",
                                "Logs rotate weekly on the web server."))
    (folder / "queue.jsonl").write_text(json.dumps(_row("my visa ref please", secret)) + "\n"
                                        + unrelated + "\n", encoding="utf-8")

    _cli_forget(tmp_path, monkeypatch, "codex:s1")
    left = "".join((folder / name).read_text(encoding="utf-8") for name in
                   ("queue.jsonl", "queue.sending") if (folder / name).exists())
    assert "ZQX998877" not in left and left.splitlines() == [unrelated]
    server = _Server()
    for _ in range(2):
        share.send(tmp_path, force=True, opener=server)
    assert [row["prompt"] for row in server.rows()] == [
        "how often do the web server logs rotate again"]


def test_a_withheld_briefing_shows_only_what_the_assistant_received(tmp_path: Path) -> None:
    """Round 2, finding 17: the written part was withheld at recall (a fact it used went), so
    the node says withheld and shows the rules that were sent, never the unsent text."""
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.capture(memory.Turn("codex", "s1", "t1", "/w", "2026-11-14T09:00:00Z",
                            "set up the repo", "Installed deps with npm."))
    fact = dev.recall_engine.add_fact("The repo installs dependencies with npm.",
                                      [_ids(dev, "codex:s1")["assistant"]], former="test")
    dev.recall_engine.backfill(None)
    for chat in ("codex:c1", "codex:c2", "codex:c3"):
        prefs.record(tmp_path, "correction", "package manager", rule="Use pnpm, never npm",
                     conversation=chat)
    profile.build(dev.store.rows, tmp_path, lambda p, s: {"profile": "UNSENT briefing text."},
                  ["internal"], fact_support=dev.recall_engine.fact_support, force=True)
    dev.recall_engine.delete_facts([fact])
    sent = dev.recall("how do I install the dependencies for this repo", host="codex",
                      exclude_session="s8")
    dev.store.close()
    assert "UNSENT" not in sent and "pnpm" in sent
    shown = inspector.open_memory(tmp_path)
    try:
        node = next(n for n in inspector.inspect(shown, ref="last")["supplied"]
                    if n["kind"] == "briefing")
    finally:
        shown.store.close()
    assert node["state"] == "withheld" and node["text"] == "" and node["profile_sent"] is False
    assert [r["rule"] for r in node["learnt_rules"]] == ["Use pnpm, never npm"]
    assert node["changed_since"] is False
    lines = "\n".join(cli._tree_lines(node))
    assert "written part withheld" in lines and "UNSENT" not in lines


def _logged(home: Path, prompts: dict[str, str], session: str = "s2") -> None:
    (home / inspector.LOG).write_text("".join(json.dumps(
        {"id": key, "host": "codex", "session": session, "prompt": prompt, "items": []}) + "\n"
        for key, prompt in prompts.items()), encoding="utf-8")


def _blanked(home: Path) -> set[str]:
    return {str(r["id"]) for r in inspector._log_lines(home) if r.get("prompt_forgotten")}


def test_a_fragment_of_a_forgotten_message_goes_unless_kept_memory_says_it_too(
        tmp_path: Path) -> None:
    """Round 2, privacy regression: a quoted fragment of a forgotten message goes from other
    chats' copies (answers log, share queue); wording kept memory also holds stays."""
    private = ("My home address is 14 Larch Close, Bramley. Please run the full test suite on "
               "the staging branch before merging.")
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.capture(memory.Turn("codex", "s1", "t1", "/w", "2026-11-14T09:00:00Z", private, "Noted."))
    dev.capture(memory.Turn("codex", "s3", "t3", "/w", "2026-11-14T10:00:00Z",
                            "Always run the full test suite on the staging branch first.", "OK."))
    user = _ids(dev, "codex:s1")["user"]
    dev.store.close()
    fragment = "address is 14 Larch Close, Bramley"
    _logged(tmp_path, {"fragment": fragment, "longer": "home address is 14 Larch Close",
                       "shared": "run the full test suite on the staging branch"})
    folder = share.folder(tmp_path)
    folder.mkdir()
    kept_row = json.dumps(_row("run the full test suite on the staging branch", "notes",
                               {"conversation": "codex:s2", "ids": ["other"]}))
    (folder / "queue.jsonl").write_text(json.dumps(_row(fragment, "Unrelated fact.", {
        "conversation": "codex:s2", "ids": ["other"]})) + "\n" + kept_row + "\n",
        encoding="utf-8")
    inspector.apply(tmp_path, "forget", user, reason="private")
    assert _blanked(tmp_path) == {"fragment", "longer"}
    assert (folder / "queue.jsonl").read_text(encoding="utf-8").splitlines() == [kept_row]


def test_a_shared_line_alone_never_blanks_a_different_text(tmp_path: Path) -> None:
    """Round 2, over-blanking regression: a prompt holding one whole common line of a forgotten
    multi-line text is not a copy of it, nor is that line alone when kept memory says it too;
    the whole text pasted in is."""
    forgotten = ("Sure! Here is how to fix it.\nRun the migration again with the force flag.\n"
                 "Let me know if you need anything else!")
    _logged(tmp_path, {
        "boilerplate": "thanks, let me know if you need anything else, then I check the logs",
        "line": "Let me know if you need anything else!",
        "pasted": "you said: " + forgotten.replace("\n", " ") + " and it failed"})
    inspector.scrub_copies(tmp_path, set(), [forgotten], threads={"import:chatgpt:c1"},
                           kept=lambda wording: wording == "let me know if you need anything else")
    assert _blanked(tmp_path) == {"pasted"}


def test_a_fact_only_forget_keeps_every_unrelated_undo(tmp_path: Path) -> None:
    """Round 2, undo regression: forgetting one fact leaves an earlier, unrelated correction
    undoable; forgetting a message takes out of an undo only what would bring it back."""
    w = _world(tmp_path)
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.capture(memory.Turn("codex", "s3", "t3", "/w", "2026-11-14T09:00:00Z", "Where do logs go?",
                            "Logs go to /var/log/app and rotate weekly on the web server."))
    logs = _ids(dev, "codex:s3")["assistant"]
    dev.recall_engine.add_fact("Logs rotate weekly on the web server.", [logs], former="test")
    dev.store.close()
    unrelated = inspector.apply(tmp_path, "correct", logs,
                                to="Logs rotate daily on the web server.")["change"]["undo"]
    related = inspector.apply(tmp_path, "correct", w["wrong"], to=RIGHT)["change"]["undo"]
    inspector.apply(tmp_path, "forget", w["old"], sources=False, reason="stale")
    assert {unrelated, related} <= {r["run"] for r in changes.runs(tmp_path)}

    receipt = inspector.apply(tmp_path, "forget", w["wrong"], reason="wrong port")
    assert related in receipt["change"]["undo_runs_changed"]
    left = {r["run"]: r for r in changes.runs(tmp_path)}
    assert unrelated in left and w["wrong"] not in left[related]["withdrawn"] and not any(
        w["wrong"] in f["sources"] for f in left[related]["facts_back"])
    for run in (unrelated, related):  # the briefing copy resting on its facts went from both
        copies = "".join(p.read_text(encoding="utf-8")
                         for p in (tmp_path / changes.UNDO / run).iterdir())
        assert "listens on port 8793" not in copies and "the owner's memory server" not in copies
        assert "Restart the memory server on port 8793" not in copies
    dev = memory.DevMemory(tmp_path, embedder=None)
    assert changes.undo(dev, unrelated)["messages_restored"] == 1
    assert dev.store.state(logs) == "active"
    dev.store.close()


def test_a_reader_never_stalls_a_forget_and_the_erasure_finishes_after_it(
        tmp_path: Path) -> None:
    """Round 2, erasure regression: another connection reading an old snapshot no longer holds
    the forget (and the store lock) for its busy timeout; the receipt says the file is not
    clean yet, and the erasure finishes as soon as the reader lets go."""
    token = "ZQXSECRETPASSPORT998877"
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.capture(memory.Turn("codex", "s6", "t6", "/w", "2026-11-14T09:00:00Z",
                            f"My passport reference is {token} for the visa form", "Noted."))
    user = _ids(dev, "codex:s6")["user"]
    dev.store.close()
    path = tmp_path / "neocore.db"
    reader = store.Store(path)
    reader._connection.execute("BEGIN")
    reader._connection.execute("SELECT count(*) FROM evidence").fetchall()
    started = time.perf_counter()
    receipt = inspector.apply(tmp_path, "forget", user, reason="private")
    assert time.perf_counter() - started < 10  # it waited 30 s for the reader
    assert receipt["change"]["file_clean"] is False and store.erasure_pending(path)
    reader._connection.execute("COMMIT")
    reader.close()  # the next NeoCore start or write finishes it; here the reader's own close
    assert not store.erasure_pending(path)
    data = b"".join(p.read_bytes() for p in tmp_path.glob("neocore.db*") if p.is_file())
    assert token.encode() not in data and token.lower().encode() not in data


_NAMES = "alpha bravo delta hotel kilos limas oscar tango".split()


def _words(ks: range) -> str:
    return " ".join(f"{_NAMES[k % 8]}{k:04d}" for k in ks)


def test_cut_copies_of_a_long_one_paragraph_message_go_too(tmp_path: Path) -> None:
    """Round 3, regression of findings 1, 2 and 5: logs cut long text by characters, so a copy
    of a one-paragraph message over 3,000 characters starts or ends mid-word. The answers log,
    a pending check, learnt-rule quotes and share rows queued before rows carried ids lose it;
    a cut copy of wording kept memory also holds stays."""
    shared = _words(range(220, 280))
    long = ("My private notes: " + _words(range(220)) + " " + shared + " "
            + _words(range(280, 360)) + " the end.")
    tail = len(long) - 800
    assert "\n" not in long and 3000 < len(long) <= memory.USER_CHARACTERS
    assert all(long[i - 1].isalnum() and long[i].isalnum() for i in (500, 600, 2000, 3000, tail))
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.capture(memory.Turn("codex", "s1", "t1", "/w", "2026-11-14T09:00:00Z", long, "Noted."))
    dev.capture(memory.Turn("codex", "s3", "t3", "/w", "2026-11-14T10:00:00Z", shared, "OK."))
    user = _ids(dev, "codex:s1")["user"]
    dev.store.close()
    _logged(tmp_path, {"own": long[:2000], "kept": "how do the web server logs rotate"}, "s1")
    with (tmp_path / inspector.LOG).open("a", encoding="utf-8") as log:
        log.write(json.dumps({"id": "shared", "host": "codex", "session": "s2",
                              "prompt": shared[3:-4], "items": []}) + "\n")
    (tmp_path / "pending.jsonl").write_text(json.dumps({
        "host": "codex", "session": "s1", "prompt": long[:3000], "ids": ["other"],
        "texts": ["Logs rotate weekly."]}) + "\n", encoding="utf-8")
    for k, chat in enumerate(("codex:s1", "codex:s7", "codex:s8")):
        prefs.record(tmp_path, "correction", "notes style", rule="Keep notes short.", quote=long,
                     conversation=chat, now=f"2026-11-14T11:00:0{k}Z")
    folder = share.folder(tmp_path)
    folder.mkdir()
    rows = [{**_row("what are my notes again", "notes"), "user_before": long[:600]},
            {**_row("and what came after", "notes"), "reply_before_end": long[-800:]}]
    stays = json.dumps({**_row("which words repeat in it", "notes"),
                        "reply_before_end": shared[3:-4]})
    (folder / "queue.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + stays
                                        + "\n", encoding="utf-8")

    scrubbed = inspector.apply(tmp_path, "forget", user, reason="private")["change"][
        "copies_scrubbed"]
    assert scrubbed == {"pending_checks": 1, "share_queue": 2, "answers_log": 1,
                        "learnt_rule_quotes": 4, "learnt_rule_log": 3}
    assert _blanked(tmp_path) == {"own"}
    assert (tmp_path / "pending.jsonl").read_text(encoding="utf-8") == ""
    for name in (prefs.FILE, prefs.LOG):
        assert "private notes" not in (tmp_path / name).read_text(encoding="utf-8")
    assert (folder / "queue.jsonl").read_text(encoding="utf-8").splitlines() == [stays]


TOKEN = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
WITH_TOKEN = f"please use my token {TOKEN} to push the release branch to origin"


def test_a_copy_holding_a_token_goes_and_new_copies_never_hold_it(tmp_path: Path) -> None:
    """Round 4, findings 1 and 5: memory keeps a message redacted, so a pending check or a
    learnt-rule quote written raw (as before 0.3.15) never matched it and kept the token after
    the receipt said the copies were scrubbed. New copies are written redacted; raw ones
    already on disk go too, from the message's own chat and from other chats."""
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.capture(memory.Turn("codex", "s1", "t1", "/w", "2026-11-14T09:00:00Z", WITH_TOKEN,
                            "Pushed."))
    user = _ids(dev, "codex:s1")["user"]
    dev.store.close()
    outcomes.remember(tmp_path, host="codex", session="s1", prompt=WITH_TOKEN,
                      items=[{"id": "other", "kind": "fact", "text": "Releases go out on Fridays."}],
                      at="2026-11-14T09:00:01Z")
    for k, chat in enumerate(("codex:s7", "codex:s8")):
        prefs.record(tmp_path, "correction", "release pushes", rule="Ask before pushing.",
                     quote=WITH_TOKEN, conversation=chat, now=f"2026-11-14T11:00:0{k}Z")
        prefs.record(tmp_path, "correction", "package manager", rule="Use pnpm.",
                     quote="always use pnpm instead of npm in this repo", conversation=chat,
                     now=f"2026-11-14T11:00:1{k}Z")
    names = ("pending.jsonl", prefs.FILE, prefs.LOG)
    assert not any(TOKEN in (tmp_path / n).read_text(encoding="utf-8") for n in names)
    raw = {name: (tmp_path / name).read_text(encoding="utf-8").replace(
        memory.redact(WITH_TOKEN), WITH_TOKEN) for name in names}
    raw["pending.jsonl"] += (tmp_path / "pending.jsonl").read_text(encoding="utf-8")
    for name, text in raw.items():  # the copies as an older version wrote them: raw
        (tmp_path / name).write_text(text, encoding="utf-8")
    assert all(TOKEN in (tmp_path / n).read_text(encoding="utf-8") for n in names)

    scrubbed = inspector.apply(tmp_path, "forget", user, reason="secret")["change"][
        "copies_scrubbed"]
    assert scrubbed["pending_checks"] == 2  # the redacted copy and the raw one
    assert scrubbed["learnt_rule_quotes"] == 3 and scrubbed["learnt_rule_log"] == 2
    for name in names:
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert TOKEN not in text and "push the release branch" not in text
    assert "always use pnpm instead of npm" in (tmp_path / prefs.FILE).read_text(
        encoding="utf-8")  # an unrelated quote stays


def _held_up(home: Path) -> tuple[store.Store, str]:
    """A message in a memory, and another connection reading an older snapshot of its file: a
    forget's erasure stays pending until that reader lets go."""
    dev = memory.DevMemory(home, embedder=None)
    dev.capture(memory.Turn("codex", "s1", "t1", "/w", "2026-11-14T08:00:00Z", WITH_TOKEN,
                            "Noted."))
    message = _ids(dev, "codex:s1")["user"]
    dev.store.close()
    reader = store.Store(home / "neocore.db")
    reader._connection.execute("BEGIN")
    reader._connection.execute("SELECT count(*) FROM evidence").fetchall()
    return reader, message


def test_a_store_closed_twice_while_its_erasure_is_pending(tmp_path: Path) -> None:
    """The second close finished the erasure on a closed connection and raised
    sqlite3.ProgrammingError. Closing is idempotent now."""
    path = tmp_path / "neocore.db"
    reader, message = _held_up(tmp_path)
    writer = store.Store(path)
    writer.forget(message, reason="private")
    assert writer.settle_erasure() is False and store.erasure_pending(path)
    writer.close()
    writer.close()
    assert store.erasure_pending(path)
    reader._connection.execute("COMMIT")
    reader.close()
    reader.close()
    assert not store.erasure_pending(path)


def test_the_change_log_says_when_a_held_up_erasure_finishes(tmp_path: Path) -> None:
    """changes.jsonl kept file_clean as it was at forget time: when the erasure a reader held
    up finishes later, a line says the file is clean now. A forget that was clean at once
    adds no such line."""
    path = tmp_path / "neocore.db"
    reader, message = _held_up(tmp_path)
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.capture(memory.Turn("codex", "s2", "t2", "/w", "2026-11-14T09:00:00Z",
                            "The staging box is called hawthorn in the inventory", "Noted."))
    other = _ids(dev, "codex:s2")["user"]
    dev.store.close()
    assert inspector.apply(tmp_path, "forget", message, reason="secret")["change"][
        "file_clean"] is False
    assert [e.get("file_clean") for e in changes.entries(tmp_path)] == [False]
    reader._connection.execute("COMMIT")
    reader.close()
    assert not store.erasure_pending(path)
    assert [(e["what"], e.get("file_clean")) for e in changes.entries(tmp_path)] == [
        ("inspector: forget", False), ("erasure finished", True)]
    assert inspector.apply(tmp_path, "forget", other, reason="stale")["change"]["file_clean"]
    assert [e["what"] for e in changes.entries(tmp_path)].count("erasure finished") == 1


def test_copies_older_versions_wrote_raw_are_redacted_once(tmp_path: Path) -> None:
    """Before 0.3.15 pending checks, learnt-rule quotes and share rows could be written raw, a
    token in them. The first start redacts them with the capture redact(), once, and changes
    nothing else: a line or file with nothing to redact stays byte for byte."""
    from neocore.assistant import upgrade

    clean = json.dumps({"prompt": "caf\u00e9 notes, nothing secret", "texts": ["\u00e9t\u00e9"],
                        "host": "codex"})
    pending = tmp_path / "pending.jsonl"
    pending.write_bytes((clean + "\r\n" + json.dumps(
        {"at": "2026-11-14T09:00:01Z", "prompt": WITH_TOKEN, "texts": [WITH_TOKEN, "Fine."],
         "ids": ["ev_1"]}) + "\r\n" + '{"half": "writ').encode())
    signal = {"quote": WITH_TOKEN, "conversation": "codex:s7", "rule": "Ask before pushing."}
    rules = {"signals": [signal, {"quote": "always use pnpm"}],
             "prefs": {"pref-1": {"quote": WITH_TOKEN, "rule": "Ask before pushing."}}}
    (tmp_path / prefs.FILE).write_text(json.dumps(rules), encoding="utf-8")
    (tmp_path / prefs.LOG).write_text(json.dumps({"do": "signal", **signal}) + "\n"
                                      + json.dumps({"do": "settle", "rule": "Use pnpm."}) + "\n",
                                      encoding="utf-8")
    run = tmp_path / changes.UNDO / "20261114T090000000000-abc123"
    run.mkdir(parents=True)
    os.link(tmp_path / prefs.FILE, run / prefs.FILE)  # undo copies are hard links
    queued = {"prompt": WITH_TOKEN, "user_before": "", "reply_before_end": WITH_TOKEN,
              "items": [{"kind": "fact", "text": WITH_TOKEN, "score": 0.5}],
              "local": {"conversation": "codex:s1", "ids": ["ev_1"]}}
    folder = share.folder(tmp_path)
    folder.mkdir()
    for name in ("queue.jsonl", "queue.sending"):
        (folder / name).write_text(json.dumps(queued) + "\n", encoding="utf-8")
    files = [pending, tmp_path / prefs.FILE, tmp_path / prefs.LOG, run / prefs.FILE,
             folder / "queue.jsonl", folder / "queue.sending"]

    memory.DevMemory(tmp_path, embedder=None).store.close()  # the first start
    hidden = memory.redact(WITH_TOKEN)
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert TOKEN not in text and hidden in text, path
    lines = pending.read_bytes().split(b"\r\n")
    assert lines[0] == clean.encode() and lines[2] == b'{"half": "writ'
    assert json.loads(lines[1]) == {"at": "2026-11-14T09:00:01Z", "prompt": hidden,
                                    "texts": [hidden, "Fine."], "ids": ["ev_1"]}
    assert prefs.load(tmp_path) == {
        "signals": [{**signal, "quote": hidden}, {"quote": "always use pnpm"}],
        "prefs": {"pref-1": {"quote": hidden, "rule": "Ask before pushing."}}}
    assert json.loads((run / prefs.FILE).read_text(encoding="utf-8")) == prefs.load(tmp_path)
    assert (tmp_path / prefs.LOG).read_text(encoding="utf-8").splitlines()[1] == json.dumps(
        {"do": "settle", "rule": "Use pnpm."})
    assert json.loads((folder / "queue.jsonl").read_text(encoding="utf-8")) == {
        **queued, "prompt": hidden, "reply_before_end": hidden,
        "items": [{"kind": "fact", "text": hidden, "score": 0.5}]}

    after = {path: path.read_bytes() for path in files}
    (tmp_path / upgrade.COPIES_REDACTED).unlink()
    assert upgrade.redact_old_copies(tmp_path)  # run again: nothing changes
    assert {path: path.read_bytes() for path in files} == after
    with pending.open("a", encoding="utf-8") as handle:  # once: a later start leaves files be
        handle.write(json.dumps({"prompt": WITH_TOKEN}) + "\n")
    memory.DevMemory(tmp_path, embedder=None).store.close()
    assert TOKEN in pending.read_text(encoding="utf-8")


def test_a_recall_while_a_forget_runs_never_brings_the_text_back(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The race: copies were scrubbed first and the messages deleted after, one transaction
    each, so a recall in another process (a hook, the serve daemon) in between still offered a
    message about to go and queued it for NeoSift, and nothing took that row out. Every message
    is withdrawn first now, all at once, and the copies are scrubbed again at the end; a
    forget that stops part way leaves them withdrawn until the next one finishes it."""
    ids = _share_world(tmp_path)
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.recall_engine.backfill(None)
    dev.store.close()
    question = "which host is the staging database on now after the move"
    sessions: list[str] = []

    def recall_elsewhere() -> str:
        sessions.append(f"live{len(sessions)}")  # a new chat each time: nothing held back
        live = memory.DevMemory(tmp_path, embedder=None)
        live.config["share"] = True
        try:
            return live.recall(question, host="claude-code", exclude_session=sessions[-1]) or ""
        finally:
            live.store.close()

    assert "db-7" in recall_elsewhere()  # offered and queued before the forget
    real, offered = store.Store.forget_many, []

    def in_the_window(self: store.Store, evidence_ids: list[str], **kwargs: object) -> int:
        offered.append(recall_elsewhere())
        # A recall that began before the withdrawal writes its copies now.
        item = {"id": ids["assistant"], "kind": "excerpt",
                "text": "Yesterday I moved the staging database to host db-7."}
        share.add(tmp_path, prompt=question, context=[], items=[item], scores=None,
                  model="none", conversation="claude-code:late")
        outcomes.remember(tmp_path, host="claude-code", session="late", prompt=question,
                          items=[item], at="2026-11-14T10:00:00Z")
        if len(offered) == 1:
            raise KeyboardInterrupt  # stopped part way, before a message was deleted
        return real(self, evidence_ids, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(store.Store, "forget_many", in_the_window)
    with pytest.raises(KeyboardInterrupt):
        _cli_forget(tmp_path, monkeypatch, "codex:s5")
    assert (tmp_path / inspector.JOB).exists()
    assert "db-7" not in recall_elsewhere()  # withdrawn until the next forget finishes it
    _cli_forget(tmp_path, monkeypatch, "codex:s5")
    assert len(offered) >= 2 and not any("db-7" in text for text in offered)
    assert not (tmp_path / inspector.JOB).exists()
    assert not _row_count(tmp_path, "codex:s5")
    for path in (share.folder(tmp_path) / "queue.jsonl", tmp_path / "pending.jsonl"):
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        assert "db-7" not in text and not any(i in text for i in ids.values()), path


def _row_count(home: Path, thread: str) -> int:
    dev = memory.DevMemory(home, embedder=None)
    try:
        return len(dev.store.rows("SELECT 1 FROM evidence WHERE thread_id=?", (thread,)))
    finally:
        dev.store.close()


def test_a_byte_that_is_not_utf8_never_stops_a_forget_and_stays(tmp_path: Path) -> None:
    """A local copy with a byte that is not UTF-8 (a write cut off, a hand edit) made the
    forget's rewrite raise UnicodeDecodeError. That line stays byte for byte now; the row
    quoting the forgotten message still goes."""
    ids = _share_world(tmp_path)
    odd = b'{"prompt": "na\xefve question about the web logs", "ids": ["other"]}'
    quoting = json.dumps({"prompt": "where is staging", "ids": [ids["assistant"]],
                          "texts": ["db-7"]}).encode()
    (tmp_path / "pending.jsonl").write_bytes(odd + b"\n" + quoting + b"\n")
    inspector.apply(tmp_path, "forget", ids["assistant"], reason="moved")
    assert (tmp_path / "pending.jsonl").read_bytes() == odd + b"\n"


def test_the_redaction_pass_keeps_bad_bytes_and_lines_appended_meanwhile(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A byte that is not UTF-8 in a copy stopped memory from starting (UnicodeDecodeError).
    Now it stays byte for byte and the token beside it is redacted; a line another process
    appends while the pass runs is kept (and redacted); and a file the pass cannot read leaves
    the pass to the next start, never stops this one."""
    from neocore.assistant import upgrade

    hidden = memory.redact(WITH_TOKEN)
    odd = b'{"prompt": "na\xefve notes", "host": "codex"}'
    folder = share.folder(tmp_path)
    folder.mkdir()
    # Each file with the field its pass redacts.
    files = {tmp_path / "pending.jsonl": "prompt", tmp_path / prefs.LOG: "quote",
             folder / "queue.jsonl": "prompt"}
    for path, field in files.items():
        raw = f'{{"{field}": "{WITH_TOKEN} '.encode() + b'\xff\xfe", "ids": ["ev_1"]}'
        path.write_bytes(odd + b"\n" + raw + b"\n")
    rules = b'{"signals": [{"quote": "caf\xe9"}]}'
    (tmp_path / prefs.FILE).write_bytes(rules)
    real_write, appended = Path.write_bytes, set()

    def append_meanwhile(self: Path, data: bytes) -> int:
        if self.name.endswith(".redact-tmp") and self.name not in appended:
            appended.add(self.name)
            target = self.with_name(self.name[:-len(".redact-tmp")])
            with target.open("ab") as handle:  # another process appends a line meanwhile
                handle.write((json.dumps({files[target]: WITH_TOKEN, "late": True}) + "\n")
                             .encode())
        return real_write(self, data)

    with monkeypatch.context() as patch:  # not monkeypatch.undo(): the conftest guard stays
        patch.setattr(Path, "write_bytes", append_meanwhile)
        memory.DevMemory(tmp_path, embedder=None).store.close()  # the first start
    assert len(appended) == len(files)
    for path, field in files.items():
        data = path.read_bytes()
        lines = data.split(b"\n")
        assert TOKEN.encode() not in data and lines[0] == odd and lines[3] == b"", path
        assert lines[1] == f'{{"{field}": "{hidden} '.encode() + b'\xff\xfe", "ids": ["ev_1"]}'
        assert json.loads(lines[2]) == {field: hidden, "late": True}, path
    assert (tmp_path / prefs.FILE).read_bytes() == rules  # not UTF-8: left as it is
    assert (tmp_path / upgrade.COPIES_REDACTED).exists()

    other = tmp_path / "other"
    (other / "pending.jsonl").mkdir(parents=True)  # cannot be read as a file
    memory.DevMemory(other, embedder=None).store.close()  # starts all the same
    assert not (other / upgrade.COPIES_REDACTED).exists()  # tried again at the next start

    def broken(home: Path) -> bool:
        raise RuntimeError("a copy no version ever wrote")

    monkeypatch.setattr(upgrade, "_redact_all", broken)
    memory.DevMemory(other, embedder=None).store.close()
    assert upgrade.redact_old_copies(other) is False


def test_a_library_store_keeps_no_change_log_and_a_log_it_cannot_write_is_no_error(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An erasure finished later wrote ``changes.jsonl`` beside any Store's file, a library's
    included, and an error writing it failed the call that finished the erasure. Only a home
    that keeps the log gets the line now, and an OSError writing it is ignored."""

    def full(*args: object) -> None:
        raise OSError("disk full")

    for keeps_a_log in (False, True):
        home = tmp_path / ("home" if keeps_a_log else "library")
        home.mkdir()
        if keeps_a_log:
            (home / changes.LOG).write_text("", encoding="utf-8")
            monkeypatch.setattr(changes, "log", full)
        path = home / "evidence.db"
        first = store.Store(path)
        message = first.capture("The staging box is called hawthorn in the inventory",
                                role="user", thread_id="t", turn_id="a")
        first.close()
        assert message
        reader = store.Store(path)  # reads an older snapshot: the erasure waits for it
        reader._connection.execute("BEGIN")
        reader._connection.execute("SELECT count(*) FROM evidence").fetchall()
        writer = store.Store(path)
        writer.forget(message, reason="private")
        assert writer.settle_erasure() is False
        writer.close()
        assert store.erasure_pending(path)
        reader._connection.execute("COMMIT")
        reader.close()  # finishes the erasure; says so only where a log is kept
        assert not store.erasure_pending(path)
        assert (home / changes.LOG).exists() is keeps_a_log
        if keeps_a_log:
            assert (home / changes.LOG).read_text(encoding="utf-8") == ""


# -- review fixes before 0.3.15, round 5: writers that read before a forget --------------------

def _queued(home: Path) -> str:
    queue = share.folder(home) / "queue.jsonl"
    return queue.read_text(encoding="utf-8") if queue.exists() else ""


def test_a_recall_scoring_slowly_through_a_forget_never_queues_the_text(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A recall reads its items, then its scorer takes seconds (up to 4.5 s hosted) and a forget
    runs meanwhile. The recall reads them again holding the lock the forget's scrub holds, so
    nothing it read before the forget is queued for NeoSift or sent."""
    ids = _share_world(tmp_path)
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.recall_engine.backfill(None)
    dev.store.close()
    scoring, forgotten = threading.Event(), threading.Event()

    def recall() -> None:
        live = memory.DevMemory(tmp_path, embedder=None)
        live.config["share"] = True
        select = live.gate.select

        def slow(*args: object, **kwargs: object) -> object:
            scoring.set()
            forgotten.wait(30)  # the scorer takes its time: the forget runs meanwhile
            return select(*args, **kwargs)

        live.gate.select = slow  # type: ignore[method-assign]
        try:
            live.recall("which host is the staging database on now after the move",
                        host="claude-code", exclude_session="live")
        finally:
            live.store.close()

    thread = threading.Thread(target=recall)
    thread.start()
    try:
        assert scoring.wait(30)
        _cli_forget(tmp_path, monkeypatch, "codex:s5")
    finally:
        forgotten.set()
        thread.join(30)
    assert "db-7" not in _queued(tmp_path)
    assert not any(i in _queued(tmp_path) for i in ids.values())
    server = _Server()
    share.send(tmp_path, force=True, opener=server)
    assert not any("db-7" in json.dumps(row) for row in server.rows())


def test_a_send_drops_a_row_quoting_what_was_forgotten_since_it_was_queued(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A row queued after the forget's scrub quotes a message that is gone: the send takes it
    out of the queue and never sends it. A row quoting a kept message goes as before."""
    ids = _share_world(tmp_path)
    other = _other_turn(tmp_path)
    _cli_forget(tmp_path, monkeypatch, "codex:s5")
    for item, prompt in (
            ({"id": ids["assistant"], "kind": "excerpt",
              "text": "Yesterday I moved the staging database to host db-7."},
             "which host is the staging database on now"),
            ({"id": other, "kind": "excerpt", "text": "Logs rotate weekly on the web server."},
             "how often do the web server logs rotate")):
        assert share.add(tmp_path, prompt=prompt, context=[], items=[item], scores=None,
                         model="none", conversation="claude-code:late")
    assert "db-7" in _queued(tmp_path)
    server = _Server()
    assert share.send(tmp_path, force=True, opener=server) == {"sent": 1}
    assert [row["items"][0]["text"] for row in server.rows()] == [
        "Logs rotate weekly on the web server."]
    assert not list(share.folder(tmp_path).glob("queue.*"))  # the dropped row is gone too


def test_a_judge_asking_slowly_through_a_forget_never_writes_its_rows_back(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``outcomes.judge`` asks the scorer for seconds a turn; a forget meanwhile scrubs
    ``pending.jsonl``. The judge writes back the file as it is then, less what it judged, and
    never asks about a row the forget took out."""
    ids = _share_world(tmp_path)
    other = _other_turn(tmp_path)  # a judge asks only about what recall can still read
    dev = memory.DevMemory(tmp_path, embedder=None)
    for session, at, prompt, reply in (
            ("live", "2026-11-14T10:00:00Z", "How often do the logs rotate?", "Weekly."),
            ("live2", "2026-11-14T10:00:29Z", "Which host is staging on?", "Host db-7.")):
        dev.capture(memory.Turn("claude-code", session, "t1", "/work/app", at, prompt, reply))
    dev.store.close()
    outcomes.remember(tmp_path, host="claude-code", session="live",
                      prompt="How often do the logs rotate?", at="2026-11-14T10:00:01Z",
                      items=[{"id": other, "kind": "excerpt", "text": "Weekly rotation."}])
    outcomes.remember(tmp_path, host="claude-code", session="live2",
                      prompt="Which host is staging on?", at="2026-11-14T10:00:30Z",
                      items=[{"id": ids["assistant"], "kind": "excerpt",
                              "text": "Yesterday I moved the staging database to host db-7."}])
    outcomes.remember(tmp_path, host="claude-code", session="live3",  # its reply not stored yet
                      prompt="When do the backups run?", at="2026-11-14T10:00:40Z",
                      items=[{"id": ids["assistant"], "kind": "excerpt",
                              "text": "Backups now run from db-7 every night at 3am."}])
    asking, forgotten = threading.Event(), threading.Event()
    asked: list[list[str]] = []
    result: dict[str, int] = {}

    def ask(prompt: str, reply: str, texts: list[str]) -> list[float]:
        asked.append(texts)
        asking.set()
        forgotten.wait(30)  # the hosted scorer takes seconds: the forget runs meanwhile
        return [0.5] * len(texts)

    reader = memory.DevMemory(tmp_path, embedder=None)
    now = datetime.fromisoformat("2026-11-14T10:01:00+00:00")
    thread = threading.Thread(target=lambda: result.update(
        outcomes.judge(tmp_path, reader.store.rows, ask, now=now)))
    thread.start()
    try:
        assert asking.wait(30)
        _cli_forget(tmp_path, monkeypatch, "codex:s5")
    finally:
        forgotten.set()
        thread.join(30)
        reader.store.close()
    assert "db-7" not in (tmp_path / "pending.jsonl").read_text(encoding="utf-8")  # not restored
    assert asked == [["Weekly rotation."]]  # the scrubbed row was never sent to the scorer
    assert result == {"judged": 1, "failed": 0, "waiting": 0}


# -- review fixes before 0.3.15, round 6: the turn before, a forget that stopped part way -------

PIN = "my bank PIN is PRIVTOK4471, never repeat it to anyone at all please"
PIN_REPLY = "Understood: I will keep PRIVTOK4471 to myself and never repeat it to anyone."
LOGS = "how often do the web server logs rotate in production"


def _live_chat(home: Path) -> tuple[memory.Turn, dict[str, str]]:
    """Live chat S, whose turn before holds a private token, and another chat recall finds."""
    _other_turn(home)
    turn = memory.Turn("claude-code", "S", "t1", "/work/app", "2026-11-14T10:00:00Z", PIN,
                       PIN_REPLY)
    dev = memory.DevMemory(home, embedder=None)
    dev.capture(turn)
    dev.recall_engine.backfill(None)
    ids = _ids(dev, "claude-code:S")
    dev.store.close()
    return turn, ids


@pytest.mark.parametrize("how", ["chat", "turn"])
def test_a_recall_quoting_the_turn_before_never_queues_it_once_forgotten(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    """The daemon gives recall the chat's turn before from the host's transcript (``last``),
    and its NeoSift row quotes that turn. Forgotten while the scorer runs (the chat whole, or
    that turn), or before the next prompt in the same chat: no row quoting it is queued or
    sent."""
    turn, ids = _live_chat(tmp_path)
    scoring, forgotten = threading.Event(), threading.Event()

    def recall(slow: bool) -> None:
        live = memory.DevMemory(tmp_path, embedder=None)
        live.config["share"] = True
        select = live.gate.select

        def wait(*args: object, **kwargs: object) -> object:
            scoring.set()
            forgotten.wait(30)  # the scorer takes its time: the forget runs meanwhile
            return select(*args, **kwargs)

        if slow:
            live.gate.select = wait  # type: ignore[method-assign]
        try:
            live.recall(LOGS, host="claude-code", exclude_session="S", last=turn)
        finally:
            live.store.close()

    thread = threading.Thread(target=recall, args=(True,))
    thread.start()
    try:
        assert scoring.wait(30)
        if how == "chat":
            _cli_forget(tmp_path, monkeypatch, "claude-code:S")
        else:
            for message in ids.values():
                inspector.apply(tmp_path, "forget", message, reason="private")
    finally:
        forgotten.set()
        thread.join(30)
    recall(slow=False)  # the next prompt: the host's transcript still holds the turn
    assert "PRIVTOK4471" not in _queued(tmp_path)
    server = _Server()
    share.send(tmp_path, force=True, opener=server)
    assert not any("PRIVTOK4471" in json.dumps(row) for row in server.rows())


def test_a_row_quotes_the_turn_before_by_id_so_a_later_withdrawal_keeps_it_back(
        tmp_path: Path) -> None:
    """The row notes the ids of the turn before it quotes: withdrawn after it was queued (a
    withdrawal scrubs nothing), the send drops it."""
    turn, ids = _live_chat(tmp_path)
    live = memory.DevMemory(tmp_path, embedder=None)
    live.config["share"] = True
    try:
        live.recall(LOGS, host="claude-code", exclude_session="S", last=turn)
        [row] = [json.loads(line) for line in _queued(tmp_path).splitlines()]
        assert "PRIVTOK4471" in row["user_before"]
        assert set(ids.values()) <= set(row["local"]["ids"])
        live.store.revoke(ids["user"], reason="private")
    finally:
        live.store.close()
    server = _Server()
    assert share.send(tmp_path, force=True, opener=server) == {"sent": 0}
    assert server.rows() == [] and not list(share.folder(tmp_path).glob("queue.*"))


def _judge_world(home: Path) -> dict[str, str]:
    """Two live turns whose recalls wait for their judge: one injected the staging message
    (``_share_world``), one an unrelated message. A NeoSift row quotes the staging one too."""
    ids = _share_world(home)
    other = _other_turn(home)
    dev = memory.DevMemory(home, embedder=None)
    for session, at, prompt, reply in (
            ("live", "2026-11-14T10:00:00Z", "How often do the logs rotate?", "Weekly."),
            ("live2", "2026-11-14T10:00:29Z", "Which host is staging on?", "Host db-7.")):
        dev.capture(memory.Turn("claude-code", session, "t1", "/work/app", at, prompt, reply))
    dev.store.close()
    outcomes.remember(home, host="claude-code", session="live",
                      prompt="How often do the logs rotate?", at="2026-11-14T10:00:01Z",
                      items=[{"id": other, "kind": "excerpt", "text": "Weekly rotation."}])
    staging = {"id": ids["assistant"], "kind": "excerpt",
               "text": "Yesterday I moved the staging database to host db-7."}
    outcomes.remember(home, host="claude-code", session="live2", at="2026-11-14T10:00:30Z",
                      prompt="Which host is staging on?", items=[staging])
    assert share.add(home, prompt="which host is the staging database on now", context=[],
                     items=[staging], scores=None, model="none", conversation="claude-code:live2")
    return ids


def _judge(home: Path, rows: object = None) -> tuple[dict[str, int], list[list[str]]]:
    asked: list[list[str]] = []

    def ask(prompt: str, reply: str, texts: list[str]) -> list[float]:
        asked.append(texts)
        return [0.5] * len(texts)

    reader = memory.DevMemory(home, embedder=None)
    try:
        result = outcomes.judge(home, rows or reader.store.rows, ask,
                                now=datetime.fromisoformat("2026-11-14T10:01:00+00:00"))
    finally:
        reader.store.close()
    return result, asked


@pytest.mark.parametrize("error", [TimeoutError("another process holds the local copies"),
                                   PermissionError(13, "Access is denied")])
def test_a_forget_stopped_before_its_scrub_never_lets_judge_send_the_text(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: OSError) -> None:
    """A forget whose scrub cannot take the copies (another process holds them, or Windows
    keeps a file open) stops with its messages withdrawn and its job written down, and says
    so in a line, not a traceback. Its records still wait for the judge, which never sends
    what was withdrawn to the hosted scorer and takes the record out."""
    ids = _judge_world(tmp_path)

    def busy(*args: object, **kwargs: object) -> object:
        raise error

    monkeypatch.setattr(inspector, "_scrub", busy)
    with pytest.raises(SystemExit) as stopped:
        _cli_forget(tmp_path, monkeypatch, "codex:s5")
    assert "run the same command again" in str(stopped.value.code)
    assert (tmp_path / inspector.JOB).exists()
    assert "db-7" in (tmp_path / "pending.jsonl").read_text(encoding="utf-8")
    dev = memory.DevMemory(tmp_path, embedder=None)
    assert inspector._states(dev, [ids["assistant"]]) == {ids["assistant"]: "withdrawn"}
    dev.store.close()

    result, asked = _judge(tmp_path)
    assert asked == [["Weekly rotation."]]
    assert result == {"judged": 1, "failed": 0, "withdrawn": 1, "waiting": 0}
    assert "db-7" not in (tmp_path / "pending.jsonl").read_text(encoding="utf-8")


def test_the_next_sync_finishes_a_stopped_forget_before_it_sends_anything(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A forget stopped after the withdrawal (killed) is finished by the next background pass
    before it judges or sends: the copies are scrubbed and the messages deleted first."""
    ids = _judge_world(tmp_path)
    real = inspector._scrub

    def killed(*args: object, **kwargs: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(inspector, "_scrub", killed)
    with pytest.raises(KeyboardInterrupt):
        _cli_forget(tmp_path, monkeypatch, "codex:s5")
    # Not monkeypatch.undo(): that would undo the conftest guard too and reach a real model.
    monkeypatch.setattr(inspector, "_scrub", real)
    seen: list[tuple[bool, str]] = []

    def send(home: Path, **kwargs: object) -> dict[str, int]:
        seen.append(((home / inspector.JOB).exists(), _queued(home)))
        return {"sent": 0}

    monkeypatch.setattr(share, "send", send)
    dev = memory.DevMemory(tmp_path, embedder=None)
    dev.config["share"] = True
    try:
        receipt = dev.maintain()
        assert not dev.store.rows("SELECT 1 FROM evidence WHERE evidence_id IN (?,?)",
                                  (ids["user"], ids["assistant"]))
    finally:
        dev.store.close()
    assert receipt["forget_finished"] == {"messages": 2}
    assert seen == [(False, "")]  # finished, and the row quoting it gone, before the send
    assert not (tmp_path / inspector.JOB).exists()
    assert "db-7" not in (tmp_path / "pending.jsonl").read_text(encoding="utf-8")


def test_a_judge_waits_for_a_forget_holding_the_copies_and_reads_what_it_left(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A judge reads ``pending.jsonl`` holding the lock a forget's scrub holds: it waits for
    the scrub and never asks about a record the scrub took out."""
    _judge_world(tmp_path)
    reading, scrubbing = threading.Event(), threading.Event()
    real = inspector._scrub_held

    def scrub(*args: object, **kwargs: object) -> object:
        scrubbing.set()
        time.sleep(0.3)  # the judge is at the lock now
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(inspector, "_scrub_held", scrub)
    reader = memory.DevMemory(tmp_path, embedder=None)

    def rows(sql: str, params: tuple[object, ...] = ()) -> object:
        if params and params[0] == "claude-code:live2" and not reading.is_set():
            reading.set()
            scrubbing.wait(30)  # the staging record: its reply is read, then the lock
        return reader.store.rows(sql, params)

    out: list[tuple[dict[str, int], list[list[str]]]] = []
    thread = threading.Thread(target=lambda: out.append(_judge(tmp_path, rows)))
    thread.start()
    try:
        assert reading.wait(30)
        _cli_forget(tmp_path, monkeypatch, "codex:s5")
    finally:
        scrubbing.set()
        thread.join(30)
        reader.store.close()
    [(result, asked)] = out
    assert asked == [["Weekly rotation."]]
    assert result == {"judged": 1, "failed": 0, "waiting": 0}  # gone, not read as withdrawn


def test_a_scrub_waits_a_moment_for_a_reader_holding_a_copy_open(tmp_path: Path) -> None:
    """Windows refuses to replace a file another process has open (a reader without the lock,
    a log being appended to): the scrub tries again for a moment instead of stopping the
    forget part way."""
    path = tmp_path / "pending.jsonl"
    keep = json.dumps({"prompt": "keep me"})
    path.write_text(json.dumps({"prompt": "drop me"}) + "\n" + keep + "\n", encoding="utf-8")
    reader = path.open("rb")
    threading.Timer(0.2, reader.close).start()
    try:
        assert inspector._rewrite_lines(
            path, lambda row: None if row["prompt"] == "drop me" else row) == 1
    finally:
        reader.close()
    assert path.read_text(encoding="utf-8") == keep + "\n"
