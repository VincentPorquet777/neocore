"""Shared erasure, overlapping passes, verified tunnels and bounded transport; no live endpoints."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

from neocore import cli
from neocore.assistant import card_queue as queue
from neocore.assistant import cards, codex_cards, inspector, memory, threads
from neocore.assistant.memory import DevMemory
from neocore.shared import admin, client, manage
from neocore.shared.server import MemoryService
from tests.test_cards import CARD
from tests.test_cards_round5 import _connect, home  # noqa: F401
from tests.test_codex_cards import SESSION, _event, _rollout
from tests.test_threads import Asker, _night, world  # noqa: F401

QUOTE = "An unusual lantern rehearsal needs nine velvet envelopes beside the empty doorway."


@pytest.mark.parametrize("entry", ["cli", "cli-mixed", "cli-queued", "server", "server-mixed"])
def test_card_erasure_scrubs_cross_chat_quotations_through_shared_job(
    home: Path, monkeypatch: pytest.MonkeyPatch, entry: str,  # noqa: F811
) -> None:
    service = MemoryService(home) if entry.startswith("server") else None
    dev = service.writer if service else DevMemory(home, embedder=None)
    if entry != "cli-queued":
        cards.save(dev.store, host="codex", session_id="family-card", text=CARD + QUOTE)
    if "mixed" in entry:
        dev.store.capture("An unrelated message", role="user", thread_id="codex:family-message")
    _connect(home)
    monkeypatch.setattr(client, "send_card", lambda *args, **kwargs: "error")
    monkeypatch.setattr(client, "_call", lambda *args: {"status": "pending"})
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)
    if entry == "cli-queued":
        assert cards.keep(home, host="codex", session_id="family-card", text=CARD + QUOTE) == "held"
    assert cards.keep(home, host="codex", session_id="other", text=CARD + QUOTE) == "held"
    try:
        if service:
            _, token = service.keys.issue("device", "tester")
            raw = json.dumps({"conversation": "codex:family*", "request_id": "a" * 32}).encode()
            reply = service.handle("POST", "/v1/forget", f"Bearer {token}", lambda: raw, len(raw))
            assert reply.status == 200, reply.body
        else:
            cli._forget_local(Namespace(conversation="codex:family*", dry_run=False, reason="test"))
        assert list((home / cards.OUTBOX).glob("*.json")) == []
        assert not dev.store.rows("SELECT 1 FROM chat_cards")
        assert not (home / inspector.JOB).exists()
    finally:
        dev.store.close()
        if service:
            service.recaller.stop()
            service.memory.store.close()


def test_overlapping_scope_passes_skip_without_overwriting_failure_backoff(
    world: tuple[DevMemory, list[str]], monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    dev, _ = world
    entered, release = threading.Event(), threading.Event()
    real = threads.material
    first = threading.get_ident()
    failures: list[Any] = []
    replies: list[Any] = []

    def material(*args: Any) -> Any:
        if threading.get_ident() != first:
            entered.set()
            assert release.wait(5)
        return real(*args)

    def running() -> None:
        try:
            replies.append(threads.form(dev.store, "internal", Asker(fail=True), now=_night(6)))
        except BaseException as error:
            failures.append(error)

    monkeypatch.setattr(threads, "material", material)
    worker = threading.Thread(target=running)
    worker.start()
    try:
        assert entered.wait(5)
        held = threads.form(dev.store, "internal", Asker(), now=_night(6), force=True)
        assert held["calls"] == 0 and held["skipped"] == "scope busy"
    finally:
        release.set()
        worker.join(5)
    assert not failures and len(replies) == 1
    state = threads._state(dev.store.rows, "internal")
    assert state["failures"] == 1 and state["retry_on"] == "2026-11-07"
    assert threads.form(dev.store, "internal", Asker(), now=_night(6), force=True)["calls"] == 0


def test_scope_pass_lock_is_interprocess_and_releases_on_exit(
    world: tuple[DevMemory, list[str]],  # noqa: F811
) -> None:
    dev, _ = world
    # A separate process owns the actual form pass while waiting at material collection.
    script = '''
import sys
from pathlib import Path
from neocore.store import Store
from neocore.assistant import threads
store = Store(sys.argv[1])
original = threads.material
def pause(*args):
    print('locked', flush=True)
    sys.stdin.readline()
    return original(*args)
threads.material = pause
threads.form(store, 'internal', None, force=True)
store.close()
'''
    process = subprocess.Popen([sys.executable, "-c", script, dev.store.path],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout is not None and process.stdout.readline().strip() == "locked"
        held = threads.form(dev.store, "internal", Asker(), now=_night(6), force=True)
        assert held["calls"] == 0 and held.get("skipped") == "scope busy"
    finally:
        process.communicate("release\n", timeout=10)
    assert process.returncode == 0
    assert threads.form(dev.store, "internal", Asker(), now=_night(7), force=True)["calls"] > 0


def test_unknown_or_previous_destination_listener_never_authorizes_a_tunnel(
    home: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    # Patch both the baseline and fixed listener probes: no socket or SSH process is opened.
    monkeypatch.setattr(client, "_port_open", lambda *args: True, raising=False)
    try:
        from neocore.shared import tunnel
    except ImportError:
        tunnel = None
    if tunnel:
        monkeypatch.setattr(tunnel, "_open", lambda *args: True)
        monkeypatch.setattr(tunnel, "_owned", lambda *args: False)
    old = client.Remote("http://127.0.0.1:18890", "", "old.example", "/memory/a.sock")
    new = client.Remote(old.url, "", "new.example", "/memory/b.sock")
    (home / "remote_tunnel.pid").write_text("1234")
    assert not client.ensure_tunnel(home, new, 0.05)


def test_dns_stall_returns_by_deadline_and_cannot_send_after_resolution_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = threading.Event(), threading.Event()
    sent: list[Any] = []

    def resolve(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert release.wait(2)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 1))]

    def make_socket(*args: Any, **kwargs: Any) -> Any:
        sent.append(args)
        raise OSError("no real socket allowed")

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket, "socket", make_socket)
    # A deterministic release also lets the old synchronous resolver finish without hanging.
    timer = threading.Timer(0.25, release.set)
    timer.start()
    started = time.monotonic()
    try:
        with pytest.raises((TimeoutError, client.RemoteError)):
            client._call(client.Remote("http://resolver.example", ""), "POST", "/v1/cards", {}, "test", 0.03)
        elapsed = time.monotonic() - started
        assert elapsed < 0.15
        assert entered.is_set()
    finally:
        release.set()
        timer.join(1)
    time.sleep(0.03)  # allow the cancelled resolver's daemon to finish its no-send check
    assert sent == []


def test_queue_thread_lock_wait_is_bounded_and_sends_nothing_after_expiry(
    home: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    _connect(home)
    entered, release = threading.Event(), threading.Event()
    calls: list[Any] = []
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)
    monkeypatch.setattr(client, "_call", lambda *args: calls.append(args) or {})

    def hold() -> None:
        with queue.locked(home):
            entered.set()
            release.wait(2)

    worker = threading.Thread(target=hold)
    worker.start()
    timer = threading.Timer(0.25, release.set)
    timer.start()
    try:
        assert entered.wait(2)
        started = time.monotonic()
        remote = client.load(home)
        assert client.send_card(remote, home, {"host": "codex", "session_id": "x"}, seconds=0.03) == "error"
        assert time.monotonic() - started < 0.15 and calls == []
    finally:
        release.set()
        worker.join(2)
        timer.join(1)


def test_disconnect_has_a_bounded_same_process_queue_wait(
    home: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    _connect(home)
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(client, "SEND_SECONDS", 0.03)

    def hold() -> None:
        with queue.locked(home):
            entered.set()
            release.wait(2)

    worker = threading.Thread(target=hold)
    worker.start()
    timer = threading.Timer(0.25, release.set)
    timer.start()
    try:
        assert entered.wait(2)
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            manage.disconnect(home)
        assert time.monotonic() - started < 0.15
        assert client.load(home) is not None  # timeout never claims the connection was dropped
    finally:
        release.set()
        worker.join(2)
        timer.join(1)


def test_clearing_threads_preserves_the_persisted_failure_wait(
    world: tuple[DevMemory, list[str]], monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    dev, _ = world
    threads.form(dev.store, "internal", Asker(fail=True), now=_night(6))
    # Exercise the command, not just a state helper.
    monkeypatch.setattr(memory, "DevMemory", lambda **kwargs: dev)
    memory._cards_command(Namespace(command="threads", name="", clear=True, run=False))
    held = threads.form(dev.store, "internal", Asker(), now=_night(6), force=True)
    assert held["calls"] == 0 and held["waiting"] == "until 2026-11-07"


@pytest.mark.parametrize("path", ["/mcp", "/v1/cards", "/v1/recall", "/v1/ack", "/v1/health"])
def test_all_read_transports_reject_a_disconnected_authority(
    home: Path, monkeypatch: pytest.MonkeyPatch, path: str,  # noqa: F811
) -> None:
    _connect(home)
    remote = client.load(home)
    assert remote
    manage.disconnect(home)
    sent: list[Any] = []
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)
    monkeypatch.setattr(client, "_call", lambda *args: sent.append(args) or {})
    with pytest.raises(client.RemoteError, match="connection changed"):
        client._post(remote, home, path, {"check": True}, 0.1)
    assert sent == []


def test_admin_withdrawal_scrubs_queued_derived_wording_without_a_permanent_ban(
    home: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    from neocore.shared import admin

    dev = DevMemory(home, embedder=None)
    ident = dev.store.capture(QUOTE, role="user", thread_id="codex:withdraw")
    _connect(home)
    monkeypatch.setattr(client, "send_card", lambda *args, **kwargs: "error")
    assert cards.keep(home, host="codex", session_id="another", text=CARD + QUOTE) == "held"
    try:
        admin.forget(home, turn=ident, reason="withdraw", authorized_by="admin:test", apply=True)
        assert list((home / cards.OUTBOX).glob("*.json")) == []
        state = json.loads((home / queue.STATE).read_text())
        assert state["erased"] == [] and dev.store.state(ident) == "revoked"
        dev.store.restore(ident, reason="undo")
        assert dev.store.state(ident) == "active"
    finally:
        dev.store.close()


def test_an_outbox_drain_spends_one_total_deadline(
    home: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    _connect(home)
    for number in range(3):
        assert cards._hold(home, {"host": "codex", "session_id": str(number), "text": CARD})
    clock = [100.0]
    budgets: list[float] = []

    def send(*args: Any, seconds: float, **kwargs: Any) -> str:
        budgets.append(seconds)
        clock[0] += min(0.06, seconds)
        return "captured"

    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(client, "send_card", send)
    cards.send_held(home, client.load(home), seconds=0.1)
    assert len(budgets) == 2 and budgets[1] < budgets[0]
    assert len(list((home / cards.OUTBOX).glob("*.json"))) == 1


def test_queue_interprocess_wait_spends_the_request_deadline(
    home: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    _connect(home)
    script = '''
import sys, time
from pathlib import Path
from neocore.assistant import copies
with copies.file_lock(Path(sys.argv[1])):
    print('locked', flush=True)
    time.sleep(0.25)
'''
    process = subprocess.Popen([sys.executable, "-c", script, str(home / "cards-outbox.lock")],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    calls: list[Any] = []
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)
    monkeypatch.setattr(client, "_call", lambda *args: calls.append(args) or {"status": "captured"})
    try:
        assert process.stdout is not None and process.stdout.readline().strip() == "locked"
        started = time.monotonic()
        assert client.send_card(client.load(home), home, {"host": "codex", "session_id": "x"},
                                seconds=0.03) == "error"
        assert time.monotonic() - started < 0.15 and not calls
    finally:
        process.communicate(timeout=5)
    assert process.returncode == 0


def test_matching_destination_and_current_listener_ownership_are_both_required(
    home: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    tunnel = pytest.importorskip("neocore.shared.tunnel")
    remote = client.Remote("http://127.0.0.1:18890", "", "box.example", "/memory/server.sock")
    record = {"pid": 1234, "port": remote.port, "token": "a" * 32,
              "identity": tunnel.identity(remote), "ssh_host": remote.ssh_host,
              "forward": f"127.0.0.1:{remote.port}:{remote.socket}"}
    (home / tunnel.FILE).write_text(json.dumps(record))
    owner = [True]
    monkeypatch.setattr(tunnel, "_owned", lambda *args: owner[0])
    monkeypatch.setattr(tunnel, "_open", lambda *args: True)
    assert client.ensure_tunnel(home, remote, 0.1)
    owner[0] = False
    assert not client.ensure_tunnel(home, remote, 0.1)
    other = client.Remote(remote.url, "", "other.example", remote.socket)
    owner[0] = True
    assert not client.ensure_tunnel(home, other, 0.1)


def test_connected_socket_is_rechecked_before_any_http_credentials_or_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = pytest.importorskip("neocore.shared.transport")
    calls: list[str] = []

    class Socket:
        def settimeout(self, value: Any) -> None:
            pass

        def connect(self, address: Any) -> None:
            calls.append("connect")

        def close(self) -> None:
            calls.append("close")

        def sendall(self, data: Any) -> None:
            calls.append("sent")

    monkeypatch.setattr(socket, "getaddrinfo", lambda *args: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 1))])
    monkeypatch.setattr(socket, "socket", lambda *args: Socket())
    with pytest.raises(OSError, match="unverified"):
        transport.request("http://127.0.0.1:1", "POST", "/v1/cards", {"text": QUOTE},
                          "synthetic-key", 0.1, 1000, lambda seconds: False)
    assert "connect" in calls and "sent" not in calls


def test_connected_card_writer_checks_local_withdrawals_before_asking_the_model(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    dev = DevMemory(home, embedder=None)
    ident = dev.store.capture(QUOTE, role="user", thread_id=f"codex:{SESSION}")
    _connect(home)
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)
    monkeypatch.setattr(client, "_call", lambda *args: {"status": "ok", "previous": ""})
    admin.forget(home, turn=ident, reason="withdraw", authorized_by="admin:test", apply=True)
    asked: list[Any] = []
    try:
        assert codex_cards.writer(_event(tmp_path, _rollout(tmp_path)), home,
                                  lambda *args: asked.append(args) or {}) == "withdrawn"
        assert asked == []
    finally:
        dev.store.close()


def test_status_health_request_rejects_a_dropped_connection(
    home: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    _connect(home)
    remote = client.load(home)
    assert remote
    manage.disconnect(home)
    sent: list[Any] = []
    monkeypatch.setattr(client, "ensure_tunnel", lambda *args: True)
    monkeypatch.setattr(client, "_call", lambda *args: sent.append(args) or {})
    monkeypatch.setattr(memory, "transcript_sources", lambda: [])
    assert client.status(remote, home).get("error") == "connection changed"
    assert sent == []


@pytest.mark.parametrize("interrupted", [False, True])
def test_card_erasure_scrubs_id_linked_paraphrases_even_after_interruption(
    home: Path, monkeypatch: pytest.MonkeyPatch, interrupted: bool,  # noqa: F811
) -> None:
    from neocore.store import Store

    dev = DevMemory(home, embedder=None)
    cards.save(dev.store, host="codex", session_id="short",
               text="As of: 2026-11-05 12:00 UTC\nOrchid flume.")
    [card] = cards.readable(dev.store.rows, {"internal"})
    dev.store.close()
    pending, queued = home / "pending.jsonl", home / "share" / "queue.jsonl"
    queued.parent.mkdir()

    def copies() -> None:
        pending.write_text(json.dumps({"ids": [card.card_id], "texts": ["The flume remains open."]}) + "\n")
        queued.write_text(json.dumps({"local": {"conversation": "codex:else", "ids": [card.card_id]},
                                     "items": [{"text": "The flume remains open."}]}) + "\n")

    copies()
    args = Namespace(conversation="codex:short", dry_run=False, reason="test")
    if interrupted:
        real = Store.forget_chat_cards

        def stop(store: Store, *args: Any, **kwargs: Any) -> int:
            real(store, *args, **kwargs)
            copies()  # a writer that had read before the forget finished late
            raise KeyboardInterrupt("stopped after card deletion")

        with monkeypatch.context() as patch:
            patch.setattr(Store, "forget_chat_cards", stop)
            with pytest.raises(KeyboardInterrupt):
                cli._forget_local(args)
        assert (home / inspector.JOB).exists()
    cli._forget_local(args)
    assert pending.read_text() == "" and queued.read_text() == ""
    assert not (home / inspector.JOB).exists()


def test_withdrawal_scrubs_id_linked_card_and_fact_copies(
    home: Path,  # noqa: F811
) -> None:
    dev = DevMemory(home, embedder=None)
    message = dev.store.capture(QUOTE, role="user", thread_id="codex:withdraw-ids")
    fact = dev.recall_engine.add_fact("Three colours selected.", [message], former="test")
    assert fact
    cards.save(dev.store, host="codex", session_id="withdraw-ids",
               text="As of: 2026-11-05 12:00 UTC\nOrchid flume.")
    [card] = cards.readable(dev.store.rows, {"internal"})
    pending = home / "pending.jsonl"
    pending.write_text("".join(json.dumps({"ids": [ident], "texts": ["A paraphrase remains."]})
                               + "\n" for ident in (fact, card.card_id)))
    try:
        admin.forget(home, turn=message, reason="withdraw", authorized_by="admin:test", apply=True)
        assert pending.read_text() == ""
        assert dev.store.state(message) == "revoked"
    finally:
        dev.store.close()
