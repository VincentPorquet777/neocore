"""``neocore doctor --network``: show that capture, import and recall stay on this machine.

It builds a throwaway memory with your settings (``config.json``: the embedder, the relevance
filter), then captures a turn, imports a small ChatGPT-style export and recalls a dated quote
from it, while every Python network call in this process (DNS lookups, ``connect``,
``create_connection``) and every program start is blocked and counted. Loopback connections
(127.0.0.1, for example to the local NeoSift filter) are let through and counted apart: they
never leave the machine.

A device connected to a memory server (``remote.json``, from ``neocore connect``) sends each
prompt to the server for recall (and, unless upload is off, its finished turns): the check says
so and fails, since its local run is not what that device does.

What it is not: an audit of the whole machine, of other processes, or of native code that
opens sockets without Python. Background syncs are not run: facts, sleep and briefings call a
model by design when you turned them on.
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_LOOPBACK = {"127.0.0.1", "::1", "localhost", "0.0.0.0"}  # noqa: S104 - a name, not a bind


class Blocked(OSError):
    """Raised in place of a network call or program start during the check."""


@dataclass
class Tally:
    outbound: list[str] = field(default_factory=list)
    loopback: list[str] = field(default_factory=list)
    programs: list[str] = field(default_factory=list)

    def network(self, host: Any) -> bool:
        """Count the call; loopback passes (it never leaves the machine), anything else raises."""
        name = str(host[0] if isinstance(host, tuple) else host)
        if name in _LOOPBACK or name.startswith("127."):
            self.loopback.append(name)
            return True
        self.outbound.append(name)
        raise Blocked(f"network blocked by the NeoCore network check: {name}")


@contextmanager
def blocked() -> Iterator[Tally]:
    """Block (and count) network calls and program starts made by Python in this process."""
    tally = Tally()
    saved = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection,
             socket.getaddrinfo, subprocess.Popen.__init__)

    def connect(self: socket.socket, address: Any) -> None:
        tally.network(address)
        return saved[0](self, address)

    def connect_ex(self: socket.socket, address: Any) -> int:
        tally.network(address)
        return saved[1](self, address)

    def create_connection(address: Any, *args: Any, **kwargs: Any) -> socket.socket:
        tally.network(address)
        return saved[2](address, *args, **kwargs)

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        tally.network(host)
        return saved[3](host, *args, **kwargs)

    def popen(self: Any, args: Any, *rest: Any, **kwargs: Any) -> None:
        tally.programs.append(str(args if isinstance(args, str) else (list(args) or [""])[0]))
        raise Blocked("program start blocked by the NeoCore network check")

    socket.socket.connect = connect  # type: ignore[method-assign,assignment]
    socket.socket.connect_ex = connect_ex  # type: ignore[method-assign,assignment]
    socket.create_connection = create_connection  # type: ignore[assignment]
    socket.getaddrinfo = getaddrinfo  # type: ignore[assignment]
    subprocess.Popen.__init__ = popen  # type: ignore[method-assign,assignment]
    try:
        yield tally
    finally:
        (socket.socket.connect, socket.socket.connect_ex, socket.create_connection,  # type: ignore[method-assign]
         socket.getaddrinfo, subprocess.Popen.__init__) = saved  # type: ignore[method-assign]


SAMPLE = [{
    "id": "netcheck-1", "conversation_id": "netcheck-1", "title": "Moving house",
    "create_time": 1714557600, "current_node": "b",
    "mapping": {
        "a": {"id": "a", "parent": None, "children": ["b"], "message": {
            "id": "a", "author": {"role": "user"}, "create_time": 1714557600,
            "content": {"content_type": "text",
                        "parts": ["We signed the lease on the flat in Porto on 1 May."]}}},
        "b": {"id": "b", "parent": "a", "children": [], "message": {
            "id": "b", "author": {"role": "assistant"}, "create_time": 1714557660,
            "recipient": "all",
            "content": {"content_type": "text", "parts": ["Congratulations on Porto!"]}}},
    },
}]


def check(home: Path, *, scratch: Path | None = None) -> dict[str, Any]:
    """Run capture, import and recall on a throwaway copy of ``home``'s settings, blocked."""
    from neocore.assistant import importer
    from neocore.assistant import memory as dev_memory

    owned = scratch is None
    folder = Path(tempfile.mkdtemp(prefix="neocore-netcheck-")) if owned else scratch
    assert folder is not None
    try:
        temp = folder / "memory"
        temp.mkdir(parents=True, exist_ok=True)
        config = dev_memory._read_json(home / "config.json")
        (temp / "config.json").write_text(json.dumps(config), encoding="utf-8")
        export = folder / "conversations.json"
        export.write_text(json.dumps(SAMPLE), encoding="utf-8")
        steps: dict[str, dict[str, Any]] = {}
        with blocked() as tally:
            def step(name: str, job: Any) -> Any:
                before = (len(tally.outbound), len(tally.loopback), len(tally.programs))
                result = job()
                steps[name] = {"outbound": len(tally.outbound) - before[0],
                               "loopback": len(tally.loopback) - before[1],
                               "programs": len(tally.programs) - before[2]}
                return result

            dev = step("open memory", lambda: dev_memory.DevMemory(temp))
            step("capture", lambda: dev.capture(dev_memory.Turn(
                "claude-code", "netcheck", "t1", "", "2024-05-02T09:00:00+00:00",
                "Remind me which bank the mortgage is with.", "Atlantic Savings, fixed rate.")))
            step("import", lambda: importer.run(
                "chatgpt", export, temp, apply=True, facts=False, out=lambda line: None))
            step("index", lambda: dev.recall_engine.refresh(embed_limit=None))
            answer = step("recall", lambda: dev.recall("When did we sign the lease in Porto?"))
            embedder = getattr(dev.recall_engine.embedder, "model_id", "") or ""
            dev.store.close()
        found = "signed the lease on the flat in Porto" in answer
        return {"outbound": len(tally.outbound), "outbound_hosts": sorted(set(tally.outbound)),
                "loopback": len(tally.loopback), "programs": len(tally.programs),
                "program_names": sorted(set(tally.programs)), "recalled_quote": found,
                "steps": steps, "relevance": str(config.get("relevance") or "off"),
                "relevance_scorer": str(config.get("relevance_scorer") or "jev"),
                "embedder": embedder, "remote": _remote(home)}
    finally:
        if owned:
            shutil.rmtree(folder, ignore_errors=True)  # a fresh temp folder this check made


def _remote(home: Path) -> dict[str, Any] | None:
    """The memory server this device uses (``remote.json``), or None: read, never contacted."""
    from neocore.shared import client

    remote = client.load(home)
    if remote is None:
        return None
    return {"url": remote.url, "valid": remote.valid, "upload": remote.valid and remote.upload}


def _remote_result(remote: dict[str, Any]) -> str:
    if not remote["valid"]:
        return ("Result: this device has a remote.json without a usable server address: recall "
                "gives no memory here until it is fixed or removed (`neocore disconnect`). The "
                "local check above is not what this device does.")
    return (f"Result: this device is connected to the memory server {remote['url']} "
            "(remote.json): each prompt is sent there for recall"
            + (" and finished turns are uploaded to it" if remote["upload"] else "")
            + ". The local check above does not cover that path; `neocore disconnect` goes back "
              "to a memory on this machine.")


def report(result: dict[str, Any]) -> list[str]:
    lines = ["Network check: a throwaway memory with your settings; every network call and "
             "program start made by Python in this process was blocked and counted."]
    lines.append(f"  settings: embedder {result['embedder'] or 'none (word matching)'}, "
                 f"relevance filter {result['relevance']}"
                 + (f" ({result['relevance_scorer']})" if result["relevance"] != "off" else ""))
    for name, counts in result["steps"].items():
        lines.append(f"  {name:<12} outbound {counts['outbound']}, loopback {counts['loopback']}, "
                     f"programs started {counts['programs']}")
    lines.append(f"  recall found the imported dated quote: {'yes' if result['recalled_quote'] else 'NO'}")
    if result.get("remote"):
        lines.append(_remote_result(result["remote"]))
    elif result["outbound"] == 0 and result["programs"] == 0:
        lines.append("Result: 0 outbound connections and 0 programs started (no model CLI): "
                     "capture, import and recall stay on this machine.")
    else:
        lines.append(f"Result: {result['outbound']} outbound connection attempt(s) "
                     f"({', '.join(result['outbound_hosts']) or '-'}), {result['programs']} "
                     f"program start(s) ({', '.join(result['program_names']) or '-'}).")
        if result["relevance"] != "off" and result["relevance_scorer"] != "neosift":
            lines.append("  Your relevance filter is on with the hosted scorer (OpenRouter): "
                         "recall sends the prompt and recalled items to it. `neocore sift "
                         "install` (local) or relevance off in config.json keeps recall local.")
    lines.append("This tests NeoCore's own code paths in this process. It is not an audit of the "
                 "machine, other programs, or background syncs (facts and briefings call your "
                 "model when you turned them on).")
    return lines
