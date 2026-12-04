"""Managed SSH forwards: a listener is usable only with verified process/destination ownership."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

FILE = "remote_tunnel.pid"
_PROOF: contextvars.ContextVar[Any] = contextvars.ContextVar("neocore_tunnel_proof", default=None)


def identity(remote: Any) -> str:
    return hashlib.sha256(json.dumps([remote.url, remote.ssh_host, remote.socket]).encode()).hexdigest()


def _read(home: Path) -> dict[str, Any]:
    try:
        value = json.loads((home / FILE).read_text(encoding="utf-8"))
        if (isinstance(value, dict) and type(value.get("pid")) is int and value["pid"] > 0
                and type(value.get("port")) is int and 0 < value["port"] < 65536
                and isinstance(value.get("token"), str) and len(value["token"]) == 32
                and isinstance(value.get("identity"), str)
                and isinstance(value.get("ssh_host"), str)
                and isinstance(value.get("forward"), str)
                and math.isfinite(float(value.get("started") or 0))):
            return value
        return {}
    except (OSError, ValueError, TypeError):
        return {}  # legacy PID files authorize no listener and no process termination


@contextlib.contextmanager
def authorized(home: Path, remote: Any) -> Any:
    record = _read(home)
    token = _PROOF.set((identity(remote), record))
    try:
        yield
    finally:
        _PROOF.reset(token)


def verifier(remote: Any) -> Any:
    if not remote.ssh_host:
        return None
    proof = _PROOF.get()
    if (not proof or proof[0] != identity(remote)
            or not _matches(proof[1], remote)):
        return lambda seconds: False
    return lambda seconds: _owned(proof[1], seconds)


def _matches(record: dict[str, Any], remote: Any) -> bool:
    return (record.get("identity") == identity(remote)
            and record.get("ssh_host") == remote.ssh_host
            and record.get("forward") == f"127.0.0.1:{remote.port}:{remote.socket}")


def _open(port: int, seconds: float) -> bool:
    if seconds <= 0:
        return False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", port))  # occupancy only: no DNS, TCP handshake or payload
            return False
    except OSError:
        return True  # occupied or unverifiable: never start another forward into that port


def _owned(record: dict[str, Any], seconds: float) -> bool:
    """Verify both the listener PID and an unguessable marker in that SSH process's argv."""
    pid, port, token = record.get("pid"), record.get("port"), record.get("token")
    if (not isinstance(pid, int) or pid <= 0 or not isinstance(port, int)
            or not isinstance(token, str) or len(token) != 32 or seconds <= 0):
        return False
    end = time.monotonic() + seconds
    try:
        if sys.platform.startswith("linux"):
            command_line = (Path("/proc") / str(pid) / "cmdline").read_bytes().replace(b"\0", b" ")
            inodes = {line.split()[9] for line in Path("/proc/net/tcp").read_text().splitlines()[1:]
                      if line.split()[1] == f"0100007F:{port:04X}" and line.split()[3] == "0A"}
            held = {os.readlink(fd) for fd in (Path("/proc") / str(pid) / "fd").iterdir()}
            return (time.monotonic() < end and bool(held & {f"socket:[{i}]" for i in inodes})
                    and f"NEOCORE_TUNNEL={token}" in command_line.decode(errors="replace")
                    and str(record.get("forward")) in command_line.decode(errors="replace")
                    and str(record.get("ssh_host")) in command_line.decode(errors="replace"))
        elif os.name == "nt":
            script = (f"$p=Get-CimInstance Win32_Process -Filter 'ProcessId={pid}'; "
                      f"$s=Get-NetTCPConnection -State Listen -LocalPort {port} "
                      f"-ErrorAction SilentlyContinue | Where-Object OwningProcess -eq {pid}; "
                      "if($s -and $p){$p.CommandLine}")
            command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script]
        else:
            # lsof must name this PID as the listener; an unrelated occupied port is refused.
            found = subprocess.run(["lsof", "-nP", "-a", "-p", str(pid),
                                    f"-iTCP:{port}", "-sTCP:LISTEN", "-Fp"],
                                   capture_output=True, timeout=seconds, check=False)
            if f"p{pid}" not in found.stdout.decode(errors="replace").splitlines():
                return False
            command = ["ps", "-p", str(pid), "-o", "args="]
        if time.monotonic() >= end:
            return False
        found = subprocess.run(command, capture_output=True, timeout=end - time.monotonic(),
                               creationflags=0x08000000 if os.name == "nt" else 0, check=False)
        text = found.stdout.decode(errors="replace")
        return (time.monotonic() < end and found.returncode == 0
                and f"NEOCORE_TUNNEL={token}" in text and str(record.get("forward")) in text
                and str(record.get("ssh_host")) in text)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return False


def stop(home: Path, seconds: float = 1.0) -> bool:
    """Under the caller's queue lock, stop only a verified managed process."""
    record = _read(home)
    if not _owned(record, seconds):
        return False
    with contextlib.suppress(OSError):
        os.kill(record["pid"], signal.SIGTERM)
        (home / FILE).unlink(missing_ok=True)
        return True
    return False


def ensure(home: Path, remote: Any, wait: float) -> bool:
    if not (remote.ssh_host and remote.socket and remote.port):
        return not (remote.ssh_host or remote.socket)  # incomplete SSH configuration fails closed
    if urlsplit(remote.url).hostname != "127.0.0.1":
        return False  # never resolve localhost onto a different, unverified IPv6 listener
    end = time.monotonic() + max(0.0, wait)
    record = _read(home)
    if record and _matches(record, remote):
        if _owned(record, end - time.monotonic()):
            return time.monotonic() < end
        from neocore.assistant.memory import _alive

        if _alive(int(record.get("pid") or 0)):
            while time.monotonic() < end:
                if _owned(record, end - time.monotonic()):
                    return time.monotonic() < end
                time.sleep(min(0.05, max(0.0, end - time.monotonic())))
            return False  # a matching process is still starting; don't spawn duplicate forwards
    if _open(remote.port, end - time.monotonic()):
        return False  # unknown, legacy, stale or different destination: never send through it
    if time.monotonic() >= end:
        return False
    token = uuid.uuid4().hex
    forward = f"127.0.0.1:{remote.port}:{remote.socket}"
    try:
        process = subprocess.Popen(
            ["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
             "-o", "ClearAllForwardings=no", "-o", "ConnectTimeout=8",
             "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
             "-o", f"SetEnv=NEOCORE_TUNNEL={token}", "-L", forward, "--", remote.ssh_host],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=0x08000200 if os.name == "nt" else 0, start_new_session=os.name != "nt")
        record = {"pid": process.pid, "identity": identity(remote), "port": remote.port,
                  "token": token, "forward": forward, "ssh_host": remote.ssh_host,
                  "started": time.time()}
        temporary = (home / FILE).with_suffix(".tmp")
        temporary.write_text(json.dumps(record), encoding="utf-8")
        temporary.replace(home / FILE)
    except OSError:
        return False
    while time.monotonic() < end:
        if process.poll() is not None:
            return False
        if _owned(record, end - time.monotonic()):
            return time.monotonic() < end
        time.sleep(min(0.05, max(0.0, end - time.monotonic())))
    return False
