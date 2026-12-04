"""Deadline-bounded HTTP. A late resolver can finish, but can never connect or send."""

from __future__ import annotations

import contextlib
import http.client
import json
import socket
import threading
import time
from typing import Any
from urllib.parse import urlsplit

_SLOTS = threading.BoundedSemaphore(4)  # even a resolver that never returns cannot grow threads


def request(url: str, method: str, path: str, body: Any, key: str, seconds: float,
            max_reply: int, verify: Any = None) -> Any:
    end = time.monotonic() + seconds
    cancelled = threading.Event()
    active: list[Any] = []
    result: list[Any] = []
    errors: list[BaseException] = []

    def remaining() -> float:
        left = end - time.monotonic()
        if left <= 0 or cancelled.is_set():
            raise TimeoutError("deadline")
        return left

    def connect(address: Any, timeout: Any = None, source_address: Any = None,
                **kwargs: Any) -> Any:
        # getaddrinfo has no portable timeout. Only this daemon worker may wait for it;
        # cancellation is checked before creating a socket or touching the destination.
        remaining()
        addresses = socket.getaddrinfo(*address, 0, socket.SOCK_STREAM)
        remaining()
        last: OSError | None = None
        for family, kind, proto, _, target in addresses:
            remaining()
            sock = socket.socket(family, kind, proto)
            active.append(sock)
            try:
                sock.settimeout(remaining())
                if source_address:
                    sock.bind(source_address)
                sock.connect(target)
                if verify is not None and not verify(remaining()):
                    raise OSError("unverified tunnel")
                sock.settimeout(remaining())  # TLS inherits only the time left after TCP/DNS
                return sock
            except OSError as error:
                sock.close()
                last = error
        raise last or OSError("no address")

    def run() -> None:
        connection: Any = None
        try:
            parts = urlsplit(url)
            kind = (http.client.HTTPSConnection if parts.scheme == "https"
                    else http.client.HTTPConnection)
            connection = kind(parts.hostname or "", parts.port, timeout=remaining())
            connection._create_connection = connect
            original_send = connection.send

            def send(data: Any) -> None:
                remaining()
                connection.sock.settimeout(remaining())
                original_send(data)

            connection.send = send
            connection.connect()
            remaining()
            payload = json.dumps(body).encode("utf-8") if body is not None else None
            headers = {"Authorization": f"Bearer {key}", "Connection": "close"}
            if payload is not None:
                headers["Content-Type"] = "application/json"
            connection.request(method, parts.path.rstrip("/") + path, payload, headers)
            remaining()
            response = connection.getresponse()
            data, status = response.read(max_reply), response.status
            remaining()
            result.append((status, json.loads(data)))
        except BaseException as error:
            errors.append(error)
        finally:
            if connection is not None:
                with contextlib.suppress(OSError):
                    connection.close()
            _SLOTS.release()

    remaining()
    if not _SLOTS.acquire(timeout=remaining()):
        raise TimeoutError("deadline")
    worker = threading.Thread(target=run, daemon=True, name="neocore-http")
    try:
        worker.start()
    except BaseException:
        _SLOTS.release()
        raise
    worker.join(max(0.0, end - time.monotonic()))
    if worker.is_alive() or time.monotonic() >= end:
        cancelled.set()
        for sock in active:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()
        raise TimeoutError("deadline")
    if errors:
        raise errors[0]
    return result[0]
