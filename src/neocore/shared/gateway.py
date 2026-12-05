"""The NeoCore Gateway: a read-only remote MCP server for ChatGPT and other OAuth MCP clients.

``neocore gateway serve`` listens on ``127.0.0.1:8797`` (HTTP, stdlib only); put HTTPS in front
of it (a Cloudflare Tunnel or Worker, Caddy, Tailscale Funnel). It lets an AI app that speaks
OAuth search and read one person's NeoCore memory, and never write to it:

    GET  /health                       liveness only ({"ok": true})
    ...  OAuth and discovery routes    answered by ``neocore.shared.oauth.AuthServer`` (the owner
                                       approves each app with a passphrase on a consent page)
    POST /mcp                          MCP over streamable HTTP (JSON replies), bearer token

Behind ``/mcp`` the gateway keeps one key to the real memory server (``neocore server``) in a
file only its owner can read. It exposes an allowlist of read-only tools (never ``remember`` or
``feedback``), forwards each call with that key, and passes back text only. Limits: 256 KB a
request body, 120 MCP requests a minute for each approved app, 300 requests a minute for each
client address. ``audit.jsonl`` records which route or tool was called, by whom, the status and
the time taken, and never an argument, a result, a token or a query.
"""

from __future__ import annotations

import contextlib
import http.client
import ipaddress
import json
import os
import signal
import socket
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, urlsplit

from neocore.shared import keys, transport

if TYPE_CHECKING:  # the OAuth side is loaded only when a gateway is really built
    from neocore.shared.oauth import AuthServer

PORT = 8797
CONFIG_NAME = "gateway.json"
MAX_BODY = 256 * 1024
MAX_UPSTREAM_REPLY = 4 * 1024 * 1024
MAX_BATCH = 20
CONNECTIONS = 64
UPSTREAM_SECONDS = 60.0
TOOLS_TTL = 600.0
RATE_PER_GRANT = 120  # MCP requests a minute for each approved app
RATE_PER_IP = 300  # requests a minute for each client address, over every route
AUDIT_BYTES = 5_000_000
PROTOCOLS = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25", "2026-07-28")
DEFAULT_TOOLS = ("neocore_profile", "neocore_search", "neocore_open", "neocore_chats",
                 "neocore_timeline", "neocore_facts")
TITLES = {
    "neocore_profile": "Read the user's profile briefing",
    "neocore_search": "Search memory",
    "neocore_open": "Open a memory item",
    "neocore_chats": "List the user's chats",
    "neocore_timeline": "Memory timeline",
    "neocore_facts": "Look up facts",
}
READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True,
             "openWorldHint": False}
INSTRUCTIONS = (
    "This is the user's long-term memory, shared by all their AIs (ChatGPT, Claude, Codex and "
    "others) across their machines. It is read-only: you can look things up, never change "
    "them. Start with neocore_search for earlier work, decisions and preferences, or "
    "neocore_chats to see their other chats by summary; open any id a result gives with "
    "neocore_open to read the whole item. Facts carry dates, and when two disagree the newer "
    "one wins. neocore_profile gives a short briefing of who the user is; neocore_timeline and "
    "neocore_facts show how things changed. Say so when memory holds nothing relevant.")
UNAVAILABLE = "NeoCore memory is unavailable right now, try again shortly"
NOT_AVAILABLE = "That tool is not available through this gateway."
_LOOPBACK = ("localhost", "127.0.0.1", "::1")


def default_home() -> Path:
    return Path(os.environ.get("NEOCORE_GATEWAY_HOME") or Path.home() / ".neocore" / "gateway")


def _version() -> str:
    from neocore import __version__

    return __version__


def default_allowed_hosts() -> tuple[str, ...]:
    from neocore.shared.oauth import DEFAULT_ALLOWED_HOSTS

    return tuple(DEFAULT_ALLOWED_HOSTS)


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    descriptor = os.open(temporary, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)
    temporary.replace(path)
    with contextlib.suppress(OSError):
        os.chmod(path, 0o600)


def log_error(home: Path, error: BaseException | str) -> None:
    """The traceback (or a short note), in ``errors.log`` on this machine only. Never request
    content: the gateway does not hold any when it fails."""
    path = home / "errors.log"
    text = (error if isinstance(error, str) else "".join(
        traceback.format_exception(type(error), error, error.__traceback__)))
    with contextlib.suppress(OSError):
        if path.exists() and path.stat().st_size > 1_000_000:
            path.replace(path.with_suffix(".log.1"))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + text + "\n")


# -- configuration ----------------------------------------------------------------------------


@dataclass
class GatewayConfig:
    """``gateway.json``: where the gateway is reached, and what it may reach."""

    public_url: str
    upstream_socket: str = ""
    upstream_url: str = ""
    key_file: str = ""
    host: str = "127.0.0.1"
    port: int = PORT
    allowed_hosts: list[str] = field(default_factory=list)  # empty: the OAuth module's defaults
    tools: list[str] = field(default_factory=lambda: list(DEFAULT_TOOLS))
    trust_forwarded_for: bool | None = None  # None: only when listening on loopback

    @property
    def trusts_forwarded(self) -> bool:
        if self.trust_forwarded_for is not None:
            return self.trust_forwarded_for
        return self.host in _LOOPBACK

    def validate(self) -> None:
        parts = urlsplit(self.public_url)
        local = parts.hostname in _LOOPBACK
        if (parts.scheme not in ("https", "http") or not parts.hostname
                or (parts.scheme == "http" and not local)
                or parts.path not in ("", "/") or parts.query or parts.fragment):
            raise ValueError("public_url must be the site's address, https://host (http only "
                             "for localhost), with no path")
        if bool(self.upstream_socket) == bool(self.upstream_url):
            raise ValueError("give exactly one of an upstream socket and an upstream URL")
        if self.upstream_url and not self.upstream_url.startswith(("http://", "https://")):
            raise ValueError("the upstream URL must start with http:// or https://")
        if not self.key_file:
            raise ValueError("a key file for the upstream memory server is required")
        if not 0 <= self.port <= 65535:
            raise ValueError("port must be 0-65535")
        if not self.tools:
            raise ValueError("the tool allowlist is empty")

    def to_json(self) -> str:
        data: dict[str, Any] = {k: v for k, v in self.__dict__.items() if v not in ("", None)}
        data["public_url"] = self.public_url.rstrip("/")
        return json.dumps(data, indent=1) + "\n"


def load_config(home: Path) -> GatewayConfig:
    """``gateway.json`` of this home, validated. ValueError says what is wrong."""
    path = home / CONFIG_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise ValueError(f"no {CONFIG_NAME} in {home}: run `neocore gateway init` first") from None
    except ValueError:
        raise ValueError(f"{path} is not valid JSON") from None
    if not isinstance(data, dict) or not isinstance(data.get("public_url"), str):
        raise ValueError(f"{path} has no public_url")
    names = GatewayConfig.__dataclass_fields__
    config = GatewayConfig(**{k: v for k, v in data.items() if k in names})
    config.validate()
    return config


def save_config(home: Path, config: GatewayConfig) -> Path:
    config.validate()
    home.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(home, 0o700)
    _write_private(home / CONFIG_NAME, config.to_json())
    return home / CONFIG_NAME


def make_auth(config: GatewayConfig, home: Path) -> AuthServer:
    """The real OAuth side for this configuration."""
    from neocore.shared.oauth import AuthServer

    return AuthServer(home, public_url=config.public_url.rstrip("/"),
                      allowed_hosts=tuple(config.allowed_hosts) or default_allowed_hosts())


# -- the upstream memory server ---------------------------------------------------------------


class UpstreamError(Exception):
    """The memory server could not answer. The message never goes to the AI app."""


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        family = getattr(socket, "AF_UNIX", None)
        if family is None:
            raise OSError("unix sockets are not available on this system")
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(self._path)
        except OSError:
            sock.close()
            raise
        self.sock = sock


class Upstream:
    """One bearer key to the memory server's ``/mcp``, over a unix socket or an http(s) URL."""

    def __init__(self, *, key_file: str, socket_path: str = "", url: str = "",
                 seconds: float = UPSTREAM_SECONDS) -> None:
        self.key_file, self.socket_path, self.seconds = key_file, socket_path, seconds
        base = url.rstrip("/")
        self.url = base[:-4] if base.endswith("/mcp") else base

    def key(self) -> str:
        key = keys.read_key_file(self.key_file)
        if not key.startswith(keys.KEY_PREFIX):
            raise UpstreamError("the upstream key file is missing or holds no key")
        return key

    def rpc(self, message: dict[str, Any]) -> dict[str, Any]:
        """One JSON-RPC request to the memory server; its JSON-RPC answer."""
        key = self.key()
        try:
            if self.socket_path:
                status, body = self._over_socket(message, key)
            else:
                status, body = transport.request(self.url, "POST", "/mcp", message, key,
                                                 self.seconds, MAX_UPSTREAM_REPLY)
        except UpstreamError:
            raise
        except Exception as error:  # timeout, refused, reset, not JSON
            raise UpstreamError(type(error).__name__) from None
        if status != 200 or not isinstance(body, dict):
            raise UpstreamError(f"HTTP {status}")
        return body

    def _over_socket(self, message: dict[str, Any], key: str) -> tuple[int, Any]:
        end = time.monotonic() + self.seconds
        connection = _UnixConnection(self.socket_path, self.seconds)
        try:
            connection.request("POST", "/mcp", json.dumps(message).encode("utf-8"),
                               {"Authorization": f"Bearer {key}", "Connection": "close",
                                "Content-Type": "application/json"})
            response = connection.getresponse()
            data = response.read(MAX_UPSTREAM_REPLY)
            if time.monotonic() >= end:
                raise TimeoutError("deadline")
            return response.status, json.loads(data)
        finally:
            connection.close()


# -- limits and audit -------------------------------------------------------------------------


class RateLimiter:
    """At most ``limit`` hits a ``window`` for each name (a sliding window)."""

    def __init__(self, limit: int, window: float = 60.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.limit, self.window, self._clock = limit, window, clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, name: str) -> float:
        """0.0 when allowed (and counted); else the seconds until it would be."""
        now = self._clock()
        with self._lock:
            if len(self._hits) > 10_000:  # forget names that have gone quiet
                self._hits = {k: v for k, v in self._hits.items() if v and v[-1] > now - self.window}
            queue = self._hits.setdefault(name, deque())
            while queue and queue[0] <= now - self.window:
                queue.popleft()
            if len(queue) >= self.limit:
                return max(0.0, queue[0] + self.window - now)
            queue.append(now)
            return 0.0


def truncate_ip(address: str) -> str:
    """An address kept only to roughly its network: a.b.c.0 or the first 48 bits of IPv6."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return ""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    bits = 24 if ip.version == 4 else 48
    return str(ipaddress.ip_network(f"{ip}/{bits}", strict=False).network_address) + f"/{bits}"


@dataclass
class Reply:
    status: int
    body: bytes = b""
    content_type: str = "application/json"
    headers: dict[str, str] = field(default_factory=dict)


def _json_reply(status: int, value: Any, headers: dict[str, str] | None = None) -> Reply:
    return Reply(status, json.dumps(value).encode("utf-8"), headers=headers or {})


def _error(status: int, message: str, headers: dict[str, str] | None = None) -> Reply:
    return _json_reply(status, {"error": message}, headers)


def _rpc_error(ident: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": ident, "error": {"code": code, "message": message}}


def _tool_error(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": True}


# -- the gateway ------------------------------------------------------------------------------


class Gateway:
    """Everything behind the HTTP layer: routing, origin check, tokens, limits, the allowlist,
    the audit. ``auth`` is the OAuth side (``neocore.shared.oauth.AuthServer`` or a stand-in
    with its interface); ``upstream`` answers JSON-RPC from the memory server."""

    def __init__(self, home: Path, *, auth: AuthServer, upstream: Upstream, public_url: str,
                 tools: tuple[str, ...] = DEFAULT_TOOLS, allowed_hosts: tuple[str, ...] = (),
                 trust_forwarded_for: bool = False, rate_per_grant: int = RATE_PER_GRANT,
                 rate_per_ip: int = RATE_PER_IP, tools_ttl: float = TOOLS_TTL,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.home = home
        home.mkdir(parents=True, exist_ok=True)
        self.auth, self.upstream = auth, upstream
        self.tools = tuple(tools)
        self.public_host = (urlsplit(public_url).hostname or "").lower()
        self.allowed_hosts = tuple(h.lower() for h in allowed_hosts)
        self.trust_forwarded_for = trust_forwarded_for
        self.grant_limiter = RateLimiter(rate_per_grant, clock=clock)
        self.ip_limiter = RateLimiter(rate_per_ip, clock=clock)
        self.tools_ttl, self._clock = tools_ttl, clock
        self._cache: tuple[float, list[dict[str, Any]]] | None = None
        self._cache_lock = threading.Lock()
        self._audit_lock = threading.Lock()

    # -- audit -----------------------------------------------------------------------------

    def audit(self, record: dict[str, Any]) -> None:
        """One JSON line per request. Never an argument, a result, a token or a query."""
        path = self.home / "audit.jsonl"
        record = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **record}
        with self._audit_lock, contextlib.suppress(OSError):
            if path.exists() and path.stat().st_size > AUDIT_BYTES:
                path.replace(path.with_suffix(".jsonl.1"))
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

    # -- one request -----------------------------------------------------------------------

    def client_ip(self, peer: str, headers: Mapping[str, str]) -> str:
        if self.trust_forwarded_for:
            first = headers.get("x-forwarded-for", "").split(",")[0].strip()
            with contextlib.suppress(ValueError):
                return str(ipaddress.ip_address(first))
        return peer

    def handle(self, method: str, target: str, headers: Mapping[str, str],
               read_body: Callable[[], bytes], content_length: int, peer: str) -> Reply:
        """One HTTP request. ``read_body()`` is called only when the route needs the body."""
        started = time.monotonic()
        parts = urlsplit(target)
        route = parts.path.rstrip("/") or "/"
        ip = self.client_ip(peer, headers)
        record: dict[str, Any] = {"route": route if route.startswith(
            ("/mcp", "/oauth", "/health", "/.well-known")) else "(other)",
            "method": method, "ip": truncate_ip(ip)}
        try:
            reply = self._route(method, route, parts.query, headers, read_body, content_length,
                                ip, record)
        except Exception as error:
            log_error(self.home, error)
            reply = _error(500, "server error")
        record.update(status=reply.status, ms=round((time.monotonic() - started) * 1000))
        self.audit(record)
        return reply

    def _route(self, method: str, route: str, query: str, headers: Mapping[str, str],
               read_body: Callable[[], bytes], length: int, ip: str,
               record: dict[str, Any]) -> Reply:
        wait = self.ip_limiter.hit(ip)
        if wait:
            return _error(429, "rate limited", {"Retry-After": str(max(1, round(wait + 0.5)))})
        if route == "/health" and method == "GET":
            return _json_reply(200, {"ok": True})
        if route == "/mcp":
            return self._mcp_http(method, headers, read_body, length, record)
        body = b""
        if method in ("POST", "PUT") and length != 0:
            if length < 0:
                return _error(411, "length required")
            if length > MAX_BODY:
                return _error(413, "request too large")
            body = read_body()
        answered = self.auth.handle(method, route, dict(parse_qsl(query)), body, headers, ip)
        if answered is None:
            return _error(404, "not found")
        return Reply(answered.status, answered.body, answered.content_type,
                     dict(answered.headers))

    # -- /mcp ------------------------------------------------------------------------------

    def _origin_ok(self, origin: str) -> bool:
        host = (urlsplit(origin).hostname or "").lower()
        if not host:
            return False
        allowed = (self.public_host, *self.allowed_hosts)
        return (host in _LOOPBACK or any(host == a or host.endswith("." + a)
                                         for a in allowed if a))

    def _mcp_http(self, method: str, headers: Mapping[str, str], read_body: Callable[[], bytes],
                  length: int, record: dict[str, Any]) -> Reply:
        origin = headers.get("origin")
        if origin is not None and not self._origin_ok(origin):
            return _error(403, "origin not allowed")
        if method != "POST":
            return _error(405, "method not allowed", {"Allow": "POST"})
        authorization = headers.get("authorization", "")
        grant = self.auth.verify(authorization) if authorization else None
        if grant is None:
            return _error(401, "unauthorized", {
                "WWW-Authenticate": self.auth.challenge(invalid=bool(authorization))})
        record.update(grant_id=grant.grant_id, client_name=str(grant.client_name)[:64])
        wait = self.grant_limiter.hit(grant.grant_id)
        if wait:
            return _error(429, "rate limited", {"Retry-After": str(max(1, round(wait + 0.5)))})
        if length < 0:
            return _error(411, "length required")
        if length == 0:
            return _json_reply(400, _rpc_error(None, -32600, "a JSON body is required"))
        if length > MAX_BODY:
            return _error(413, "request too large")
        try:
            message = json.loads(read_body())
        except (ValueError, UnicodeDecodeError):
            return _json_reply(400, _rpc_error(None, -32700, "parse error"))
        messages = message if isinstance(message, list) else [message]
        if not messages or len(messages) > MAX_BATCH:
            return _json_reply(400, _rpc_error(None, -32600,
                                               f"one to {MAX_BATCH} JSON-RPC messages"))
        replies = [r for r in (self._rpc_one(m, record) for m in messages) if r is not None]
        if not replies:
            return Reply(202)
        return _json_reply(200, replies if isinstance(message, list) else replies[0])

    def _rpc_one(self, message: Any, record: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _rpc_error(None, -32600, "invalid request")
        method, ident = message.get("method"), message.get("id")
        if "id" not in message or not isinstance(method, str):
            return None  # a notification (or a stray response): nothing to answer
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        # Only names this gateway knows go to the audit: a client could put anything else there.
        known = method if method in ("initialize", "ping", "tools/list", "tools/call") else "other"
        record["rpc"] = ",".join(filter(None, (record.get("rpc", ""), known)))
        if method == "initialize":
            return {"jsonrpc": "2.0", "id": ident, "result": self._initialize(params)}
        if method == "ping":
            return {"jsonrpc": "2.0", "id": ident, "result": {}}
        if method == "tools/list":
            tools = self._tools()
            if tools is None:
                return _rpc_error(ident, -32603, UNAVAILABLE)
            return {"jsonrpc": "2.0", "id": ident, "result": {"tools": tools}}
        if method == "tools/call":
            name = params.get("name")
            if isinstance(name, str) and name in self.tools:
                record["tool"] = ",".join(filter(None, (record.get("tool", ""), name)))
            return {"jsonrpc": "2.0", "id": ident, "result": self._call(params)}
        return _rpc_error(ident, -32601, "method not found")

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        asked = params.get("protocolVersion")
        return {
            "protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[-1],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "neocore-gateway", "title": "NeoCore memory",
                           "version": _version()},
            "instructions": INSTRUCTIONS,
        }

    def _tools(self) -> list[dict[str, Any]] | None:
        """The upstream's tools filtered to the allowlist, cached for ten minutes; the last
        good list is kept when the memory server is briefly away. None: nothing to show."""
        with self._cache_lock:
            now = self._clock()
            if self._cache and now - self._cache[0] < self.tools_ttl:
                return self._cache[1]
            try:
                answer = self.upstream.rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                listed = answer["result"]["tools"]
                if not isinstance(listed, list):
                    raise UpstreamError("bad tools/list")
            except (UpstreamError, KeyError, TypeError) as error:
                log_error(self.home, f"tools/list upstream failed: {error}")
                return self._cache[1] if self._cache else None
            exposed = [expose(t) for t in listed
                       if isinstance(t, dict) and t.get("name") in self.tools]
            self._cache = (now, exposed)
            return exposed

    def _call(self, params: dict[str, Any]) -> dict[str, Any]:
        name, arguments = params.get("name"), params.get("arguments")
        if not isinstance(name, str) or name not in self.tools:
            return _tool_error(NOT_AVAILABLE)
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return _tool_error("The tool arguments must be a JSON object.")
        try:
            answer = self.upstream.rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                        "params": {"name": name, "arguments": arguments}})
        except UpstreamError as error:
            log_error(self.home, f"tools/call upstream failed: {error}")
            return _tool_error(UNAVAILABLE)
        result = answer.get("result")
        if not isinstance(result, dict):
            log_error(self.home, "tools/call upstream answered without a result")
            return _tool_error("NeoCore memory could not answer that request.")
        content = result.get("content")
        texts = [{"type": "text", "text": c["text"]} for c in content or []
                 if isinstance(c, dict) and c.get("type") == "text"
                 and isinstance(c.get("text"), str)] if isinstance(content, list) else []
        return {"content": texts, "isError": bool(result.get("isError"))}


def expose(tool: dict[str, Any]) -> dict[str, Any]:
    """One upstream tool as this gateway shows it: read-only hints and a title."""
    name = str(tool["name"])
    shown = {k: tool[k] for k in ("name", "description", "inputSchema", "outputSchema")
             if k in tool}
    title = TITLES.get(name) or name.replace("_", " ")
    shown["title"] = title
    shown["annotations"] = {"title": title, **READ_ONLY}
    return shown


# -- HTTP -------------------------------------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30  # a stalled client frees its thread
    gateway: Gateway

    def version_string(self) -> str:
        return "gateway"  # neutral: no software or version

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass  # the audit log is the record

    def _run(self) -> None:
        raw = self.headers.get("Content-Length")
        try:
            length = int(raw) if raw is not None else (-1 if self.command in ("POST", "PUT") else 0)
        except ValueError:
            length = -1
        headers = {k.lower(): v for k, v in self.headers.items()}
        consumed = [False]

        def read_body() -> bytes:
            consumed[0] = True
            return self.rfile.read(length)

        reply = self.gateway.handle(self.command, self.path, headers, read_body, length,
                                    str(self.client_address[0]))
        if length > 0 and not consumed[0]:
            self._drain(length)  # lets a client that is still sending read the refusal
        self.send_response(reply.status)
        payload = b"" if reply.status in (202, 204) else reply.body
        self.send_header("Content-Type", reply.content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        sent = {k.lower() for k in reply.headers}
        for name, value in reply.headers.items():
            self.send_header(name, value)
        if "cache-control" not in sent:
            self.send_header("Cache-Control", "no-store")
        if "x-content-type-options" not in sent:
            self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)
        self.close_connection = True

    def _drain(self, length: int) -> None:
        left = min(length, 2 * MAX_BODY)
        with contextlib.suppress(OSError):
            while left > 0:
                chunk = self.rfile.read(min(left, 65536))
                if not chunk:
                    break
                left -= len(chunk)

    do_GET = do_POST = do_PUT = do_DELETE = do_OPTIONS = do_HEAD = _run


class _Bounded:
    """At most ``CONNECTIONS`` requests in flight; more are dropped, not queued as threads."""

    daemon_threads = True
    request_queue_size = 64

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._slots = threading.BoundedSemaphore(CONNECTIONS)
        super().__init__(*args, **kwargs)  # type: ignore[call-arg]

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)  # type: ignore[attr-defined]
            return
        super().process_request(request, client_address)  # type: ignore[misc]

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)  # type: ignore[misc]
        finally:
            self._slots.release()


class _TcpServer(_Bounded, ThreadingHTTPServer):
    pass


class GatewayServer:
    """The listener around a ``Gateway``."""

    def __init__(self, gateway: Gateway, *, host: str = "127.0.0.1", port: int = PORT) -> None:
        handler = type("Handler", (_Handler,), {"gateway": gateway})
        self.gateway = gateway
        self.server = _TcpServer((host, port), handler)

    @property
    def port(self) -> int:
        return int(self.server.server_address[1])

    def start(self) -> None:
        threading.Thread(target=self.server.serve_forever, daemon=True,
                         kwargs={"poll_interval": 0.2}).start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def build(home: Path, config: GatewayConfig, auth: AuthServer | None = None) -> Gateway:
    """A gateway for this configuration (the real OAuth side unless ``auth`` is given)."""
    upstream = Upstream(key_file=config.key_file, socket_path=config.upstream_socket,
                        url=config.upstream_url)
    return Gateway(home, auth=auth or make_auth(config, home), upstream=upstream,
                   public_url=config.public_url, tools=tuple(config.tools),
                   allowed_hosts=tuple(config.allowed_hosts) or default_allowed_hosts(),
                   trust_forwarded_for=config.trusts_forwarded)


def serve(home: Path, config: GatewayConfig, *, port: int | None = None) -> int:
    """Run in the foreground until interrupted."""
    gateway = build(home, config)
    server = GatewayServer(gateway, host=config.host, port=config.port if port is None else port)
    stop = threading.Event()
    for name in ("SIGINT", "SIGTERM"):
        number = getattr(signal, name, None)
        if number is not None:
            with contextlib.suppress(ValueError):
                signal.signal(number, lambda *_: stop.set())
    server.start()
    print(json.dumps({"serving": True, "home": str(home), "port": server.port,
                      "mcp_url": config.public_url.rstrip("/") + "/mcp",
                      "passphrase_set": gateway.auth.has_passphrase()}), flush=True)
    while not stop.wait(1.0):  # wakes for signals on Windows too
        pass
    server.stop()
    return 0
