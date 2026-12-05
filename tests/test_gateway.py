"""The gateway: a real HTTP service on a free localhost port, a stand-in OAuth side and a stand-in
memory server. Nothing here touches the network beyond 127.0.0.1 or a real home."""

from __future__ import annotations

import http.client
import json
import os
import socket
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from neocore.shared import gateway, gateway_cli

KEY = "ncm_abcd1234_not-a-real-secret"
TOKEN = "good-token-value"
PUBLIC = "https://memory.example.com"
SECRET_QUERY = "my private search words"
SECRET_ANSWER = "the secret answer text"


@dataclass(frozen=True)
class HttpReply:
    status: int
    body: bytes = b""
    content_type: str = "application/json"
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Grant:
    grant_id: str = "grant_1"
    client_id: str = "https://chatgpt.com/oauth/client.json"
    client_name: str = "ChatGPT"
    scope: str = "memory:read"
    resource: str = PUBLIC + "/mcp"


class FakeAuth:
    """The interface of ``neocore.shared.oauth.AuthServer``, with none of its behaviour."""

    def __init__(self) -> None:
        self.issuer, self.resource = PUBLIC, PUBLIC + "/mcp"
        self.seen: list[tuple[str, str, dict[str, str], bytes, str]] = []
        self.passphrase = ""
        self.live = {"grant_1": {"grant_id": "grant_1", "client_name": "ChatGPT"},
                     "grant_2": {"grant_id": "grant_2", "client_name": "Claude"}}

    def handle(self, method: str, path: str, query: dict[str, str], body: bytes,
               headers: Any, remote_ip: str) -> HttpReply | None:
        if not path.startswith(("/oauth/", "/.well-known/")):
            return None
        self.seen.append((method, path, query, body, remote_ip))
        return HttpReply(200, json.dumps({"route": path}).encode(),
                         headers={"X-Fake": "yes"})

    def verify(self, authorization: str) -> Grant | None:
        return Grant() if authorization == f"Bearer {TOKEN}" else None

    def challenge(self, *, invalid: bool) -> str:
        return 'Bearer resource_metadata="x"' + (', error="invalid_token"' if invalid else "")

    def set_passphrase(self, passphrase: str) -> None:
        self.passphrase = passphrase

    def has_passphrase(self) -> bool:
        return bool(self.passphrase)

    def grants(self) -> list[dict[str, Any]]:
        return list(self.live.values())

    def revoke_grant(self, grant_id: str) -> int:
        if grant_id == "all":
            count, self.live = len(self.live), {}
            return count
        return 1 if self.live.pop(grant_id, None) else 0


def _upstream_tools() -> list[dict[str, Any]]:
    schema = {"type": "object", "properties": {}}
    names = ("neocore_profile", "neocore_search", "neocore_open", "neocore_chats",
             "neocore_timeline", "neocore_facts", "neocore_remember", "neocore_feedback")
    return [{"name": n, "description": f"{n} does a thing", "inputSchema": schema,
             "annotations": {"readOnlyHint": n not in ("neocore_remember", "neocore_feedback")}}
            for n in names]


class FakeMemory:
    """A stand-in for the memory server's ``/mcp``."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.delay = 0.0
        self.status = 200
        memory = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                memory.requests.append({"path": self.path, "auth": self.headers.get(
                    "Authorization"), "body": body})
                time.sleep(memory.delay)
                if body["method"] == "tools/list":
                    result: dict[str, Any] = {"tools": _upstream_tools()}
                else:
                    result = {"content": [{"type": "text", "text": SECRET_ANSWER},
                                          {"type": "image", "data": "AAAA"},
                                          {"type": "text", "text": "second"}],
                              "isError": False, "structuredContent": {"leak": 1}}
                payload = json.dumps({"jsonrpc": "2.0", "id": body["id"],
                                      "result": result}).encode()
                self.send_response(memory.status)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class Client:
    def __init__(self, port: int) -> None:
        self.port = port

    def call(self, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None,
             raw: bytes | None = None) -> tuple[int, dict[str, str], bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        payload = raw if raw is not None else (json.dumps(body).encode() if body is not None
                                               else None)
        try:
            connection.request(method, path, payload, headers or {})
            response = connection.getresponse()
            data = response.read()
            return response.status, {k.lower(): v for k, v in response.getheaders()}, data
        finally:
            connection.close()

    def rpc(self, body: Any, token: str | None = TOKEN,
            headers: dict[str, str] | None = None) -> tuple[int, Any]:
        sent = {"Content-Type": "application/json", **(headers or {})}
        if token:
            sent["Authorization"] = f"Bearer {token}"
        status, _, data = self.call("POST", "/mcp", body, sent)
        return status, (json.loads(data) if data else None)


def _message(method: str, ident: int | None = 1, **params: Any) -> dict[str, Any]:
    message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if ident is not None:
        message["id"] = ident
    if params:
        message["params"] = params
    return message


@pytest.fixture
def memory() -> Iterator[FakeMemory]:
    fake = FakeMemory()
    yield fake
    fake.stop()


@pytest.fixture
def key_file(tmp_path: Path) -> Path:
    path = tmp_path / "gateway.key"
    path.write_text(KEY + "\n", encoding="utf-8")
    return path


def _start(tmp_path: Path, memory: FakeMemory, key_file: Path, **options: Any
           ) -> tuple[gateway.GatewayServer, Client, FakeAuth]:
    auth = FakeAuth()
    upstream = gateway.Upstream(key_file=str(key_file), url=memory.url,
                                seconds=options.pop("seconds", 5.0))
    service = gateway.Gateway(tmp_path / "home", auth=auth, upstream=upstream, public_url=PUBLIC,  # type: ignore[arg-type]
                              allowed_hosts=("chatgpt.com",), **options)
    server = gateway.GatewayServer(service, port=0)
    server.start()
    return server, Client(server.port), auth


@pytest.fixture
def running(tmp_path: Path, memory: FakeMemory, key_file: Path
            ) -> Iterator[SimpleNamespace]:
    server, client, auth = _start(tmp_path, memory, key_file)
    yield SimpleNamespace(client=client, auth=auth, memory=memory, home=tmp_path / "home",
                          server=server)
    server.stop()


# -- routes -----------------------------------------------------------------------------------


def test_health_and_neutral_headers(running: SimpleNamespace) -> None:
    status, headers, data = running.client.call("GET", "/health")
    assert (status, json.loads(data)) == (200, {"ok": True})
    assert headers["server"] == "gateway"
    assert headers["cache-control"] == "no-store"
    assert headers["x-content-type-options"] == "nosniff"


def test_oauth_routes_go_to_the_auth_server_and_unknown_paths_404(
        running: SimpleNamespace) -> None:
    status, headers, data = running.client.call(
        "POST", "/oauth/token?x=1", raw=b"grant_type=authorization_code",
        headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert status == 200 and headers["x-fake"] == "yes" and json.loads(data) == {
        "route": "/oauth/token"}
    method, path, query, body, _ip = running.auth.seen[0]
    assert (method, path, query, body) == ("POST", "/oauth/token", {"x": "1"},
                                           b"grant_type=authorization_code")
    status, _, data = running.client.call("GET", "/nothing")
    assert status == 404 and "error" in json.loads(data)
    assert running.client.call("GET", "/.well-known/oauth-authorization-server")[0] == 200


def test_mcp_needs_a_token_and_says_how_to_get_one(running: SimpleNamespace) -> None:
    status, headers, _ = running.client.call(
        "POST", "/mcp", _message("ping"), {"Content-Type": "application/json"})
    assert status == 401
    assert headers["www-authenticate"] == 'Bearer resource_metadata="x"'
    status, headers, _ = running.client.call(
        "POST", "/mcp", _message("ping"), {"Authorization": "Bearer wrong"})
    assert status == 401 and 'error="invalid_token"' in headers["www-authenticate"]
    assert running.memory.requests == []


def test_get_and_delete_mcp_are_405(running: SimpleNamespace) -> None:
    for method in ("GET", "DELETE"):
        status, headers, _ = running.client.call(method, "/mcp")
        assert status == 405 and headers["allow"] == "POST"


def test_origin_must_be_the_public_host_or_an_allowed_host(running: SimpleNamespace) -> None:
    for origin, expected in (("https://evil.example.net", 403), ("https://chatgpt.com", 200),
                             ("https://memory.example.com", 200),
                             ("https://sub.chatgpt.com", 200),
                             ("https://notchatgpt.com", 403), ("null", 403)):
        status, _ = running.client.rpc(_message("ping"), headers={"Origin": origin})
        assert status == expected, origin
    status, _ = running.client.rpc(_message("ping"), token=None,
                                   headers={"Origin": "https://evil.example.net"})
    assert status == 403  # refused before anyone asks who it is


# -- MCP --------------------------------------------------------------------------------------


def test_initialize_negotiates_the_protocol_and_gives_instructions(
        running: SimpleNamespace) -> None:
    for asked, answered in (("2025-06-18", "2025-06-18"), ("2024-11-05", "2024-11-05"),
                            ("2026-07-28", "2026-07-28"), ("1999-01-01", "2026-07-28"),
                            (None, "2026-07-28")):
        status, reply = running.client.rpc(_message(
            "initialize", protocolVersion=asked, capabilities={},
            clientInfo={"name": "x", "version": "1"}))
        assert status == 200 and reply["id"] == 1
        result = reply["result"]
        assert result["protocolVersion"] == answered
        assert result["capabilities"] == {"tools": {"listChanged": False}}
        assert result["serverInfo"]["name"] == "neocore-gateway"
        assert result["serverInfo"]["title"] == "NeoCore memory"
        assert result["serverInfo"]["version"]
        first = result["instructions"][:512]
        assert "read-only" in first and "neocore_search" in first and "neocore_open" in first
        assert "newer" in result["instructions"]


def test_notifications_get_202_and_no_body(running: SimpleNamespace) -> None:
    status, _, data = running.client.call(
        "POST", "/mcp", _message("notifications/initialized", ident=None),
        {"Authorization": f"Bearer {TOKEN}"})
    assert status == 202 and data == b""
    assert running.client.rpc(_message("ping")) == (200, {"jsonrpc": "2.0", "id": 1,
                                                          "result": {}})


def test_tools_list_is_filtered_annotated_and_cached(running: SimpleNamespace) -> None:
    status, reply = running.client.rpc(_message("tools/list"))
    names = [t["name"] for t in reply["result"]["tools"]]
    assert status == 200
    assert names == ["neocore_profile", "neocore_search", "neocore_open", "neocore_chats",
                     "neocore_timeline", "neocore_facts"]
    assert "neocore_remember" not in names and "neocore_feedback" not in names
    for tool in reply["result"]["tools"]:
        assert tool["title"] and tool["inputSchema"] and tool["description"]
        assert tool["annotations"] == {"title": tool["title"], "readOnlyHint": True,
                                       "destructiveHint": False, "idempotentHint": True,
                                       "openWorldHint": False}
    running.client.rpc(_message("tools/list", 2))
    assert [r["body"]["method"] for r in running.memory.requests] == ["tools/list"]
    assert running.memory.requests[0]["auth"] == f"Bearer {KEY}"


def test_tools_call_is_forwarded_with_the_upstream_key_and_text_only(
        running: SimpleNamespace) -> None:
    status, reply = running.client.rpc(_message(
        "tools/call", name="neocore_search", arguments={"query": SECRET_QUERY},
        _meta={"neocore/exclude_chat": "x"}))
    assert status == 200
    assert reply["result"] == {"content": [{"type": "text", "text": SECRET_ANSWER},
                                           {"type": "text", "text": "second"}],
                               "isError": False}
    sent = running.memory.requests[-1]
    assert sent["path"] == "/mcp" and sent["auth"] == f"Bearer {KEY}"
    assert sent["body"]["params"] == {"name": "neocore_search",
                                      "arguments": {"query": SECRET_QUERY}}
    assert TOKEN not in json.dumps(sent)  # the app's token never goes upstream


def test_tools_not_on_the_allowlist_are_refused_without_asking_upstream(
        running: SimpleNamespace) -> None:
    for name in ("neocore_remember", "neocore_feedback", "anything_else", 7, None):
        status, reply = running.client.rpc(_message(
            "tools/call", name=name, arguments={"text": "write this"}))
        assert status == 200 and reply["result"]["isError"] is True
    assert running.memory.requests == []


def test_bad_arguments_are_a_tool_error(running: SimpleNamespace) -> None:
    _, reply = running.client.rpc(_message("tools/call", name="neocore_search",
                                           arguments=["x"]))
    assert reply["result"]["isError"] is True and running.memory.requests == []


def test_upstream_down_or_slow_is_a_friendly_error(tmp_path: Path, memory: FakeMemory,
                                                   key_file: Path) -> None:
    server, client, _ = _start(tmp_path, memory, key_file, seconds=0.5)
    try:
        memory.delay = 1.5
        _, reply = client.rpc(_message("tools/call", name="neocore_search", arguments={}))
        assert reply["result"] == {"content": [{"type": "text", "text": gateway.UNAVAILABLE}],
                                   "isError": True}
        memory.delay = 0
        memory.stop()
        _, reply = client.rpc(_message("tools/call", name="neocore_open", arguments={}))
        assert reply["result"]["isError"] is True
        assert gateway.UNAVAILABLE in reply["result"]["content"][0]["text"]
        _, reply = client.rpc(_message("tools/list"))
        assert reply["error"]["code"] == -32603
        errors = (tmp_path / "home" / "errors.log").read_text(encoding="utf-8")
        assert "Traceback" not in errors and SECRET_QUERY not in errors
    finally:
        server.stop()


def test_upstream_that_refuses_the_key_is_unavailable_not_a_leak(
        running: SimpleNamespace) -> None:
    running.memory.status = 401
    _, reply = running.client.rpc(_message("tools/call", name="neocore_profile", arguments={}))
    assert reply["result"]["isError"] is True
    assert SECRET_ANSWER not in json.dumps(reply)


def test_a_missing_key_file_is_unavailable(tmp_path: Path, memory: FakeMemory) -> None:
    server, client, _ = _start(tmp_path, memory, tmp_path / "no-such.key")
    try:
        _, reply = client.rpc(_message("tools/call", name="neocore_profile", arguments={}))
        assert reply["result"]["isError"] is True and memory.requests == []
    finally:
        server.stop()


def test_batch_unknown_method_and_invalid_json(running: SimpleNamespace) -> None:
    status, reply = running.client.rpc([_message("ping", 1), _message("nope", 2),
                                        _message("notifications/initialized", None),
                                        {"hello": 1}])
    assert status == 200
    assert [r.get("id") for r in reply] == [1, 2, None]
    assert reply[1]["error"]["code"] == -32601 and reply[2]["error"]["code"] == -32600
    status, reply = running.client.rpc([_message("ping", i) for i in range(21)])
    assert status == 400 and reply["error"]["code"] == -32600
    status, reply = running.client.rpc([])
    assert status == 400
    status, _, data = running.client.call("POST", "/mcp", raw=b"{not json",
                                          headers={"Authorization": f"Bearer {TOKEN}"})
    assert status == 400 and json.loads(data)["error"]["code"] == -32700


def test_body_too_large_is_413_on_every_route(running: SimpleNamespace) -> None:
    big = b"x" * (gateway.MAX_BODY + 1000)
    status, _, _ = running.client.call("POST", "/mcp", raw=big,
                                       headers={"Authorization": f"Bearer {TOKEN}"})
    assert status == 413
    status, _, _ = running.client.call("POST", "/oauth/token", raw=big)
    assert status == 413 and running.auth.seen == []


def test_post_without_a_length_is_411(running: SimpleNamespace) -> None:
    sock = socket.create_connection(("127.0.0.1", running.server.port), timeout=5)
    try:
        sock.sendall(b"POST /oauth/token HTTP/1.1\r\nHost: x\r\n\r\n")
        assert sock.recv(100).startswith(b"HTTP/1.1 411")
    finally:
        sock.close()


# -- limits -----------------------------------------------------------------------------------


def test_each_app_is_limited_per_minute(tmp_path: Path, memory: FakeMemory,
                                        key_file: Path) -> None:
    server, client, _ = _start(tmp_path, memory, key_file, rate_per_grant=3)
    try:
        assert [client.rpc(_message("ping"))[0] for _ in range(3)] == [200, 200, 200]
        status, headers, _ = client.call("POST", "/mcp", _message("ping"),
                                         {"Authorization": f"Bearer {TOKEN}"})
        assert status == 429 and int(headers["retry-after"]) >= 1
        assert client.call("GET", "/health")[0] == 200  # only MCP calls count against the app
    finally:
        server.stop()


def test_each_address_is_limited_over_every_route(tmp_path: Path, memory: FakeMemory,
                                                  key_file: Path) -> None:
    server, client, _ = _start(tmp_path, memory, key_file, rate_per_ip=4)
    try:
        codes = [client.call("GET", "/health")[0] for _ in range(6)]
        assert codes == [200, 200, 200, 200, 429, 429]
        status, headers, _ = client.call("GET", "/health")
        assert status == 429 and int(headers["retry-after"]) >= 1
    finally:
        server.stop()


def test_forwarded_for_is_used_only_when_trusted(tmp_path: Path, memory: FakeMemory,
                                                 key_file: Path) -> None:
    server, client, _ = _start(tmp_path, memory, key_file, rate_per_ip=2,
                               trust_forwarded_for=True)
    try:
        a, b = {"X-Forwarded-For": "203.0.113.7, 10.0.0.1"}, {"X-Forwarded-For": "203.0.113.8"}
        assert [client.call("GET", "/health", headers=a)[0] for _ in range(3)] == [200, 200, 429]
        assert client.call("GET", "/health", headers=b)[0] == 200
        assert client.call("GET", "/health", headers={"X-Forwarded-For": "junk"})[0] == 200
    finally:
        server.stop()
    server, client, _ = _start(tmp_path, memory, key_file, rate_per_ip=2)
    try:
        codes = [client.call("GET", "/health", headers={"X-Forwarded-For": f"203.0.113.{i}"})[0]
                 for i in range(3)]
        assert codes == [200, 200, 429]  # a spoofed header buys nothing
    finally:
        server.stop()


def test_rate_limiter_window_slides() -> None:
    now = [0.0]
    limiter = gateway.RateLimiter(2, window=10, clock=lambda: now[0])
    assert limiter.hit("a") == 0 and limiter.hit("a") == 0
    assert limiter.hit("a") == pytest.approx(10)
    assert limiter.hit("b") == 0
    now[0] = 10.5
    assert limiter.hit("a") == 0


# -- audit ------------------------------------------------------------------------------------


def test_audit_never_holds_arguments_results_tokens_or_queries(running: SimpleNamespace) -> None:
    running.client.rpc(_message("tools/call", name="neocore_search",
                                arguments={"query": SECRET_QUERY}))
    running.client.rpc(_message("tools/call", name=SECRET_QUERY, arguments={}))
    running.client.rpc(_message("tools/list", 2))
    running.client.rpc(_message("ping"), token="wrong-token-value")
    running.client.call("GET", "/health")
    running.client.call("GET", f"/secret-path-{SECRET_QUERY.replace(' ', '-')}")
    text = (running.home / "audit.jsonl").read_text(encoding="utf-8")
    for forbidden in (SECRET_QUERY, SECRET_ANSWER, TOKEN, "wrong-token-value", KEY,
                      "secret-path", SECRET_QUERY.replace(" ", "-")):
        assert forbidden not in text
    lines = [json.loads(line) for line in text.splitlines()]
    search = next(r for r in lines if r.get("tool") == "neocore_search")
    assert search["route"] == "/mcp" and search["status"] == 200 and "ms" in search
    assert search["grant_id"] == "grant_1" and search["client_name"] == "ChatGPT"
    assert search["ip"] == "127.0.0.0/24" and search["at"]
    assert any(r["status"] == 401 and "grant_id" not in r for r in lines)
    assert {r["route"] for r in lines} >= {"/mcp", "/health", "(other)"}


def test_a_crash_is_logged_without_content_and_answers_500(running: SimpleNamespace) -> None:
    def boom(*args: Any) -> None:
        raise RuntimeError("internal detail")

    running.auth.handle = boom  # type: ignore[method-assign]
    status, _, data = running.client.call("GET", "/oauth/authorize?code=SECRETCODE")
    assert status == 500 and json.loads(data) == {"error": "server error"}
    assert b"internal detail" not in data
    audit = (running.home / "audit.jsonl").read_text(encoding="utf-8")
    assert "SECRETCODE" not in audit
    assert "RuntimeError" in (running.home / "errors.log").read_text(encoding="utf-8")


# -- configuration and CLI ----------------------------------------------------------------------


def test_config_round_trip_and_validation(tmp_path: Path) -> None:
    config = gateway.GatewayConfig(public_url="https://memory.example.com/",
                                   upstream_url="http://127.0.0.1:8793", key_file="/k")
    gateway.save_config(tmp_path, config)
    loaded = gateway.load_config(tmp_path)
    assert loaded.public_url == "https://memory.example.com" and loaded.port == 8797
    assert loaded.tools == list(gateway.DEFAULT_TOOLS) and loaded.trusts_forwarded is True
    assert gateway.GatewayConfig(public_url=PUBLIC, upstream_url="http://x", key_file="k",
                                 host="0.0.0.0").trusts_forwarded is False
    if os.name == "posix":
        assert (tmp_path / "gateway.json").stat().st_mode & 0o077 == 0
    for bad in (dict(public_url="http://memory.example.com"),
                dict(public_url="https://memory.example.com/path"),
                dict(public_url=PUBLIC, upstream_socket="/s", upstream_url="http://x"),
                dict(public_url=PUBLIC),
                dict(public_url=PUBLIC, upstream_url="ftp://x"),
                dict(public_url=PUBLIC, upstream_url="http://x", key_file="")):
        fields = {"key_file": "/k", **bad}
        with pytest.raises(ValueError):
            gateway.GatewayConfig(**fields).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="init"):
        gateway.load_config(tmp_path / "empty")


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key_file: Path,
        capsys: pytest.CaptureFixture[str]) -> SimpleNamespace:
    auth = FakeAuth()
    monkeypatch.setattr(gateway, "make_auth", lambda config, home: auth)
    home = tmp_path / "cli-home"

    def run(*argv: str) -> tuple[int, str, str]:
        code = gateway_cli.main(["--home", str(home), *argv])
        out = capsys.readouterr()
        return code, out.out, out.err

    return SimpleNamespace(run=run, auth=auth, home=home, key_file=key_file)


def _init(cli: SimpleNamespace, memory: FakeMemory) -> tuple[int, str, str]:
    return cli.run("init", "--public-url", PUBLIC, "--upstream-url", memory.url,
                   "--key-file", str(cli.key_file), "--port", "9911",
                   "--allow-host", "example.org")


def test_cli_init_writes_config_and_refuses_a_bad_key(cli: SimpleNamespace,
                                                      memory: FakeMemory,
                                                      tmp_path: Path) -> None:
    code, out, _ = _init(cli, memory)
    assert code == 0 and json.loads(out)["mcp_url"] == PUBLIC + "/mcp"
    config = gateway.load_config(cli.home)
    assert (config.port, config.allowed_hosts, config.upstream_url) == (
        9911, ["example.org"], memory.url)
    assert KEY not in (cli.home / "gateway.json").read_text(encoding="utf-8")
    empty = tmp_path / "empty.key"
    empty.write_text("nonsense", encoding="utf-8")
    code, _, err = cli.run("init", "--public-url", PUBLIC, "--upstream-url", memory.url,
                           "--key-file", str(empty))
    assert code == 2 and "does not hold a NeoCore key" in err
    with pytest.raises(SystemExit):  # a socket and a URL together
        cli.run("init", "--public-url", PUBLIC, "--upstream-url", "http://x",
                "--upstream-socket", "/s", "--key-file", str(cli.key_file))


def test_cli_check_lists_what_would_be_exposed(cli: SimpleNamespace,
                                               memory: FakeMemory) -> None:
    _init(cli, memory)
    code, out, _ = cli.run("check")
    report = json.loads(out)
    assert code == 0 and report["upstream"] == "ok" and report["passphrase_set"] is False
    assert report["exposed"] == list(gateway.DEFAULT_TOOLS)
    assert report["not_exposed"] == ["neocore_remember", "neocore_feedback"]
    assert "passphrase" in report["warning"]
    cli.auth.set_passphrase("a long enough passphrase")
    assert json.loads(cli.run("check")[1])["passphrase_set"] is True
    memory.stop()
    code, out, _ = cli.run("check")
    assert code == 1 and json.loads(out)["upstream"].startswith("not reachable")


def test_cli_grants_and_revoke(cli: SimpleNamespace, memory: FakeMemory) -> None:
    _init(cli, memory)
    code, out, _ = cli.run("grants")
    assert code == 0 and [g["grant_id"] for g in json.loads(out)] == ["grant_1", "grant_2"]
    code, out, _ = cli.run("revoke", "grant_1")
    assert (code, json.loads(out)["revoked"]) == (0, 1)
    code, out, _ = cli.run("revoke", "grant_1")
    assert (code, json.loads(out)["revoked"]) == (1, 0)
    assert json.loads(cli.run("revoke", "all")[1])["revoked"] == 1
    assert json.loads(cli.run("grants")[1]) == []


def test_cli_without_init_says_what_to_do(cli: SimpleNamespace) -> None:
    code, _, err = cli.run("check")
    assert code == 2 and "neocore gateway init" in err


def test_cli_passphrase_prompts_twice_and_enforces_a_minimum(
        cli: SimpleNamespace, memory: FakeMemory, monkeypatch: pytest.MonkeyPatch) -> None:
    _init(cli, memory)
    answers = iter(["short", "a long enough passphrase", "different one entirely",
                    "a long enough passphrase", "a long enough passphrase"])
    monkeypatch.setattr(gateway_cli.getpass, "getpass", lambda prompt="": next(answers))
    code, _, err = cli.run("passphrase")
    assert code == 2 and "at least 12" in err and not cli.auth.has_passphrase()
    code, _, err = cli.run("passphrase")
    assert code == 2 and "did not match" in err and not cli.auth.has_passphrase()
    code, out, _ = cli.run("passphrase")
    assert code == 0 and cli.auth.passphrase == "a long enough passphrase"
    assert "long enough" not in out


def test_cli_passphrase_generate_writes_a_private_file_and_prints_only_its_path(
        cli: SimpleNamespace, memory: FakeMemory, tmp_path: Path) -> None:
    _init(cli, memory)
    target = tmp_path / "secret" / "phrase.txt"
    code, out, _ = cli.run("passphrase", "--generate", str(target))
    phrase = target.read_text(encoding="utf-8").strip()
    assert code == 0 and str(target) in out and phrase not in out
    assert len(phrase) >= 24 and cli.auth.passphrase == phrase
    if os.name == "posix":
        assert target.stat().st_mode & 0o077 == 0
    code, _, err = cli.run("passphrase", "--generate", str(target))
    assert code == 2 and "already exists" in err and cli.auth.passphrase == phrase


def test_neocore_help_lists_the_gateway() -> None:
    from neocore import cli as top

    assert "neocore gateway init" in (top.__doc__ or "")


def test_truncate_ip() -> None:
    assert gateway.truncate_ip("203.0.113.77") == "203.0.113.0/24"
    assert gateway.truncate_ip("::ffff:203.0.113.77") == "203.0.113.0/24"
    assert gateway.truncate_ip("2001:db8:1:2:3:4:5:6") == "2001:db8:1::/48"
    assert gateway.truncate_ip("junk") == ""
