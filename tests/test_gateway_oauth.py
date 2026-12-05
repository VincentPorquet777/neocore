"""The gateway's OAuth server (``neocore.shared.oauth``): registration, client metadata
documents, the owner's consent, codes, tokens, revocation and the token check. No network: the
clock and the document fetcher are injected."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import threading
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest

from neocore.shared import oauth
from neocore.shared.oauth import SCOPE, AuthServer, HttpReply

PUBLIC = "https://memory.example.com"
RESOURCE = PUBLIC + "/mcp"
REDIRECT = "https://chatgpt.com/connector_platform_oauth_redirect"
CIMD_URL = "https://chatgpt.com/oauth/client.json"
PASSPHRASE = "correct horse battery staple"
IP = "203.0.113.7"
# The app's real client ID metadata document, as published (logo and key URLs shortened).
CHATGPT_DOCUMENT: dict[str, Any] = {
    "client_id": CIMD_URL,
    "client_uri": "https://chatgpt.com/",
    "redirect_uris": [REDIRECT],
    "token_endpoint_auth_method": "private_key_jwt",
    "token_endpoint_auth_methods_supported": ["none", "private_key_jwt"],
    "grant_types": ["authorization_code", "refresh_token",
                    "urn:ietf:params:oauth:grant-type:jwt-bearer"],
    "response_types": ["code"],
    "client_name": "ChatGPT",
    "logo_uri": "https://chatgpt.com/logo.png",
    "token_endpoint_auth_signing_alg": "RS256",
    "jwks_uri": "https://chatgpt.com/oauth/jwks.json",
}


class Clock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class Fetcher:
    def __init__(self, documents: dict[str, Any] | None = None) -> None:
        self.documents = documents if documents is not None else {CIMD_URL: CHATGPT_DOCUMENT}
        self.calls: list[str] = []

    def __call__(self, url: str) -> dict[str, Any]:
        self.calls.append(url)
        if url not in self.documents:
            raise OSError("not reachable")
        return self.documents[url]


@pytest.fixture(autouse=True)
def quick_scrypt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(oauth, "SCRYPT_N", 2 ** 10)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def fetcher() -> Fetcher:
    return Fetcher()


@pytest.fixture
def server(tmp_path: Path, clock: Clock, fetcher: Fetcher) -> AuthServer:
    auth = AuthServer(tmp_path / "gateway", public_url=PUBLIC + "/", clock=clock,
                      fetch_json=fetcher)
    auth.set_passphrase(PASSPHRASE)
    yield auth
    auth.close()


def call(auth: AuthServer, method: str, path: str, *, query: dict[str, str] | None = None,
         form: dict[str, str] | None = None, body: Any = None,
         headers: dict[str, str] | None = None, ip: str = IP) -> HttpReply:
    raw = b""
    sent: dict[str, str] = {}
    if form is not None:
        raw = urlencode(form).encode()
        sent["content-type"] = "application/x-www-form-urlencoded"
    elif body is not None:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        sent["content-type"] = "application/json"
    sent.update(headers or {})
    reply = auth.handle(method, path, query or {}, raw, sent, ip)
    assert reply is not None
    return reply


def data(reply: HttpReply) -> Any:
    return json.loads(reply.body)


def pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(
        hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


def register(auth: AuthServer, **extra: Any) -> str:
    reply = call(auth, "POST", "/oauth/register",
                 body={"client_name": "ChatGPT", "redirect_uris": [REDIRECT], **extra})
    assert reply.status == 201, reply.body
    return data(reply)["client_id"]


def authorize_query(client_id: str, challenge: str, **extra: str) -> dict[str, str]:
    query = {"response_type": "code", "client_id": client_id, "redirect_uri": REDIRECT,
             "code_challenge": challenge, "code_challenge_method": "S256",
             "state": "st-123", "scope": SCOPE, "resource": RESOURCE}
    query.update(extra)
    return {key: value for key, value in query.items() if value != "-"}


def request_id(reply: HttpReply) -> str:
    found = re.search(r'name="request_id" value="([^"]+)"', reply.body.decode())
    assert found, reply.body
    return found.group(1)


def returned(reply: HttpReply, start: str = REDIRECT) -> dict[str, str]:
    assert reply.status == 302, reply.body
    location = reply.headers["Location"]
    assert location.startswith(start)
    return {key: values[0] for key, values in parse_qs(urlsplit(location).query).items()}


def approve(auth: AuthServer, client_id: str, *, redirect: str = REDIRECT,
            ip: str = IP) -> tuple[str, str]:
    """Run authorize + consent; (code, verifier)."""
    verifier, challenge = pkce()
    page = call(auth, "GET", "/oauth/authorize",
                query=authorize_query(client_id, challenge, redirect_uri=redirect), ip=ip)
    assert page.status == 200, page.body
    answer = call(auth, "POST", "/oauth/authorize", ip=ip, form={
        "request_id": request_id(page), "action": "approve", "passphrase": PASSPHRASE})
    params = returned(answer, redirect)
    assert params["state"] == "st-123" and params["iss"] == PUBLIC
    return params["code"], verifier


def exchange(auth: AuthServer, client_id: str, code: str, verifier: str,
             **extra: str) -> HttpReply:
    form = {"grant_type": "authorization_code", "code": code, "redirect_uri": REDIRECT,
            "client_id": client_id, "code_verifier": verifier, "resource": RESOURCE}
    form.update(extra)
    return call(auth, "POST", "/oauth/token",
                form={key: value for key, value in form.items() if value != "-"})


def refresh(auth: AuthServer, client_id: str, token: str, **extra: str) -> HttpReply:
    return call(auth, "POST", "/oauth/token", form={
        "grant_type": "refresh_token", "refresh_token": token, "client_id": client_id,
        "resource": RESOURCE, **extra})


def tokens(auth: AuthServer, client_id: str) -> dict[str, Any]:
    code, verifier = approve(auth, client_id)
    reply = exchange(auth, client_id, code, verifier)
    assert reply.status == 200, reply.body
    return data(reply)


def bearer(token: str) -> str:
    return f"Bearer {token}"


# -- discovery --------------------------------------------------------------------------------


def test_metadata_documents(server: AuthServer) -> None:
    assert server.issuer == PUBLIC and server.resource == RESOURCE
    for path in ("/.well-known/oauth-protected-resource",
                 "/.well-known/oauth-protected-resource/mcp"):
        reply = call(server, "GET", path)
        assert reply.status == 200 and reply.headers["Access-Control-Allow-Origin"] == "*"
        document = data(reply)
        assert document["resource"] == RESOURCE
        assert document["authorization_servers"] == [PUBLIC]
        assert document["scopes_supported"] == [SCOPE]
    metadata = data(call(server, "GET", "/.well-known/oauth-authorization-server"))
    assert metadata == {
        "issuer": PUBLIC,
        "authorization_endpoint": PUBLIC + "/oauth/authorize",
        "token_endpoint": PUBLIC + "/oauth/token",
        "registration_endpoint": PUBLIC + "/oauth/register",
        "revocation_endpoint": PUBLIC + "/oauth/revoke",
        "scopes_supported": [SCOPE],
        "response_types_supported": ["code"],
        "response_modes_supported": ["query"],
        "grant_types_supported": ["authorization_code", "refresh_token"],
        "token_endpoint_auth_methods_supported": ["none"],
        "revocation_endpoint_auth_methods_supported": ["none"],
        "code_challenge_methods_supported": ["S256"],
        "authorization_response_iss_parameter_supported": True,
        "client_id_metadata_document_supported": True,
    }
    assert "openid" not in json.dumps(metadata) and "service_documentation" not in metadata
    assert server.handle("GET", "/.well-known/openid-configuration", {}, b"", {}, IP) is None
    assert server.handle("POST", "/mcp", {}, b"", {}, IP) is None


def test_preflight_and_wrong_methods(server: AuthServer) -> None:
    for path in ("/oauth/token", "/oauth/register", "/oauth/revoke", "/oauth/authorize",
                 "/.well-known/oauth-authorization-server"):
        reply = call(server, "OPTIONS", path)
        assert reply.status == 204 and reply.headers["Access-Control-Allow-Origin"] == "*"
        assert "Access-Control-Allow-Credentials" not in reply.headers
    reply = call(server, "GET", "/oauth/token")
    assert reply.status == 405 and "POST" in reply.headers["Allow"]


def test_challenge(server: AuthServer) -> None:
    metadata = f'resource_metadata="{PUBLIC}/.well-known/oauth-protected-resource/mcp"'
    assert server.challenge(invalid=False) == f'Bearer {metadata}, scope="{SCOPE}"'
    assert server.challenge(invalid=True).endswith(', error="invalid_token"')


def test_public_url_must_be_https(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        AuthServer(tmp_path, public_url="http://memory.example.com")
    assert AuthServer(tmp_path, public_url="http://127.0.0.1:8797").issuer == \
        "http://127.0.0.1:8797"


# -- full flows -------------------------------------------------------------------------------


def test_registered_client_full_flow(server: AuthServer) -> None:
    reply = call(server, "POST", "/oauth/register",
                 body={"client_name": "ChatGPT", "redirect_uris": [REDIRECT],
                       "grant_types": ["authorization_code", "refresh_token"],
                       "response_types": ["code"], "token_endpoint_auth_method": "none"})
    assert reply.status == 201 and reply.headers["Cache-Control"] == "no-store"
    registered = data(reply)
    client_id = registered["client_id"]
    assert registered["redirect_uris"] == [REDIRECT]
    assert registered["token_endpoint_auth_method"] == "none"
    assert registered["client_name"] == "ChatGPT" and "client_secret" not in registered

    verifier, challenge = pkce()
    page = call(server, "GET", "/oauth/authorize", query=authorize_query(client_id, challenge))
    text = page.body.decode()
    assert page.status == 200 and page.content_type.startswith("text/html")
    assert "ChatGPT" in text and "chatgpt.com" in text
    assert "It cannot add, change or delete anything." in text
    assert "AI provider" in text and 'type="password"' in text

    answer = call(server, "POST", "/oauth/authorize", form={
        "request_id": request_id(page), "action": "approve", "passphrase": PASSPHRASE})
    params = returned(answer)
    assert set(params) == {"code", "state", "iss"}
    assert params["state"] == "st-123" and params["iss"] == PUBLIC

    issued = exchange(server, client_id, params["code"], verifier)
    assert issued.status == 200
    assert issued.headers["Cache-Control"] == "no-store" and issued.headers["Pragma"] == "no-cache"
    first = data(issued)
    assert first["token_type"] == "Bearer" and first["expires_in"] == 3600
    assert first["scope"] == SCOPE and first["refresh_token"] != first["access_token"]

    grant = server.verify(bearer(first["access_token"]))
    assert grant is not None
    assert (grant.client_id, grant.client_name, grant.scope, grant.resource) == (
        client_id, "ChatGPT", SCOPE, RESOURCE)

    renewed = refresh(server, client_id, first["refresh_token"])
    assert renewed.status == 200
    second = data(renewed)
    assert second["refresh_token"] != first["refresh_token"]
    assert server.verify(bearer(second["access_token"])).grant_id == grant.grant_id

    # The rotated refresh token used again: the whole grant goes.
    reused = refresh(server, client_id, first["refresh_token"])
    assert reused.status == 400 and data(reused)["error"] == "invalid_grant"
    assert server.verify(bearer(second["access_token"])) is None
    assert server.verify(bearer(first["access_token"])) is None
    assert refresh(server, client_id, second["refresh_token"]).status == 400
    assert server.grants()[0]["revoked"] is True


def test_metadata_document_client_full_flow(server: AuthServer, fetcher: Fetcher,
                                            clock: Clock) -> None:
    first = tokens(server, CIMD_URL)
    assert fetcher.calls == [CIMD_URL]
    grant = server.verify(bearer(first["access_token"]))
    assert grant is not None and grant.client_id == CIMD_URL and grant.client_name == "ChatGPT"
    listed = server.grants()[0]
    assert listed["client_host"] == "chatgpt.com" and listed["client_id"] == CIMD_URL

    second = data(refresh(server, CIMD_URL, first["refresh_token"]))
    assert server.verify(bearer(second["access_token"])) is not None
    assert data(refresh(server, CIMD_URL, first["refresh_token"]))["error"] == "invalid_grant"
    assert server.verify(bearer(second["access_token"])) is None

    # The document is cached for an hour, then fetched again.
    tokens(server, CIMD_URL)
    assert fetcher.calls == [CIMD_URL]
    clock.advance(3601)
    tokens(server, CIMD_URL)
    assert fetcher.calls == [CIMD_URL, CIMD_URL]


def test_metadata_document_problems_stop_at_a_page(server: AuthServer, fetcher: Fetcher) -> None:
    _, challenge = pkce()

    def page_for(client_id: str, **extra: str) -> HttpReply:
        reply = call(server, "GET", "/oauth/authorize",
                     query=authorize_query(client_id, challenge, **extra))
        assert reply.status >= 400 and "Location" not in reply.headers
        assert reply.content_type.startswith("text/html")
        return reply

    other = "https://chatgpt.com/oauth/other.json"
    fetcher.documents[other] = {**CHATGPT_DOCUMENT, "client_id": CIMD_URL}
    page_for(other)  # the document's client_id is not its own address
    private_only = "https://chatgpt.com/oauth/private.json"
    fetcher.documents[private_only] = {**CHATGPT_DOCUMENT, "client_id": private_only,
                                       "token_endpoint_auth_methods_supported":
                                           ["private_key_jwt"]}
    page_for(private_only)
    page_for(CIMD_URL, redirect_uri="https://chatgpt.com/somewhere-else")
    page_for("https://chatgpt.com/oauth/missing.json")  # the fetch fails
    calls = len(fetcher.calls)
    page_for("https://evil.example/oauth/client.json")  # never fetched: host not allowed
    page_for("http://chatgpt.com/oauth/client.json")
    page_for("https://chatgpt.com/")
    page_for("https://chatgpt.com/oauth/client.json#x")
    assert len(fetcher.calls) == calls


def test_default_fetcher_refuses_unsafe_addresses() -> None:
    with pytest.raises(ValueError):
        oauth.fetch_client_document("http://chatgpt.com/oauth/client.json")
    for url in ("https://127.0.0.1/client.json", "https://localhost/client.json",
                "https://10.0.0.8/client.json", "https://[::1]/client.json"):
        with pytest.raises(ValueError):
            oauth.fetch_client_document(url)


# -- registration -----------------------------------------------------------------------------


def test_registration_checks(server: AuthServer) -> None:
    def error(body: Any) -> str:
        reply = call(server, "POST", "/oauth/register", body=body)
        assert reply.status == 400
        return data(reply)["error"]

    assert error(b"not json") == "invalid_client_metadata"
    assert error({"client_name": "x"}) == "invalid_redirect_uri"
    assert error({"redirect_uris": ["http://chatgpt.com/cb"]}) == "invalid_redirect_uri"
    assert error({"redirect_uris": ["https://evil.example/cb"]}) == "invalid_redirect_uri"
    assert error({"redirect_uris": ["https://chatgpt.com.evil.example/cb"]}) == \
        "invalid_redirect_uri"
    assert error({"redirect_uris": ["https://chatgpt.com/cb#x"]}) == "invalid_redirect_uri"
    assert error({"redirect_uris": ["https://user@chatgpt.com/cb"]}) == "invalid_redirect_uri"
    assert error({"redirect_uris": [REDIRECT],
                  "token_endpoint_auth_method": "client_secret_basic"}) == \
        "invalid_client_metadata"
    assert error({"redirect_uris": [REDIRECT], "grant_types": ["client_credentials"]}) == \
        "invalid_client_metadata"

    for uri in ("http://127.0.0.1:33418/callback", "http://localhost:6274/cb",
                "http://[::1]:9000/cb", "https://sub.claude.ai/api/mcp/auth_callback"):
        assert call(server, "POST", "/oauth/register",
                    body={"redirect_uris": [uri]}).status == 201
    named = data(call(server, "POST", "/oauth/register",
                      body={"redirect_uris": [REDIRECT],
                            "client_name": "  A\x00pp\n\t" + "x" * 300}))
    assert named["client_name"].startswith("App x") and len(named["client_name"]) == 100
    unnamed = data(call(server, "POST", "/oauth/register", body={"redirect_uris": [REDIRECT]}))
    assert unnamed["client_name"] == "chatgpt.com"


def test_registration_limits(server: AuthServer, clock: Clock,
                             monkeypatch: pytest.MonkeyPatch) -> None:
    for _ in range(20):
        register(server)
    limited = call(server, "POST", "/oauth/register", body={"redirect_uris": [REDIRECT]})
    assert limited.status == 429 and "Retry-After" in limited.headers
    assert call(server, "POST", "/oauth/register", body={"redirect_uris": [REDIRECT]},
                ip="198.51.100.9").status == 201
    clock.advance(3601)
    register(server)

    monkeypatch.setattr(oauth, "MAX_CLIENTS", 22)
    assert call(server, "POST", "/oauth/register", body={"redirect_uris": [REDIRECT]},
                ip="198.51.100.10").status == 503
    clock.advance(86400 * 2)  # a day on, clients without a live grant make room
    register(server)


# -- authorization requests -------------------------------------------------------------------


def test_bad_client_or_redirect_never_redirects(server: AuthServer) -> None:
    client_id = register(server)
    _, challenge = pkce()
    for query in (authorize_query("ncg_c_unknown", challenge),
                  authorize_query(client_id, challenge,
                                  redirect_uri="https://chatgpt.com/other"),
                  authorize_query(client_id, challenge, redirect_uri="https://evil.example/cb"),
                  authorize_query("", challenge)):
        reply = call(server, "GET", "/oauth/authorize", query=query)
        assert reply.status == 400 and "Location" not in reply.headers
        assert "form-action 'none'" in reply.headers["Content-Security-Policy"]


def test_error_redirects_carry_iss_and_state(server: AuthServer) -> None:
    client_id = register(server)
    _, challenge = pkce()
    cases = {
        "unsupported_response_type": {"response_type": "token"},
        "invalid_request": {"code_challenge_method": "plain"},
        "invalid_scope": {"scope": "memory:read openid"},
        "invalid_target": {"resource": "https://other.example.com/mcp"},
    }
    for expected, change in cases.items():
        reply = call(server, "GET", "/oauth/authorize",
                     query=authorize_query(client_id, challenge, **change))
        params = returned(reply)
        assert params["error"] == expected and params["error_description"]
        assert params["state"] == "st-123" and params["iss"] == PUBLIC

    # An existing query on the redirect URI is kept.
    local = "http://127.0.0.1:8123/cb?x=1"
    local_id = register(server, redirect_uris=[local])
    reply = call(server, "GET", "/oauth/authorize", query=authorize_query(
        local_id, challenge, redirect_uri=local, response_type="token"))
    params = returned(reply, "http://127.0.0.1:8123/cb?x=1&")
    assert params["x"] == "1" and params["iss"] == PUBLIC


def test_pkce_is_required(server: AuthServer) -> None:
    client_id = register(server)
    verifier, challenge = pkce()
    for change in ({"code_challenge": "-"}, {"code_challenge_method": "-"},
                   {"code_challenge_method": "plain"}, {"code_challenge": "short"}):
        params = returned(call(server, "GET", "/oauth/authorize",
                               query=authorize_query(client_id, challenge, **change)))
        assert params["error"] == "invalid_request" and params["iss"] == PUBLIC

    code, verifier = approve(server, client_id)
    short = exchange(server, client_id, code, "a" * 42)
    assert data(short)["error"] == "invalid_request"
    missing = exchange(server, client_id, code, "-")
    assert data(missing)["error"] == "invalid_request"
    wrong = exchange(server, client_id, code, pkce()[0])
    assert wrong.status == 400 and data(wrong)["error"] == "invalid_grant"
    # A failed try spends the code.
    assert data(exchange(server, client_id, code, verifier))["error"] == "invalid_grant"


def test_resource_forms(server: AuthServer) -> None:
    client_id = register(server)
    for form in (PUBLIC, PUBLIC + "/", RESOURCE + "/", "-"):
        verifier, challenge = pkce()
        page = call(server, "GET", "/oauth/authorize",
                    query=authorize_query(client_id, challenge, resource=form))
        assert page.status == 200
        answer = call(server, "POST", "/oauth/authorize", form={
            "request_id": request_id(page), "action": "approve", "passphrase": PASSPHRASE})
        issued = data(exchange(server, client_id, returned(answer)["code"], verifier,
                               resource=form))
        assert server.verify(bearer(issued["access_token"])).resource == RESOURCE

    code, verifier = approve(server, client_id)
    reply = exchange(server, client_id, code, verifier, resource="https://other.example/mcp")
    assert reply.status == 400 and data(reply)["error"] == "invalid_target"
    issued = tokens(server, client_id)
    reply = refresh(server, client_id, issued["refresh_token"],
                    resource="https://other.example/mcp")
    assert data(reply)["error"] == "invalid_target"


def test_a_token_is_good_only_for_its_resource(tmp_path: Path, clock: Clock,
                                               fetcher: Fetcher) -> None:
    first = AuthServer(tmp_path, public_url=PUBLIC, clock=clock, fetch_json=fetcher)
    first.set_passphrase(PASSPHRASE)
    issued = tokens(first, register(first))
    moved = AuthServer(tmp_path, public_url="https://elsewhere.example.com", clock=clock)
    try:
        assert first.verify(bearer(issued["access_token"])) is not None
        assert moved.verify(bearer(issued["access_token"])) is None
    finally:
        first.close()
        moved.close()


# -- the owner's consent ----------------------------------------------------------------------


def test_deny(server: AuthServer) -> None:
    client_id = register(server)
    _, challenge = pkce()
    page = call(server, "GET", "/oauth/authorize", query=authorize_query(client_id, challenge))
    answer = call(server, "POST", "/oauth/authorize",
                  form={"request_id": request_id(page), "action": "deny"})
    params = returned(answer)
    assert params["error"] == "access_denied" and params["state"] == "st-123"
    assert params["iss"] == PUBLIC and "code" not in params
    again = call(server, "POST", "/oauth/authorize", form={
        "request_id": request_id(page), "action": "approve", "passphrase": PASSPHRASE})
    assert again.status == 400 and "Location" not in again.headers


def test_consent_page_escapes_and_locks_down(server: AuthServer) -> None:
    hostile = '<script>alert("x")</script><img src=x onerror=alert(1)>&\''
    client_id = register(server, client_name=hostile)
    _, challenge = pkce()
    page = call(server, "GET", "/oauth/authorize", query=authorize_query(client_id, challenge))
    text = page.body.decode()
    assert "<script" not in text and "<img" not in text
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in text
    assert "&amp;&#x27;" in text
    assert "src=" not in text.replace("&lt;img src=x", "") and "<link" not in text
    headers = page.headers
    policy = headers["Content-Security-Policy"]
    assert policy == ("default-src 'none'; style-src 'unsafe-inline'; "
                      "form-action 'self' https://chatgpt.com; frame-ancestors 'none'; "
                      "base-uri 'none'")
    assert headers["X-Frame-Options"] == "DENY"
    assert headers["Referrer-Policy"] == "no-referrer"
    assert headers["Cache-Control"] == "no-store"
    assert "Access-Control-Allow-Origin" not in headers
    assert f'action="{PUBLIC}/oauth/authorize"' in text


def test_csp_names_a_local_redirect_origin(server: AuthServer) -> None:
    local = "http://127.0.0.1:33418/callback"
    client_id = register(server, redirect_uris=[local])
    _, challenge = pkce()
    page = call(server, "GET", "/oauth/authorize",
                query=authorize_query(client_id, challenge, redirect_uri=local))
    assert "form-action 'self' http://127.0.0.1:33418;" in page.headers["Content-Security-Policy"]
    assert "127.0.0.1:33418" in page.body.decode()


def test_without_a_passphrase_the_page_says_how(tmp_path: Path, clock: Clock) -> None:
    auth = AuthServer(tmp_path, public_url=PUBLIC, clock=clock)
    try:
        assert not auth.has_passphrase()
        client_id = register(auth)
        _, challenge = pkce()
        page = call(auth, "GET", "/oauth/authorize", query=authorize_query(client_id, challenge))
        text = page.body.decode()
        assert "neocore gateway passphrase" in text and 'type="password"' not in text
        answer = call(auth, "POST", "/oauth/authorize", form={
            "request_id": request_id(page), "action": "approve", "passphrase": PASSPHRASE})
        assert answer.status == 403 and "Location" not in answer.headers
        auth.set_passphrase(PASSPHRASE)
        assert auth.has_passphrase()
        answer = call(auth, "POST", "/oauth/authorize", form={
            "request_id": request_id(page), "action": "approve", "passphrase": PASSPHRASE})
        assert returned(answer)["code"]
    finally:
        auth.close()


def test_passphrase_rules(tmp_path: Path) -> None:
    auth = AuthServer(tmp_path, public_url=PUBLIC)
    with pytest.raises(ValueError):
        auth.set_passphrase("too short")
    assert not auth.has_passphrase()
    auth.set_passphrase(PASSPHRASE)
    stored = (tmp_path / "owner.json").read_text(encoding="utf-8")
    assert PASSPHRASE not in stored and json.loads(stored)["kdf"] == "scrypt"


def test_wrong_passphrase_keeps_the_request_then_locks(server: AuthServer, clock: Clock) -> None:
    client_id = register(server)
    _, challenge = pkce()
    page = call(server, "GET", "/oauth/authorize", query=authorize_query(client_id, challenge))
    rid = request_id(page)

    def answer(passphrase: str, ip: str = IP) -> HttpReply:
        return call(server, "POST", "/oauth/authorize", ip=ip, form={
            "request_id": rid, "action": "approve", "passphrase": passphrase})

    for _ in range(5):
        wrong = answer("not the passphrase")
        assert wrong.status == 200 and "Location" not in wrong.headers
        assert "not right" in wrong.body.decode() and request_id(wrong) == rid
    locked = answer(PASSPHRASE)
    assert locked.status == 429 and "Location" not in locked.headers
    assert "Retry-After" in locked.headers
    # Another address is not locked; the request is still there.
    clock.advance(60)
    assert returned(answer(PASSPHRASE, ip="198.51.100.9"))["code"]

    page = call(server, "GET", "/oauth/authorize", query=authorize_query(client_id, challenge))
    rid = request_id(page)
    assert answer(PASSPHRASE).status == 429
    clock.advance(15 * 60)  # the lock is over; the old request has expired by now
    page = call(server, "GET", "/oauth/authorize", query=authorize_query(client_id, challenge))
    rid = request_id(page)
    assert returned(answer(PASSPHRASE))["code"]


def test_many_wrong_passphrases_lock_everyone(server: AuthServer, clock: Clock) -> None:
    client_id = register(server)
    _, challenge = pkce()
    page = call(server, "GET", "/oauth/authorize", query=authorize_query(client_id, challenge))
    rid = request_id(page)
    for number in range(20):
        call(server, "POST", "/oauth/authorize", ip=f"192.0.2.{number}", form={
            "request_id": rid, "action": "approve", "passphrase": "guess number one"})
    fresh = call(server, "POST", "/oauth/authorize", ip="198.51.100.200", form={
        "request_id": rid, "action": "approve", "passphrase": PASSPHRASE})
    assert fresh.status == 429
    clock.advance(15 * 60 + 1)
    page = call(server, "GET", "/oauth/authorize", query=authorize_query(client_id, challenge))
    fresh = call(server, "POST", "/oauth/authorize", ip="198.51.100.200", form={
        "request_id": request_id(page), "action": "approve", "passphrase": PASSPHRASE})
    assert returned(fresh)["code"]


# -- codes and tokens -------------------------------------------------------------------------


def test_a_reused_code_revokes_its_grant(server: AuthServer) -> None:
    client_id = register(server)
    code, verifier = approve(server, client_id)
    issued = data(exchange(server, client_id, code, verifier))
    assert server.verify(bearer(issued["access_token"])) is not None
    again = exchange(server, client_id, code, verifier)
    assert again.status == 400 and data(again)["error"] == "invalid_grant"
    assert server.verify(bearer(issued["access_token"])) is None
    assert data(refresh(server, client_id, issued["refresh_token"]))["error"] == "invalid_grant"


def test_a_code_is_bound_to_its_client_and_redirect(server: AuthServer) -> None:
    client_id, other = register(server), register(server)
    code, verifier = approve(server, client_id)
    assert data(exchange(server, other, code, verifier))["error"] == "invalid_grant"
    code, verifier = approve(server, client_id)
    reply = exchange(server, client_id, code, verifier,
                     redirect_uri="https://chatgpt.com/other")
    assert data(reply)["error"] == "invalid_grant"
    code, verifier = approve(server, client_id)
    reply = exchange(server, "ncg_c_nobody", code, verifier)
    assert reply.status == 401 and data(reply)["error"] == "invalid_client"


def test_one_code_one_winner_across_threads(server: AuthServer) -> None:
    client_id = register(server)
    code, verifier = approve(server, client_id)
    statuses: list[int] = []
    workers = [threading.Thread(
        target=lambda: statuses.append(exchange(server, client_id, code, verifier).status))
        for _ in range(6)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert sorted(statuses) == [200, 400, 400, 400, 400, 400]


def test_expiry(server: AuthServer, clock: Clock) -> None:
    client_id = register(server)
    _, challenge = pkce()
    page = call(server, "GET", "/oauth/authorize", query=authorize_query(client_id, challenge))
    clock.advance(601)
    late = call(server, "POST", "/oauth/authorize", form={
        "request_id": request_id(page), "action": "approve", "passphrase": PASSPHRASE})
    assert late.status == 400 and "expired" in late.body.decode()

    code, verifier = approve(server, client_id)
    clock.advance(61)
    assert data(exchange(server, client_id, code, verifier))["error"] == "invalid_grant"

    issued = tokens(server, client_id)
    clock.advance(3599)
    assert server.verify(bearer(issued["access_token"])) is not None
    clock.advance(2)
    assert server.verify(bearer(issued["access_token"])) is None
    issued = data(refresh(server, client_id, issued["refresh_token"]))
    assert server.verify(bearer(issued["access_token"])) is not None

    clock.advance(30 * 86400 + 1)  # the refresh token sat unused for 30 days
    assert data(refresh(server, client_id, issued["refresh_token"]))["error"] == "invalid_grant"

    # Used every 20 days, a grant still ends 180 days after approval.
    issued = tokens(server, client_id)
    for _ in range(8):
        clock.advance(20 * 86400)
        reply = refresh(server, client_id, issued["refresh_token"])
        assert reply.status == 200
        issued = data(reply)
    clock.advance(20 * 86400 + 1)
    assert data(refresh(server, client_id, issued["refresh_token"]))["error"] == "invalid_grant"


def test_token_endpoint_requests(server: AuthServer) -> None:
    client_id = register(server)
    code, verifier = approve(server, client_id)
    form = {"grant_type": "authorization_code", "code": code, "redirect_uri": REDIRECT,
            "client_id": client_id, "code_verifier": verifier}
    as_json = call(server, "POST", "/oauth/token", body=form)
    assert as_json.status == 400 and data(as_json)["error"] == "invalid_request"
    for extra in ({"client_secret": "s3cret"}, {"client_assertion": "x.y.z",
                                                 "client_assertion_type": "jwt"}):
        reply = call(server, "POST", "/oauth/token", form={**form, **extra})
        assert reply.status == 401 and data(reply)["error"] == "invalid_client"
    basic = call(server, "POST", "/oauth/token", form=form,
                 headers={"authorization": "Basic eDp5"})
    assert basic.status == 401 and "WWW-Authenticate" in basic.headers
    assert data(call(server, "POST", "/oauth/token",
                     form={**form, "grant_type": "client_credentials"}))["error"] == \
        "unsupported_grant_type"
    assert data(call(server, "POST", "/oauth/token", form={"code": code}))["error"] == \
        "invalid_request"
    twice = urlencode(list(form.items()) + [("code", code)]).encode()
    reply = server.handle("POST", "/oauth/token", {}, twice,
                          {"content-type": "application/x-www-form-urlencoded"}, IP)
    assert data(reply)["error"] == "invalid_request"
    # None of the bad tries spent the code.
    assert call(server, "POST", "/oauth/token", form=form).status == 200
    issued = tokens(server, client_id)
    assert data(refresh(server, client_id, issued["refresh_token"],
                        scope="memory:write"))["error"] == "invalid_scope"
    assert data(refresh(server, "ncg_c_other", issued["refresh_token"]))["error"] == \
        "invalid_grant"
    assert refresh(server, client_id, issued["refresh_token"], scope=SCOPE).status == 200


def test_verify_takes_only_live_access_tokens(server: AuthServer) -> None:
    issued = tokens(server, register(server))
    assert server.verify(bearer(issued["access_token"])) is not None
    assert server.verify("bearer  " + issued["access_token"] + " ") is not None
    for header in ("", "Bearer", "Bearer ", f"Basic {issued['access_token']}",
                   issued["access_token"], bearer(issued["refresh_token"]),
                   bearer("ncg_at_" + "x" * 43), bearer("x" * 600)):
        assert server.verify(header) is None


# -- revocation and the owner's view ----------------------------------------------------------


def test_revoke_endpoint(server: AuthServer) -> None:
    client_id = register(server)
    issued = tokens(server, client_id)
    reply = call(server, "POST", "/oauth/revoke", form={"token": issued["access_token"]})
    assert reply.status == 200
    assert server.verify(bearer(issued["access_token"])) is None
    renewed = data(refresh(server, client_id, issued["refresh_token"]))
    assert server.verify(bearer(renewed["access_token"])) is not None

    assert call(server, "POST", "/oauth/revoke", form={
        "token": renewed["refresh_token"], "token_type_hint": "refresh_token"}).status == 200
    assert server.verify(bearer(renewed["access_token"])) is None
    assert refresh(server, client_id, renewed["refresh_token"]).status == 400

    assert call(server, "POST", "/oauth/revoke", form={"token": "nothing-like-it"}).status == 200
    assert call(server, "POST", "/oauth/revoke", form={}).status == 400

    # Another client's token is left alone.
    issued = tokens(server, client_id)
    call(server, "POST", "/oauth/revoke",
         form={"token": issued["refresh_token"], "client_id": "ncg_c_other"})
    assert server.verify(bearer(issued["access_token"])) is not None


def test_grants_and_revoke_grant(server: AuthServer, clock: Clock) -> None:
    first = tokens(server, register(server))
    clock.advance(10)
    second = tokens(server, CIMD_URL)
    listed = server.grants()
    assert [grant["client_id"] for grant in listed][1].startswith("ncg_c_")
    newest = listed[0]
    assert newest["client_id"] == CIMD_URL and newest["client_name"] == "ChatGPT"
    assert newest["client_host"] == "chatgpt.com" and newest["scope"] == SCOPE
    assert newest["last_used_at"] is None and newest["created_at"].endswith("Z")
    assert newest["active"] and not newest["revoked"] and not newest["expired"]

    server.verify(bearer(second["access_token"]))
    used = server.grants()[0]["last_used_at"]
    assert used is not None
    clock.advance(30)
    server.verify(bearer(second["access_token"]))
    assert server.grants()[0]["last_used_at"] == used  # at most once a minute
    clock.advance(31)
    server.verify(bearer(second["access_token"]))
    assert server.grants()[0]["last_used_at"] != used

    assert server.revoke_grant(newest["grant_id"]) == 1
    assert server.revoke_grant(newest["grant_id"]) == 0
    assert server.revoke_grant("g_nothing") == 0
    assert server.verify(bearer(second["access_token"])) is None
    assert server.verify(bearer(first["access_token"])) is not None
    tokens(server, CIMD_URL)
    assert server.revoke_grant("all") == 2
    assert server.revoke_grant("all") == 0
    assert server.verify(bearer(first["access_token"])) is None
    assert all(grant["revoked"] and not grant["active"] for grant in server.grants())


def test_another_process_sees_revocations(tmp_path: Path, clock: Clock) -> None:
    gateway = AuthServer(tmp_path, public_url=PUBLIC, clock=clock)
    gateway.set_passphrase(PASSPHRASE)
    cli = AuthServer(tmp_path, public_url=PUBLIC, clock=clock)
    try:
        issued = tokens(gateway, register(gateway))
        assert len(cli.grants()) == 1
        assert cli.revoke_grant("all") == 1
        assert gateway.verify(bearer(issued["access_token"])) is None
    finally:
        gateway.close()
        cli.close()


# -- storage ----------------------------------------------------------------------------------


def test_nothing_secret_is_stored_in_plain_text(server: AuthServer) -> None:
    client_id = register(server)
    verifier, challenge = pkce()
    page = call(server, "GET", "/oauth/authorize", query=authorize_query(client_id, challenge))
    rid = request_id(page)
    answer = call(server, "POST", "/oauth/authorize", form={
        "request_id": rid, "action": "approve", "passphrase": PASSPHRASE})
    code = returned(answer)["code"]
    first = data(exchange(server, client_id, code, verifier))
    second = data(refresh(server, client_id, first["refresh_token"]))
    secrets_seen = [rid, code, verifier, PASSPHRASE, first["access_token"],
                    first["refresh_token"], second["access_token"], second["refresh_token"]]
    stored = b"".join(path.read_bytes() for path in server.home.iterdir() if path.is_file())
    server.close()
    stored += b"".join(path.read_bytes() for path in server.home.iterdir() if path.is_file())
    assert b"ChatGPT" in stored  # the files were read
    for value in secrets_seen:
        assert value.encode() not in stored


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_files_are_private(server: AuthServer) -> None:
    tokens(server, register(server))
    for name in ("oauth.db", "owner.json"):
        assert (server.home / name).stat().st_mode & 0o777 == 0o600
