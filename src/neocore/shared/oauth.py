"""OAuth 2.1 for the NeoCore Gateway: one owner, read-only access, public clients only.

The gateway (``neocore.shared.gateway``) lets an AI app such as ChatGPT search one person's
memory. This module is its authorization server and its token check:

    GET  /.well-known/oauth-protected-resource[/mcp]   RFC 9728 resource metadata
    GET  /.well-known/oauth-authorization-server       RFC 8414 server metadata
    POST /oauth/register     RFC 7591 dynamic client registration (JSON)
    GET  /oauth/authorize    checks the request, then shows the owner's consent page
    POST /oauth/authorize    the owner's answer: passphrase + Approve, or Deny
    POST /oauth/token        authorization_code (PKCE S256) and refresh_token (rotated)
    POST /oauth/revoke       RFC 7009

An app names itself with a client ID metadata document (an https ``client_id`` we fetch and
check) or registers once (DCR). Only public clients: no client secrets, PKCE S256 always. Every
authorization redirect, success or error, carries ``iss`` (RFC 9207). Tokens are bound to the
canonical resource ``<public_url>/mcp`` and the one scope ``memory:read``.

Storage is ``<home>/oauth.db`` (SQLite, WAL) and ``<home>/owner.json`` (the passphrase as a
scrypt hash), both mode 600 on POSIX. Codes, tokens and request ids are stored only as SHA-256
hashes; nothing here logs a secret.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import http.client
import ipaddress
import json
import os
import re
import secrets
import socket
import sqlite3
import ssl
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit

from neocore.shared import oauth_pages

SCOPE = "memory:read"
DEFAULT_ALLOWED_HOSTS = ("chatgpt.com", "chat.openai.com", "openai.com", "claude.ai", "claude.com")

ACCESS_TTL = 3600.0                 # an access token lives an hour
REFRESH_IDLE_TTL = 30 * 86400.0     # a refresh token unused for 30 days expires
GRANT_TTL = 180 * 86400.0           # a grant ends 180 days after the owner approved it
CODE_TTL = 60.0
PENDING_TTL = 600.0                 # the consent page is good for 10 minutes
CIMD_CACHE_TTL = 3600.0
TOUCH_EVERY = 60.0                  # a grant's last_used_at is written at most once a minute
SWEEP_EVERY = 600.0
KEEP_SPENT = 86400.0                # used codes and expired tokens are kept a day for reuse checks
KEEP_ENDED_GRANTS = 30 * 86400.0

MAX_CLIENTS = 500
REGISTRATIONS_PER_IP = 20           # per hour
CIMD_FETCHES_PER_IP = 30            # per hour, cache misses only
MAX_PENDING = 200
IP_FAILURES, IP_WINDOW = 5, 900.0           # wrong passphrases from one address
ALL_FAILURES, ALL_WINDOW = 20, 3600.0       # wrong passphrases from anywhere
LOCKOUT = 900.0

MIN_PASSPHRASE, MAX_PASSPHRASE = 12, 1024
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2 ** 15, 8, 1

MAX_JSON_BODY = 64 * 1024
MAX_FORM_BODY = 16 * 1024
MAX_FIELDS = 40
MAX_REDIRECT_URIS = 10
MAX_STATE = 1024
FETCH_TIMEOUT = 5.0
FETCH_LIMIT = 64 * 1024

_JSON = "application/json"
_HTML = "text/html; charset=utf-8"
_TEXT = "text/plain; charset=utf-8"
_LOOPBACK = ("localhost", "127.0.0.1", "::1")
_URI_CHARS = re.compile(r"^[\x21-\x7e]{1,2048}$")
_HOSTNAME = re.compile(
    r"^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)*[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_CHALLENGE = re.compile(r"^[A-Za-z0-9_-]{43}$")
_VERIFIER = re.compile(r"^[A-Za-z0-9._~-]{43,128}$")
_GRANT_TYPES = frozenset({"authorization_code", "refresh_token"})
_CORS = {"Access-Control-Allow-Origin": "*"}
_NO_STORE = {"Cache-Control": "no-store", "Pragma": "no-cache"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS clients (
    client_id TEXT PRIMARY KEY, client_name TEXT NOT NULL, redirect_uris TEXT NOT NULL,
    created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS pending (
    request_hash TEXT PRIMARY KEY, client_id TEXT NOT NULL, client_name TEXT NOT NULL,
    redirect_uri TEXT NOT NULL, state TEXT, code_challenge TEXT NOT NULL, scope TEXT NOT NULL,
    resource TEXT NOT NULL, created_at REAL NOT NULL, expires_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS codes (
    code_hash TEXT PRIMARY KEY, client_id TEXT NOT NULL, client_name TEXT NOT NULL,
    redirect_uri TEXT NOT NULL, code_challenge TEXT NOT NULL, scope TEXT NOT NULL,
    resource TEXT NOT NULL, expires_at REAL NOT NULL, used_at REAL, grant_id TEXT);
CREATE TABLE IF NOT EXISTS grants (
    grant_id TEXT PRIMARY KEY, client_id TEXT NOT NULL, client_name TEXT NOT NULL,
    client_host TEXT NOT NULL, scope TEXT NOT NULL, resource TEXT NOT NULL,
    created_at REAL NOT NULL, expires_at REAL NOT NULL, last_used_at REAL, revoked_at REAL);
CREATE TABLE IF NOT EXISTS tokens (
    token_hash TEXT PRIMARY KEY, grant_id TEXT NOT NULL, kind TEXT NOT NULL,
    created_at REAL NOT NULL, expires_at REAL NOT NULL, rotated_at REAL, revoked_at REAL);
CREATE INDEX IF NOT EXISTS tokens_by_grant ON tokens(grant_id);
PRAGMA user_version = 1;
"""


@dataclass(frozen=True)
class HttpReply:
    status: int
    body: bytes = b""
    content_type: str = _JSON
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Grant:
    grant_id: str
    client_id: str
    client_name: str
    scope: str
    resource: str


@dataclass(frozen=True)
class _Client:
    client_id: str
    client_name: str
    redirect_uris: tuple[str, ...]


class _PageError(Exception):
    """Stop at an HTML page: the client or its return address cannot be trusted."""

    def __init__(self, status: int, title: str, message: str) -> None:
        super().__init__(message)
        self.status, self.title, self.message = status, title, message


class _RedirectError(Exception):
    """Send the browser back to the app with an RFC 6749 error."""

    def __init__(self, error: str, description: str) -> None:
        super().__init__(description)
        self.error, self.description = error, description


class _TokenError(Exception):
    """An RFC 6749 section 5.2 error from the token endpoint."""

    def __init__(self, error: str, description: str, status: int = 400) -> None:
        super().__init__(description)
        self.error, self.description, self.status = error, description, status


# -- small helpers ----------------------------------------------------------------------------


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def _iso(moment: float | None) -> str | None:
    if moment is None:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(moment))


def _s256(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _json(status: int, payload: Any, headers: Mapping[str, str] | None = None) -> HttpReply:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return HttpReply(status, body, _JSON, {**_CORS, **(headers or {})})


def _oauth_error(status: int, error: str, description: str,
                 headers: Mapping[str, str] | None = None) -> HttpReply:
    return _json(status, {"error": error, "error_description": description},
                 {**_NO_STORE, **(headers or {})})


def _page(status: int, page: str, headers: dict[str, str]) -> HttpReply:
    return HttpReply(status, page.encode("utf-8"), _HTML, headers)


def _message(status: int, title: str, message: str) -> HttpReply:
    return _page(status, oauth_pages.message_page(title, message), oauth_pages.page_headers())


def _clean_name(value: Any) -> str:
    """A display name: printable characters only, spaces collapsed, at most 100 characters."""
    if not isinstance(value, str):
        return ""
    printable = "".join(ch if ch.isprintable() else (" " if ch.isspace() else "")
                        for ch in value)
    return " ".join(printable.split())[:100]


def _form(body: bytes) -> dict[str, str]:
    """An ``application/x-www-form-urlencoded`` body; a parameter given twice is an error."""
    if len(body) > MAX_FORM_BODY:
        raise ValueError("the request body is too large")
    try:
        text = body.decode("utf-8")
        pairs = parse_qsl(text, keep_blank_values=True, max_num_fields=MAX_FIELDS)
    except (UnicodeDecodeError, ValueError):
        raise ValueError("the request body is not a valid form") from None
    form: dict[str, str] = {}
    for key, value in pairs:
        if key in form:
            raise ValueError(f"{key} is given more than once")
        form[key] = value
    return form


def _host_allowed(host: str, allowed: Sequence[str]) -> bool:
    return any(host == entry or host.endswith("." + entry) for entry in allowed)


def redirect_problem(uri: Any, allowed_hosts: Sequence[str]) -> str | None:
    """Why ``uri`` may not receive authorization codes, or None when it may: https on an
    allowed host (or a subdomain of one), or http/https on localhost, 127.0.0.1 or [::1]."""
    if not isinstance(uri, str) or not _URI_CHARS.match(uri):
        return "must be an absolute URL without spaces, at most 2048 characters"
    try:
        parts = urlsplit(uri)
        parts.port  # noqa: B018 - raises ValueError for a bad port
    except ValueError:
        return "is not a valid URL"
    if "#" in uri:
        return "must not have a fragment"
    if parts.username is not None or parts.password is not None:
        return "must not carry a user name or password"
    host = parts.hostname or ""
    if host in _LOOPBACK:
        return None if parts.scheme in ("http", "https") else "must use http or https"
    if parts.scheme != "https":
        return "must use https (http is only for localhost)"
    if not _HOSTNAME.match(host):
        return "has an invalid host name"
    if not _host_allowed(host, allowed_hosts):
        return f"goes to {host}, which this gateway does not allow"
    return None


def _cimd_problem(url: str, allowed_hosts: Sequence[str]) -> str | None:
    """Why ``url`` cannot be a client ID metadata document address, or None."""
    if not _URI_CHARS.match(url):
        return "it is not a valid URL"
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises ValueError for a bad port
    except ValueError:
        return "it is not a valid URL"
    host = parts.hostname or ""
    if parts.scheme != "https":
        return "it must use https"
    if "#" in url or parts.username is not None or parts.password is not None:
        return "it must not carry a fragment, user name or password"
    if not _HOSTNAME.match(host) or not _host_allowed(host, allowed_hosts):
        return f"{host or 'its host'} is not an app this gateway allows"
    if parts.path in ("", "/"):
        return "it must name a document, not a bare host"
    return None


def _client_from_document(url: str, document: Any) -> _Client:
    """Check a fetched client ID metadata document; raise ValueError when it is not usable.

    The document's own ``client_id`` must be its URL. We accept only public clients: when the
    document lists ``token_endpoint_auth_methods_supported`` it must include ``none`` (the app
    then picks ``none``, the one method we advertise, whatever its singular preference says);
    a document with only the singular field must name ``none``."""
    if not isinstance(document, dict):
        raise ValueError("the document is not a JSON object")
    if document.get("client_id") != url:
        raise ValueError("the document's client_id is not its own address")
    uris = document.get("redirect_uris")
    if (not isinstance(uris, list) or not uris or len(uris) > MAX_REDIRECT_URIS
            or not all(isinstance(uri, str) for uri in uris)):
        raise ValueError("the document has no valid redirect_uris")
    methods = document.get("token_endpoint_auth_methods_supported")
    if isinstance(methods, list):
        if "none" not in methods:
            raise ValueError("the app does not support public-client token requests")
    elif document.get("token_endpoint_auth_method", "none") != "none":
        raise ValueError("the app does not support public-client token requests")
    name = _clean_name(document.get("client_name")) or (urlsplit(url).hostname or url)
    return _Client(url, name, tuple(uris))


# -- fetching a client ID metadata document ----------------------------------------------------


def _public_address(host: str, port: int) -> str:
    """The address to connect to for ``host``; refuse when any address it resolves to is not a
    public one (loopback, private, link-local, reserved and the like), so a document URL cannot
    reach into the network the gateway runs in."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as error:
        raise ValueError(f"{host} does not resolve") from error
    addresses = []
    for info in infos:
        text = str(info[4][0]).split("%", 1)[0]
        address = ipaddress.ip_address(text)
        mapped = getattr(address, "ipv4_mapped", None)
        if not address.is_global or (mapped is not None and not mapped.is_global):
            raise ValueError(f"{host} resolves to a non-public address")
        addresses.append(text)
    if not addresses:
        raise ValueError(f"{host} does not resolve")
    return addresses[0]


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS to an address checked beforehand, with the certificate checked for the host name,
    so a DNS answer cannot change between the check and the connection."""

    def __init__(self, host: str, port: int, address: str, timeout: float,
                 context: ssl.SSLContext) -> None:
        super().__init__(host, port, timeout=timeout, context=context)
        self._address = address
        self._tls = context

    def connect(self) -> None:
        raw = socket.create_connection((self._address, self.port), self.timeout)
        self.sock = self._tls.wrap_socket(raw, server_hostname=self.host)


def fetch_client_document(url: str) -> dict[str, Any]:
    """Fetch a client ID metadata document: https only, public addresses only, no redirects,
    5 seconds, 64 KB at most, a JSON object."""
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError("client metadata documents must use https")
    port = parts.port or 443
    address = _public_address(parts.hostname, port)
    connection = _PinnedHTTPSConnection(parts.hostname, port, address, FETCH_TIMEOUT,
                                        ssl.create_default_context())
    target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    try:
        connection.request("GET", target, headers={"Accept": "application/json",
                                                   "User-Agent": "neocore-gateway"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"the document answered HTTP {response.status}")
        data = response.read(FETCH_LIMIT + 1)
    finally:
        connection.close()
    if len(data) > FETCH_LIMIT:
        raise ValueError("the document is larger than 64 KB")
    document = json.loads(data.decode("utf-8"))
    if not isinstance(document, dict):
        raise ValueError("the document is not a JSON object")
    return document


# -- in-memory limits --------------------------------------------------------------------------


class _Window:
    """Counts events per key in a sliding window, in memory."""

    def __init__(self, limit: int, window: float) -> None:
        self.limit, self.window = limit, window
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float]:
        events = self._events.setdefault(key, deque())
        while events and events[0] <= now - self.window:
            events.popleft()
        return events

    def full(self, key: str, now: float) -> bool:
        with self._lock:
            full = len(self._prune(key, now)) >= self.limit
            if not self._events[key]:
                del self._events[key]
            return full

    def add(self, key: str, now: float) -> None:
        with self._lock:
            self._prune(key, now).append(now)


class _Lockout:
    """Wrong passphrases: 5 from one address in 15 minutes lock that address, 20 from anywhere
    in an hour lock every address; either lock lasts 15 minutes."""

    def __init__(self) -> None:
        self._failures: deque[tuple[float, str]] = deque()
        self._address_until: dict[str, float] = {}
        self._all_until = 0.0
        self._lock = threading.Lock()

    def wait(self, address: str, now: float) -> float:
        """Seconds until ``address`` may try again; 0 when it may now."""
        with self._lock:
            until = max(self._all_until, self._address_until.get(address, 0.0))
            return max(0.0, until - now)

    def failed(self, address: str, now: float) -> None:
        with self._lock:
            self._failures.append((now, address))
            while self._failures and self._failures[0][0] <= now - ALL_WINDOW:
                self._failures.popleft()
            recent = sum(1 for moment, who in self._failures
                         if who == address and moment > now - IP_WINDOW)
            if recent >= IP_FAILURES:
                self._address_until[address] = now + LOCKOUT
            if len(self._failures) >= ALL_FAILURES:
                self._all_until = now + LOCKOUT
            for who in [who for who, until in self._address_until.items() if until <= now]:
                del self._address_until[who]

    def succeeded(self, address: str) -> None:
        with self._lock:
            self._failures = deque(item for item in self._failures if item[1] != address)


# -- the server --------------------------------------------------------------------------------


def _issuer(public_url: str) -> str:
    text = public_url.strip().rstrip("/")
    parts = urlsplit(text)
    if (parts.scheme not in ("https", "http") or not parts.hostname or parts.query
            or parts.fragment or parts.username or parts.password):
        raise ValueError("public_url must be an https URL such as https://memory.example.com")
    if parts.scheme == "http" and parts.hostname not in _LOOPBACK:
        raise ValueError("public_url must use https (http only for localhost)")
    return text


def _write_private(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    descriptor = os.open(temporary, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)
    temporary.replace(path)
    with contextlib.suppress(OSError):
        os.chmod(path, 0o600)


def _scrypt(passphrase: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(passphrase.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32,
                          maxmem=128 * r * (n + p + 2) + (1 << 20))


class AuthServer:
    """The single-owner OAuth 2.1 authorization server and token check for one gateway home.

    Safe across threads (one SQLite connection behind a lock) and across processes (WAL, so
    the CLI can list or revoke grants while the gateway runs)."""

    def __init__(self, home: Path, *, public_url: str,
                 allowed_hosts: Sequence[str] = DEFAULT_ALLOWED_HOSTS,
                 clock: Callable[[], float] = time.time,
                 fetch_json: Callable[[str], dict[str, Any]] | None = None) -> None:
        self.home = Path(home)
        self.issuer = _issuer(public_url)
        self.resource = self.issuer + "/mcp"
        self.allowed_hosts = tuple(host.strip().lower().lstrip(".") for host in allowed_hosts
                                   if host.strip())
        self._clock = clock
        self._fetch_json = fetch_json or fetch_client_document
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        self._lockout = _Lockout()
        self._registrations = _Window(REGISTRATIONS_PER_IP, 3600.0)
        self._fetches = _Window(CIMD_FETCHES_PER_IP, 3600.0)
        self._documents: dict[str, tuple[float, _Client]] = {}
        self._touched: dict[str, float] = {}
        self._swept = float("-inf")
        self._resource_forms = {self.resource, self.resource + "/", self.issuer,
                                self.issuer + "/"}
        issuer_path = urlsplit(self.issuer).path
        prm = "/.well-known/oauth-protected-resource"
        asm = "/.well-known/oauth-authorization-server"
        self._routes = {prm: "resource_metadata", prm + "/mcp": "resource_metadata",
                        prm + issuer_path + "/mcp": "resource_metadata",
                        asm: "server_metadata", asm + issuer_path: "server_metadata",
                        "/oauth/register": "register", "/oauth/authorize": "authorize",
                        "/oauth/token": "token", "/oauth/revoke": "revoke"}

    # -- storage ------------------------------------------------------------------------------

    def _db(self) -> sqlite3.Connection:
        if self._connection is None:
            self.home.mkdir(parents=True, exist_ok=True)
            path = self.home / "oauth.db"
            if not path.exists():
                os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
            with contextlib.suppress(OSError):
                os.chmod(path, 0o600)
            connection = sqlite3.connect(str(path), timeout=10.0, check_same_thread=False,
                                         isolation_level=None)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA busy_timeout=10000")
            connection.executescript(_SCHEMA)
            self._connection = connection
        return self._connection

    @contextlib.contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """One write transaction, committed unless the block raises."""
        with self._lock:
            db = self._db()
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")

    def _read(self, sql: str, args: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db().execute(sql, tuple(args)).fetchall()

    def close(self) -> None:
        """Close the database connection (a later call opens it again)."""
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def _sweep(self, db: sqlite3.Connection, now: float) -> None:
        """Drop what can no longer be used, at most every ten minutes."""
        if now - self._swept < SWEEP_EVERY:
            return
        self._swept = now
        db.execute("DELETE FROM pending WHERE expires_at <= ?", (now,))
        db.execute("DELETE FROM codes WHERE expires_at <= ?", (now - KEEP_SPENT,))
        db.execute("DELETE FROM tokens WHERE expires_at <= ?", (now - KEEP_SPENT,))
        db.execute("DELETE FROM grants WHERE revoked_at <= ? OR expires_at <= ?",
                   (now - KEEP_ENDED_GRANTS, now - KEEP_ENDED_GRANTS))
        db.execute("DELETE FROM tokens WHERE grant_id NOT IN (SELECT grant_id FROM grants)")

    # -- the owner's passphrase ---------------------------------------------------------------

    def set_passphrase(self, passphrase: str) -> None:
        """Set or replace the owner's passphrase (stored as a scrypt hash in owner.json)."""
        if len(passphrase) < MIN_PASSPHRASE:
            raise ValueError(f"the passphrase needs at least {MIN_PASSPHRASE} characters")
        if len(passphrase) > MAX_PASSPHRASE:
            raise ValueError(f"the passphrase may have at most {MAX_PASSPHRASE} characters")
        salt = secrets.token_bytes(16)
        digest = _scrypt(passphrase, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P)
        record = {"version": 1, "kdf": "scrypt", "n": SCRYPT_N, "r": SCRYPT_R, "p": SCRYPT_P,
                  "salt": base64.b64encode(salt).decode("ascii"),
                  "hash": base64.b64encode(digest).decode("ascii"),
                  "set_at": _iso(self._clock())}
        self.home.mkdir(parents=True, exist_ok=True)
        _write_private(self.home / "owner.json", json.dumps(record, indent=1))

    def _owner_record(self) -> dict[str, Any] | None:
        try:
            record = json.loads((self.home / "owner.json").read_text(encoding="utf-8"))
            n, r, p = int(record["n"]), int(record["r"]), int(record["p"])
            salt = base64.b64decode(record["salt"], validate=True)
            digest = base64.b64decode(record["hash"], validate=True)
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if (record.get("kdf") != "scrypt" or n < 2 or n & (n - 1) or n > 2 ** 17
                or not 1 <= r <= 16 or not 1 <= p <= 4 or len(salt) < 16 or len(digest) != 32):
            return None
        return {"n": n, "r": r, "p": p, "salt": salt, "hash": digest}

    def has_passphrase(self) -> bool:
        """Whether the owner has set a passphrase, so consent can be given."""
        return self._owner_record() is not None

    def _passphrase_matches(self, candidate: str) -> bool | None:
        """True or False, or None while no passphrase is set. Constant time in the candidate."""
        record = self._owner_record()
        if record is None:
            return None
        if not candidate or len(candidate) > MAX_PASSPHRASE:
            candidate = "\0" * MIN_PASSPHRASE  # still pay the scrypt, then fail
            _scrypt(candidate, record["salt"], record["n"], record["r"], record["p"])
            return False
        digest = _scrypt(candidate, record["salt"], record["n"], record["r"], record["p"])
        return hmac.compare_digest(digest, record["hash"])

    # -- routing ------------------------------------------------------------------------------

    def handle(self, method: str, path: str, query: dict[str, str], body: bytes,
               headers: Mapping[str, str], remote_ip: str) -> HttpReply | None:
        """OAuth + well-known routes; None when ``path`` is not one of them."""
        route = self._routes.get(path)
        if route is None:
            return None
        verb = method.upper()
        allowed = ("GET", "POST") if route == "authorize" else (
            ("GET",) if route.endswith("metadata") else ("POST",))
        if verb == "OPTIONS":
            return HttpReply(204, b"", _TEXT, {
                **_CORS, "Access-Control-Allow-Methods": ", ".join((*allowed, "OPTIONS")),
                "Access-Control-Allow-Headers": "Authorization, Content-Type, "
                                                "MCP-Protocol-Version",
                "Access-Control-Max-Age": "600"})
        if verb not in allowed:
            return _json(405, {"error": "invalid_request",
                               "error_description": f"use {' or '.join(allowed)}"},
                         {"Allow": ", ".join((*allowed, "OPTIONS"))})
        if route == "resource_metadata":
            return _json(200, self.resource_metadata(), {"Cache-Control": "max-age=300"})
        if route == "server_metadata":
            return _json(200, self.server_metadata(), {"Cache-Control": "max-age=300"})
        if route == "register":
            return self._register(body, remote_ip)
        if route == "authorize":
            if verb == "GET":
                return self._authorize_page(query, remote_ip)
            return self._authorize_answer(body, remote_ip)
        if route == "token":
            return self._token(body, headers)
        return self._revoke(body)

    def resource_metadata(self) -> dict[str, Any]:
        """RFC 9728 protected resource metadata for ``<public_url>/mcp``."""
        return {"resource": self.resource, "authorization_servers": [self.issuer],
                "scopes_supported": [SCOPE], "bearer_methods_supported": ["header"],
                "resource_name": "NeoCore memory"}

    def server_metadata(self) -> dict[str, Any]:
        """RFC 8414 authorization server metadata (no OpenID Connect on purpose)."""
        return {
            "issuer": self.issuer,
            "authorization_endpoint": f"{self.issuer}/oauth/authorize",
            "token_endpoint": f"{self.issuer}/oauth/token",
            "registration_endpoint": f"{self.issuer}/oauth/register",
            "revocation_endpoint": f"{self.issuer}/oauth/revoke",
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

    def challenge(self, *, invalid: bool) -> str:
        """The ``WWW-Authenticate`` value for a 401 from /mcp."""
        value = (f'Bearer resource_metadata="{self.issuer}/.well-known/oauth-protected-resource'
                 f'/mcp", scope="{SCOPE}"')
        return value + ', error="invalid_token"' if invalid else value

    # -- dynamic client registration ----------------------------------------------------------

    def _register(self, body: bytes, remote_ip: str) -> HttpReply:
        now = self._clock()
        if self._registrations.full(remote_ip, now):
            return _oauth_error(429, "temporarily_unavailable",
                                "too many registrations from this address; try in an hour",
                                {"Retry-After": "3600"})
        if len(body) > MAX_JSON_BODY:
            return _oauth_error(413, "invalid_client_metadata", "the request body is too large")
        try:
            metadata = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            metadata = None
        if not isinstance(metadata, dict):
            return _oauth_error(400, "invalid_client_metadata", "the body must be a JSON object")
        uris = metadata.get("redirect_uris")
        if (not isinstance(uris, list) or not uris or len(uris) > MAX_REDIRECT_URIS
                or not all(isinstance(uri, str) for uri in uris)):
            return _oauth_error(400, "invalid_redirect_uri",
                                f"redirect_uris must list 1 to {MAX_REDIRECT_URIS} URLs")
        for uri in uris:
            problem = redirect_problem(uri, self.allowed_hosts)
            if problem:
                return _oauth_error(400, "invalid_redirect_uri", f"redirect URI {problem}")
        method = metadata.get("token_endpoint_auth_method", "none")
        if method != "none":
            return _oauth_error(400, "invalid_client_metadata",
                                "only public clients are accepted: token_endpoint_auth_method "
                                "must be none")
        grant_types = metadata.get("grant_types", ["authorization_code"])
        if not isinstance(grant_types, list) or not set(grant_types) <= _GRANT_TYPES:
            return _oauth_error(400, "invalid_client_metadata",
                                "grant_types may be authorization_code and refresh_token only")
        response_types = metadata.get("response_types", ["code"])
        if not isinstance(response_types, list) or not set(response_types) <= {"code"}:
            return _oauth_error(400, "invalid_client_metadata", "response_types may be code only")
        name = _clean_name(metadata.get("client_name")) or (urlsplit(uris[0]).hostname or "app")
        client_id = "ncg_c_" + secrets.token_urlsafe(16)
        with self._write() as db:
            self._sweep(db, now)
            if db.execute("SELECT COUNT(*) FROM clients").fetchone()[0] >= MAX_CLIENTS:
                # Room first: clients a day old with no live grant are dropped.
                db.execute("DELETE FROM clients WHERE created_at < ? AND client_id NOT IN "
                           "(SELECT client_id FROM grants WHERE revoked_at IS NULL "
                           "AND expires_at > ?)", (now - 86400.0, now))
            full = db.execute("SELECT COUNT(*) FROM clients").fetchone()[0] >= MAX_CLIENTS
            if not full:
                db.execute("INSERT INTO clients VALUES (?, ?, ?, ?)",
                           (client_id, name, json.dumps(uris), now))
        if full:
            return _oauth_error(503, "temporarily_unavailable",
                                "this gateway has too many registered apps")
        self._registrations.add(remote_ip, now)
        return _json(201, {
            "client_id": client_id, "client_id_issued_at": int(now), "client_name": name,
            "redirect_uris": uris, "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"], "token_endpoint_auth_method": "none", "scope": SCOPE,
        }, _NO_STORE)

    # -- the authorization endpoint -----------------------------------------------------------

    def _client(self, client_id: str, remote_ip: str) -> _Client:
        """The registered client or the checked metadata document; _PageError when unknown."""
        if not client_id:
            raise _PageError(400, "This request names no app",
                             "The app did not say who it is (no client_id).")
        if client_id.startswith(("https://", "http://")):
            return self._document_client(client_id, remote_ip)
        rows = self._read("SELECT * FROM clients WHERE client_id = ?", (client_id,))
        if not rows:
            raise _PageError(400, "Unknown app",
                             "This app is not registered with this memory. Remove the "
                             "connection in the app and add it again.")
        row = rows[0]
        return _Client(row["client_id"], row["client_name"],
                       tuple(json.loads(row["redirect_uris"])))

    def _document_client(self, url: str, remote_ip: str) -> _Client:
        problem = _cimd_problem(url, self.allowed_hosts)
        if problem:
            raise _PageError(400, "Unknown app", f"This app cannot connect: {problem}.")
        now = self._clock()
        cached = self._documents.get(url)
        if cached and cached[0] > now:
            return cached[1]
        if self._fetches.full(remote_ip, now):
            raise _PageError(429, "Too many requests", "Try again in an hour.")
        self._fetches.add(remote_ip, now)
        host = urlsplit(url).hostname
        try:
            document = self._fetch_json(url)
        except Exception:  # any network, TLS, HTTP or JSON failure reads the same to the owner
            raise _PageError(502, "Could not check the app",
                             f"The app's description at {host} could not be read. Try "
                             "again in a minute.") from None
        try:
            client = _client_from_document(url, document)
        except ValueError as error:
            raise _PageError(400, "Unknown app",
                             f"The app's description at {host} is not usable: {error}.") from None
        with self._lock:
            if len(self._documents) >= 100:
                self._documents = {key: value for key, value in self._documents.items()
                                   if value[0] > now}
            self._documents[url] = (now + CIMD_CACHE_TTL, client)
        return client

    def _return_address(self, client: _Client, redirect_uri: str | None) -> str:
        if not redirect_uri:
            if len(client.redirect_uris) != 1:
                raise _PageError(400, "No return address",
                                 "The app did not say where to return (no redirect_uri).")
            redirect_uri = client.redirect_uris[0]
        if redirect_uri not in client.redirect_uris:
            raise _PageError(400, "Unknown return address",
                             "This return address is not registered for this app.")
        problem = redirect_problem(redirect_uri, self.allowed_hosts)
        if problem:
            raise _PageError(400, "Return address not allowed", f"The return address {problem}.")
        return redirect_uri

    def _scope(self, requested: str | None) -> str:
        words = (requested or "").split()
        if any(word != SCOPE for word in words):
            raise _RedirectError("invalid_scope", f"this server grants {SCOPE} only")
        return SCOPE

    def _resource(self, requested: str | None) -> str:
        if requested is not None and requested not in self._resource_forms:
            raise _RedirectError("invalid_target", f"the resource must be {self.resource}")
        return self.resource

    def _redirect(self, redirect_uri: str, params: Mapping[str, str | None]) -> HttpReply:
        """302 back to the app, keeping any query its redirect URI already has; always ``iss``."""
        values = {key: value for key, value in params.items() if value is not None}
        values["iss"] = self.issuer
        if redirect_uri.endswith(("?", "&")):
            joiner = ""
        else:
            joiner = "&" if urlsplit(redirect_uri).query else "?"
        return HttpReply(302, b"", _TEXT, {"Location": redirect_uri + joiner + urlencode(values),
                                           "Cache-Control": "no-store",
                                           "Referrer-Policy": "no-referrer"})

    def _consent(self, *, client_name: str, redirect_uri: str, request_id: str,
                 status: int = 200, error: str = "",
                 extra: Mapping[str, str] | None = None) -> HttpReply:
        parts = urlsplit(redirect_uri)
        page = oauth_pages.consent_page(
            app_name=client_name, return_host=parts.netloc, request_id=request_id,
            action_url=f"{self.issuer}/oauth/authorize", ready=self.has_passphrase(),
            error=error)
        headers = oauth_pages.page_headers([f"{parts.scheme}://{parts.netloc}"])
        return _page(status, page, {**headers, **(extra or {})})

    def _authorize_page(self, query: Mapping[str, str], remote_ip: str) -> HttpReply:
        try:
            client = self._client(query.get("client_id", ""), remote_ip)
            redirect_uri = self._return_address(client, query.get("redirect_uri"))
        except _PageError as problem:
            return _message(problem.status, problem.title, problem.message)
        state = query.get("state")
        try:
            if state is not None and len(state) > MAX_STATE:
                state = None
                raise _RedirectError("invalid_request",
                                     f"state may have at most {MAX_STATE} characters")
            if query.get("response_type") != "code":
                raise _RedirectError("unsupported_response_type", "response_type must be code")
            if query.get("code_challenge_method") != "S256":
                raise _RedirectError("invalid_request", "PKCE with code_challenge_method S256 "
                                                        "is required")
            challenge = query.get("code_challenge", "")
            if not _CHALLENGE.match(challenge):
                raise _RedirectError("invalid_request", "code_challenge must be an S256 value")
            scope = self._scope(query.get("scope"))
            resource = self._resource(query.get("resource"))
        except _RedirectError as problem:
            return self._redirect(redirect_uri, {"error": problem.error,
                                                 "error_description": problem.description,
                                                 "state": state})
        request_id = secrets.token_urlsafe(32)
        now = self._clock()
        with self._write() as db:
            self._sweep(db, now)
            db.execute("DELETE FROM pending WHERE expires_at <= ?", (now,))
            extra = db.execute("SELECT COUNT(*) FROM pending").fetchone()[0] - MAX_PENDING + 1
            if extra > 0:
                db.execute("DELETE FROM pending WHERE request_hash IN (SELECT request_hash FROM "
                           "pending ORDER BY created_at LIMIT ?)", (extra,))
            db.execute("INSERT INTO pending VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (_hash(request_id), client.client_id, client.client_name, redirect_uri,
                        state, challenge, scope, resource, now, now + PENDING_TTL))
        return self._consent(client_name=client.client_name, redirect_uri=redirect_uri,
                             request_id=request_id)

    def _authorize_answer(self, body: bytes, remote_ip: str) -> HttpReply:
        try:
            form = _form(body)
        except ValueError as error:
            return _message(400, "Bad request", f"The form could not be read: {error}.")
        request_id = form.get("request_id", "")
        now = self._clock()
        rows = self._read("SELECT * FROM pending WHERE request_hash = ? AND expires_at > ?",
                          (_hash(request_id), now)) if request_id else []
        if not rows:
            return _message(400, "This request has expired",
                            "Start the connection again from the app.")
        pending = rows[0]
        redirect_uri, state = pending["redirect_uri"], pending["state"]
        action = form.get("action")
        if action == "deny":
            with self._write() as db:
                db.execute("DELETE FROM pending WHERE request_hash = ?", (_hash(request_id),))
            return self._redirect(redirect_uri, {"error": "access_denied",
                                                 "error_description": "the owner said no",
                                                 "state": state})
        if action != "approve":
            return _message(400, "Bad request", "The form must say approve or deny.")

        def again(status: int, error: str, extra: Mapping[str, str] | None = None) -> HttpReply:
            return self._consent(client_name=pending["client_name"], redirect_uri=redirect_uri,
                                 request_id=request_id, status=status, error=error, extra=extra)

        wait = self._lockout.wait(remote_ip, now)
        if wait:
            minutes = max(1, round(wait / 60))
            return again(429, f"Too many wrong passphrases. Try again in {minutes} minutes.",
                         {"Retry-After": str(max(1, round(wait)))})
        matches = self._passphrase_matches(form.get("passphrase", ""))
        if matches is None:
            return again(403, "No passphrase is set yet.")
        if not matches:
            self._lockout.failed(remote_ip, now)
            return again(200, "That passphrase is not right.")
        self._lockout.succeeded(remote_ip)
        code = secrets.token_urlsafe(32)
        with self._write() as db:
            taken = db.execute("DELETE FROM pending WHERE request_hash = ? AND expires_at > ?",
                               (_hash(request_id), now)).rowcount
            if taken:
                db.execute("INSERT INTO codes VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)",
                           (_hash(code), pending["client_id"], pending["client_name"],
                            redirect_uri, pending["code_challenge"], pending["scope"],
                            pending["resource"], now + CODE_TTL))
        if not taken:
            return _message(400, "This request has expired",
                            "Start the connection again from the app.")
        return self._redirect(redirect_uri, {"code": code, "state": state})

    # -- the token endpoint -------------------------------------------------------------------

    def _token(self, body: bytes, headers: Mapping[str, str]) -> HttpReply:
        try:
            payload = self._token_payload(body, headers)
        except _TokenError as problem:
            extra = ({"WWW-Authenticate": 'Basic realm="neocore"'}
                     if problem.status == 401 and headers.get("authorization") else None)
            return _oauth_error(problem.status, problem.error, problem.description, extra)
        return _json(200, payload, _NO_STORE)

    def _token_payload(self, body: bytes, headers: Mapping[str, str]) -> dict[str, Any]:
        kind = headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if kind != "application/x-www-form-urlencoded":
            raise _TokenError("invalid_request", "send the request as "
                                                 "application/x-www-form-urlencoded")
        try:
            form = _form(body)
        except ValueError as error:
            raise _TokenError("invalid_request", str(error)) from None
        if (form.get("client_secret") or "client_assertion" in form
                or "client_assertion_type" in form or headers.get("authorization")):
            raise _TokenError("invalid_client", "only public clients are accepted (token "
                                                "endpoint auth method none)", 401)
        grant_type = form.get("grant_type")
        if grant_type == "authorization_code":
            return self._exchange_code(form)
        if grant_type == "refresh_token":
            return self._refresh(form)
        if not grant_type:
            raise _TokenError("invalid_request", "grant_type is missing")
        raise _TokenError("unsupported_grant_type",
                          "grant_type must be authorization_code or refresh_token")

    def _known_client(self, client_id: str) -> bool:
        if client_id.startswith("https://"):
            return _cimd_problem(client_id, self.allowed_hosts) is None
        return bool(self._read("SELECT 1 FROM clients WHERE client_id = ?", (client_id,)))

    def _exchange_code(self, form: Mapping[str, str]) -> dict[str, Any]:
        missing = [name for name in ("code", "redirect_uri", "client_id", "code_verifier")
                   if not form.get(name)]
        if missing:
            raise _TokenError("invalid_request", f"missing {', '.join(missing)}")
        verifier, client_id = form["code_verifier"], form["client_id"]
        if not _VERIFIER.match(verifier):
            raise _TokenError("invalid_request", "code_verifier must be 43 to 128 characters "
                                                 "of A-Z a-z 0-9 - . _ ~")
        if not self._known_client(client_id):
            raise _TokenError("invalid_client", "this client is not registered", 401)
        requested = form.get("resource")
        if requested is not None and requested not in self._resource_forms:
            raise _TokenError("invalid_target", f"the resource must be {self.resource}")
        now = self._clock()
        failure: _TokenError | None = None
        payload: dict[str, Any] = {}
        with self._write() as db:
            self._sweep(db, now)
            code_hash = _hash(form["code"])
            row = db.execute("SELECT * FROM codes WHERE code_hash = ?", (code_hash,)).fetchone()
            if row is None:
                failure = _TokenError("invalid_grant", "the code is not valid")
            elif row["used_at"] is not None:
                if row["grant_id"]:
                    db.execute("UPDATE grants SET revoked_at = ? WHERE grant_id = ? AND "
                               "revoked_at IS NULL", (now, row["grant_id"]))
                failure = _TokenError("invalid_grant", "the code was already used; the access "
                                                       "it gave has been revoked")
            else:
                # Burn the code before any other check: a code is good for one try only.
                db.execute("UPDATE codes SET used_at = ? WHERE code_hash = ?", (now, code_hash))
                if row["expires_at"] <= now:
                    failure = _TokenError("invalid_grant", "the code has expired")
                elif row["client_id"] != client_id:
                    failure = _TokenError("invalid_grant", "the code was issued to another client")
                elif row["redirect_uri"] != form["redirect_uri"]:
                    failure = _TokenError("invalid_grant", "redirect_uri does not match")
                elif not hmac.compare_digest(_s256(verifier), row["code_challenge"]):
                    failure = _TokenError("invalid_grant", "code_verifier does not match")
                elif row["resource"] != self.resource:
                    failure = _TokenError("invalid_target", "the code is for another resource")
                else:
                    grant_id = "g_" + secrets.token_urlsafe(9)
                    expires = now + GRANT_TTL
                    db.execute("INSERT INTO grants VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)",
                               (grant_id, client_id, row["client_name"],
                                urlsplit(row["redirect_uri"]).hostname or "", row["scope"],
                                row["resource"], now, expires))
                    db.execute("UPDATE codes SET grant_id = ? WHERE code_hash = ?",
                               (grant_id, code_hash))
                    payload = self._issue(db, grant_id, row["scope"], expires, now)
        if failure is not None:
            raise failure
        return payload

    def _refresh(self, form: Mapping[str, str]) -> dict[str, Any]:
        token = form.get("refresh_token")
        if not token:
            raise _TokenError("invalid_request", "missing refresh_token")
        if form.get("scope") is not None:
            try:
                self._scope(form["scope"])
            except _RedirectError as problem:
                raise _TokenError("invalid_scope", problem.description) from None
        requested = form.get("resource")
        if requested is not None and requested not in self._resource_forms:
            raise _TokenError("invalid_target", f"the resource must be {self.resource}")
        client_id = form.get("client_id")
        now = self._clock()
        failure: _TokenError | None = None
        payload: dict[str, Any] = {}
        with self._write() as db:
            self._sweep(db, now)
            row = db.execute(
                "SELECT t.token_hash, t.expires_at AS token_expires, t.rotated_at, "
                "t.revoked_at AS token_revoked, g.* FROM tokens t JOIN grants g "
                "ON g.grant_id = t.grant_id WHERE t.token_hash = ? AND t.kind = 'refresh'",
                (_hash(token),)).fetchone()
            if row is None:
                failure = _TokenError("invalid_grant", "the refresh token is not valid")
            elif client_id and client_id != row["client_id"]:
                failure = _TokenError("invalid_grant", "the refresh token belongs to another "
                                                       "client")
            elif row["rotated_at"] is not None:
                db.execute("UPDATE grants SET revoked_at = ? WHERE grant_id = ? AND "
                           "revoked_at IS NULL", (now, row["grant_id"]))
                failure = _TokenError("invalid_grant", "the refresh token was already used; "
                                                       "the access it gave has been revoked")
            elif row["token_revoked"] is not None or row["revoked_at"] is not None:
                failure = _TokenError("invalid_grant", "access was revoked")
            elif row["token_expires"] <= now or row["expires_at"] <= now:
                failure = _TokenError("invalid_grant", "the refresh token has expired")
            elif row["resource"] != self.resource:
                failure = _TokenError("invalid_target", "the grant is for another resource")
            else:
                db.execute("UPDATE tokens SET rotated_at = ? WHERE token_hash = ?",
                           (now, row["token_hash"]))
                payload = self._issue(db, row["grant_id"], row["scope"], row["expires_at"], now)
        if failure is not None:
            raise failure
        return payload

    def _issue(self, db: sqlite3.Connection, grant_id: str, scope: str, grant_expires: float,
               now: float) -> dict[str, Any]:
        access = "ncg_at_" + secrets.token_urlsafe(32)
        refresh = "ncg_rt_" + secrets.token_urlsafe(32)
        access_expires = min(now + ACCESS_TTL, grant_expires)
        db.execute("INSERT INTO tokens VALUES (?, ?, 'access', ?, ?, NULL, NULL)",
                   (_hash(access), grant_id, now, access_expires))
        db.execute("INSERT INTO tokens VALUES (?, ?, 'refresh', ?, ?, NULL, NULL)",
                   (_hash(refresh), grant_id, now, min(now + REFRESH_IDLE_TTL, grant_expires)))
        return {"access_token": access, "token_type": "Bearer",
                "expires_in": max(1, int(access_expires - now)), "refresh_token": refresh,
                "scope": scope}

    # -- revocation (RFC 7009) ----------------------------------------------------------------

    def _revoke(self, body: bytes) -> HttpReply:
        try:
            form = _form(body)
        except ValueError as error:
            return _oauth_error(400, "invalid_request", str(error))
        token = form.get("token")
        if not token:
            return _oauth_error(400, "invalid_request", "missing token")
        client_id = form.get("client_id")
        now = self._clock()
        with self._write() as db:
            row = db.execute("SELECT t.kind, t.token_hash, g.grant_id, g.client_id FROM tokens t "
                             "JOIN grants g ON g.grant_id = t.grant_id WHERE t.token_hash = ?",
                             (_hash(token),)).fetchone()
            if row is not None and (not client_id or client_id == row["client_id"]):
                if row["kind"] == "refresh":
                    db.execute("UPDATE grants SET revoked_at = ? WHERE grant_id = ? AND "
                               "revoked_at IS NULL", (now, row["grant_id"]))
                else:
                    db.execute("UPDATE tokens SET revoked_at = ? WHERE token_hash = ? AND "
                               "revoked_at IS NULL", (now, row["token_hash"]))
        return _json(200, {}, _NO_STORE)

    # -- the resource side --------------------------------------------------------------------

    def verify(self, authorization: str) -> Grant | None:
        """The raw Authorization header -> the grant, or None (missing/expired/revoked/wrong
        resource or scope)."""
        scheme, _, token = (authorization or "").strip().partition(" ")
        token = token.strip()
        if scheme.lower() != "bearer" or not token or len(token) > 512:
            return None
        now = self._clock()
        rows = self._read(
            "SELECT t.kind, t.expires_at AS token_expires, t.revoked_at AS token_revoked, g.* "
            "FROM tokens t JOIN grants g ON g.grant_id = t.grant_id WHERE t.token_hash = ?",
            (_hash(token),))
        if not rows:
            return None
        row = rows[0]
        if (row["kind"] != "access" or row["token_revoked"] is not None
                or row["token_expires"] <= now or row["revoked_at"] is not None
                or row["expires_at"] <= now or SCOPE not in row["scope"].split()
                or row["resource"] != self.resource):
            return None
        self._touch(row["grant_id"], now)
        return Grant(row["grant_id"], row["client_id"], row["client_name"], row["scope"],
                     row["resource"])

    def _touch(self, grant_id: str, now: float) -> None:
        with self._lock:
            last = self._touched.get(grant_id)
            if last is not None and now - last < TOUCH_EVERY:
                return
            self._touched[grant_id] = now
        with self._write() as db:
            db.execute("UPDATE grants SET last_used_at = ? WHERE grant_id = ?", (now, grant_id))

    # -- the owner's view ---------------------------------------------------------------------

    def grants(self) -> list[dict[str, Any]]:
        """Every grant, newest first: who has access, since when, last use, and whether it is
        still active. Times are UTC ISO strings."""
        now = self._clock()
        result = []
        for row in self._read("SELECT * FROM grants ORDER BY created_at DESC"):
            revoked = row["revoked_at"] is not None
            expired = row["expires_at"] <= now
            result.append({
                "grant_id": row["grant_id"], "client_id": row["client_id"],
                "client_name": row["client_name"], "client_host": row["client_host"],
                "scope": row["scope"], "resource": row["resource"],
                "created_at": _iso(row["created_at"]), "last_used_at": _iso(row["last_used_at"]),
                "expires_at": _iso(row["expires_at"]), "revoked": revoked, "expired": expired,
                "active": not revoked and not expired,
            })
        return result

    def revoke_grant(self, grant_id: str) -> int:
        """Revoke one grant, or every grant with ``"all"``; how many were revoked now."""
        now = self._clock()
        with self._write() as db:
            if grant_id == "all":
                cursor = db.execute("UPDATE grants SET revoked_at = ? WHERE revoked_at IS NULL",
                                    (now,))
            else:
                cursor = db.execute("UPDATE grants SET revoked_at = ? WHERE grant_id = ? AND "
                                    "revoked_at IS NULL", (now, grant_id))
            return cursor.rowcount
