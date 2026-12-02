"""``neocore viewer``: the inspector as a page on this computer only.

The page is served on 127.0.0.1 (never another address) at a random free port, and every
request must carry a token made for this run (in the page address, then sent back by the page
with each call), so another program or web page on the machine cannot read or change the memory
through it. The Host header must be the loopback address too (no DNS rebinding). The page makes
no request anywhere else: its styles and script are inline and its security policy forbids
anything external. The server stops after ``IDLE_SECONDS`` without a request, or on Ctrl+C.
Zero model calls: it only runs ``neocore.assistant.inspector``.
"""

from __future__ import annotations

import hmac
import json
import secrets
import sys
import threading
import time
import webbrowser
from collections.abc import Collection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

IDLE_SECONDS = 1800.0
BODY_BYTES = 64_000  # a longer request body: its first BODY_BYTES are read, then a 413
READ_SECONDS = 30.0  # a request that stops sending is dropped, never holds the viewer
HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
        "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"),
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}


class _App:
    def __init__(self, home: Path, scopes: Collection[str], embedder: Any) -> None:
        from neocore.assistant import inspector

        self.home = home
        self.scopes = sorted(set(scopes))
        self.embedder = embedder
        self.token = secrets.token_urlsafe(24)
        self.last = time.monotonic()
        self.lock = threading.Lock()
        self.memory = inspector.open_memory(home, embedder)

    def close(self) -> None:
        self.memory.store.close()

    def reopen(self) -> None:
        from neocore.assistant import inspector

        self.memory.store.close()
        self.memory = inspector.open_memory(self.home, self.embedder)

    def handle(self, method: str, path: str, query: dict[str, str],
               body: dict[str, Any]) -> tuple[int, Any]:
        from neocore.assistant import inspector

        if method == "GET" and path == "/api/answers":
            rows = inspector.answers(self.home, limit=int(query.get("limit") or 60))
            return 200, {"answers": [{k: r.get(k) for k in ("id", "at", "host", "prompt",
                                                            "bytes", "prompt_forgotten")}
                                     | {"items": len(r["items"])} for r in rows],
                         "home": str(self.home), "scopes": self.scopes}
        if method == "GET" and path == "/api/inspect":
            try:
                return 200, inspector.inspect(self.memory, ref=query.get("answer", ""),
                                              question=query.get("q", ""), scopes=self.scopes,
                                              embedder=self.embedder)
            except KeyError:
                return 404, {"error": "That answer is no longer in the log."}
            except ValueError as error:
                return 400, {"error": str(error)}
        if method == "POST" and path in ("/api/plan", "/api/apply"):
            action = str(body.get("action") or "")
            ident = str(body.get("id") or "")
            sources = bool(body.get("sources", True))
            try:
                if path == "/api/plan":
                    return 200, inspector.plan(self.memory, action, ident, sources=sources)
                if body.get("confirm") is not True:
                    return 400, {"error": "Confirm the change first."}
                receipt = inspector.apply(
                    self.home, action, ident, to=str(body.get("to") or ""),
                    reason=str(body.get("reason") or ""), sources=sources,
                    question=str(body.get("question") or ""), scopes=self.scopes,
                    embedder=self.embedder, memory=self.memory)
                self.reopen()  # read what the change left, as a restart would
                return 200, receipt
            except KeyError:
                return 404, {"error": "That item is no longer in memory."}
            except ValueError as error:
                return 400, {"error": str(error)}
            except (TimeoutError, PermissionError):  # another process holds the copies
                return 409, {"error": inspector.busy(action)}
        return 404, {"error": "not found"}


def _handler(app: _App, port_box: list[int]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "neocore-viewer"
        sys_version = ""
        timeout = READ_SECONDS

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # nothing logged: addresses carry the token

        def _send(self, status: int, body: bytes, kind: str, *, close: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for key, value in HEADERS.items():
                self.send_header(key, value)
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, value: Any, *, close: bool = False) -> None:
            self._send(status, json.dumps(value, ensure_ascii=False).encode(),
                       "application/json; charset=utf-8", close=close)

        def _allowed(self, query: dict[str, str]) -> bool:
            host = (self.headers.get("Host") or "").lower()
            if host not in (f"127.0.0.1:{port_box[0]}", f"localhost:{port_box[0]}"):
                return False
            given = self.headers.get("X-NeoCore-Token") or query.get("t") or ""
            return hmac.compare_digest(given.encode(), app.token.encode())

        def _read_body(self) -> tuple[int, bytes]:
            """The request body, read before any answer, refusals included: a connection
            closed with bytes still unread is reset, and the client can lose the answer.
            With it a refusal to give (0 when none): 413 when longer than ``BODY_BYTES`` (its
            first ``BODY_BYTES`` are read and dropped; the connection then closes), 400 when
            ``Content-Length`` is not a number (nothing can be read: it closes too)."""
            given = (self.headers.get("Content-Length") or "0").strip()
            if not (given.isascii() and given.isdigit()):
                return 400, b""
            size = int(given)
            data = self.rfile.read(min(size, BODY_BYTES)) if size else b""
            return (413 if size > BODY_BYTES else 0), data

        def _route(self, method: str) -> None:
            app.last = time.monotonic()
            refused, raw = self._read_body() if method == "POST" else (0, b"")
            parts = urlsplit(self.path)
            query = {k: v[0] for k, v in parse_qs(parts.query).items()}
            if not self._allowed(query):
                self._json(403, {"error": "This page needs the address neocore viewer printed."},
                           close=bool(refused))
                return
            if refused:
                self._json(refused, {"error": "request too large" if refused == 413
                                     else "bad request"}, close=True)
                return
            if method == "GET" and parts.path == "/":
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                return
            body: dict[str, Any] = {}
            if method == "POST":
                kind = (self.headers.get("Content-Type") or "").split(";")[0].strip()
                if kind != "application/json" or not raw:
                    self._json(400, {"error": "bad request"})
                    return
                try:
                    body = json.loads(raw)
                except ValueError:
                    self._json(400, {"error": "bad request"})
                    return
                if not isinstance(body, dict):
                    self._json(400, {"error": "bad request"})
                    return
            with app.lock:
                status, value = app.handle(method, parts.path, query, body)
            self._json(status, value)

        def do_GET(self) -> None:  # noqa: N802
            self._route("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._route("POST")

    return Handler


class Viewer:
    """One running viewer: ``url`` (with its token), ``serve_forever``-like ``run`` and ``stop``."""

    def __init__(self, home: Path, *, scopes: Collection[str] = ("internal",),
                 embedder: Any = None, port: int = 0) -> None:
        self.app = _App(home, scopes, embedder)
        port_box = [0]
        self.server = HTTPServer(("127.0.0.1", port), _handler(self.app, port_box))
        self.server.timeout = 0.5
        port_box[0] = self.server.server_address[1]
        self.port = port_box[0]
        self.url = f"http://127.0.0.1:{self.port}/?t={self.app.token}"
        self._stop = threading.Event()

    def run(self, idle: float = IDLE_SECONDS) -> None:
        try:
            while not self._stop.is_set():
                self.server.handle_request()
                if time.monotonic() - self.app.last > idle:
                    break
        finally:
            self.server.server_close()
            self.app.close()

    def stop(self) -> None:
        self._stop.set()


def main(home: Path, *, scopes: Collection[str], open_browser: bool = True,
         idle: float = IDLE_SECONDS, embedder: Any = None) -> None:
    viewer = Viewer(home, scopes=scopes, embedder=embedder)
    print("NeoCore inspector, on this computer only (no model is called):")
    print(f"  {viewer.url}")
    print(f"Stops after {int(idle // 60)} idle minutes, or press Ctrl+C.")
    sys.stdout.flush()
    if open_browser:
        try:
            webbrowser.open(viewer.url)
        except Exception:
            pass
    try:
        viewer.run(idle)
    except KeyboardInterrupt:
        pass
    print("Inspector stopped.")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>NeoCore Inspector</title>
<style>
:root{
  --bg:#0D0B0A; --panel:rgba(239,232,221,.045); --panel-2:rgba(239,232,221,.075);
  --line:rgba(239,232,221,.12); --text:#EFE8DD; --muted:rgba(239,232,221,.62);
  --faint:rgba(239,232,221,.4); --c1:#9AF8FF; --c2:#22E4FF; --c3:#16A6FF; --red:#FF4A2E;
  --ok:#5BE3A8; --warn:#FFC266; --glow:rgba(34,228,255,.18);
  --grad:linear-gradient(120deg,var(--c1),var(--c2) 45%,var(--c3));
}
@media (prefers-color-scheme: light){
  :root{ --bg:#F6F2EC; --panel:rgba(13,11,10,.035); --panel-2:rgba(13,11,10,.06);
    --line:rgba(13,11,10,.12); --text:#1A1614; --muted:rgba(26,22,20,.66);
    --faint:rgba(26,22,20,.45); --c1:#0B8FA8; --c2:#0A9FCC; --c3:#0B6FCF;
    --glow:rgba(10,159,204,.12); --ok:#178a5a; --warn:#a86500; }
}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--text)}
body{font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  min-height:100vh;background-image:radial-gradient(900px 500px at 85% -10%,var(--glow),transparent 60%),
  radial-gradient(700px 400px at -10% 110%,rgba(22,166,255,.08),transparent 60%);background-attachment:fixed}
button,input,textarea{font:inherit;color:inherit}
header{display:flex;align-items:center;gap:14px;padding:22px 28px;border-bottom:1px solid var(--line);
  backdrop-filter:blur(8px);position:sticky;top:0;background:color-mix(in srgb,var(--bg) 82%,transparent);z-index:5}
.mark{width:34px;height:34px;border-radius:10px;background:var(--grad);display:grid;place-items:center;
  color:#0D0B0A;font-weight:800;font-size:18px;box-shadow:0 0 24px var(--glow)}
h1{font-size:18px;margin:0;font-weight:650;letter-spacing:.2px}
.sub{color:var(--muted);font-size:13px}
.brand{background:var(--grad);-webkit-background-clip:text;background-clip:text;color:transparent;font-weight:750;letter-spacing:1.5px;font-size:12px}
main{display:grid;grid-template-columns:340px 1fr;gap:22px;padding:22px 28px;max-width:1400px;margin:0 auto}
@media (max-width:900px){main{grid-template-columns:1fr;padding:16px}header{padding:16px}}
.glass{background:var(--panel);border:1px solid var(--line);border-radius:16px;backdrop-filter:blur(14px)}
aside{padding:14px;align-self:start;position:sticky;top:92px;max-height:calc(100vh - 110px);overflow:auto}
@media (max-width:900px){aside{position:static;max-height:none}}
.label{font-size:12px;text-transform:uppercase;letter-spacing:1.2px;color:var(--faint);margin:6px 4px 10px}
.ask{display:flex;gap:8px;margin-bottom:14px}
.ask input{flex:1;min-width:0;background:var(--panel-2);border:1px solid var(--line);border-radius:10px;padding:9px 11px}
input:focus,textarea:focus,button:focus-visible{outline:2px solid var(--c2);outline-offset:1px}
.btn{border:1px solid var(--line);background:var(--panel-2);border-radius:10px;padding:8px 13px;cursor:pointer;transition:.15s}
.btn:hover{border-color:var(--c2)}
.btn.primary{background:var(--grad);color:#0D0B0A;border:0;font-weight:650}
.btn.danger{border-color:color-mix(in srgb,var(--red) 55%,transparent);color:var(--red)}
.btn.danger.solid{background:var(--red);color:#fff;border:0;font-weight:650}
.btn[disabled]{opacity:.5;cursor:default}
.answer{display:block;width:100%;text-align:left;border:1px solid transparent;background:none;border-radius:12px;padding:10px;cursor:pointer;margin-bottom:4px}
.answer:hover{background:var(--panel-2)}
.answer.on{border-color:color-mix(in srgb,var(--c2) 60%,transparent);background:var(--panel-2)}
.answer .q{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.meta{color:var(--muted);font-size:12.5px}
.empty{color:var(--muted);padding:12px 6px}
section#view{min-width:0}
.hero{padding:20px 22px;margin-bottom:18px}
.hero .q{font-size:19px;font-weight:600;margin:4px 0 6px;word-break:break-word}
.card{padding:16px 18px;margin-bottom:14px;animation:rise .35s ease both}
@keyframes rise{from{transform:translateY(8px)}to{transform:none}}
@media (prefers-reduced-motion: reduce){.card{animation:none}}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.kind{font-size:11px;text-transform:uppercase;letter-spacing:1.2px;padding:3px 8px;border-radius:999px;border:1px solid var(--line);color:var(--c2)}
.pill{font-size:12px;padding:2px 9px;border-radius:999px;background:var(--panel-2);border:1px solid var(--line)}
.pill.current,.pill.active{color:var(--ok)} .pill.withdrawn,.pill.gone,.pill.forgotten{color:var(--red)}
.pill.replaced,.pill.duplicate,.pill.withheld,.pill.set-aside{color:var(--warn)}
.text{white-space:pre-wrap;word-break:break-word;margin:10px 0;padding:10px 12px;border-left:2px solid var(--c2);background:var(--panel-2);border-radius:0 10px 10px 0}
.src{color:var(--muted);font-size:13px}
.mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px;color:var(--faint);word-break:break-all}
details{margin-top:10px}
summary{cursor:pointer;color:var(--c2);font-size:13.5px}
.tree{margin:8px 0 0 6px;padding-left:14px;border-left:1px dashed var(--line)}
.node{margin:8px 0}
.node .t{word-break:break-word}
.actions{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap}
.actions.mini{margin:0 0 0 auto;gap:12px}
.link{background:none;border:0;padding:2px 0;cursor:pointer;color:var(--muted);font-size:12px;text-decoration:underline;text-underline-offset:3px;text-decoration-color:var(--line)}
.link:hover{color:var(--c2)}
.link.danger{color:color-mix(in srgb,var(--red) 75%,var(--muted))}
.link.danger:hover{color:var(--red)}
.outside{padding:16px 18px}
.outside li{margin:6px 0}
.note{color:var(--muted);font-size:13px}
dialog{border:1px solid var(--line);border-radius:18px;background:var(--bg);color:var(--text);padding:0;width:min(680px,calc(100vw - 32px));max-height:calc(100vh - 40px)}
dialog::backdrop{background:rgba(0,0,0,.6);backdrop-filter:blur(3px)}
.dlg{padding:20px 22px;overflow:auto;max-height:calc(100vh - 44px)}
.dlg h2{margin:0 0 6px;font-size:18px}
.field{display:block;margin:12px 0}
.field span{display:block;font-size:13px;color:var(--muted);margin-bottom:5px}
.field textarea,.field input[type=text]{width:100%;background:var(--panel-2);border:1px solid var(--line);border-radius:10px;padding:9px 11px;resize:vertical}
.check{display:flex;gap:8px;align-items:flex-start;margin:10px 0;font-size:14px}
ul.plan{padding-left:18px;margin:6px 0} ul.plan li{margin:5px 0;word-break:break-word}
.verdict{font-size:22px;font-weight:700;margin:4px 0 10px}
.verdict.ok{color:var(--ok)} .verdict.bad{color:var(--red)}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media (max-width:640px){.cols{grid-template-columns:1fr}}
.col{padding:10px 12px;background:var(--panel-2);border-radius:12px;border:1px solid var(--line)}
.col h3{margin:0 0 6px;font-size:13px;color:var(--muted);font-weight:600}
.strike{text-decoration:line-through;color:var(--red)}
.newitem{color:var(--ok)}
.spinner{display:inline-block;width:14px;height:14px;border:2px solid var(--line);border-top-color:var(--c2);border-radius:50%;animation:spin .8s linear infinite;vertical-align:-2px}
@keyframes spin{to{transform:rotate(360deg)}}
.error{color:var(--red);margin:8px 0}
</style>
</head>
<body>
<header>
  <div class="mark" aria-hidden="true">N</div>
  <div>
    <div class="brand">NEOCORE</div>
    <h1>Why did my assistant say that?</h1>
    <div class="sub">Runs on this computer only. No model is called.</div>
  </div>
</header>
<main>
  <aside class="glass">
    <div class="label">Ask a question</div>
    <form class="ask" id="ask"><input id="q" type="text" placeholder="What did it get wrong?" aria-label="Question"><button class="btn primary" type="submit">Check</button></form>
    <div class="label">Recent answers</div>
    <div id="answers"><div class="empty"><span class="spinner"></span> Loading</div></div>
  </aside>
  <section id="view">
    <div class="glass hero">
      <div class="label" style="margin:0">Start here</div>
      <div class="q">Pick an answer on the left, or ask a question.</div>
      <div class="note">You will see exactly what NeoCore gave your assistant, where each piece came from, and what was built on it. Correct or forget anything, then get a receipt that shows the change holds.</div>
    </div>
  </section>
</main>
<dialog id="dlg"><div class="dlg" id="dlgBody"></div></dialog>
<script>
"use strict";
const TOKEN = new URLSearchParams(location.search).get("t") || "";
const $ = (s, el=document) => el.querySelector(s);
function add(el, ...kids){ el.append(...kids.flat(Infinity).filter(k => k != null && k !== false)); return el; }
function fill(el, ...kids){ el.replaceChildren(...kids.flat(Infinity).filter(k => k != null && k !== false)); return el; }
function h(tag, attrs, ...kids){
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})){
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)){
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
async function call(path, body){
  const opts = {headers: {"X-NeoCore-Token": TOKEN}};
  if (body){ opts.method = "POST"; opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  const r = await fetch(path, opts);
  const data = await r.json().catch(() => ({error: "No answer from the inspector."}));
  if (!r.ok) throw new Error(data.error || ("Error " + r.status));
  return data;
}
const HOSTS = {"claude-code":"Claude Code", codex:"Codex", hermes:"Hermes", note:"Saved note", inspector:"Inspector"};
function day(s){ if(!s) return ""; const d = new Date(s); return isNaN(d) ? s.slice(0,16) : d.toLocaleString(undefined,{day:"numeric",month:"short",year:"numeric",hour:"2-digit",minute:"2-digit"}); }
function short(id){ return id && id.length > 18 ? id.slice(0, 16) + "…" : id; }
const STATE = {current:"Current", active:"Active", withdrawn:"Withdrawn", "set-aside":"Set aside (no longer shown in the chat)", forgotten:"Forgotten", gone:"No longer in memory",
  replaced:"Replaced", duplicate:"Same as another fact", withheld:"Withheld (a fact it used changed)", missing:"Missing"};
function pill(state){ return h("span", {class: "pill " + state}, STATE[state] || state); }

let current = null;

async function loadAnswers(selected){
  const box = $("#answers");
  try{
    const data = await call("/api/answers");
    fill(box);
    if (!data.answers.length){ box.append(h("div",{class:"empty"},"No answers logged yet. They appear after your next prompt in Claude Code, Codex or another connected assistant.")); return; }
    for (const a of data.answers){
      const b = h("button", {class: "answer" + (selected === a.id ? " on" : ""), type:"button", onclick: () => openAnswer(a.id, b)},
        h("div",{class:"q"}, a.prompt_forgotten ? "(question removed: it quoted something forgotten)" : (a.prompt || "(no question text)")),
        h("div",{class:"meta"}, [HOSTS[a.host] || a.host || "Assistant", day(a.at), a.items + (a.items === 1 ? " item" : " items")].join(" · ")));
      box.append(b);
    }
  }catch(e){ fill(box, h("div",{class:"error"}, e.message)); }
}

async function openAnswer(id, btn){
  document.querySelectorAll(".answer").forEach(x => x.classList.toggle("on", x === btn));
  await show("/api/inspect?answer=" + encodeURIComponent(id));
}
$("#ask").addEventListener("submit", async ev => {
  ev.preventDefault();
  const q = $("#q").value.trim(); if (!q) return;
  document.querySelectorAll(".answer").forEach(x => x.classList.remove("on"));
  await show("/api/inspect?q=" + encodeURIComponent(q));
});

async function show(path){
  const view = $("#view");
  fill(view, h("div",{class:"glass hero"}, h("span",{class:"spinner"}), " Reading the memory…"));
  try{ current = await call(path); render(current); }
  catch(e){ fill(view, h("div",{class:"glass hero"}, h("div",{class:"error"}, e.message))); }
}

function source(s){
  if (!s || !s.conversation) return h("div",{class:"src"}, s && s.state === "forgotten" ? "Forgotten" + (s.forgotten_at ? " on " + day(s.forgotten_at) : "") + ". Only an audit tombstone (hash, date, reason) is kept." : "Source not found.");
  const who = s.role === "assistant" ? "Assistant reply" : (s.role === "user" ? "Your message" : (s.speaker || "Message"));
  return h("div",{class:"src"}, [who, "in " + (s.host_label || s.host || "unknown host"), s.project ? "project " + s.project : null, day(s.at)].filter(Boolean).join(" · "),
    h("div",{class:"mono"}, "conversation " + s.conversation + " · message " + s.id + (s.scope ? " · scope " + s.scope : "")));
}

function factNode(f){
  const kids = [];
  if (f.sleep) kids.push(h("div",{class:"meta"}, "Sleep judged it “" + f.sleep.status + "”" + (f.sleep.by ? " (by " + short(f.sleep.by) + ")" : "") + (f.sleep.at ? " on " + day(f.sleep.at) : "")));
  if (f.replaced_by) kids.push(h("div",{class:"meta"}, "Replaced by " + f.replaced_by));
  if (f.holds) kids.push(h("div",{class:"meta"}, "Holds " + (f.holds.from ? "from " + f.holds.from + " " : "") + (f.holds.until ? "until " + f.holds.until : "")));
  if (f.sources && f.sources.length) kids.push(h("div",{class:"mono"}, "from " + f.sources.map(s => s.id + (s.state && s.state !== "active" ? " (" + s.state + ")" : "")).join(", ")));
  if (f.briefings && f.briefings.length) kids.push(h("div",{class:"meta"}, "Used in the briefing for: " + f.briefings.join("; ")));
  const sub = [];
  if (f.same_claim && f.same_claim.length) sub.push(h("div",{class:"node"}, h("div",{class:"meta"},"Same claim, from other messages:"), h("div",{class:"tree"}, f.same_claim.map(factNode))));
  if (f.replaced && f.replaced.length) sub.push(h("div",{class:"node"}, h("div",{class:"meta"},"Older facts it replaced:"), h("div",{class:"tree"}, f.replaced.map(factNode))));
  return h("div",{class:"node"},
    h("div",{class:"row"}, h("span",{class:"kind"}, f.lesson ? "Lesson" : "Fact"), pill(f.state), h("span",{class:"mono"}, f.id),
      actions({kind:"fact", id:f.id, text:f.text, state:f.state}, true)),
    f.text ? h("div",{class:"t"}, f.text) : h("div",{class:"note"}, f.note || ""), kids, sub);
}

function related(item){
  const out = [];
  if (item.learnt_rules && item.learnt_rules.length) out.push(h("div",{class:"node"}, h("div",{class:"meta"},"Learnt rules with a correction from the same conversation (review):"),
    h("div",{class:"tree"}, item.learnt_rules.map(r => h("div",{class:"node"}, h("span",{class:"pill"}, r.status), " ", r.rule, h("div",{class:"mono"}, r.id + " · neocore prefs reject " + r.id))))));
  if (item.why_records && item.why_records.length) out.push(h("div",{class:"node"}, h("div",{class:"meta"},"Why records with similar wording (linked by wording only, review):"),
    h("div",{class:"tree"}, item.why_records.map(w => h("div",{class:"node"}, h("span",{class:"pill"}, w.status), " ", w.change, h("div",{class:"mono"}, w.id + " · neocore why retire " + w.id))))));
  return out;
}

function actions(target, small){
  if (["gone","forgotten","missing"].includes(target.state)) return null;
  const cls = small ? "link" : "btn";
  return h("div",{class: small ? "actions mini" : "actions"},
    ["withdrawn","set-aside"].includes(target.state) ? null : h("button",{class:cls, type:"button", onclick: () => openAction("correct", target)}, small ? "Correct" : "Correct this"),
    h("button",{class:cls + " danger", type:"button", onclick: () => openAction("forget", target)}, small ? "Forget" : "Forget this"));
}

function render(data){
  const view = $("#view");
  const a = data.answer || {};
  const supplied = data.supplied || [];
  const hero = h("div",{class:"glass hero"},
    h("div",{class:"label", style:"margin:0"}, data.source === "fresh" ? "A fresh recall, as a new chat would get it now" : "What your assistant received"),
    h("div",{class:"q"}, a.prompt_forgotten ? "(question removed: it quoted something forgotten)" : (data.question || "")),
    h("div",{class:"meta"}, [a.host ? (HOSTS[a.host] || a.host) : null, a.at ? day(a.at) : null, supplied.length + (supplied.length === 1 ? " item supplied" : " items supplied"), "0 model calls"].filter(Boolean).join(" · ")));
  const cards = supplied.map((item, i) => {
    const card = h("div",{class:"glass card", style:"animation-delay:" + (i * 45) + "ms"});
    if (item.kind === "excerpt"){
      add(card, h("div",{class:"row"}, h("span",{class:"kind"},"Excerpt"), pill(item.state)), source(item.source),
        item.text ? h("div",{class:"text"}, item.text) : null,
        item.spans ? h("div",{class:"mono"}, "characters " + item.spans.map(s => s[0] + "–" + s[1]).join(", ")) : null);
      const built = [];
      if (item.facts && item.facts.length) built.push(item.facts.map(factNode));
      if (item.briefings && item.briefings.length) built.push(h("div",{class:"node"}, h("span",{class:"kind"},"Briefing"), " ", "Uses facts from this message: " + item.briefings.join("; ")));
      built.push(...related(item));
      const count = (item.facts || []).length + (item.briefings || []).length;
      add(card, h("details",{open: count ? true : false}, h("summary",{}, count ? "Built on this: " + count : "Nothing built on this"), h("div",{class:"tree"}, built)));
      add(card, actions({kind:"excerpt", id:item.id, text:item.text, state:item.state}, false));
    } else if (item.kind === "fact"){
      add(card, h("div",{class:"row"}, h("span",{class:"kind"}, item.lesson ? "Lesson" : "Fact"), pill(item.state), h("span",{class:"mono"}, item.id)),
        item.text ? h("div",{class:"text"}, item.text) : h("div",{class:"note"}, item.note || ""),
        h("div",{class:"meta"}, item.formed_by ? "Formed by " + item.formed_by + (item.formed_at ? " on " + day(item.formed_at) : "") : ""));
      const srcs = (item.sources || []).map(s => h("div",{class:"node"}, pill(s.state || "active"), " ", source(s), s.text ? h("div",{class:"text"}, s.text) : null));
      if (item.state !== "gone") add(card, h("details",{open:true}, h("summary",{}, "Came from " + (item.sources || []).length + " message" + ((item.sources || []).length === 1 ? "" : "s")), h("div",{class:"tree"}, srcs)));
      const built = [];
      if (item.same_claim && item.same_claim.length) built.push(h("div",{class:"node"}, h("div",{class:"meta"},"Same claim, from other messages:"), h("div",{class:"tree"}, item.same_claim.map(factNode))));
      if (item.replaced && item.replaced.length) built.push(h("div",{class:"node"}, h("div",{class:"meta"},"Older facts it replaced:"), h("div",{class:"tree"}, item.replaced.map(factNode))));
      if (item.siblings && item.siblings.length) built.push(h("div",{class:"node"}, h("div",{class:"meta"},"Other facts from the same messages:"), h("div",{class:"tree"}, item.siblings.map(factNode))));
      if (item.briefings && item.briefings.length) built.push(h("div",{class:"node"}, h("span",{class:"kind"},"Briefing"), " Uses this fact: " + item.briefings.join("; ")));
      built.push(...related(item));
      add(card, h("details",{open: built.length ? true : false}, h("summary",{}, built.length ? "Related and built on it" : "Nothing built on it"), h("div",{class:"tree"}, built)));
      add(card, actions({kind:"fact", id:item.id, text:item.text, state:item.state}, false));
    } else {
      const rules = item.learnt_rules || [];
      add(card, h("div",{class:"row"}, h("span",{class:"kind"},"Briefing"), pill(item.state)),
        item.changed_since ? h("div",{class:"error"}, "It has changed since this answer: this is the briefing as it is now, not exactly what the assistant received.") : null,
        item.text ? h("div",{class:"text"}, item.text) : null,
        rules.length ? h("div",{class:"node"}, h("div",{class:"meta"},"Learnt rules sent with it:"),
          h("div",{class:"tree"}, rules.map(r => h("div",{class:"node"}, h("span",{class:"pill"}, r.status), " ", r.rule, h("div",{class:"mono"}, r.id + " · neocore prefs reject " + r.id))))) : null,
        h("div",{class:"note"}, item.note + " Built from " + item.facts_used + " facts" + (item.written_at ? ", written " + day(item.written_at) : "") + ". Correct or forget a fact above and the briefing is removed until the next sync rewrites it."));
    }
    return card;
  });
  const outside = h("div",{class:"glass outside"}, h("div",{class:"label", style:"margin:0 0 6px"},"Outside NeoCore: not verified"),
    h("ul",{}, (data.outside || []).map(o => h("li",{}, h("b",{}, o.what + ": "), o.detail))));
  fill(view, hero, ...(cards.length ? cards : [h("div",{class:"glass card"}, "Nothing was supplied.")]), outside);
}

const dlg = $("#dlg");
function close(){ dlg.close(); }
dlg.addEventListener("click", e => { if (e.target === dlg) close(); });

function openAction(action, target){
  const body = $("#dlgBody");
  const isFact = target.kind === "fact";
  const to = h("textarea",{rows:3, id:"to", maxlength:400, placeholder:"What is true instead (at most 400 characters)"});
  const reason = h("input",{type:"text", id:"reason", placeholder: action === "forget" ? "Why forget it (kept in the audit log)" : "Why (optional)"});
  const sources = h("input",{type:"checkbox", id:"sources"}); sources.checked = action === "correct";
  const err = h("div",{class:"error"});
  const next = h("button",{class: "btn " + (action === "forget" ? "danger" : "primary"), type:"button", onclick: async () => {
    if (action === "correct" && !to.value.trim()){ err.textContent = "Write what is true instead."; return; }
    if (action === "forget" && !reason.value.trim()){ err.textContent = "Give a short reason. It is kept in the audit log."; return; }
    next.disabled = true; err.textContent = "";
    try{
      const plan = await call("/api/plan", {action, id: target.id, sources: isFact ? sources.checked : true});
      confirmStep(action, target, plan, {to: to.value.trim(), reason: reason.value.trim(), sources: isFact ? sources.checked : true});
    }catch(e){ err.textContent = e.message; next.disabled = false; }
  }}, "Next: see what changes");
  fill(body, 
    h("h2",{}, action === "correct" ? "Correct this" : "Forget this"),
    h("div",{class:"note"}, action === "correct" ? "The wrong item and everything built on it stop being recalled. Your correction is saved in its place. You can undo it." : "The text is deleted for good, with everything built on it. Only an audit tombstone (hash, date, reason) is kept. This cannot be undone."),
    target.text ? h("div",{class:"text"}, target.text) : null,
    action === "correct" ? h("label",{class:"field"}, h("span",{},"What is true instead"), to) : null,
    h("label",{class:"field"}, h("span",{}, action === "forget" ? "Reason" : "Reason (optional)"), reason),
    isFact ? h("label",{class:"check"}, sources, h("span",{}, action === "correct" ? "Also withdraw the message(s) it came from (recommended: they still say it)" : "Also forget the message(s) it came from, for good")) : null,
    err, h("div",{class:"actions"}, next, h("button",{class:"btn", type:"button", onclick: close}, "Cancel")));
  dlg.showModal(); (action === "correct" ? to : reason).focus();
}

function li(text, mono){ return h("li",{}, text, mono ? h("div",{class:"mono"}, mono) : null); }

function confirmStep(action, target, plan, input){
  const body = $("#dlgBody");
  const list = [];
  for (const m of plan.messages) list.push(li((action === "forget" ? "Forget message: " : "Withdraw message: ") + (m.text || "").slice(0, 220), m.id + " · " + (m.host_label || "") + " · " + day(m.at)));
  for (const f of plan.facts) list.push(li("Withdraw fact: " + f.text + (f.other_sources ? " (other messages also supported it)" : ""), f.id));
  for (const f of plan.same_claim) list.push(li("Withdraw the same claim from another message: " + f.text, f.id));
  for (const b of plan.briefings) list.push(li("Remove the briefing for scope " + b + " (the next sync writes it again)"));
  if (action === "correct") list.push(li("Save your correction: " + input.to));
  const review = plan.review.map(r => li(r.why, (r.ids || r.messages || [r.id]).join(", ")));
  const err = h("div",{class:"error"});
  const go = h("button",{class: "btn " + (action === "forget" ? "danger solid" : "primary"), type:"button", onclick: async () => {
    go.disabled = true; fill(err, h("span",{class:"spinner"}), " Changing, reopening the memory and recalling again…");
    try{
      const receipt = await call("/api/apply", {action, id: target.id, to: input.to, reason: input.reason, sources: input.sources, question: current ? current.question : "", confirm: true});
      receiptStep(action, receipt);
    }catch(e){ err.textContent = e.message; go.disabled = false; }
  }}, action === "forget" ? "Forget for good" : "Correct it");
  fill(body, h("h2",{}, "Confirm"), h("div",{class:"note"}, "This is everything that will change. Nothing has changed yet."),
    h("ul",{class:"plan"}, list), review.length ? h("div",{}, h("div",{class:"label"},"Needs your review (not changed)"), h("ul",{class:"plan"}, review)) : null,
    err, h("div",{class:"actions"}, go, h("button",{class:"btn", type:"button", onclick: close}, "Cancel")));
}

function receiptStep(action, r){
  const body = $("#dlgBody");
  const c = r.check;
  const parts = [h("h2",{}, "Receipt")];
  if (c){
    parts.push(h("div",{class:"verdict " + (c.holds ? "ok" : "bad")}, c.holds ? "It holds." : "Not yet: something still comes back."),
      h("div",{class:"note"}, "The memory file was reopened and its index brought up to date" + (c.index && c.index.spans_purged != null ? " (" + c.index.spans_purged + " lines purged, " + c.index.spans_added + " added)" : "") + ". Then the same question was recalled again, as a new chat would get it."));
    const before = new Set(r.before.ids), after = new Set(r.after.ids);
    const col = (title, ids, other, cls) => h("div",{class:"col"}, h("h3",{}, title), ids.length ? h("ul",{class:"plan"}, ids.map(id => h("li",{class: other.has(id) ? "" : cls}, h("span",{class:"mono"}, id)))) : h("div",{class:"note"},"Nothing"));
    parts.push(h("div",{class:"cols"}, col("Before (" + before.size + ")", r.before.ids, after, "strike"), col("After (" + after.size + ")", r.after.ids, before, "newitem")));
    if (c.came_back.length) parts.push(h("div",{class:"error"}, "Came back: " + c.came_back.join(", ")));
    if (c.wording_still_delivered.length) parts.push(h("div",{class:"error"}, "The same words still arrive from another message: " + c.wording_still_delivered.map(t => "“" + t.slice(0, 160) + "”").join("; ") + ". Open the new recall to correct or forget that one too."));
    if ((c.sources_still_supplied || []).length) parts.push(h("div",{class:"error"}, "The message(s) the fact came from are still supplied, and still say it: " + c.sources_still_supplied.join(", ") + ". Correct or forget them too, or redo this with “the message(s) it came from” ticked."));
  } else {
    parts.push(h("div",{class:"verdict ok"}, "Done."));
  }
  const ch = r.change;
  const done = [];
  (ch.withdrawn_messages || []).forEach(id => done.push(li("Message withdrawn", id)));
  (ch.forgotten_messages || []).forEach(id => done.push(li("Message forgotten for good (tombstone kept)", id)));
  (ch.withdrawn_facts || []).forEach(id => done.push(li("Fact withdrawn", id)));
  (ch.same_claim || []).forEach(id => done.push(li("Same claim withdrawn", id)));
  (ch.briefings_removed || []).forEach(k => done.push(li("Briefing removed until the next sync", k)));
  if (ch.correction) done.push(li("Correction saved as a fact", ch.correction.fact));
  if (ch.copies_scrubbed){ const n = Object.values(ch.copies_scrubbed).reduce((a,b) => a + b, 0); if (n) done.push(li("Local copies that quoted it removed: " + n)); }
  if (ch.file_clean === false) done.push(li("Memory file: another program is reading it, so its freed pages are erased as soon as it lets go (the next NeoCore write or start finishes it)"));
  else if (ch.file_clean) done.push(li("Memory file: freed pages erased"));
  parts.push(h("div",{class:"label"},"What changed"), h("ul",{class:"plan"}, done));
  parts.push(h("div",{class:"note"}, action === "correct" ? (ch.undo ? "Undo: neocore undo " + ch.undo : "") : "Permanent: cannot be undone." + (ch.same_claim_undo ? " The same claim from other conversations can come back: neocore undo " + ch.same_claim_undo : "")));
  parts.push(h("div",{class:"label"},"Outside NeoCore: not verified"), h("ul",{class:"plan"}, (r.outside || []).map(o => li(o.what + ": " + o.detail))));
  parts.push(h("div",{class:"actions"}, h("button",{class:"btn primary", type:"button", onclick: () => { close(); if (r.question) { $("#q").value = r.question; show("/api/inspect?q=" + encodeURIComponent(r.question)); } loadAnswers(); }}, r.question ? "See the new recall" : "Close")));
  fill(body, ...parts);
}

const OPEN = new URLSearchParams(location.search).get("a");  // ?a=last opens that answer
loadAnswers(OPEN);
if (OPEN) show("/api/inspect?answer=" + encodeURIComponent(OPEN));
</script>
</body>
</html>
"""
