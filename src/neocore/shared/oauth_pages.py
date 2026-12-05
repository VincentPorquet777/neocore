"""The owner's pages for the gateway's OAuth server (``neocore.shared.oauth``).

Self-contained HTML: inline CSS, no script, no image, font or other request, so the strict
content security policy from :func:`page_headers` holds. Every value that came from a request
or a client document is escaped here; callers pass plain text.
"""

from __future__ import annotations

import html
from collections.abc import Sequence

PASSPHRASE_COMMAND = "neocore gateway passphrase"
READ_ONLY_TEXT = ("Read-only: it can search and open your threads, chat cards, facts and past "
                  "messages. It cannot add, change or delete anything.")

_STYLE = """
:root{color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;
padding:24px 16px;background:#0e1116;color:#e6e9ef;
font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{width:100%;max-width:440px;background:#161b22;border:1px solid #262d38;
border-radius:16px;padding:28px 24px}
.eyebrow{margin:0 0 6px;color:#8b95a7;font-size:13px;letter-spacing:.08em;
text-transform:uppercase}
h1{margin:0 0 14px;font-size:22px;line-height:1.3;font-weight:600;overflow-wrap:anywhere}
p{margin:0 0 14px}
strong{overflow-wrap:anywhere}
.muted{color:#9aa4b5;font-size:14px}
.box{background:#11161d;border:1px solid #232a35;border-radius:12px;padding:14px 16px}
.warn{border-color:#584a2a;background:#1a1710;color:#eadbb8}
.error{border-color:#6b2c2c;background:#1f1313;color:#f3c6c6}
label{display:block;margin:20px 0 6px;font-size:14px;color:#c4cbd7}
input{width:100%;padding:12px 14px;border-radius:10px;border:1px solid #2f3846;
background:#0e1218;color:#e6e9ef;font-size:16px}
input:focus,button:focus{outline:2px solid #4f7cac;outline-offset:1px}
.actions{display:flex;gap:10px;margin-top:18px}
button{flex:1;padding:12px 14px;border-radius:10px;border:1px solid #2f3846;
background:#1c232d;color:#e6e9ef;font-size:16px;cursor:pointer}
button.approve{background:#2f5d8a;border-color:#3b6fa1;color:#fff}
code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:14px;
background:#0e1218;padding:2px 6px;border-radius:6px}
@media (max-width:420px){main{padding:22px 18px}.actions{flex-direction:column}}
"""


def _e(value: str) -> str:
    return html.escape(value, quote=True)


def page_headers(form_origins: Sequence[str] = ()) -> dict[str, str]:
    """Security headers for a page. ``form_origins`` are the origins a form on the page may
    send the browser to besides this one: browsers apply ``form-action`` to the redirect that
    follows a submit too, so the consent page names the app's return origin. A page without a
    form gets ``form-action 'none'``."""
    form_action = " ".join(("'self'", *form_origins)) if form_origins else "'none'"
    return {
        "Content-Security-Policy": (f"default-src 'none'; style-src 'unsafe-inline'; "
                                    f"form-action {form_action}; frame-ancestors 'none'; "
                                    "base-uri 'none'"),
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
    }


def _document(title: str, content: str) -> str:
    return ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<meta name=\"referrer\" content=\"no-referrer\">\n"
            f"<title>{_e(title)}</title>\n<style>{_STYLE}</style>\n</head>\n<body>\n<main>\n"
            "<p class=\"eyebrow\">NeoCore memory</p>\n"
            f"{content}\n</main>\n</body>\n</html>\n")


def consent_page(*, app_name: str, return_host: str, request_id: str, action_url: str,
                 ready: bool, error: str = "") -> str:
    """The owner's consent page for one authorization request.

    ``ready`` is False while no passphrase is set: the page then says how to set one and
    offers only Deny. ``error`` (plain text) is shown above the form, for a wrong passphrase
    or a lockout."""
    app = _e(app_name)
    parts = [
        f"<h1>{app} wants to read your memory</h1>",
        f"<p class=\"muted\">If you approve, you return to <strong>{_e(return_host)}</strong>."
        "</p>",
        f"<p class=\"box\">{_e(READ_ONLY_TEXT)}</p>",
        f"<p class=\"box warn\">What it reads is sent to the AI provider behind {app} and "
        "handled under that provider's terms. Approve only if you are happy for that.</p>",
    ]
    if error:
        parts.append(f"<p class=\"box error\" role=\"alert\">{_e(error)}</p>")
    hidden = f"<input type=\"hidden\" name=\"request_id\" value=\"{_e(request_id)}\">"
    form = f"<form method=\"post\" action=\"{_e(action_url)}\">\n{hidden}\n"
    if ready:
        form += (
            "<label for=\"passphrase\">Your gateway passphrase</label>\n"
            "<input id=\"passphrase\" type=\"password\" name=\"passphrase\" "
            "autocomplete=\"current-password\" required autofocus>\n"
            "<div class=\"actions\">\n"
            "<button class=\"approve\" type=\"submit\" name=\"action\" value=\"approve\">"
            "Approve</button>\n"
            "<button type=\"submit\" name=\"action\" value=\"deny\" formnovalidate>Deny</button>\n"
            "</div>\n</form>")
    else:
        parts.append(
            "<p class=\"box error\">No passphrase is set yet. The owner must run "
            f"<code>{_e(PASSPHRASE_COMMAND)}</code> on the computer that runs the gateway "
            "first, then start the connection again.</p>")
        form += ("<div class=\"actions\">\n<button type=\"submit\" name=\"action\" "
                 "value=\"deny\">Deny</button>\n</div>\n</form>")
    parts.append(form)
    parts.append("<p class=\"muted\">Only the owner of this memory can approve. Access can be "
                 "withdrawn at any time.</p>")
    return _document(f"Connect {app_name} to NeoCore", "\n".join(parts))


def message_page(title: str, message: str) -> str:
    """A plain page that explains why a request stopped here (no form, no redirect)."""
    return _document(title, f"<h1>{_e(title)}</h1>\n<p>{_e(message)}</p>")
