"""The NeoCore Gateway from the command line.

    neocore gateway init --public-url URL (--upstream-socket PATH | --upstream-url URL)
                         --key-file FILE [--port N] [--allow-host HOST ...]
    neocore gateway passphrase [--generate FILE]
    neocore gateway serve [--port N]
    neocore gateway grants
    neocore gateway revoke GRANT_ID | all
    neocore gateway check

``--home DIR`` (or the environment variable ``NEOCORE_GATEWAY_HOME``) picks the folder; the
default is ``~/.neocore/gateway``. Nothing here prints a token, a passphrase or memory text.
"""

from __future__ import annotations

import argparse
import contextlib
import getpass
import json
import secrets
import sys
from pathlib import Path
from typing import Any

from neocore.shared import gateway, keys

MIN_PASSPHRASE = 12


def _print(value: Any) -> None:
    print(json.dumps(value, indent=1, default=str))


def _init(home: Path, args: argparse.Namespace) -> int:
    key_file = Path(args.key_file).expanduser()
    if not keys.read_key_file(key_file).startswith(keys.KEY_PREFIX):
        print(f"{key_file} does not hold a NeoCore key (make one with "
              "`neocore server keys issue`)", file=sys.stderr)
        return 2
    config = gateway.GatewayConfig(
        public_url=args.public_url.rstrip("/"), upstream_socket=args.upstream_socket or "",
        upstream_url=args.upstream_url or "", key_file=str(key_file.resolve()),
        port=args.port, allowed_hosts=list(args.allow_host or ()))
    path = gateway.save_config(home, config)
    _print({"gateway": "configured", "config": str(path), "mcp_url": config.public_url + "/mcp",
            "next": ["neocore gateway passphrase", "neocore gateway check",
                     "neocore gateway serve", "put HTTPS in front of 127.0.0.1:"
                     f"{config.port} and add {config.public_url}/mcp in your AI app"]})
    return 0


def _passphrase(home: Path, args: argparse.Namespace) -> int:
    config = gateway.load_config(home)
    auth = gateway.make_auth(config, home)
    if args.generate:
        out = Path(args.generate).expanduser()
        if out.exists():
            print(f"{out} already exists; passphrase files are never written over",
                  file=sys.stderr)
            return 2
        phrase = secrets.token_urlsafe(24)
        keys.write_key_file(out, phrase)  # a new file, mode 600, never overwritten
        auth.set_passphrase(phrase)
        print(f"passphrase set; it is in {out} (only you can read it)")
        return 0
    first = getpass.getpass("New passphrase: ")
    if len(first) < MIN_PASSPHRASE:
        print(f"use at least {MIN_PASSPHRASE} characters", file=sys.stderr)
        return 2
    if getpass.getpass("Again: ") != first:
        print("the two did not match; nothing changed", file=sys.stderr)
        return 2
    auth.set_passphrase(first)
    print("passphrase set")
    return 0


def _check(home: Path) -> int:
    config = gateway.load_config(home)
    auth = gateway.make_auth(config, home)
    upstream = gateway.Upstream(key_file=config.key_file, socket_path=config.upstream_socket,
                                url=config.upstream_url)
    report: dict[str, Any] = {
        "mcp_url": config.public_url.rstrip("/") + "/mcp",
        "listen": f"{config.host}:{config.port}",
        "passphrase_set": auth.has_passphrase(),
    }
    code = 0
    try:
        answer = upstream.rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        listed = [str(t.get("name")) for t in answer["result"]["tools"] if isinstance(t, dict)]
    except (gateway.UpstreamError, KeyError, TypeError) as error:
        report["upstream"] = f"not reachable ({error})"
        code = 1
    else:
        report["upstream"] = "ok"
        report["exposed"] = [n for n in listed if n in config.tools]
        report["not_exposed"] = [n for n in listed if n not in config.tools]
        missing = [n for n in config.tools if n not in listed]
        if missing:
            report["allowed_but_missing_upstream"] = missing
    if not report["passphrase_set"]:
        report["warning"] = "no passphrase yet: run `neocore gateway passphrase`"
    _print(report)
    return code


def _grants(home: Path) -> int:
    config = gateway.load_config(home)
    _print(gateway.make_auth(config, home).grants())
    return 0


def _revoke(home: Path, grant_id: str) -> int:
    config = gateway.load_config(home)
    count = gateway.make_auth(config, home).revoke_grant(grant_id)
    _print({"revoked": count, "grant_id": grant_id})
    return 0 if count else 1


def _serve(home: Path, args: argparse.Namespace) -> int:
    config = gateway.load_config(home)
    if not gateway.make_auth(config, home).has_passphrase():
        print("no passphrase is set yet, so no app can be approved: run "
              "`neocore gateway passphrase`", file=sys.stderr)
    return gateway.serve(home, config, port=args.port)


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="neocore gateway",
                                  description="a read-only remote MCP server for ChatGPT and "
                                              "other OAuth MCP clients")
    top.add_argument("--home", default=str(gateway.default_home()))
    actions = top.add_subparsers(dest="action", required=True)
    one = actions.add_parser("init", help="write gateway.json")
    one.add_argument("--public-url", required=True, help="the HTTPS address people reach it at")
    where = one.add_mutually_exclusive_group(required=True)
    where.add_argument("--upstream-socket", help="the memory server's unix socket")
    where.add_argument("--upstream-url", help="the memory server's http(s) URL")
    one.add_argument("--key-file", required=True,
                     help="a key (read scopes only is enough) from `neocore server keys issue`")
    one.add_argument("--port", type=int, default=gateway.PORT)
    one.add_argument("--allow-host", action="append", metavar="HOST",
                     help="an AI app's host that may be redirected to (default: ChatGPT, Claude)")
    one = actions.add_parser("passphrase", help="set the passphrase that approves apps")
    one.add_argument("--generate", metavar="FILE",
                     help="write a strong random passphrase to a new FILE (mode 600)")
    one = actions.add_parser("serve", help="run the gateway in the foreground")
    one.add_argument("--port", type=int, default=None, help="override the configured port")
    actions.add_parser("grants", help="the apps you have approved")
    one = actions.add_parser("revoke", help="cut an approved app off at once")
    one.add_argument("grant_id", help="a grant id from `grants`, or `all`")
    actions.add_parser("check", help="ask the memory server what would be exposed")
    for action in actions.choices.values():  # `gateway init --home X` works too
        action.add_argument("--home", default=argparse.SUPPRESS, help="the gateway's folder")
    return top


def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    home = Path(args.home).expanduser()
    try:
        if args.action == "init":
            return _init(home, args)
        if args.action == "passphrase":
            return _passphrase(home, args)
        if args.action == "serve":
            return _serve(home, args)
        if args.action == "grants":
            return _grants(home)
        if args.action == "revoke":
            return _revoke(home, args.grant_id)
        return _check(home)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        with contextlib.suppress(OSError):
            sys.stdout.flush()
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
