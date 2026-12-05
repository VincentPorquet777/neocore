# The NeoCore Gateway: your memory inside ChatGPT (read-only)

The gateway lets an AI app that speaks OAuth (ChatGPT as a custom MCP server, and other MCP
clients) **search and read** your NeoCore memory. It never writes. You approve each app yourself
with a passphrase, and you can cut any app off with one command.

```
ChatGPT --HTTPS--> your proxy --> NeoCore Gateway (127.0.0.1:8797) --> NeoCore memory server
                                    OAuth + consent page                (neocore server serve)
                                    read-only tool allowlist
                                    rate limits + audit log
```

## What it does, and what it will not do

- It shows the app six read-only tools: `neocore_profile`, `neocore_search`, `neocore_open`,
  `neocore_chats`, `neocore_timeline`, `neocore_facts`. Each says it is read-only, so ChatGPT
  does not treat it as a write action.
- `neocore_remember`, `neocore_feedback` and anything else the memory server offers are never
  shown and are refused if an app asks for them by name. The list lives in `gateway.json`
  (`tools`) if you want it shorter.
- It passes back text only, and only what the memory server says the key may read.

## The security model

- **You approve every app.** An app that wants in is sent to a consent page on your gateway. It
  asks for your passphrase, then shows which app is asking and what it may do (read your
  memory). Without the passphrase nobody gets a token.
- **Read-only by construction.** The gateway holds one key to your memory server. Use a key
  with read scopes only (see below). Even a bug in the gateway could not write with it.
- **Tokens are never stored.** Only SHA-256 hashes of codes and tokens are kept, and the
  passphrase is stored as a scrypt hash. Files are readable by you only.
- **Audit.** `<home>/audit.jsonl` has one line per request: time, route, the tool name, status,
  how long it took, which approved app (grant id and name) and the caller's network (the last
  part of the address is cut off). It never holds an argument, a result, a token or a query.
  Failures go to `errors.log` without any request content.
- **Limits.** 120 MCP requests a minute for each approved app, 300 requests a minute for each
  address, request bodies up to 256 KB, 60 seconds for the memory server to answer.
- **Origin check.** A browser request to `/mcp` from a site that is neither yours nor an allowed
  AI app's host is refused (this stops DNS-rebinding tricks).
- **Revoke.** `neocore gateway revoke GRANT_ID` (or `all`) ends an app's access at once.

What an AI app reads is sent to that app's provider (for example OpenAI for ChatGPT) and is
handled under their terms. Approve only apps you trust with the memory they can reach, and
give the gateway's key only the scopes you are happy to share.

## Set it up

You need a running memory server (`neocore server init`, see [shared-memory.md](shared-memory.md))
on the same machine or one the gateway can reach.

1. **A key with read scopes.** Make a separate key for the gateway, so you can revoke it alone:

   ```bash
   neocore server keys issue --device gateway --person alex --out ~/gateway.key \
       --write-scope gateway --read-scopes internal
   ```

   The read scopes are what ChatGPT will be able to see. The write scope is never used.

2. **Configure the gateway.** Use `--upstream-socket PATH` for a server on the same machine
   (its `http.sock`), or `--upstream-url http://127.0.0.1:8793`:

   ```bash
   neocore gateway init --public-url https://memory.example.com \
       --upstream-url http://127.0.0.1:8793 --key-file ~/gateway.key
   ```

   `--public-url` is the HTTPS address the AI app will reach (no path). `--port` changes 8797;
   `--allow-host HOST` (repeatable) replaces the default list of AI app hosts that may be
   redirected to after you approve (ChatGPT and Claude). The files go in `~/.neocore/gateway`
   (`NEOCORE_GATEWAY_HOME` or `--home` to change).

3. **Set the passphrase** (at least 12 characters), or let it make a strong one:

   ```bash
   neocore gateway passphrase
   neocore gateway passphrase --generate ~/gateway-passphrase.txt   # prints only the path
   ```

4. **Check.** This asks the memory server for its tools and prints which would be exposed:

   ```bash
   neocore gateway check
   ```

5. **Run it,** for example as a user service. `~/.config/systemd/user/neocore-gateway.service`:

   ```ini
   [Unit]
   Description=NeoCore Gateway
   After=network.target

   [Service]
   ExecStart=/usr/bin/python3 -m neocore gateway serve
   Restart=on-failure
   UMask=0077

   [Install]
   WantedBy=default.target
   ```

   then `systemctl --user daemon-reload && systemctl --user enable --now neocore-gateway`.
   (Use the Python that has `neocore-memory` installed.) It listens on `127.0.0.1:8797` only.

6. **Put HTTPS in front,** pointing at `http://127.0.0.1:8797`, so that
   `https://memory.example.com/health` answers `{"ok": true}`. Any of these work:
   - a Cloudflare Tunnel (`cloudflared tunnel --url http://127.0.0.1:8797`, or a named tunnel
     with your domain) or a Cloudflare Worker that proxies to the tunnel;
   - Caddy: `memory.example.com { reverse_proxy 127.0.0.1:8797 }`;
   - Tailscale Funnel: `tailscale funnel 8797`.

   The proxy must pass the `Authorization` header through and keep paths as they are. The
   gateway trusts the first `X-Forwarded-For` address for its rate limits only while it listens
   on 127.0.0.1; if you bind it to another address, set `trust_forwarded_for` in `gateway.json`
   yourself, and only when a proxy you control sets that header.

## Add it in ChatGPT

1. Open chatgpt.com/plugins, press **+**, choose **Add custom MCP server** (turn on developer
   mode first if it asks).
2. **Server URL:** `https://memory.example.com/mcp` (your public URL plus `/mcp`).
3. **Authentication:** OAuth. Tick **I understand** and press **Create as a plugin**.
4. ChatGPT sends you to your own consent page. Enter your passphrase and approve.
5. Install the plugin, then start a chat and type `@` to pick it. Ask something your memory
   would know, for example "what did we decide about the invoice layout?".

Other MCP clients that support OAuth work the same way: give them the `/mcp` URL.

## Looking after it

```bash
neocore gateway grants          # the apps you approved, and when each was last used
neocore gateway revoke GRANT_ID # cut one off (or: all)
```

To switch the whole thing off, stop the service. To stop one app, revoke it. To change what is
shared, issue a new key with different read scopes, point `gateway.json` at it and revoke the
old key with `neocore server keys revoke`.
