"""``neocore``: set up shared memory for Claude Code and Codex, then run its hooks.

    neocore setup [--dry-run] [--no-embedder] [--multilingual] [--no-sift] [--no-claude]
                  [--no-codex]
                  [--tools gemini-cli,cursor,copilot-cli,opencode,cline | none]
    neocore mcp-config                                   (the MCP server entry for any other tool)
    neocore sift install [--force] | remove | status   (NeoSift, the local relevance filter)
    neocore embedder english | multilingual | status   (memories in other languages: multilingual)
    neocore share on | off | status | send | delete     (opt-in: help train NeoSift)
    neocore rules add | remove | list | check | build | stats | off | on   (``neocore rules -h``)
    neocore why add | observe | for | list | capture   (why code is the way it is, shown before changes)
    neocore update [check | status | rollback | on | notify | off | pin X | unpin | idle N]
                    install the newest release now (it is checked daily and installed by
                    itself once your assistant is idle; ``neocore update -h``)
    neocore uninstall
    neocore doctor [--network]      (--network: prove capture, import and recall stay local)
    neocore recall "QUERY" | status | stats | sync ...  (memory commands: ``neocore memory -h``)
    neocore chats [--query Q] | card ID|CHAT   each chat's own card (its goal, state, next steps)
    neocore threads [NAME] [--run] [--clear]   opt-in: subjects followed across chats
    neocore import chatgpt|claude|claude-mem [PATH] [--list] [--only X] [--since D] [--until D]
                   [--yes] [--no-facts]   past conversations into memory (a preview without --yes)
    neocore forget CONVERSATION     (``'import:chatgpt:*'``: every conversation of one import)
    neocore prefs list [--all] | add TOPIC RULE | pin|unpin|reject ID | log   (learnt rules)
    neocore changes [--limit N]     what changed the memory, newest last
    neocore export DIR              the memory as Markdown notes (opens as an Obsidian vault)
    neocore backup FILE | restore FILE [--force]   the memory as one file, and back
    neocore undo [RUN | --list]     take one background pass back (``neocore changes``)
    neocore hygiene [--apply]       duplicates, clashing numbers, overlapping rules (no model)
    neocore correct ID [--to TEXT] [--apply]   what rests on a fact or message, then fix it
    neocore valid FACT [--from DATE] [--until DATE] [--clear]   when a fact holds
    neocore inspect [QUESTION | last | ANSWER_ID] [--list] [--json]   why it said that (no model)
    neocore inspect --correct ID --to TEXT | --forget ID --reason R [--apply]  fix it + receipt
    neocore viewer [--no-open]      the same as a page on this computer only (127.0.0.1, token)
    neocore connect --url URL --key-file FILE [--ssh HOST --socket PATH] [--tools-only]
    neocore disconnect
    neocore server init | serve | keys | scopes | audit | export | forget  (shared memory)
    neocore gateway init | passphrase | serve | grants | revoke | check   (read-only remote MCP for
                    ChatGPT and other OAuth AI apps; ``neocore gateway -h``, docs/gateway.md)

Setup only edits what it names: ``~/.claude/settings.json`` (four hooks, merged, a backup
kept), ``~/.claude/CLAUDE.md`` (the chat card recipe between marked lines, a backup kept; not
with ``"chat_cards": false``) and ``~/.codex/config.toml`` (an MCP server and three hooks inside
marked lines). Codex asks you to trust new hooks the first time they run; NeoCore never marks
them trusted for you.

Chat cards (``neocore.assistant.cards``): when Claude Code compacts a chat, its summary is saved
as that chat's card, and a new or compacted chat is shown the other chats' cards (no model call).
Codex chats get cards only with ``"codex_cards": true`` (a capped background writer, one model
call per compaction). Threads (``"chat_threads": true``) follow one subject across chats, built
by a capped nightly pass. Both opt-ins are off by default.
Other AI tools found on this machine (Gemini CLI, Cursor, GitHub Copilot CLI, opencode, Cline) get
what their hooks allow, merged into their own settings files (``neocore.tools``).

Rules check (``neocore rules``): its hooks are installed only while you have rules, and only the
ones your rules need. ``neocore rules add/remove/build`` bring them up to date on every host
NeoCore is set up on; with no rules there are no rules hooks at all.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from neocore import llm, tools
from neocore.assistant import memory, neosift, rules, share

EMBEDDER = "bge-small-en-v1.5-onnx-Q"
EMBEDDER_URL = "https://huggingface.co/Qdrant/bge-small-en-v1.5-onnx-Q/resolve/main/"
# Pinned: a download that does not match is refused, never loaded.
EMBEDDER_FILES = {
    "model_optimized.onnx": "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "config.json": "13582bcf2effc85b7bf3d3f5532e686bc1c9ce86bb009d10f0ec33cbe92299dd",
}
# For memories in any language (about 100): multilingual-e5-small, 8-bit. Measured on the same
# 20 memories in five languages, top hit right: Arabic 5% -> 90%, Chinese 15% -> 100%, French
# and Spanish 55% -> 85-90%, English 95% -> 95%.
MULTILINGUAL = "multilingual-e5-small-onnx-Q"
MULTILINGUAL_URL = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/"
MULTILINGUAL_FILES = {  # local name: (path in the repository, pinned sha256)
    "model.onnx": ("onnx/model_quantized.onnx",
                   "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"),
    "tokenizer.json": ("tokenizer.json",
                       "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
}
# e5 embeds a question and a memory with different prefixes and pools by mean. Its cosines run
# higher than bge's: 0.92 groups as many fact pairs as bge does at 0.80 (2,963 facts), so sleep
# makes as many calls as before.
MULTILINGUAL_RECIPE = {"pooling": "mean", "query_prefix": "query: ",
                       "passage_prefix": "passage: ", "same_topic": 0.92}
LANGUAGES = {"english": (EMBEDDER, "~65 MB"), "multilingual": (MULTILINGUAL, "~135 MB")}
BEGIN, END = "# >>> neocore >>>", "# <<< neocore <<<"
RULES_BEGIN, RULES_END = "# >>> neocore rules >>>", "# <<< neocore rules <<<"
RULES_MODULE = "neocore.assistant.rules"


def _python() -> str:
    return Path(sys.executable).as_posix()


def _claude_settings() -> Path:
    return Path.home() / ".claude" / "settings.json"


def _codex_config() -> Path:
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml"


def _is_rules_hook(hook: dict[str, Any]) -> bool:
    return RULES_MODULE in str(hook.get("command") or "")


def _is_ours(hook: dict[str, Any]) -> bool:
    """One of the memory hooks (the rules check's hooks are managed apart)."""
    command = str(hook.get("command") or "")
    return "neocore" in command and "-hook" in command and not _is_rules_hook(hook)


def claude_hooks(settings: dict[str, Any]) -> dict[str, Any]:
    """``settings`` with NeoCore's hooks, replacing any earlier NeoCore hooks: recall on each
    prompt, a sync when a reply ends, the compaction summary saved as the chat's card, and the
    other chats' index when a chat starts or is compacted (no model call in any of them)."""
    python = f'"{_python()}" -m neocore'
    hooks = dict(settings.get("hooks") or {})
    wanted = {
        "UserPromptSubmit": {"type": "command", "command": f"{python} claude-prompt-hook",
                             "timeout": 10},
        "Stop": {"type": "command", "command": f"{python} claude-stop-hook", "timeout": 10,
                 "async": True},
        "PostCompact": {"type": "command", "command": f"{python} claude-compact-hook",
                        "timeout": 20},
        "SessionStart": {"type": "command", "command": f"{python} claude-session-hook",
                         "timeout": 10},
    }
    for event, hook in wanted.items():
        groups = [
            {**g, "hooks": [h for h in g.get("hooks", []) if not _is_ours(h)]}
            for g in hooks.get(event, [])
        ]
        groups = [g for g in groups if g["hooks"]]
        groups.append({"hooks": [hook]})
        hooks[event] = groups
    return {**settings, "hooks": hooks}


def without_claude_hooks(settings: dict[str, Any], *, memory_hooks: bool = True,
                         rule_hooks: bool = True) -> dict[str, Any]:
    """``settings`` without NeoCore's hooks (by default both the memory and the rules hooks)."""
    def drop(hook: dict[str, Any]) -> bool:
        return (memory_hooks and _is_ours(hook)) or (rule_hooks and _is_rules_hook(hook))

    hooks = dict(settings.get("hooks") or {})
    for event in list(hooks):
        groups = [{**g, "hooks": [h for h in g.get("hooks", []) if not drop(h)]}
                  for g in hooks[event]]
        hooks[event] = [g for g in groups if g["hooks"]]
        if not hooks[event]:
            del hooks[event]
    return {**settings, "hooks": hooks}


def claude_rule_hooks(settings: dict[str, Any], plan: dict[str, str | None]) -> dict[str, Any]:
    """``settings`` with the rules check's hooks for ``plan`` ({event: tool matcher}); an empty
    plan (no rules) removes them all."""
    python = f'"{_python()}" -m {RULES_MODULE}'
    out = without_claude_hooks(settings, memory_hooks=False)
    hooks = dict(out.get("hooks") or {})
    for event, matcher in plan.items():
        group: dict[str, Any] = {"hooks": [{
            "type": "command", "timeout": 5,
            "command": f"{python} {rules.HOOK_EVENT_TO_CHECK[event]} --host claude-code"}]}
        if matcher:
            group = {"matcher": matcher, **group}
        hooks[event] = list(hooks.get(event, [])) + [group]
    return {**out, "hooks": hooks}


def _has_claude_hooks(settings: dict[str, Any]) -> bool:
    return any(_is_ours(h) or _is_rules_hook(h)
               for groups in (settings.get("hooks") or {}).values()
               for g in groups for h in g.get("hooks", []))


def codex_block() -> str:
    python = _python()
    run = f"& '{python}' -m neocore" if os.name == "nt" else f"'{python}' -m neocore"
    return "\n".join([
        BEGIN,
        "# NeoCore: shared Claude Code + Codex memory. `neocore uninstall` removes this block.",
        "[mcp_servers.neocore]",
        f"command = '{python}'",
        'args = ["-m", "neocore", "mcp"]',
        "startup_timeout_sec = 60",
        "tool_timeout_sec = 30",
        "",
        "[[hooks.UserPromptSubmit]]",
        "[[hooks.UserPromptSubmit.hooks]]",
        'type = "command"',
        f'command = "{run} codex-prompt-hook"',
        "timeout = 10",
        "",
        "[[hooks.Stop]]",
        "[[hooks.Stop.hooks]]",
        'type = "command"',
        f'command = "{run} codex-stop-hook"',
        "timeout = 10",
        "",
        "[[hooks.PostCompact]]",
        "[[hooks.PostCompact.hooks]]",
        'type = "command"',
        f'command = "{run} codex-compact-hook"',
        "timeout = 20",
        END,
    ]) + "\n"


def without_codex_block(text: str, begin: str = BEGIN, end: str = END) -> str:
    if begin not in text:
        return text
    head, rest = text.split(begin, 1)
    tail = rest.split(end, 1)[1] if end in rest else ""
    return head.rstrip("\n") + "\n" + tail.lstrip("\n")


def codex_rules_block(plan: dict[str, str | None]) -> str:
    """The rules check's Codex hooks inside their own marked lines ("" for an empty plan)."""
    if not plan:
        return ""
    python = _python()
    run = f"& '{python}' -m {RULES_MODULE}" if os.name == "nt" else f"'{python}' -m {RULES_MODULE}"
    lines = [RULES_BEGIN,
             "# NeoCore rules check (`neocore rules`): zero model calls, present only while you",
             "# have rules. `neocore rules off` pauses it; `neocore uninstall` removes this block."]
    for event, matcher in plan.items():
        lines += ["", f"[[hooks.{event}]]"]
        if matcher:
            lines.append(f"matcher = {json.dumps(matcher)}")
        lines += [f"[[hooks.{event}.hooks]]", 'type = "command"',
                  f'command = "{run} {rules.HOOK_EVENT_TO_CHECK[event]} --host codex"',
                  "timeout = 5"]
    return "\n".join(lines + [RULES_END]) + "\n"


def with_codex_rules(text: str, plan: dict[str, str | None]) -> str:
    """``text`` with the rules block for ``plan`` (none for an empty plan)."""
    text = without_codex_block(text, RULES_BEGIN, RULES_END)
    block = codex_rules_block(plan)
    return text.rstrip("\n") + "\n\n" + block if block else text


def _rule_plans() -> dict[str, dict[str, str | None]]:
    live = rules.load_rules(rules.rules_home() / rules.RULES_FILE, verified_only=True)
    return {host: rules.hook_plan(live, host) for host in rules.HOSTS}


def _neocore_set_up() -> bool:
    claude, codex = _claude_settings(), _codex_config()
    return ((claude.exists() and _has_claude_hooks(json.loads(claude.read_text(encoding="utf-8"))))
            or (codex.exists() and BEGIN in codex.read_text(encoding="utf-8")))


def refresh_rule_hooks() -> list[str]:
    """Bring the rules check's hooks in line with the rules, on every host NeoCore is already set
    up on (never on one it is not). Returns the files changed."""
    plans = _rule_plans()
    changed = []
    path = _claude_settings()
    if path.exists():
        settings = json.loads(path.read_text(encoding="utf-8"))
        if _has_claude_hooks(settings):
            new = claude_rule_hooks(settings, plans["claude-code"])
            if new != settings:
                _backup(path)
                path.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
                changed.append(str(path))
    path = _codex_config()
    if path.exists():
        text = path.read_text(encoding="utf-8")
        if BEGIN in text or RULES_BEGIN in text:
            new_text = with_codex_rules(text, plans["codex"])
            if new_text != text:
                _backup(path)
                path.write_text(new_text, encoding="utf-8")
                changed.append(str(path))
    for name in changed:
        print(f"  rules hooks updated in {name}")
    if not changed and any(plans.values()) and not _neocore_set_up():
        print("  run `neocore setup` to install the hooks that check these rules")
    return changed


def _backup(path: Path) -> None:
    if path.exists():
        shutil.copy2(path, path.with_name(path.name + ".before-neocore"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_embedder(target: Path, opener: Any = None, language: str = "english") -> str:
    """Fetch the pinned embedder files into ``target``; refuse any file whose hash differs."""
    opener = opener or urllib.request.urlopen
    target.mkdir(parents=True, exist_ok=True)
    if language == "multilingual":
        from neocore.embedder import RECIPE

        base, files = MULTILINGUAL_URL, MULTILINGUAL_FILES
        # First: weights already in place must never be read without it (e5 run as bge).
        (target / RECIPE).write_text(json.dumps(MULTILINGUAL_RECIPE, indent=1) + "\n",
                                     encoding="utf-8")
    else:
        base, files = EMBEDDER_URL, {name: (name, sha) for name, sha in EMBEDDER_FILES.items()}
    for name, (remote, pinned) in files.items():
        final = target / name
        if final.exists() and _sha256(final) == pinned:
            continue
        print(f"  downloading {name} ...", flush=True)
        # Streamed and hashed on the way; a temp file of its own, so two downloads never mix.
        handle, partial_name = tempfile.mkstemp(dir=target, prefix=name + ".", suffix=".part")
        partial = Path(partial_name)
        digest = hashlib.sha256()
        try:
            with os.fdopen(handle, "wb") as out, opener(base + remote, timeout=300) as response:
                for block in iter(lambda: response.read(1 << 20), b""):
                    digest.update(block)
                    out.write(block)
            if digest.hexdigest() != pinned:
                raise OSError(f"{name} does not match its pinned hash; not used")
            partial.replace(final)
        finally:
            partial.unlink(missing_ok=True)
    return next(iter(files.values()))[1][:12]


def _language(config: dict[str, Any]) -> str:
    """Which embedder the config names: ``english`` (bge-small) or ``multilingual`` (e5)."""
    return "multilingual" if MULTILINGUAL in str(config.get("embedder_dir") or "") else "english"


def _embed_extra() -> str:
    """The first missing module of the ``embed`` extra, or ``""`` when it is installed."""
    for name in ("numpy", "onnxruntime", "tokenizers"):
        try:
            __import__(name)
        except ImportError:
            return name
    return ""


def _embedder_status(config: dict[str, Any]) -> dict[str, Any]:
    folder = str(config.get("embedder_dir") or "")
    status: dict[str, Any] = {"embedder": _language(config) if folder else "none",
                              "folder": folder or None, "installed": False, "usable": False}
    if not folder:
        return status
    status["installed"] = (Path(folder) / "tokenizer.json").exists() and any(
        (Path(folder) / name).exists() for name in ("model_optimized.onnx", "model.onnx"))
    missing = _embed_extra()
    if missing:
        status["problem"] = f"{missing} is not installed: pip install 'neocore-memory[embed]'"
    elif status["installed"]:
        try:
            from neocore.embedder import LocalEmbedder

            status["model"] = LocalEmbedder(folder).model_id
            status["usable"] = True
        except Exception as error:  # noqa: BLE001 - reported, recall then falls back to words
            status["problem"] = f"the model does not load: {error}"
    else:
        status["problem"] = "model files missing: run `neocore embedder " + status["embedder"] + "`"
    return status


def embedder_command(args: argparse.Namespace) -> None:
    """Switch the embedder. The next syncs embed the memory again, a batch at a time (recall
    stays word-matched for what is not embedded yet); the old model's vectors are dropped.
    Running it again for the current model repairs missing files and leftover vectors."""
    home = memory.HOME
    config_path = home / "config.json"
    if args.language == "status":
        print(json.dumps(_embedder_status(memory._read_json(config_path)), indent=1))
        return
    from neocore.shared import client

    if client.load(home) is not None:
        raise SystemExit("This device uses a NeoCore memory server, which holds the memory and "
                         "its embedder: run `neocore embedder " + args.language + "` on the "
                         "server, with NEOCORE_HOME set to the server's memory folder.")
    missing = _embed_extra()
    if missing:
        raise SystemExit(f"The embedder needs {missing}: pip install 'neocore-memory[embed]'")
    folder, size = LANGUAGES[args.language]
    target = home / "models" / folder
    print(f"Checking the {args.language} embedder ({size}; downloaded from Hugging Face "
          "only if missing) ...", flush=True)
    try:
        _download_embedder(target, language=args.language)
        from neocore.embedder import LocalEmbedder

        embedder = LocalEmbedder(target)
    except Exception as error:  # noqa: BLE001 - network, pinned hash, a model that will not load
        raise SystemExit(f"Embedder not switched (nothing changed): {error}") from error
    model = embedder.model_id
    # Read again just before writing, and change only the embedder: a sync may have written.
    config = memory._read_json(config_path)
    config["embedder_dir"] = target.as_posix()
    memory._write_json(config_path, config)
    dropped = 0
    if (home / "neocore.db").exists():
        from neocore.recall import GovernedRecall
        from neocore.store import Store

        store = Store(home / "neocore.db")
        engine = GovernedRecall(store)  # creates the vector tables an older memory lacks
        with store.connection() as connection:
            for table in ("recall_vectors", "recall_fact_vectors"):
                dropped += connection.execute(
                    f"DELETE FROM {table} WHERE model<>?", (model,)).rowcount
        if getattr(args, "now", False):
            engine.use_embedder(embedder, model)
            done = 0
            while True:
                step = engine.backfill(2048)
                added = int(step.get("vectors_added", 0)) + int(step.get("fact_vectors_added", 0))
                if not added:
                    break
                done += added
                print(f"  embedded {done} ...", flush=True)
    print(f"Now {args.language}. Dropped {dropped} vectors of the old model; "
          + ("your memory is embedded again. " if getattr(args, "now", False) else
             "the next syncs embed your memory again (or run this with --now). ")
          + "The memory daemon picks up the new model within a minute; restart Hermes or a "
          "NeoCore memory server for them to use it.")


def _claude_md() -> Path:
    return Path.home() / ".claude" / "CLAUDE.md"


def card_guidance(add: bool) -> str:
    """Add (or take out) the chat card recipe in ``~/.claude/CLAUDE.md``, so Claude Code writes
    its compaction summary as the chat's card. A file whose own text already asks for a NeoCore
    card is left as it is. A backup is kept beside the file."""
    from neocore.assistant import cards

    path = _claude_md()
    raw = path.read_bytes().decode("utf-8") if path.exists() else ""
    # The file's own line endings: a file written with CRLF throughout stays so, any other is
    # left byte for byte as it was outside the recipe (no newline translation either way).
    crlf = "\r\n" in raw and raw.count("\r\n") == raw.count("\n")
    text = raw.replace("\r\n", "\n") if crlf else raw
    new = cards.with_guide(text) if add else cards.without_guide(text)
    if new == text:
        return "unchanged"
    if not add and not new.strip() and path.exists():
        _backup(path)
        path.unlink()
        return "removed"
    path.parent.mkdir(parents=True, exist_ok=True)
    _backup(path)
    path.write_bytes((new.replace("\n", "\r\n") if crlf else new).encode("utf-8"))
    return "added" if add else "removed"


def install_hooks(*, claude: bool, codex: bool) -> None:
    """Add (or refresh) NeoCore's hooks and MCP server; earlier files are backed up first."""
    plans = _rule_plans()
    if claude:
        path = _claude_settings()
        path.parent.mkdir(parents=True, exist_ok=True)
        current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        _backup(path)
        new = claude_rule_hooks(claude_hooks(current), plans["claude-code"])
        path.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
    if codex:
        path = _codex_config()
        path.parent.mkdir(parents=True, exist_ok=True)
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        _backup(path)
        text = without_codex_block(text).rstrip("\n") + "\n\n" + codex_block()
        path.write_text(with_codex_rules(text, plans["codex"]), encoding="utf-8")


def setup(args: argparse.Namespace) -> None:
    home = memory.HOME
    config_path = home / "config.json"
    config = memory._read_json(config_path)
    plan: list[str] = [f"memory folder: {home}"]
    language = "multilingual" if args.multilingual else "english"
    if not args.no_embedder and not config.get("embedder_dir"):
        folder, size = LANGUAGES[language]
        plan.append(f"download the {folder} embedder ({size}) from Hugging Face"
                    + ("" if args.multilingual else
                       "; for memories in other languages than English: --multilingual"))
    elif args.multilingual and _language(config) != "multilingual":
        plan.append("embedder: setup keeps the one you have (" + _language(config) + "); to "
                    "switch it and embed your memory again: `neocore embedder multilingual`")
    key = bool(os.environ.get("OPENROUTER_API_KEY")) or bool(config.get("relevance_key_file"))
    device = "" if args.no_sift or neosift.installed(home) else neosift.gpu()
    if device:
        plan.append("relevance filter: NeoSift on this machine's graphics card")
        plan += ["  " + line for line in neosift.plan(device)[1:]]
    else:
        plan.append("relevance filter: " + (
            "NeoSift (installed)" if neosift.installed(home) else
            "Jev on OpenRouter (filter)" if key else
            "none. NeoSift skipped: no graphics card found. Recall gives its top matches "
            "within the budget (set OPENROUTER_API_KEY and run setup again for the hosted "
            "filter)"))
    plan.append(f"background model for facts, sleep and lessons: {llm.backend(config)}")
    plan.append("first-install catch-up: existing Claude Code/Codex summaries become cards "
                "locally or through the connected server's checked cards upload; enabled "
                "threads catch up on sync until finished, with no token or call budget "
                "(Claude CLI: Sonnet; 6 story writers by default, thread_workers configures it). "
                "Off: first_install_catchup: false" if config.get("first_install_catchup", True)
                else "first-install catch-up: off")
    plan.append("threads: " + ("on; fresh setup enables automatic catch-up, then nightly passes"
                if config.get("chat_threads", True) else "off (chat_threads: false)"))
    if not args.no_claude:
        plan.append(f"Claude Code hooks in {_claude_settings()}")
        if config.get("chat_cards", True) is not False:
            plan.append(f"chat cards: the compaction recipe in {_claude_md()} (between marked "
                        "lines, a backup kept), so each compaction summary becomes the chat's "
                        "card; off: \"chat_cards\": false")
    if not args.no_codex:
        plan.append(f"Codex MCP server and hooks in {_codex_config()}")
    others = _other_tools(args.tools)
    for tool in others:
        plan.append(f"{tool}: {tools.WHAT[tool]}, in "
                    + ", ".join(str(path) for path in tools.files(tool)))
    plans = _rule_plans()
    if any(plans.values()):
        plan.append("rules check hooks: " + "; ".join(
            f"{host} {', '.join(events)}" for host, events in plans.items() if events))
    else:
        plan.append("rules check: no rules, so no hooks (`neocore rules add` to start)")
    print("NeoCore setup:\n  " + "\n  ".join(plan))
    if args.dry_run:
        return
    home.mkdir(parents=True, exist_ok=True)
    defaults = {"budget_bytes": 8000, "facts_enabled": True, "chat_threads": True,
                "relevance": "filter" if key else "off"}
    config = {**defaults, **config}
    if not args.no_embedder and not config.get("embedder_dir"):
        target = home / "models" / LANGUAGES[language][0]
        try:
            _download_embedder(target, language=language)
            config["embedder_dir"] = target.as_posix()
        except OSError as error:
            print(f"  embedder download failed ({error}); recall stays lexical for now")
    if device:
        try:
            config.update(neosift.install(home))
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            print(f"  NeoSift not installed ({error}); recall works without it")
    if "share" not in config:
        config["share"] = _ask_share()
    memory._write_json(config_path, config)
    install_hooks(claude=not args.no_claude, codex=not args.no_codex)
    if not args.no_claude and config.get("chat_cards", True) is not False:
        card_guidance(add=True)
    for tool in others:
        try:
            tools.install(tool)
        except (OSError, ValueError) as error:
            print(f"  {tool} not set up ({error}); `neocore mcp-config` prints the entry to add")
    print("Done. Your next prompt starts the memory daemon; existing Claude Code and Codex "
          "history is read on the first sync (`neocore sync`).")
    if not args.no_codex:
        print("Codex will ask you to trust the three NeoCore hooks the first time they run.")


def uninstall(_: argparse.Namespace) -> None:
    path = _claude_settings()
    if path.exists():
        settings = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(without_claude_hooks(settings), indent=2) + "\n",
                        encoding="utf-8")
    path = _codex_config()
    if path.exists():
        text = without_codex_block(path.read_text(encoding="utf-8"))
        path.write_text(without_codex_block(text, RULES_BEGIN, RULES_END), encoding="utf-8")
    for tool in tools.TOOLS:
        tools.uninstall(tool)
    card_guidance(add=False)
    print(f"Hooks removed. Your memory is still in {memory.HOME}; delete that folder to erase it.")


def _other_language_share(db: Path, sample: int = 200) -> float | None:
    """The share of the latest user turns not written in English, or None without enough."""
    if not db.exists():
        return None
    import sqlite3

    try:
        connection = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
        try:
            rows = connection.execute(
                "SELECT content FROM evidence WHERE (lower(speaker)='user' OR "
                "json_extract(metadata_json,'$.experience_role')='user') AND length(content)>=20 "
                "ORDER BY timestamp DESC LIMIT ?", (sample,)).fetchall()
        finally:
            connection.close()
    except sqlite3.Error:
        return None
    if len(rows) < 20:
        return None
    return sum(not neosift.english(str(row[0])) for row in rows) / len(rows)


def doctor(args: argparse.Namespace) -> None:
    if getattr(args, "network", False):
        from neocore.assistant import netcheck

        result = netcheck.check(memory.HOME)
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # Windows console
        print("\n".join(netcheck.report(result)))
        if (result["outbound"] or result["programs"] or not result["recalled_quote"]
                or result.get("remote")):
            sys.exit(1)
        return
    config = memory._read_json(memory.HOME / "config.json")
    claude = _claude_settings().read_text(encoding="utf-8") if _claude_settings().exists() else ""
    codex = _codex_config().read_text(encoding="utf-8") if _codex_config().exists() else ""
    checks = {
        "memory folder": str(memory.HOME),
        "config": bool(config),
        "embedder": (_language(config) + ": " + str(config["embedder_dir"]))
        if config.get("embedder_dir") else "none (lexical recall only)",
        "background model": llm.backend(config),
        "relevance filter": config.get("relevance", "off"),
        "relevance scorer": config.get("relevance_scorer", "jev")
        if config.get("relevance", "off") != "off" else "none",
        "neosift installed": neosift.installed(memory.HOME),
        "claude hooks": "neocore" in (_claude_settings().read_text(encoding="utf-8")
                                      if _claude_settings().exists() else ""),
        "codex block": BEGIN in (_codex_config().read_text(encoding="utf-8")
                                 if _codex_config().exists() else ""),
        "daemon running": bool(memory._read_json(memory.HOME / "daemon.json")),
        "other tools set up": {tool: tools.status(tool) for tool in tools.TOOLS},
        "rules check": {**rules.summary(),
                        "claude-code hooks installed": RULES_MODULE in claude,
                        "codex hooks installed": RULES_BEGIN in codex},
        "chat cards": _cards_status(config, claude),
    }
    share = _other_language_share(memory.HOME / "neocore.db")
    if share is not None and share >= 0.3 and _language(config) == "english":
        checks["language"] = (f"{share:.0%} of your latest messages are not in English: "
                              "`neocore embedder multilingual` recalls them much better")
    print(json.dumps(checks, indent=1))


def _cards_status(config: dict[str, Any], claude: str) -> dict[str, Any]:
    """Chat cards, threads and the Codex card writer, as ``doctor`` shows them."""
    from neocore.assistant import cards, codex_cards, threads

    status: dict[str, Any] = {
        "chat cards": "on" if cards.enabled(config) else "off (\"chat_cards\": false)",
        "claude-code compaction hook": "claude-compact-hook" in claude,
        "compaction recipe in CLAUDE.md": cards.GUIDE_BEGIN in (
            _claude_md().read_text(encoding="utf-8") if _claude_md().exists() else ""),
        "codex card writer": "on (at most 15 cards and about 1M tokens a day)"
        if codex_cards.enabled(config) else "off (opt-in: \"codex_cards\": true)",
        "threads": "on (one capped pass a night)" if threads.enabled(config)
        else "off (opt-in: \"chat_threads\": true)",
    }
    db = memory.HOME / "neocore.db"
    if db.exists():
        import sqlite3

        try:
            connection = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
            try:
                status["cards held"] = connection.execute(
                    "SELECT count(*) FROM chat_cards").fetchone()[0]
                status["threads held"] = connection.execute(
                    "SELECT count(*) FROM threads").fetchone()[0]
                status["first-install catch-up"] = threads.catchup_status(
                    lambda sql, params: connection.execute(sql, params).fetchall(), config)
            finally:
                connection.close()
        except sqlite3.Error:
            pass  # an older memory: the tables appear on its next open
    return status


def _other_tools(chosen: str | None) -> list[str]:
    """``--tools``: a comma list, ``none``, or (not given) every supported tool found here."""
    if chosen is None:
        return tools.installed()
    names = [n.strip() for n in chosen.split(",") if n.strip() and n.strip() != "none"]
    unknown = [n for n in names if n not in tools.TOOLS]
    if unknown:
        sys.exit(f"unknown tool {', '.join(unknown)}; known: {', '.join(tools.TOOLS)}")
    return names


def prefs_command(argv: list[str]) -> None:
    """``neocore prefs``: rules learnt from repeated corrections (``neocore.assistant.prefs``)."""
    from neocore.assistant import prefs

    parser = argparse.ArgumentParser(prog="neocore prefs")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list").add_argument("--all", action="store_true",
                                        help="also retired rules and corrections still counting")
    one = sub.add_parser("add", help="report a correction yourself (one conversation's worth)")
    one.add_argument("topic")
    one.add_argument("rule")
    for name in ("pin", "unpin", "reject"):
        sub.add_parser(name).add_argument("id")
    sub.add_parser("log", help="every change, oldest first")
    args = parser.parse_args(argv)
    home = memory.HOME
    if args.action == "list":
        try:
            data = prefs.settle(home) if (home / prefs.FILE).exists() else prefs.load(home)
        except TimeoutError:  # a forget holds the copies: list the rules as they stand
            data = prefs.load(home)
        rows = [p for p in data["prefs"].values() if args.all or p["status"] in prefs.ACTIVE]
        for pref in sorted(rows, key=lambda p: (p["status"] not in prefs.ACTIVE, p["id"])):
            flags = ("pinned, " if pref.get("pinned") else "") + pref["status"]
            broken = f", broken {pref['broken']}x" if pref.get("broken") else ""
            print(f"{pref['id']}  [{flags}{broken}]  {pref.get('topic', '')}: {pref.get('rule', '')}")
        if args.all:
            counting: dict[str, set[str]] = {}
            for signal in data["signals"]:
                if signal["event"] == "correction" and all(
                        p["key"] != signal["key"] for p in data["prefs"].values()):
                    counting.setdefault(signal["topic"], set()).add(signal["conversation"])
            for topic, seen in sorted(counting.items()):
                print(f"(counting, {len(seen)} of {prefs.THRESHOLD})  {topic}")
        if not rows:
            print("No learnt rules yet. A correction becomes a rule once two conversations "
                  "make it (the AI reports them with neocore_feedback).")
    elif args.action == "add":
        print(json.dumps(prefs.record(home, "correction", args.topic, rule=args.rule,
                                      conversation=f"cli-{os.getpid()}-{int(time.time())}",
                                      by="cli"), indent=1))
    elif args.action == "log":
        path = home / prefs.LOG
        print(path.read_text(encoding="utf-8") if path.exists() else "", end="")
    else:
        try:
            pref = prefs.set_flag(home, args.id, reject=args.action == "reject",
                                  pinned={"pin": True, "unpin": False}.get(args.action))
        except KeyError:
            sys.exit(f"no learnt rule {args.id} (`neocore prefs list --all`)")
        except TimeoutError:
            sys.exit("another NeoCore process is busy with the local copies: run the same "
                     "command again in a moment")
        print(json.dumps(pref, indent=1))


def _ask_share() -> bool:
    """Asked once, at setup; anything but yes (or no terminal to ask in) leaves it off."""
    if not sys.stdin.isatty():
        print("  sharing to improve NeoSift: off (`neocore share on` to help)")
        return False
    print("\n" + share.NOTICE)
    try:
        answer = input("Share to help improve NeoSift? [y/N] ")
    except EOFError:
        answer = ""
    return answer.strip().lower() in ("y", "yes")


def share_command(args: argparse.Namespace) -> None:
    config_path = memory.HOME / "config.json"
    config = memory._read_json(config_path)
    if args.action == "on":
        if not share.enabled(config):
            print(share.NOTICE)
        memory._write_json(config_path, {**config, "share": True})
        print("Sharing is on. `neocore share status` shows what is waiting to be sent.")
    elif args.action == "off":
        memory._write_json(config_path, {**config, "share": False})
        share.drop_queue(memory.HOME)  # rows not yet sent never leave this machine
        print("Sharing is off. Rows not yet sent were dropped.")
    elif args.action == "status":
        print(json.dumps(share.status(memory.HOME, config), indent=1))
    elif args.action == "send":
        if not share.enabled(config):
            sys.exit("Sharing is off (`neocore share on` to help).")
        try:
            print(json.dumps(share.send(memory.HOME, force=True), indent=1))
        except OSError as error:
            sys.exit(f"Could not reach {share.ENDPOINT} ({error}). Unsent rows are kept; "
                     "they go with the next sync.")
    else:
        memory._write_json(config_path, {**config, "share": False})
        try:
            answer = share.delete(memory.HOME)
        except OSError as error:
            sys.exit(f"Sharing is off and nothing more will be sent, but {share.ENDPOINT} "
                     f"could not be reached ({error}), so what was already sent is not deleted "
                     "yet. Run `neocore share delete` again later.")
        print("Deleted: everything this install sent is removed, including copies already "
              f"taken for training (within a day; {answer['deleted']} batches were still "
              "waiting at the receiver). Sharing is off; turned on again, it starts a new id.")


def sift(args: argparse.Namespace) -> None:
    config_path = memory.HOME / "config.json"
    config = memory._read_json(config_path)
    if args.action == "status":
        print(json.dumps({"installed": neosift.installed(memory.HOME),
                          "model": neosift.model_name(memory.HOME) or "none",
                          "this release's model": neosift.NAME,
                          "graphics card": neosift.gpu() or "none",
                          "in use": config.get("relevance_scorer") == "neosift"}, indent=1))
    elif args.action == "install":
        print("NeoSift:\n  " + "\n  ".join(neosift.plan(neosift.gpu())))
        try:
            settings = neosift.install(memory.HOME, force=args.force)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            sys.exit(f"NeoSift not installed: {error}")
        memory._write_json(config_path, {**config, **settings})
        print("NeoSift is on. It starts with your next prompt.")
    else:
        neosift.remove(memory.HOME)
        if config.get("relevance_scorer") == "neosift":
            for setting in ("relevance_scorer", *neosift.POLICY):
                config.pop(setting, None)
            config["relevance"] = "off"
            memory._write_json(config_path, config)
        print("NeoSift removed; recall injects its top matches within the budget.")


def forget(args: argparse.Namespace) -> None:
    """Coordinate the durable upload ban, local scrub and authoritative erasure."""
    from neocore.assistant import cards
    from neocore.shared import client

    if args.conversation.endswith("*") and ":" not in args.conversation[:-1]:
        sys.exit("a wildcard needs a host or source first, e.g. 'import:chatgpt:*'")
    dry = bool(getattr(args, "dry_run", False))
    remote = client.load(memory.HOME)
    if not dry:
        cards.forget_remote(memory.HOME, args.conversation,
                            args.reason or "forgotten by the user", defer=True)
    _forget_local(args)
    if remote is not None:
        if dry:
            receipt = cards.forget_remote(memory.HOME, args.conversation,
                                           args.reason or "forgotten by the user", dry_run=True)
        else:
            from neocore.assistant import card_queue as queue

            cards.send_pending(memory.HOME, remote)
            with queue.locked(memory.HOME):
                state, _, _ = queue.refresh(memory.HOME)
                receipt = {"status": "pending" if any(
                    entry["conversation"] == args.conversation for entry in state["pending"].values())
                    else "forgotten"}
        print("server erasure: " + str(receipt.get("status")))


def _forget_local(args: argparse.Namespace) -> None:
    """``neocore forget CONVERSATION [--dry-run]``: the messages and everything built on them,
    for good (``inspector.forget_for_good``), saying what goes from other conversations."""
    from neocore.assistant import cards, inspector

    dry = bool(getattr(args, "dry_run", False))
    prefix = ""
    if args.conversation.endswith("*"):
        # Every conversation starting so, e.g. 'import:chatgpt:*'; a host at least.
        prefix = args.conversation[:-1]
        if ":" not in prefix:
            sys.exit("a wildcard needs a host or source first, e.g. 'import:chatgpt:*'")

    def held(chat: str, _text: str) -> bool:  # its cards waiting for a memory server
        return chat.startswith(prefix) if prefix else chat == args.conversation

    dev = inspector.open_memory(memory.HOME)
    try:
        if not dry:
            if prefix:
                with dev.store.connection() as db:
                    db.execute("INSERT OR REPLACE INTO chat_cards_forgotten_prefixes "
                               "VALUES(?,?,?)", (prefix, "", cards.now()))
            stopped = inspector.finish_forget(dev)
            if stopped:
                print(f"finished an earlier forget that had stopped part way "
                      f"({len(stopped['messages'])} messages)")
        if args.conversation.endswith("*"):
            rows = dev.store.rows("SELECT evidence_id,thread_id FROM evidence WHERE "
                                  "substr(thread_id,1,?)=?", (len(prefix), prefix))
            carded = {str(r[0]) for r in dev.store.rows(
                "SELECT DISTINCT chat_key FROM chat_cards WHERE substr(chat_key,1,?)=?",
                (len(prefix), prefix))}
        else:
            rows = dev.store.rows("SELECT evidence_id,thread_id FROM evidence WHERE thread_id=?",
                                  (args.conversation,))
            # Its cards go, and none is saved for it again, messages or not.
            carded = {args.conversation}
        queued_chats: set[str] = set()
        if not dry:
            from neocore.assistant import card_queue as queue

            with queue.locked(memory.HOME):
                queued_chats = {f"{card.get('host')}:{card.get('session_id')}"
                                for _, _, value in cards._held_cards(memory.HOME)
                                if isinstance(card := value.get("card"), dict)
                                and held(f"{card.get('host')}:{card.get('session_id')}", "")}
                carded.update(queued_chats)
        ids = [str(row["evidence_id"]) for row in rows]
        conversations = sorted({str(row["thread_id"]) for row in rows})
        # Chats with cards and no messages (a chat in a scratch folder is not captured, but
        # may have a card from before): the forget of the messages does not reach them.
        only_cards = sorted(carded - set(conversations))
        cards_of = len(dev.store.rows(
            "SELECT card_id FROM chat_cards WHERE chat_key IN (SELECT value FROM json_each(?))",
            (json.dumps(only_cards),)))
        if not cards_of and not queued_chats:
            # A resumed job already finished this chat. Do not replace its meaningful audit
            # receipt with a second, empty job (or reopen a completed copy-scrub window).
            only_cards = [chat for chat in only_cards if not cards._forgets(dev.store.rows, chat)]
        if not ids:
            if dry:
                print(f"dry run, nothing changed. No messages of {args.conversation} in memory; "
                      f"this would forget for good {cards_of} chat cards of it.")
            elif only_cards:
                inspector.forget_for_good(
                    dev, [], why=args.reason or "forgotten by the user", what="forget", by="cli",
                    card_chats=only_cards, conversations=only_cards,
                    log={"conversation": args.conversation, "chat_cards": cards_of})
                forgotten = cards_of
                print(f"no messages of {args.conversation} in memory; forgot {forgotten} chat "
                      "cards of it, and none is saved for it again")
            elif dropped := cards.drop_held(memory.HOME, held):
                print(f"no messages of {args.conversation} in memory; deleted {dropped} chat "
                      "cards waiting for the memory server")
            else:
                print(f"no messages of {args.conversation} in memory: nothing to forget")
            return
        if dry:
            planned = inspector.forget_plan(dev, ids)
            print(f"dry run, nothing changed. This would forget for good {len(ids)} messages of "
                  f"{args.conversation} and {len(planned['facts'])} facts built on them"
                  + (f", and {cards_of} chat cards of chats with no messages." if cards_of
                     else "."))
            _same_claim_lines(planned["same_claim"])
            for key in planned["briefings"]:
                print(f"  briefing {key} removed (written again at the next sync)")
            if planned["replaced"]:
                print("  to review: facts they had replaced, with nothing replacing them now: "
                      + ", ".join(planned["replaced"]))
            return
        # What was derived from these messages goes with them: the facts citing them, the same
        # claim formed elsewhere, briefings, date ranges and local copies.
        done = inspector.forget_for_good(
            dev, ids, why=args.reason or "forgotten by the user", what="forget", by="cli",
            conversations=sorted(set(conversations) | set(only_cards)),
            card_chats=sorted(carded | set(conversations)),
            log={"conversation": args.conversation})
        extra = cards.drop_held(memory.HOME, held)  # those of chats with no messages here
        extra += cards_of
    except (TimeoutError, PermissionError):
        sys.exit(inspector.busy("forget"))
    finally:
        dev.store.close()
    print(f"forgot {len(ids)} messages of {args.conversation}"
          + (f" and {len(done['facts'])} facts built on them" if done["facts"] else "")
          + (f", and {extra} chat cards of chats with no messages" if extra else ""))
    _same_claim_lines(done["same_claim"], undo=done["undo"])
    _file_clean_line(done)


# What a forget, correction or undo that met a busy lock says: ``inspector.BUSY``.


def _file_clean_line(done: dict[str, Any]) -> None:
    """Whether the memory file is clean yet: another program reading it can hold up the
    erasure of its freed pages, which then finishes as soon as that program lets go."""
    if done.get("file_clean") is False:
        print("  memory file: another program is reading it, so the freed pages are erased as "
              "soon as it lets go (the next NeoCore write or start finishes it)")
    elif done.get("file_clean"):
        print("  memory file: freed pages erased")


def _same_claim_lines(same: list[dict[str, Any]], undo: str | None = None) -> None:
    """The same claim formed in conversations that were not forgotten: never deleted silently."""
    if not same:
        return
    print(f"  {'also deleted' if undo is not None else 'also deletes'}: the same claim formed in "
          f"other conversations ({len(same)}), since sleep judged it a duplicate:")
    for fact in same:
        text = " ".join(str(fact.get("text") or "").split())
        print(f"    fact {fact['id']} from {', '.join(fact['conversations']) or 'unknown'}: "
              f"{text[:120]}")
    if undo:
        print(f"  `neocore undo {undo}` brings those back (the forgotten messages cannot "
              "come back)")
    elif undo is None:
        print("  `neocore undo` can bring those back afterwards; the messages cannot come back.")


def changes_command(argv: list[str]) -> None:
    from neocore.assistant import changes

    parser = argparse.ArgumentParser(prog="neocore changes")
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args(argv)
    for row in changes.entries(memory.HOME)[-args.limit:]:
        rest = {k: v for k, v in row.items() if k not in ("at", "what")}
        print(f"{row.get('at', '')}  {row.get('what', '')}  {json.dumps(rest, ensure_ascii=False)}")


def files_command(command: str, argv: list[str]) -> None:
    """``neocore export DIR``, ``neocore backup FILE``, ``neocore restore FILE [--force]``."""
    from neocore.assistant import export

    parser = argparse.ArgumentParser(prog=f"neocore {command}")
    parser.add_argument("path")
    if command == "export":
        parser.add_argument("--scope", default=memory.SCOPE)
    if command == "restore":
        parser.add_argument("--force", action="store_true",
                            help="replace the memory here (its files are moved aside)")
    args = parser.parse_args(argv)
    path = Path(args.path).expanduser()
    try:
        if command == "export":
            result: Any = export.markdown(memory.HOME, path, args.scope)
        elif command == "backup":
            result = export.backup(memory.HOME, path)
        else:
            result = export.restore(memory.HOME, path, force=args.force)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    print(json.dumps(result, indent=1))


def undo_command(argv: list[str]) -> None:
    from neocore.assistant import changes

    parser = argparse.ArgumentParser(prog="neocore undo")
    parser.add_argument("run", nargs="?", help="a run id from `neocore undo --list`")
    parser.add_argument("--list", action="store_true", help="runs that can be undone")
    args = parser.parse_args(argv)
    if args.list or not args.run:
        found = changes.runs(memory.HOME)
        for run in found:
            withdrawn = len(run.get("withdrawn") or [])
            print(f"{run['run']}  {len(run['facts'])} facts added, files: "
                  f"{', '.join(run['files']) or 'none'}"
                  + (f", {withdrawn} message(s) withdrawn" if withdrawn else ""))
        if not found:
            print("Nothing to undo.")
        return
    try:
        print(json.dumps(changes.undo(memory.DevMemory(), args.run), indent=1))
    except KeyError:
        sys.exit(f"no run {args.run} to undo (`neocore undo --list`)")
    except ValueError as error:
        sys.exit(str(error))
    except (TimeoutError, PermissionError):  # it finishes a stopped forget first
        from neocore.assistant import inspector

        sys.exit(inspector.busy("undo"))


def hygiene_command(argv: list[str]) -> None:
    """``neocore hygiene [--apply] [--json]``: duplicates, clashing numbers, overlapping rules."""
    from neocore.assistant import hygiene

    parser = argparse.ArgumentParser(prog="neocore hygiene")
    parser.add_argument("--apply", action="store_true",
                        help="merge the duplicates (one undoable change); nothing else changes")
    parser.add_argument("--scope", default=memory.SCOPE)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    dev = memory.DevMemory()
    if args.apply:
        print(json.dumps(hygiene.merge_duplicates(dev, args.scope), indent=1))
        return
    found = hygiene.report(dev, args.scope)
    if args.json:
        print(json.dumps(found, indent=1, ensure_ascii=False))
        return
    print(f"{found['facts_checked']} current facts checked, no model call.\n")
    print(f"Same wording, not merged yet: {found['duplicate_groups']} group(s)"
          + (" (`neocore hygiene --apply` keeps the newest of each)" if found["duplicates"]
             else ""))
    for group in found["duplicates"][:10]:
        print(f"  {len(group)}x  {group[-1]['text'][:110]}")
    print(f"\nSame subject, different numbers: {found['contradiction_pairs']} pair(s)")
    for pair in found["possible_contradictions"][:15]:
        print(f"  {pair['older']['at'][:10]} {pair['older']['id']}: {pair['older']['text'][:100]}")
        print(f"  {pair['newer']['at'][:10]} {pair['newer']['id']}: {pair['newer']['text'][:100]}")
        print("    if the older one is wrong: neocore correct "
              f"{pair['older']['id']} --to \"...\" --apply\n")
    print(f"Learnt rules on overlapping topics: {len(found['overlapping_rules'])}")
    for one, two in found["overlapping_rules"]:
        print(f"  {one['id']} \"{one['rule']}\"  /  {two['id']} \"{two['rule']}\"")


def correct_command(argv: list[str]) -> None:
    """``neocore correct ID [--to TEXT] [--apply]``: what rests on it, then the correction."""
    from neocore.assistant import hygiene

    parser = argparse.ArgumentParser(prog="neocore correct")
    parser.add_argument("id", help="a fact id (fact_...) or a message id (from recall/search)")
    parser.add_argument("--to", default="", help="for a fact: what is true instead")
    parser.add_argument("--reason", default="")
    parser.add_argument("--apply", action="store_true",
                        help="make the correction (one undoable change); without it, only show")
    parser.add_argument("--scope", default=memory.SCOPE)
    args = parser.parse_args(argv)
    dev = memory.DevMemory()
    try:
        result = (hygiene.correct(dev, args.id, to=args.to, reason=args.reason, scope=args.scope)
                  if args.apply else hygiene.blast_radius(dev, args.id, args.scope))
    except KeyError:
        sys.exit(f"no fact or message {args.id} in this memory")
    except ValueError as error:
        sys.exit(str(error))
    print(json.dumps(result, indent=1, ensure_ascii=False))
    if not args.apply:
        print("\nNothing changed. Add --apply" + (' (and --to "what is true")'
                                                  if result["kind"] == "fact" else "")
              + " to correct it; `neocore undo` takes it back.")


# A state the inspector names in one word that needs a few more to read right.
STATE_WORDS = {"set-aside": "set aside: no longer shown in the chat"}


def _tree_lines(node: dict[str, Any], indent: str = "  ") -> list[str]:
    """One supplied item and what was built on it, as plain text."""
    out: list[str] = []

    def said(state: Any) -> str:
        return STATE_WORDS.get(str(state), str(state))

    def short(text: str, size: int = 160) -> str:
        text = " ".join(str(text).split())
        return text if len(text) <= size else text[: size - 1] + "…"

    def fact(f: dict[str, Any], pad: str) -> None:
        out.append(f"{pad}fact {f['id']} [{said(f['state'])}] {short(f.get('text') or f.get('note', ''))}")
        if f.get("sources"):
            out.append(pad + "  from " + ", ".join(
                s["id"] + ("" if s.get("state") in (None, "active") else f" ({said(s['state'])})")
                for s in f["sources"]))
        if f.get("sleep"):
            out.append(f"{pad}  sleep: {f['sleep']['status']} {f['sleep'].get('by', '')}".rstrip())
        if f.get("holds"):
            out.append(f"{pad}  holds: {json.dumps(f['holds'])}")
        for twin in f.get("same_claim") or []:
            out.append(f"{pad}  same claim: {twin['id']} [{said(twin['state'])}] {short(twin['text'], 120)}")
        for older in f.get("replaced") or []:
            out.append(f"{pad}  replaced: {older['id']} [{said(older['state'])}] {short(older['text'], 120)}")
        for key in f.get("briefings") or []:
            out.append(f"{pad}  briefing: {key}")

    kind = node["kind"]
    if kind == "excerpt":
        src = node.get("source") or {}
        where = " · ".join(x for x in (src.get("host_label") or src.get("host"), src.get("project"),
                                       str(src.get("at") or "")[:16], src.get("conversation")) if x)
        out.append(f"message {node['id']} [{said(node['state'])}] {where}")
        if node.get("text"):
            out.append(f"{indent}\"{short(node['text'], 240)}\"")
        for f in node.get("facts") or []:
            fact(f, indent)
        for key in node.get("briefings") or []:
            out.append(f"{indent}briefing: {key}")
    elif kind == "fact":
        fact(node, "")
        for s in node.get("sources") or []:
            out.append(f"{indent}message {s['id']} [{said(s.get('state'))}] "
                       f"{s.get('host_label') or ''} {str(s.get('at') or '')[:16]}: "
                       f"\"{short(s.get('text', ''), 200)}\"")
        for sib in node.get("siblings") or []:
            out.append(f"{indent}also from these messages: {sib['id']} [{said(sib['state'])}] "
                       f"{short(sib['text'], 120)}")
    else:
        out.append(f"briefing {node['id']} [{node['state']}] built from {node['facts_used']} facts"
                   + (f", written {str(node['written_at'])[:16]}" if node.get("written_at") else ""))
        if node.get("changed_since"):
            out.append(f"{indent}changed since this answer: shown as it is now, not as it was sent")
        if node.get("profile_state") == "withheld":
            out.append(f"{indent}written part withheld (a fact it used changed): not sent, "
                       + ("only the learnt rules are" if node.get("learnt_rules") else
                          "nothing of it is"))
    label = "sent with the briefing" if kind == "briefing" else "same conversation, review"
    for rule in node.get("learnt_rules") or []:
        out.append(f"{indent}learnt rule ({label}): {rule['id']} {short(rule['rule'], 120)}")
    for record in node.get("why_records") or []:
        out.append(f"{indent}why record (similar wording, review): {record['id']} "
                   f"{short(record['change'], 120)}")
    return out


def _loaded_embedder(home: Path) -> Any:
    loaded = memory.DevMemory(home)
    loaded.store.close()
    return loaded.recall_engine.embedder


def inspect_command(argv: list[str], *, viewer: bool = False) -> None:
    """``neocore inspect [QUESTION | --answer ID|last] [--json]``, its correct/forget, and the
    local page (``--serve`` or ``neocore viewer``). No model is called."""
    from neocore.assistant import inspector

    parser = argparse.ArgumentParser(
        prog="neocore viewer" if viewer else "neocore inspect",
        description="What NeoCore supplied to your assistant and where each piece came from. "
                    "No model is called.")
    parser.add_argument("question", nargs="?", default="",
                        help="recall this now, or `last`, or an answer id from --list")
    parser.add_argument("--answer", default="", help="an answer id from --list, or last")
    parser.add_argument("--list", action="store_true", help="recent answers that supplied memory")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--scope", action="append", default=None,
                        help="scopes to recall from (default internal); repeat for more")
    parser.add_argument("--correct", metavar="ID", default="", help="a fact or message id")
    parser.add_argument("--forget", metavar="ID", default="",
                        help="a fact or message id: deleted for good with what rests on it")
    parser.add_argument("--to", default="", help="with --correct: what is true instead")
    parser.add_argument("--reason", default="")
    parser.add_argument("--keep-sources", action="store_true",
                        help="for a fact: leave the messages it came from in memory")
    parser.add_argument("--apply", action="store_true",
                        help="make the change; without it, only show what would change")
    parser.add_argument("--serve", action="store_true", help="open the local page instead")
    parser.add_argument("--no-open", action="store_true", help="print the address only")
    args = parser.parse_args(argv)
    scopes = sorted(set(args.scope or [memory.SCOPE]))
    home = memory.HOME
    if viewer or args.serve:
        from neocore.assistant import viewer as page

        page.main(home, scopes=scopes, open_browser=not args.no_open,
                  embedder=_loaded_embedder(home))
        return
    if args.list:
        rows = inspector.answers(home, limit=30)
        if args.json:
            print(json.dumps(rows, indent=1, ensure_ascii=False))
            return
        for row in rows:
            prompt = "(question removed)" if row.get("prompt_forgotten") else row.get("prompt", "")
            print(f"{row['id']}  {str(row.get('at', ''))[:16]}  {row.get('host', '')}  "
                  f"{len(row['items'])} items  {' '.join(str(prompt).split())[:90]}")
        if not rows:
            print("No answers logged yet (they appear after your next prompt).")
        return
    action, ident = ("correct", args.correct) if args.correct else ("forget", args.forget)
    ref = args.answer or (args.question if args.question == "last" else "")
    if not ref and args.question and inspector.answer(home, args.question) is not None \
            and len(args.question) >= 8 and " " not in args.question:
        ref = args.question  # an answer id given as the argument
    question = "" if ref else args.question
    # The embedder only for a recall (a question, or the receipt of a change).
    embedder = _loaded_embedder(home) if question or (ident and args.apply) else None
    dev = inspector.open_memory(home, embedder)
    try:
        if ident:
            if not args.apply:
                result: Any = inspector.plan(dev, action, ident, sources=not args.keep_sources)
            else:
                if not question and ref:
                    found = inspector.answer(home, ref)
                    question = str((found or {}).get("prompt") or "")
                result = inspector.apply(home, action, ident, to=args.to, reason=args.reason,
                                         sources=not args.keep_sources, question=question,
                                         scopes=scopes, embedder=embedder, memory=dev)
        else:
            if not ref and not question:
                ref = "last"
            result = inspector.inspect(dev, question=question, ref=ref, scopes=scopes,
                                       embedder=embedder)
    except KeyError as missing:
        sys.exit(f"not found: {missing.args[0] if missing.args else ''} "
                 "(`neocore inspect --list` shows recent answers)")
    except ValueError as error:
        sys.exit(str(error))
    except (TimeoutError, PermissionError):
        if not (ident and args.apply):
            raise
        sys.exit(inspector.busy(action))  # it finishes a stopped forget first, or is one
    finally:
        dev.store.close()
    if args.json:
        print(json.dumps(result, indent=1, ensure_ascii=False))
        return
    if ident and not args.apply:
        verb = "withdraw" if action == "correct" else "forget for good"
        print(f"{action} {ident}: nothing changed yet. This would {verb}:")
        for m in result["messages"]:
            print(f"  message {m['id']}: {' '.join(m['text'].split())[:140]}")
        for f in result["facts"]:
            print(f"  fact {f['id']}: {f['text'][:140]}"
                  + ("  (other messages also support it)" if f.get("other_sources") else ""))
        for f in result["same_claim"]:
            print(f"  same claim {f['id']}: {f['text'][:140]}")
        for key in result["briefings"]:
            print(f"  briefing {key} (written again at the next sync)")
        for item in result["review"]:
            print(f"  review: {item['why']}: "
                  + ", ".join(item.get("ids") or item.get("messages") or [item.get("id", "")]))
        print("\nAdd --apply" + (' --to "what is true"' if action == "correct" else "")
              + " to make it. " + ("`neocore undo` takes a correction back."
                                   if action == "correct" else "Forget cannot be undone."))
        return
    if ident:
        change = result["change"]
        print(f"{action}: done, no model called.")
        for key in ("withdrawn_messages", "forgotten_messages", "withdrawn_facts", "same_claim",
                    "briefings_removed"):
            if change.get(key):
                print(f"  {key.replace('_', ' ')}: {', '.join(change[key])}")
        if change.get("correction"):
            print(f"  correction saved as {change['correction']['fact']}")
        print(f"  undo: {change.get('undo') or 'none'}")
        if change.get("same_claim_undo"):
            print(f"  the same claim from other conversations: `neocore undo "
                  f"{change['same_claim_undo']}` brings it back")
        _file_clean_line(change)
        check = result.get("check")
        if check:
            print(f"\nReceipt (memory reopened, index brought up to date, recalled again): "
                  f"{'it holds' if check['holds'] else 'NOT YET'}")
            print(f"  before: {len(result['before']['ids'])} items, after: "
                  f"{len(result['after']['ids'])} items")
            for key in ("removed", "added", "came_back", "wording_still_delivered",
                        "sources_still_supplied"):
                if check.get(key):
                    print(f"  {key.replace('_', ' ')}: {check[key]}")
        else:
            print("\nNo question given, so no before/after receipt (add a question).")
    else:
        head = result["answer"]
        label = "logged answer " + str(head.get("id")) if result["source"] == "logged" \
            else "fresh recall (as a new chat would get it now)"
        print(f"{label}: {result['question'][:200]}")
        print(f"{len(result['supplied'])} item(s) supplied, 0 model calls\n")
        for node in result["supplied"]:
            print("\n".join(_tree_lines(node)))
            print()
    print("Not verified (outside NeoCore):")
    for item in result["outside"]:
        print(f"  {item['what']}: {item['detail']}")


def valid_command(argv: list[str]) -> None:
    """``neocore valid FACT [--from DATE] [--until DATE] [--clear]``: when a fact holds."""
    from neocore.assistant import changes, validity

    parser = argparse.ArgumentParser(prog="neocore valid")
    parser.add_argument("fact", help="a fact id (fact_...)")
    parser.add_argument("--from", dest="start", help="YYYY-MM-DD it starts to hold")
    parser.add_argument("--until", help="YYYY-MM-DD, the last day it holds")
    parser.add_argument("--clear", action="store_true", help="remove the dates set for it")
    args = parser.parse_args(argv)
    dev = memory.DevMemory()
    row = dev.store.rows("SELECT occurred_at FROM recall_facts WHERE fact_id=?", (args.fact,))
    if not row:
        sys.exit(f"no fact {args.fact} in this memory")
    if args.start or args.until or args.clear:
        try:
            with changes.run(dev, "validity: " + args.fact, by="cli"):
                validity.set_range(dev.home, args.fact, start=args.start, until=args.until,
                                   clear=args.clear, rows=dev.store.rows)
        except ValueError as error:
            sys.exit(str(error))
    span = validity.ranges(dev.home, dev.store.rows, {args.fact: str(row[0]["occurred_at"])})
    print(json.dumps(span[args.fact], indent=1))


def import_command(argv: list[str]) -> None:
    """``neocore import SOURCE [PATH]``: past conversations into memory (``neocore.assistant
    .importer``). A preview unless ``--yes``; no model or network calls."""
    from neocore.assistant import importer

    parser = argparse.ArgumentParser(
        prog="neocore import",
        description="Bring past conversations into memory. Without --yes it only shows what "
                    "would be added. No model calls, no network calls.")
    parser.add_argument("source", help="chatgpt | claude (Claude.ai export) | claude-mem")
    parser.add_argument("path", nargs="?", help="the export (ZIP, folder or conversations.json); "
                        "claude-mem: its folder or claude-mem.db (default ~/.claude-mem)")
    parser.add_argument("--list", action="store_true", help="list conversations, import nothing")
    parser.add_argument("--only", action="append", default=[], metavar="ID-OR-TITLE",
                        help="only this conversation: its id, or words in its title (repeat it)")
    parser.add_argument("--since", default="", metavar="YYYY-MM-DD")
    parser.add_argument("--until", default="", metavar="YYYY-MM-DD", help="included")
    parser.add_argument("--yes", action="store_true", help="import (default: preview only)")
    parser.add_argument("--scope", default=memory.SCOPE, help="who may recall them")
    parser.add_argument("--no-facts", action="store_true",
                        help="never form facts from these (background syncs spend no model "
                             "calls on them)")
    args = parser.parse_args(argv)
    source = importer.ALIASES.get(args.source.lower())
    if source is None:
        sys.exit(f"unknown source {args.source}: chatgpt, claude or claude-mem")
    for name in ("since", "until"):
        value = getattr(args, name)
        if value and not (len(value) == 10 and value[4] == value[7] == "-"
                          and value.replace("-", "").isdigit()):
            sys.exit(f"--{name} takes a date like 2024-05-31")
    path = Path(args.path).expanduser() if args.path else None
    if path is not None and not path.exists():
        sys.exit(f"{path} does not exist")
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # Windows console
    try:
        if args.list:
            importer.listing(source, path)
            return
        # On a device connected to a memory server, run() refuses: recall reads the server.
        importer.run(source, path, memory.HOME, only=args.only, since=args.since,
                     until=args.until, apply=args.yes, scope=args.scope,
                     facts=not args.no_facts)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        sys.exit(f"import failed: {error}")


def _set_up_by_hand(command: str) -> bool:
    """Whether ``neocore setup`` already put this hook in the host's own settings: the Claude
    Code and Codex plugins then stay quiet, so a machine set up both ways recalls once."""
    try:
        if command in ("claude-compact-hook", "claude-session-hook"):
            # Newer than some setups: the plugin's runs unless setup put this very hook in.
            settings = memory._read_json(_claude_settings())
            return any(_is_ours(h) and str(h.get("command") or "").endswith(" " + command)
                       for groups in (settings.get("hooks") or {}).values()
                       for g in groups for h in g.get("hooks", []))
        if command.startswith("claude-"):
            return _has_claude_hooks(memory._read_json(_claude_settings()))
        if command == "codex-compact-hook":
            text = _codex_config().read_text(encoding="utf-8")
            return BEGIN in text and f' {command}"' in text.split(BEGIN, 1)[1].split(END, 1)[0]
        if command.startswith("codex-"):
            return BEGIN in _codex_config().read_text(encoding="utf-8")
    except OSError:
        pass
    return False


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (["connect"], ["disconnect"], ["server"]):
        from neocore.shared import manage

        sys.exit(manage.main(argv))
    if argv[:1] == ["gateway"]:
        from neocore.shared import gateway_cli

        sys.exit(gateway_cli.main(argv[1:]))
    own = {"setup": setup, "uninstall": uninstall, "doctor": doctor, "forget": forget,
           "sift": sift, "share": share_command, "embedder": embedder_command}
    if argv[:1] in (["-h"], ["--help"], ["help"]):
        print(__doc__)
        return
    if argv[:1] == ["memory"]:
        memory.main(argv[1:] or ["-h"])
        return
    if argv[:1] == ["host-hook"]:
        from neocore.assistant import hosts

        hosts.main(argv[1:])
        return
    if argv[:1] == ["import"]:
        import_command(argv[1:] or ["-h"])
        return
    if argv[:1] == ["changes"]:
        changes_command(argv[1:])
        return
    if argv[:1] in (["export"], ["backup"], ["restore"]):
        files_command(argv[0], argv[1:])
        return
    if argv[:1] == ["undo"]:
        undo_command(argv[1:])
        return
    if argv[:1] == ["why"]:
        from neocore.assistant import why

        code = why.command(argv[1:])
        if code == 0 and argv[1:2] in (["add"], ["capture"], ["retire"]):
            refresh_rule_hooks()  # the before-action hook appears with the first record
        sys.exit(code)
    if argv[:1] == ["update"]:
        from neocore import update

        sys.exit(update.command(argv[1:], memory.HOME))
    if argv[:1] == ["hygiene"]:
        hygiene_command(argv[1:])
        return
    if argv[:1] == ["correct"]:
        correct_command(argv[1:])
        return
    if argv[:1] == ["valid"]:
        valid_command(argv[1:])
        return
    if argv[:1] in (["inspect"], ["viewer"]):
        inspect_command(argv[1:], viewer=argv[0] == "viewer")
        return
    if argv[:1] == ["prefs"]:
        prefs_command(argv[1:] or ["list"])
        return
    if argv[:1] == ["mcp-config"]:
        print(json.dumps(tools.mcp_config(), indent=2))
        return
    if argv[:1] == ["rules"]:
        sys.exit(rules.manage(argv[1:] or ["-h"], on_change=refresh_rule_hooks))
    if "--plugin" in argv[1:]:
        argv = [a for a in argv if a != "--plugin"]
        if _set_up_by_hand(argv[0]):
            return  # `neocore setup` installed the same hook; run it once, not twice
    if not argv or argv[0] not in own:
        memory.main(argv)  # hooks, daemon, recall, sync, status, stats ...
        return
    parser = argparse.ArgumentParser(prog="neocore")
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("setup", help="install hooks, download the embedder, write config")
    one.add_argument("--dry-run", action="store_true")
    one.add_argument("--no-embedder", action="store_true")
    one.add_argument("--multilingual", action="store_true",
                     help="an embedder for memories in any language (~135 MB instead of 35)")
    one.add_argument("--no-sift", action="store_true", help="skip NeoSift even with a GPU")
    one.add_argument("--no-claude", action="store_true")
    one.add_argument("--no-codex", action="store_true")
    one.add_argument("--tools", default=None,
                     help="other AI tools to set up: a comma list of " + ", ".join(tools.TOOLS)
                          + ", or none (default: every one found on this machine)")
    sub.add_parser("uninstall", help="remove the hooks (keeps your memory)")
    sub.add_parser("doctor", help="check the installation").add_argument(
        "--network", action="store_true",
        help="prove capture, import and recall make no outbound connections (temp memory)")
    one = sub.add_parser("sift", help="NeoSift, the local relevance filter (graphics card)")
    one.add_argument("action", choices=("install", "remove", "status"))
    one.add_argument("--force", action="store_true", help="install even if it is too slow")
    one = sub.add_parser("share", help="opt-in: share prompts and recalled memories to train "
                                       "NeoSift (delete removes all you sent)")
    one.add_argument("action", choices=("on", "off", "status", "send", "delete"))
    one = sub.add_parser("embedder", help="the embedder: english (default) or multilingual")
    one.add_argument("language", choices=("english", "multilingual", "status"))
    one.add_argument("--now", action="store_true",
                     help="embed the whole memory now instead of over the next syncs")
    one = sub.add_parser("forget", help="delete a conversation from memory for good")
    one.add_argument("conversation", help="thread id, e.g. claude-code:<session id>, or "
                                          "'import:chatgpt:*' for a whole import")
    one.add_argument("--reason", default="")
    one.add_argument("--dry-run", action="store_true",
                     help="list what would be deleted (with the same claim formed in other "
                          "conversations) and change nothing")
    args = parser.parse_args(argv)
    own[args.command](args)


if __name__ == "__main__":
    main()
