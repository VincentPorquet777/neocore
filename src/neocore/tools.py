"""``neocore setup`` for AI tools beyond Claude Code and Codex.

What each tool gets depends on what its hooks allow (checked against each tool's docs, Nov 2026):

- Gemini CLI: the memory tools (MCP), recall with every prompt (``BeforeAgent`` hook) and every
  finished turn kept (``AfterAgent``), in ``~/.gemini/settings.json``.
- Cursor: the memory tools in ``~/.cursor/mcp.json`` and every finished turn kept
  (``beforeSubmitPrompt`` + ``afterAgentResponse`` in ``~/.cursor/hooks.json``). Cursor's prompt
  hook cannot add text to a prompt, so recall there is the agent calling ``neocore_search``.
- GitHub Copilot CLI: the memory tools in ``~/.copilot/mcp-config.json``.
- opencode: the memory tools in ``~/.config/opencode/opencode.json``.
- Cline (VS Code extension, Dec 2026): the memory tools in its data folder's
  ``settings/cline_mcp_settings.json``, recall with every prompt (``UserPromptSubmit``) and every
  finished turn kept (``TaskComplete``; ``TaskCancel`` ends the turn), as hook scripts in
  ``Documents/Cline/Hooks``: ``<Event>.ps1`` on Windows, an executable file elsewhere. Cline runs
  one file per event, so a hook file that is not NeoCore's is never replaced.
- Anything else that speaks MCP: ``neocore mcp-config`` prints the server entry to paste.

Every edit merges into the user's own file, keeps a ``.neocore-backup`` copy of it first, and
touches only NeoCore's own entries; ``neocore uninstall`` removes exactly those.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

NAME = "neocore"


def _python() -> str:
    return Path(sys.executable).as_posix()


def _hook(host: str, step: str, *, powershell: bool = False) -> str:
    """The hook command. ``powershell``: the host runs hooks in PowerShell on Windows (Gemini CLI
    does), where a quoted program path needs ``&`` in front."""
    run = "& " if powershell and os.name == "nt" else ""
    return f'{run}"{_python()}" -m neocore host-hook {host} {step}'


def _server() -> dict[str, Any]:
    return {"command": _python(), "args": ["-m", "neocore", "mcp"]}


def mcp_config() -> dict[str, Any]:
    """The MCP server entry, in the ``mcpServers`` shape most tools read."""
    return {"mcpServers": {NAME: _server()}}


def _ours(entry: Any) -> bool:
    return isinstance(entry, dict) and "neocore host-hook" in str(entry.get("command") or "")


# -- where each tool keeps its configuration ------------------------------------------------

def _gemini() -> Path:
    return Path.home() / ".gemini" / "settings.json"


def _cursor() -> Path:
    return Path.home() / ".cursor"


def _copilot() -> Path:
    return Path(os.environ.get("COPILOT_HOME") or Path.home() / ".copilot") / "mcp-config.json"


def _opencode() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "opencode" / "opencode.json"


def _cline_data() -> Path:
    """Cline's data folder: ``CLINE_DATA_DIR``, else ``CLINE_DIR``/data, else ~/.cline/data."""
    if os.environ.get("CLINE_DATA_DIR", "").strip():
        return Path(os.environ["CLINE_DATA_DIR"].strip())
    if os.environ.get("CLINE_DIR", "").strip():
        return Path(os.environ["CLINE_DIR"].strip()) / "data"
    return Path.home() / ".cline" / "data"


def _documents() -> Path:
    """The Documents folder, found the way Cline finds it: Windows' own Documents folder (it may
    have been moved, e.g. into OneDrive), the XDG one on Linux, else ~/Documents."""
    try:
        if os.name == "nt":
            import ctypes
            import uuid
            from ctypes import wintypes

            class Guid(ctypes.Structure):
                _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD),
                            ("d", ctypes.c_ubyte * 8)]

            known = uuid.UUID("FDD39AD0-238F-46AF-ADB4-6C85480369C7")  # FOLDERID_Documents
            guid = Guid(known.time_low, known.time_mid, known.time_hi_version,
                        (ctypes.c_ubyte * 8).from_buffer_copy(known.bytes[8:]))
            found = ctypes.c_wchar_p()
            shell32 = ctypes.windll.shell32  # type: ignore[attr-defined]
            if shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(found)) == 0:
                path = found.value
                ctypes.windll.ole32.CoTaskMemFree(found)  # type: ignore[attr-defined]
                if path:
                    return Path(path)
        elif sys.platform.startswith("linux") and shutil.which("xdg-user-dir"):
            path = subprocess.run(["xdg-user-dir", "DOCUMENTS"], capture_output=True, text=True,
                                  timeout=5).stdout.strip()
            if path:
                return Path(path)
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        pass
    return Path.home() / "Documents"


# -- each tool's entries, added to and taken from its own settings --------------------------

def _strip(groups: Any, *, grouped: bool) -> list[Any]:
    """An event's hook list without NeoCore's entries (and without groups left empty)."""
    kept: list[Any] = []
    for group in groups if isinstance(groups, list) else []:
        if grouped and isinstance(group, dict) and isinstance(group.get("hooks"), list):
            hooks = [h for h in group["hooks"] if not _ours(h)]
            if hooks:
                kept.append({**group, "hooks": hooks})
        elif not _ours(group):
            kept.append(group)
    return kept


def _with_hooks(groups: Any, entry: dict[str, Any], *, grouped: bool) -> list[Any]:
    """An event's hook list without earlier NeoCore entries, then ours."""
    return _strip(groups, grouped=grouped) + ([{"hooks": [entry]}] if grouped else [entry])


def _without_hooks(hooks: dict[str, Any], *, grouped: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for event, groups in hooks.items():
        kept = _strip(groups, grouped=grouped) if isinstance(groups, list) else groups
        if kept:
            out[event] = kept
    return out


def gemini_settings(settings: dict[str, Any]) -> dict[str, Any]:
    servers = {**(settings.get("mcpServers") or {}), NAME: {**_server(), "timeout": 30000}}
    hooks = dict(settings.get("hooks") or {})
    for event, step, label in (("BeforeAgent", "prompt", "neocore-recall"),
                               ("AfterAgent", "reply", "neocore-keep-turn")):
        entry = {"type": "command", "name": label, "command": _hook("gemini-cli", step, powershell=True),
                 "timeout": 10000}  # milliseconds
        hooks[event] = _with_hooks(hooks.get(event), entry, grouped=True)
    return {**settings, "mcpServers": servers, "hooks": hooks}


def without_gemini(settings: dict[str, Any]) -> dict[str, Any]:
    out = dict(settings)
    servers = {k: v for k, v in (settings.get("mcpServers") or {}).items() if k != NAME}
    hooks = _without_hooks(dict(settings.get("hooks") or {}), grouped=True)
    for key, value in (("mcpServers", servers), ("hooks", hooks)):
        if value:
            out[key] = value
        else:
            out.pop(key, None)
    return out


def cursor_hooks_set_up() -> bool:
    """Whether ``~/.cursor/hooks.json`` already runs NeoCore's Cursor hook (put there by
    ``neocore setup``, or by a development install that runs it from another module): the Grok
    Build (Cursor) plugin's own hooks then stay quiet, so a turn is kept once."""
    try:
        hooks = json.loads((_cursor() / "hooks.json").read_text(encoding="utf-8")).get("hooks")
    except (OSError, ValueError, AttributeError):
        return False
    return isinstance(hooks, dict) and any(
        _ours(entry) or (isinstance(entry, dict)
                         and " host-hook cursor " in f" {entry.get('command') or ''} ")
        for entries in hooks.values() if isinstance(entries, list) for entry in entries)


def cursor_mcp(config: dict[str, Any]) -> dict[str, Any]:
    servers = {**(config.get("mcpServers") or {}), NAME: {"type": "stdio", **_server()}}
    return {**config, "mcpServers": servers}


def cursor_hooks(config: dict[str, Any]) -> dict[str, Any]:
    hooks = dict(config.get("hooks") or {})
    for event, step in (("beforeSubmitPrompt", "prompt"), ("afterAgentResponse", "reply")):
        entry = {"command": _hook("cursor", step), "timeout": 10}  # seconds
        hooks[event] = _with_hooks(hooks.get(event), entry, grouped=False)
    return {"version": 1, **config, "hooks": hooks}


def without_cursor_hooks(config: dict[str, Any]) -> dict[str, Any]:
    return {**config, "hooks": _without_hooks(dict(config.get("hooks") or {}), grouped=False)}


def copilot_mcp(config: dict[str, Any]) -> dict[str, Any]:
    entry = {"type": "local", **_server(), "tools": ["*"]}
    return {**config, "mcpServers": {**(config.get("mcpServers") or {}), NAME: entry}}


def opencode_config(config: dict[str, Any]) -> dict[str, Any]:
    """opencode: the legacy top-level ``mcp.<name>`` unless the file already uses the newer
    ``mcp.servers`` object (both are read by current releases)."""
    mcp = dict(config.get("mcp") or {})
    entry = {"type": "local", "command": [_python(), "-m", "neocore", "mcp"]}
    if isinstance(mcp.get("servers"), dict):
        mcp["servers"] = {**mcp["servers"], NAME: {**entry, "disabled": False}}
    else:
        mcp[NAME] = {**entry, "enabled": True}
    return {**config, "mcp": mcp}


def without_server(config: dict[str, Any], *path: str) -> dict[str, Any]:
    """``config`` without NeoCore's server at ``path`` (e.g. ``mcpServers``)."""
    out = dict(config)
    parent = out
    for key in path[:-1]:
        if not isinstance(parent.get(key), dict):
            return out
        parent[key] = dict(parent[key])
        parent = parent[key]
    if isinstance(parent.get(path[-1]), dict):
        parent[path[-1]] = {k: v for k, v in parent[path[-1]].items() if k != NAME}
    return out


def without_opencode(config: dict[str, Any]) -> dict[str, Any]:
    out = without_server(config, "mcp")
    if isinstance((out.get("mcp") or {}).get("servers"), dict):
        out = without_server(out, "mcp", "servers")
    return out


def cline_mcp(config: dict[str, Any]) -> dict[str, Any]:
    entry = {"type": "stdio", **_server(), "disabled": False}
    return {**config, "mcpServers": {**(config.get("mcpServers") or {}), NAME: entry}}


# Cline's hook events and the NeoCore step each runs. TaskCancel keeps nothing (there is no
# reply) but ends the turn, so a cancelled task does not hold an update back.
CLINE_HOOKS = {"UserPromptSubmit": "prompt", "TaskComplete": "reply", "TaskCancel": "reply"}
_NOTE = "# NeoCore memory hook, written by `neocore setup`; `neocore uninstall` removes it."


def _cline_script(step: str) -> str:
    """A hook file: PowerShell on Windows (``.ps1``, read there as the system code page unless
    it starts with a byte-order mark, so it is written with one), ``sh`` elsewhere. The hook's
    input reaches Python unchanged: the script never reads it."""
    if os.name == "nt":
        python = "'" + _python().replace("'", "''") + "'"
        return f"{_NOTE}\n& {python} -m neocore host-hook cline {step}\nexit 0\n"
    python = "'" + _python().replace("'", "'\\''") + "'"
    return f"#!/bin/sh\n{_NOTE}\n{python} -m neocore host-hook cline {step}\nexit 0\n"


def _scripts(tool: str) -> dict[Path, str]:
    """Whole files a tool's setup writes (hook scripts), with their text."""
    if tool != "cline":
        return {}
    folder = _documents() / "Cline" / "Hooks"
    suffix = ".ps1" if os.name == "nt" else ""
    return {folder / f"{event}{suffix}": _cline_script(step) for event, step in CLINE_HOOKS.items()}


def _our_script(path: Path) -> bool:
    try:
        return "neocore host-hook" in path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return False


# -- the tools setup knows -----------------------------------------------------------------

Edit = Callable[[dict[str, Any]], dict[str, Any]]


def _files(tool: str) -> list[tuple[Path, Edit, Edit]]:
    """(file, add, remove) for each file a tool's setup edits."""
    if tool == "gemini-cli":
        return [(_gemini(), gemini_settings, without_gemini)]
    if tool == "cursor":
        return [(_cursor() / "mcp.json", cursor_mcp, lambda c: without_server(c, "mcpServers")),
                (_cursor() / "hooks.json", cursor_hooks, without_cursor_hooks)]
    if tool == "copilot-cli":
        return [(_copilot(), copilot_mcp, lambda c: without_server(c, "mcpServers"))]
    if tool == "opencode":
        return [(_opencode(), opencode_config, without_opencode)]
    if tool == "cline":
        return [(_cline_data() / "settings" / "cline_mcp_settings.json", cline_mcp,
                 lambda c: without_server(c, "mcpServers"))]
    raise ValueError(tool)


TOOLS = ("gemini-cli", "cursor", "copilot-cli", "opencode", "cline")
WHAT = {"gemini-cli": "memory tools, recall with every prompt, turns kept",
        "cursor": "memory tools, turns kept (its prompt hook cannot add recall)",
        "copilot-cli": "memory tools", "opencode": "memory tools",
        "cline": "memory tools, recall with every prompt, turns kept (the VS Code extension; "
                 "the Cline CLI gets the memory tools)"}


def installed() -> list[str]:
    """The tools this machine has used (their settings folder exists)."""
    return [t for t in TOOLS
            if (_cline_data() if t == "cline" else _files(t)[0][0].parent).is_dir()]


def _read(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return {}
    data = json.loads(text)  # a file NeoCore cannot parse is left alone: ValueError
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")
    return data


def files(tool: str) -> list[Path]:
    return [path for path, _, _ in _files(tool)] + list(_scripts(tool))


def install(tool: str) -> list[Path]:
    """Add NeoCore to ``tool``'s settings; returns the files written. Raises ``ValueError``
    (nothing written) when one of them is not plain JSON, e.g. JSONC with comments, or a hook
    file there is someone else's."""
    if tool == "opencode" and not _opencode().exists()             and _opencode().with_suffix(".jsonc").exists():
        raise ValueError(f"{_opencode().with_suffix('.jsonc')} may hold comments NeoCore would "
                         "drop; add the server by hand (`neocore mcp-config`)")
    scripts = _scripts(tool)
    for path in scripts:
        if path.exists() and not _our_script(path):
            raise ValueError(f"{path} is a hook of your own, and Cline runs one file per event: "
                             f"NeoCore left it alone. To have both, add this line to it: "
                             f"{scripts[path].splitlines()[-2]}")
    plans = [(path, add(_read(path))) for path, add, _ in _files(tool)]
    for path, new in plans:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            shutil.copy2(path, path.with_name(path.name + ".neocore-backup"))
        path.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
    for path, text in scripts.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8-sig" if path.suffix == ".ps1" else "utf-8",
                        newline="\n")
        if os.name != "nt":
            path.chmod(0o755)
    return [path for path, _ in plans] + list(scripts)


def uninstall(tool: str) -> list[Path]:
    """Remove NeoCore's entries from ``tool``'s settings; returns the files changed."""
    changed = []
    for path, _, remove in _files(tool):
        try:
            current = _read(path)
        except (OSError, ValueError):
            continue
        new = remove(current)
        if path.exists() and new != current:
            path.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
            changed.append(path)
    for path in _scripts(tool):
        if path.exists() and _our_script(path):
            path.unlink()
            changed.append(path)
    return changed


def status(tool: str) -> bool:
    """NeoCore's MCP server is registered in ``tool``'s settings."""
    try:
        config = _read(_files(tool)[0][0])
    except (OSError, ValueError):
        return False
    servers = config.get("mcp" if tool == "opencode" else "mcpServers")
    if not isinstance(servers, dict):
        return False
    return NAME in servers or NAME in (servers.get("servers") or {})
