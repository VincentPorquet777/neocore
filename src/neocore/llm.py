"""The model behind formation, sleep and lessons: ``ask(prompt, schema) -> dict``.

Recall itself never calls a model. The background passes that turn conversations into facts,
retire stale ones and write lessons use one of:

- ``hermes`` (default when installed): the Hermes CLI, on the model and provider you set up in
  Hermes, with no tools, no rules or memory, and no session in your lists.
- ``codex``  (next when installed): the Codex CLI on your own ChatGPT sign-in, no API key.
- ``claude``: the Claude Code CLI on your own sign-in.
- ``openai``: any OpenAI-compatible endpoint (OpenAI, OpenRouter, a local server), with
  ``llm_base_url`` and the key in the environment variable named by ``llm_key_env``.

Every call runs without your hooks or session files, so memory never records its own work.

``NEOCORE_NO_MODEL=1`` turns every model off for this process and the ones it starts: no backend
is found on its own, and each ``ask`` here (and the hosted relevance and outcome checks) refuses
before it reaches a model. The test suite sets it for the whole session.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable

Ask = Callable[[str, dict[str, Any]], dict[str, Any]]

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
# What a program NeoCore starts may see of this process's environment: where things live, the
# locale, temp folders, proxies and certificates. Never API keys or tokens: a host such as Hermes
# loads every provider key into its environment, and ``claude -p`` with ANTHROPIC_API_KEY set
# bills that key instead of the user's subscription.
_PASS = frozenset({
    "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "OS",
    "NUMBER_OF_PROCESSORS", "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "USERNAME", "USER",
    "LOGNAME", "SHELL", "TERM", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "ALLUSERSPROFILE",
    "PUBLIC", "TEMP", "TMP", "TMPDIR", "LANG", "LANGUAGE", "TZ", "CODEX_HOME", "HERMES_HOME",
    "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_GIT_BASH_PATH", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
    "ALL_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
    "PYTHONIOENCODING", "PYTHONUTF8", "LD_LIBRARY_PATH", "HF_HOME", "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE", "TORCH_HOME", "PYTORCH_CUDA_ALLOC_CONF", "NVIDIA_VISIBLE_DEVICES",
})
_PASS_PREFIXES = ("LC_", "XDG_", "NEOCORE_", "CUDA_", "PROGRAMFILES", "COMMONPROGRAMFILES",
                  "PROCESSOR_")
_SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL|COOKIE|SESSION", re.IGNORECASE)


def child_env(*keep: str, **extra: str) -> dict[str, str]:
    """A minimal environment for a program NeoCore starts. ``keep`` names variables to pass as
    they are even when they hold a secret (the ``openai`` backend's own ``llm_key_env``);
    ``extra`` sets values."""
    env = {name: value for name, value in os.environ.items()
           if (name.upper() in _PASS or name.upper().startswith(_PASS_PREFIXES))
           and not _SECRET.search(name)}
    env.update({name: os.environ[name] for name in keep if name and name in os.environ})
    env.update(extra)
    return env


def key_envs(config: dict[str, Any]) -> list[str]:
    """The variables holding API keys this config itself uses: the ``openai`` backend's
    ``llm_key_env``, and OpenRouter's for the hosted relevance filter without a key file."""
    names = []
    if str(config.get("llm") or "") == "openai":
        names.append(str(config.get("llm_key_env") or "OPENAI_API_KEY"))
    if (str(config.get("relevance") or "off") != "off"
            and str(config.get("relevance_scorer") or "jev") == "jev"
            and not config.get("relevance_key_file")):
        names.append("OPENROUTER_API_KEY")
    return names


NO_MODEL = "NEOCORE_NO_MODEL"


def models_off() -> bool:
    """True when ``NEOCORE_NO_MODEL`` forbids every model call."""
    return os.environ.get(NO_MODEL, "") not in ("", "0")


def refuse_if_off() -> None:
    """Raise before a model (or a hosted scorer) is reached while ``NEOCORE_NO_MODEL`` is set."""
    if models_off():
        raise RuntimeError(f"{NO_MODEL} is set: no model calls")


def _quiet() -> dict[str, str]:
    return child_env(NEOCORE_DISABLED="1")  # our own hooks stay out of these calls


def find_codex() -> str | None:
    """The Codex CLI: on PATH, or the newest one the Codex desktop app keeps current."""
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    bundled = sorted((local / "OpenAI" / "Codex" / "bin").glob("*/codex.exe"),
                     key=lambda p: p.stat().st_mtime) if local.name else []
    return shutil.which("codex") or (str(bundled[-1]) if bundled else None)


def find_claude() -> str | None:
    return shutil.which("claude")


def find_hermes() -> str | None:
    return shutil.which("hermes")


def backend(config: dict[str, Any]) -> str:
    chosen = str(config.get("llm") or "")
    if chosen:
        return chosen
    if models_off():
        return "none"  # never pick up an installed CLI on our own
    if find_hermes():
        return "hermes"
    if find_codex():
        return "codex"
    if find_claude():
        return "claude"
    return "none"


def asker(config: dict[str, Any]) -> Ask | None:
    """``ask`` for the configured backend, or None when there is none (recall still works)."""
    chosen = backend(config)
    model = str(config.get("llm_model") or "")
    if chosen == "hermes":
        return hermes(str(config.get("hermes_path") or find_hermes() or "hermes"), model,
                      str(config.get("llm_effort") or "low"))
    if chosen == "codex":
        executable = str(config.get("codex_path") or find_codex() or "codex")
        return codex(executable, model, str(config.get("llm_effort") or "low"))
    if chosen == "claude":
        return claude(str(config.get("claude_path") or find_claude() or "claude"),
                      model or "haiku")
    if chosen == "openai":
        return openai_compatible(
            str(config.get("llm_base_url") or "https://api.openai.com/v1"),
            os.environ.get(str(config.get("llm_key_env") or "OPENAI_API_KEY"), ""),
            model or "gpt-4.1-mini")
    return None


def codex(executable: str, model: str = "", effort: str = "low") -> Ask:
    def ask(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        refuse_if_off()
        with tempfile.TemporaryDirectory(prefix="neocore-codex-") as temp:
            schema_file, answer = Path(temp) / "schema.json", Path(temp) / "answer.json"
            schema_file.write_text(json.dumps(schema), encoding="utf-8")
            # Ephemeral and without the user's config: no session file to ingest, and no
            # hooks, MCP servers or plugins (NeoCore's own would recurse).
            command = [executable, "exec", "-c", f'model_reasoning_effort="{effort}"',
                       "-c", "features.plugins=false", "--sandbox", "read-only",
                       "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
                       "--ignore-rules", "--output-schema", str(schema_file),
                       "--output-last-message", str(answer), "-"]
            if model:
                command[2:2] = ["--model", model]
            subprocess.run(  # noqa: S603
                command, input=prompt, cwd=temp, capture_output=True, text=True,
                encoding="utf-8", timeout=600, check=True, env=_quiet(), creationflags=_NO_WINDOW)
            return dict(json.loads(answer.read_text(encoding="utf-8")))

    return ask


def hermes(executable: str, model: str = "", effort: str = "low") -> Ask:
    def ask(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        refuse_if_off()
        with tempfile.TemporaryDirectory(prefix="neocore-hermes-") as temp:
            query = Path(temp) / "query.txt"
            query.write_text(f"{prompt}\n\nReply with JSON only, matching this JSON Schema:\n"
                             f"{json.dumps(schema)}", encoding="utf-8")
            # Hermes reads its own keys and model from its home, so the minimal environment is
            # enough. No tools (an unknown toolset name enables none), no SOUL.md, rules or memory
            # (NeoCore's own provider would recurse), one turn, and tagged as a tool session so it
            # stays out of the user's session lists.
            command = [executable, "chat", "--query-file", str(query), "--quiet",
                       "--ignore-rules", "--source", "tool", "--toolsets", "none",
                       "--max-turns", "1", "--reasoning", effort]
            if model:
                command += ["--model", model]
            completed = subprocess.run(  # noqa: S603
                command, cwd=temp, capture_output=True, text=True, encoding="utf-8",
                timeout=600, check=True, env=_quiet(), creationflags=_NO_WINDOW)
        return _json_in(completed.stdout)

    return ask


class NoJSON(ValueError):
    """No answer object: usually a CLI/service message, rather than malformed answer JSON."""


def _json_in(text: str) -> dict[str, Any]:
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise NoJSON("the model returned no JSON")
    return dict(json.loads(match.group(0)))


def claude(executable: str, model: str = "haiku") -> Ask:
    def ask(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        refuse_if_off()
        with tempfile.TemporaryDirectory(prefix="neocore-claude-") as temp:
            completed = subprocess.run(  # noqa: S603
                [executable, "-p", "--model", model, "--output-format", "text",
                 "--no-session-persistence"],
                input=f"{prompt}\n\nReply with JSON only, matching this JSON Schema:\n"
                      f"{json.dumps(schema)}",
                cwd=temp, capture_output=True, text=True, encoding="utf-8", timeout=600,
                check=True, env=_quiet(), creationflags=_NO_WINDOW)
        return _json_in(completed.stdout)

    return ask


def openai_compatible(base_url: str, key: str, model: str) -> Ask:
    def ask(prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        refuse_if_off()
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "answer", "schema": schema, "strict": True}}}
        request = urllib.request.Request(  # noqa: S310
            base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
            reply = json.loads(response.read())
        return _json_in(str(reply["choices"][0]["message"]["content"]))

    return ask
