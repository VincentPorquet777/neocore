"""The Claude Code, Codex and Grok Build plugins: valid manifests, hooks that exist, and no
double hooks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from neocore import cli

ROOT = Path(__file__).resolve().parents[1]


def load(path: str) -> Any:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def commands(hooks: dict[str, Any]) -> list[str]:
    return [h["command"] for groups in hooks["hooks"].values() for g in groups for h in g["hooks"]]


def test_marketplaces_point_at_the_plugins() -> None:
    claude = load(".claude-plugin/marketplace.json")["plugins"][0]
    assert (ROOT / claude["source"] / ".claude-plugin" / "plugin.json").is_file()
    codex = load(".agents/plugins/marketplace.json")["plugins"][0]
    assert (ROOT / codex["source"]["path"] / ".codex-plugin" / "plugin.json").is_file()
    grok = load(".cursor-plugin/marketplace.json")
    entry = grok["plugins"][0]
    plugin = ROOT / entry["source"]
    assert grok["owner"]["name"] and entry["name"] == load(
        f"{entry['source']}/.cursor-plugin/plugin.json")["name"] == "neocore"
    assert (plugin / entry["logo"]).is_file() and (plugin / "README.md").is_file()
    assert load(f"{entry['source']}/mcp.json")["mcpServers"]["neocore"] == {
        "command": "neocore", "args": ["mcp"]}


def test_versions_match_the_package() -> None:
    import neocore

    for path in ("integrations/claude-code/.claude-plugin/plugin.json",
                 "integrations/codex/.codex-plugin/plugin.json",
                 "integrations/grok-build/.cursor-plugin/plugin.json"):
        assert load(path)["version"] == neocore.__version__


def test_the_hermes_plugin_installs_on_its_own() -> None:
    """Hermes copies only integrations/hermes into $HERMES_HOME/plugins/neocore and runs uv lock
    there, so the plugin must not point at the repository: neocore-memory comes from PyPI."""
    folder = ROOT / "integrations" / "hermes"
    project = (folder / "pyproject.toml").read_text(encoding="utf-8")
    code = [line for line in project.splitlines() if not line.lstrip().startswith("#")]
    assert not any("[tool.uv.sources]" in line or "../" in line for line in code)
    lock = (folder / "uv.lock").read_text(encoding="utf-8")
    assert "directory =" not in lock and "editable =" not in lock and "path =" not in lock
    assert 'name = "neocore-memory"' in lock
    manifest = (folder / "plugin.yaml").read_text(encoding="utf-8")
    assert f'version = "{_line(manifest, "version: ")}"' in project


def _line(text: str, start: str) -> str:
    return next(line[len(start):].strip() for line in text.splitlines() if line.startswith(start))


@pytest.mark.parametrize(("hooks", "host"), [
    ("integrations/claude-code/hooks/hooks.json", "claude"),
    ("integrations/codex/hooks.json", "codex"),
])
def test_hooks_run_neocore_with_the_plugin_flag(hooks: str, host: str) -> None:
    found = commands(load(hooks))
    cards = (["neocore claude-compact-hook --plugin", "neocore claude-session-hook --plugin"]
             if host == "claude" else ["neocore codex-compact-hook --plugin"])
    assert sorted(found) == sorted([f"neocore {host}-prompt-hook --plugin",
                                    f"neocore {host}-stop-hook --plugin", *cards])


def test_grok_build_hooks_run_the_cursor_host_hook_with_the_plugin_flag() -> None:
    hooks = load("integrations/grok-build/hooks/hooks.json")["hooks"]
    assert {event: [h["command"] for h in entries] for event, entries in hooks.items()} == {
        "beforeSubmitPrompt": ["neocore host-hook cursor prompt --plugin"],
        "afterAgentResponse": ["neocore host-hook cursor reply --plugin"]}


def test_plugin_hook_stays_quiet_when_setup_installed_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    settings, config = tmp_path / "settings.json", tmp_path / "config.toml"
    monkeypatch.setattr(cli, "_claude_settings", lambda: settings)
    monkeypatch.setattr(cli, "_codex_config", lambda: config)
    ran: list[list[str]] = []
    monkeypatch.setattr(cli.memory, "main", lambda argv: ran.append(argv))

    cli.main(["claude-prompt-hook", "--plugin"])  # nothing set up by hand: the plugin runs it
    cli.main(["codex-stop-hook", "--plugin"])
    assert ran == [["claude-prompt-hook"], ["codex-stop-hook"]]

    settings.write_text(json.dumps(cli.claude_hooks({})), encoding="utf-8")
    config.write_text(cli.codex_block(), encoding="utf-8")
    ran.clear()
    cli.main(["claude-prompt-hook", "--plugin"])
    cli.main(["codex-stop-hook", "--plugin"])
    assert ran == []  # setup's own hooks run instead, so memory recalls once
    cli.main(["claude-prompt-hook"])  # setup's hook itself is unaffected
    assert ran == [["claude-prompt-hook"]]


def test_card_hooks_from_the_plugin_run_beside_an_older_setup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A setup from before chat cards has no compaction or session hook: the plugin's run."""
    settings, config = tmp_path / "settings.json", tmp_path / "config.toml"
    monkeypatch.setattr(cli, "_claude_settings", lambda: settings)
    monkeypatch.setattr(cli, "_codex_config", lambda: config)
    ran: list[list[str]] = []
    monkeypatch.setattr(cli.memory, "main", lambda argv: ran.append(argv))
    older = cli.claude_hooks({})
    older["hooks"] = {k: v for k, v in older["hooks"].items()
                      if k in ("UserPromptSubmit", "Stop")}
    settings.write_text(json.dumps(older), encoding="utf-8")
    block = cli.codex_block()
    config.write_text(block[:block.index("[[hooks.PostCompact]]")] + cli.END + "\n",
                      encoding="utf-8")
    for command in ("claude-prompt-hook", "claude-compact-hook", "claude-session-hook",
                    "codex-stop-hook", "codex-compact-hook"):
        cli.main([command, "--plugin"])
    assert ran == [["claude-compact-hook"], ["claude-session-hook"], ["codex-compact-hook"]]

    settings.write_text(json.dumps(cli.claude_hooks({})), encoding="utf-8")
    config.write_text(cli.codex_block(), encoding="utf-8")
    ran.clear()
    for command in ("claude-compact-hook", "claude-session-hook", "codex-compact-hook"):
        cli.main([command, "--plugin"])
    assert ran == []  # setup's own card hooks run instead
