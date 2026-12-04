"""``neocore setup`` merges into the user's own settings and can be undone."""

from pathlib import Path

import pytest

from neocore import cli
from neocore.assistant import cards


def test_claude_hooks_merge_and_uninstall_keep_the_users_own_hooks() -> None:
    mine = {"type": "command", "command": "prettier --write"}
    settings = {"theme": "dark", "hooks": {"Stop": [{"hooks": [mine]}]}}
    once = cli.claude_hooks(settings)
    twice = cli.claude_hooks(once)
    assert twice == once  # running setup again changes nothing
    assert once["theme"] == "dark"
    assert {"hooks": [mine]} in once["hooks"]["Stop"]
    prompt = once["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
    assert prompt.endswith("-m neocore claude-prompt-hook")
    assert cli.without_claude_hooks(once) == settings


def test_codex_block_is_replaced_not_duplicated_and_removable() -> None:
    config = 'model = "x"\n\n[mcp_servers.other]\ncommand = "y"\n'
    once = cli.without_codex_block(config).rstrip("\n") + "\n\n" + cli.codex_block()
    twice = cli.without_codex_block(once).rstrip("\n") + "\n\n" + cli.codex_block()
    assert once == twice and once.count(cli.BEGIN) == 1
    assert "[mcp_servers.neocore]" in once and "codex-prompt-hook" in once
    assert "trusted_hash" not in once  # Codex asks the user to trust the hooks
    assert cli.without_codex_block(once).strip() == config.strip()


def test_setup_adds_the_card_hooks_and_uninstall_takes_them_out() -> None:
    once = cli.claude_hooks({})
    assert once["hooks"]["PostCompact"][0]["hooks"][0]["command"].endswith("claude-compact-hook")
    assert once["hooks"]["SessionStart"][0]["hooks"][0]["command"].endswith("claude-session-hook")
    assert cli.without_claude_hooks(once) == {"hooks": {}}
    assert "codex-compact-hook" in cli.codex_block()


def test_the_card_recipe_goes_into_claude_md_once_and_comes_out_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / ".claude" / "CLAUDE.md"
    monkeypatch.setattr(cli, "_claude_md", lambda: path)
    path.parent.mkdir()
    mine = "# My rules\n\nBe brief.\n"
    path.write_text(mine, encoding="utf-8")
    assert cli.card_guidance(add=True) == "added"
    assert cli.card_guidance(add=True) == "unchanged"
    text = path.read_text(encoding="utf-8")
    assert text.startswith(mine.rstrip()) and text.count(cards.GUIDE_BEGIN) == 1
    assert "As of: <UTC date and time of the last turn>" in text
    assert cli.card_guidance(add=False) == "removed"
    assert path.read_text(encoding="utf-8") == mine
    own = "When compacting, write the NeoCore card my own way.\n"
    path.write_text(own, encoding="utf-8")
    assert cli.card_guidance(add=True) == "unchanged"  # the user's own recipe stays
    path.unlink()
    assert cli.card_guidance(add=True) == "added"  # a file setup made goes again
    assert cli.card_guidance(add=False) == "removed" and not path.exists()


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_the_card_recipe_keeps_the_files_own_line_endings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str,
) -> None:
    path = tmp_path / ".claude" / "CLAUDE.md"
    monkeypatch.setattr(cli, "_claude_md", lambda: path)
    path.parent.mkdir()
    mine = ending.join(["# My rules", "", "Be brief.", ""]).encode("utf-8")
    path.write_bytes(mine)
    assert cli.card_guidance(add=True) == "added"
    added = path.read_bytes()
    assert added.startswith(mine.rstrip()) and cards.GUIDE_BEGIN.encode() in added
    if ending == "\n":
        assert b"\r" not in added
    else:
        assert added.count(b"\r\n") == added.count(b"\n")
    assert cli.card_guidance(add=False) == "removed" and path.read_bytes() == mine
