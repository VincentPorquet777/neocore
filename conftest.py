"""Tests never reach a real model: on a machine with the Codex or Claude Code CLI installed,
``neocore.llm`` would otherwise pick it up and every ``maintain()`` in a test would spend the
user's allowance on facts, sleep, lessons and briefings. A test that wants a model passes one
(``_ask`` stand-ins) or names a backend in its config explicitly.

Two guards. ``NEOCORE_NO_MODEL`` is set for the whole session, before any test runs: the model
code itself refuses on it (no backend found on its own, every ``ask`` and hosted scorer raises,
no detached sync starts), and processes the tests start inherit it. ``monkeypatch.undo()`` in a
test cannot take it away. A test that checks a real ``ask`` builds its command with
``subprocess.run`` stubbed and clears the flag for itself only (``monkeypatch.delenv``). The
fixture below adds the stand-ins on top.

Tests never update NeoCore either: ``NEOCORE_NO_UPDATE`` turns the daily PyPI check off for the
session, and no background ``neocore update apply`` is ever started. ``test_update`` clears the
flag for itself and stubs the network, the installer and the clock."""

from __future__ import annotations

import os
from typing import Any

import pytest

from neocore import llm, update
from neocore.assistant import memory as dev_memory

os.environ[llm.NO_MODEL] = "1"
os.environ["NEOCORE_NO_UPDATE"] = "1"


@pytest.fixture(autouse=True)
def _no_real_model(monkeypatch: pytest.MonkeyPatch) -> None:
    # A detached `neocore sync` or `serve` is a new process this guard does not reach: it would
    # find the CLI and spend real calls after the test is over. Tests that check the spawn
    # replace this with their own stand-in.
    monkeypatch.setattr(dev_memory, "_detached", lambda *args: None)
    monkeypatch.setattr(update, "spawn_apply", lambda: None)
    monkeypatch.setattr(llm, "backend",
                        lambda config: str((config or {}).get("llm") or "none"))
    real_asker = llm.asker

    def asker(config: dict[str, Any]) -> Any:
        return real_asker(config) if (config or {}).get("llm") else None

    monkeypatch.setattr(llm, "asker", asker)
