"""Shared by the Hermes plugin tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def no_neosift_install(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test never installs NeoSift (its own Python environment and model, ~2-3 GB), even on a
    machine with a graphics card: the plugin installs it in the background when it finds one."""
    try:
        from neocore.assistant import neosift
    except ImportError:
        return
    monkeypatch.setattr(neosift, "gpu", lambda: "")
