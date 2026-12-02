"""Access decisions that share one clock tick: the decision written last wins, every time."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from neocore import store as store_module
from neocore.assistant import inspector, render
from neocore.recall import GovernedRecall
from neocore.store import Store

TICK = "2026-12-02T10:00:00+00:00"


def test_decisions_in_one_clock_tick_follow_the_order_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every timestamp is the same: only the order written can tell the decisions apart.
    monkeypatch.setattr(store_module, "_now", lambda: TICK)
    store = Store(tmp_path / "recall.db")
    recall = GovernedRecall(store)
    memory = SimpleNamespace(store=store)
    message = store.capture("Orchid's number is ten.", role="user", thread_id="t", turn_id="a")
    assert message
    for step, state in [(store.revoke, "revoked"), (store.restore, "active")] * 2:
        step(message, reason=state)
        active = state == "active"
        current = {message} if active else set()
        assert store.state(message) == state
        assert recall._inactive_evidence() == {message} - current
        assert recall._permitted_evidence({"internal"}, set()) == current
        assert {str(r[0]) for r in store.rows(render.WITHDRAWN)} == {message} - current
        shown = "active" if active else "withdrawn"
        assert inspector._states(memory, [message]) == {message: shown}
        found = recall.recall("Orchid number", allowed_scopes={"internal"})
        assert {s.evidence_id for s in found.spans} == current
    store.forget(message, reason="gone")
    store.forget(message, reason="gone again")  # already forgotten: no second tombstone
    assert store.state(message) == "forgotten"
    assert len(store.rows("SELECT 1 FROM evidence_access WHERE state='forgotten'")) == 1
    with pytest.raises(ValueError):
        store.restore(message, reason="too late")
    store.close()


def test_a_branch_abandoned_twice_in_one_clock_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The id was built from the branch and the time only: a second decision in the same tick
    failed on its unique id. It gets its own random part, as access decisions do."""
    monkeypatch.setattr(store_module, "_now", lambda: TICK)
    store = Store(tmp_path / "recall.db")
    recall = GovernedRecall(store)
    old = store.capture("Orchid's number is ten.", role="user", thread_id="t", turn_id="a",
                        branch_id="t:old")
    new = store.capture("Orchid's number is eleven.", role="user", thread_id="t", turn_id="b",
                        branch_id="t:new")
    store.abandon_branch("t:old", reason="edited", replacement="t:new")
    store.abandon_branch("t:old", reason="edited again", replacement="t:new")
    assert len(store.rows("SELECT 1 FROM branch_status WHERE branch_id='t:old'")) == 2
    found = recall.recall("Orchid number", allowed_scopes={"internal"})
    assert {s.evidence_id for s in found.spans} == {new} and old
    store.close()
