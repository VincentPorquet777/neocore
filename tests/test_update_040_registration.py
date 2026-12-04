"""0.4.0 follow-up: opening memory for a new home must not mistake another registration for an
update. The environment lock names a process, so two threads of one process (or two processes
starting together) used to see each other's registration as "An update is running"."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

from neocore import update
from neocore.store import Store
from tests.test_update import Machine
from tests.test_update_round8 import machine as machine  # noqa: F401 - fixture


def test_new_homes_opened_together_by_threads_all_register(machine: Machine) -> None:
    homes = [machine.home.parent / f"together-{index}" for index in range(8)]
    start = threading.Barrier(len(homes))
    errors: list[BaseException] = []

    def open_store(home: Path) -> None:
        try:
            start.wait()
            Store(home / "neocore.db").close()
        except BaseException as error:  # noqa: BLE001 - collected for the assertion
            errors.append(error)

    threads = [threading.Thread(target=open_store, args=(home,)) for home in homes]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert errors == []
    assert set(homes) <= set(update._served_homes(machine.home)[0])


def test_a_new_home_waits_for_a_registration_held_a_moment(machine: Machine) -> None:
    lock = update._bindings().with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(str(os.getpid()), encoding="utf-8")  # another registration holds it
    threading.Timer(0.3, lambda: lock.unlink(missing_ok=True)).start()
    new = machine.home.parent / "late"
    update.register_served_home(new)
    assert new.resolve() in update._served_homes(machine.home)[0]


def test_a_new_home_still_cannot_enter_during_an_installation(
        machine: Machine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update, "REGISTER_WAIT", 0.2)
    new = machine.home.parent / "blocked"
    with update._installation_locks(machine.home) as reason:
        assert not reason
        with pytest.raises(BlockingIOError):
            update.register_served_home(new)
    assert new.resolve() not in update._served_homes(machine.home)[0]
