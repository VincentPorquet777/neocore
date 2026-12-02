"""Second lookup (``fact_lines``): a ranked fact leads back to the line it came from, with no
model call, inside the same governance boundary as the fact itself."""

from pathlib import Path
from typing import Any

from neocore.recall import GovernedRecall
from neocore.store import Store

FILLER = " ".join(f"Paragraph {n} is about the garden fence, paint colours and weekend chores."
                  for n in range(40))
LONG_TURN = FILLER + "\n\nOh and the kayak trip to Lake Garda is booked for 14 June, finally."


def _setup(tmp_path: Path) -> tuple[Store, GovernedRecall, list[str]]:
    store = Store(tmp_path / "m.db")
    source = store.capture_turn(thread_id="planning", turn_id="t1", user=LONG_TURN,
                                assistant="Noted.", occurred_at="2023-05-25T13:56:00+00:00")
    store.capture_turn(thread_id="later", turn_id="t2",
                       user="Lake Garda kayak trip: which date did we pick again?",
                       assistant="Noted.", occurred_at="2023-06-01T09:00:00+00:00")
    recall = GovernedRecall(store)
    assert recall.add_fact("The user's kayak trip to Lake Garda is on 14 June.", [source[0]],
                           former="test")
    return store, recall, source


def _ask(recall: GovernedRecall, **options: Any) -> Any:
    options = {"top_spans": 1, "window": 0, **options}
    return recall.recall("Lake Garda kayak trip date", allowed_scopes={"internal"}, **options)


def test_a_fact_brings_back_its_own_source_line(tmp_path: Path) -> None:
    _, recall, source = _setup(tmp_path)
    plain = _ask(recall, fact_lines=0)
    assert "is on 14 June" in plain.rendered  # the fact itself
    assert "booked for 14 June" not in plain.rendered  # its source line is not shown
    hop = _ask(recall)  # on by default
    assert "booked for 14 June" in hop.rendered
    assert any(s.evidence_id == source[0] and "booked for 14 June" in s.text for s in hop.spans)


def test_no_line_is_added_twice_or_from_a_forgotten_turn(tmp_path: Path) -> None:
    store, recall, source = _setup(tmp_path)
    hop = _ask(recall, top_spans=8, window=1)
    assert len({s.span_id for s in hop.spans}) == len(hop.spans)
    store.revoke(source[0], reason="private")
    assert "14 June" not in _ask(recall).rendered


def test_no_hop_when_no_excerpts_are_asked_for(tmp_path: Path) -> None:
    # neocore_search kind=facts|lessons and neocore_facts ask for top_spans=0: the hop must not
    # put raw source lines into a facts-only answer.
    _, recall, _ = _setup(tmp_path)
    result = _ask(recall, top_spans=0, fact_lines=24)
    assert not result.spans
    assert "is on 14 June" in result.rendered  # the fact itself still comes back
