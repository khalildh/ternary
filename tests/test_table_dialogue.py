from copy import deepcopy

import pytest

from tfs.table_dialogue import Dialogue
from tfs.table_query import train


@pytest.fixture()
def session():
    return Dialogue(train(), [["team", "time", "cost"], ["A", "1", "1"], ["A", "5", "7"], ["B", "3", "4"]])


def test_ambiguous_correction_resolved_by_second_answer(session):
    assert session.teach("latency", "min", 1) == ["time", "cost"]
    assert session.clarify("latency") in ("max", "sum", "mean")
    with pytest.raises(ValueError, match="ambiguous"):
        session.ask("highest latency")
    assert session.teach("latency", "max", 5) == ["time"]
    assert session.clarify("latency") is None
    assert session.ask("total latency")["result"] == "9"
    prior = deepcopy(session.aliases)
    with pytest.raises(ValueError, match="contradicts"):
        session.teach("latency", "max", 7)
    assert prior == session.aliases


def test_followups_commit_only_on_success(session):
    session.teach("turnaround duration", "max", 5)
    assert session.ask('mean turnaround duration for "A"')["rows"] == 2
    assert session.ask("what about the maximum?")["result"] == "5"
    with pytest.raises(ValueError):
        session.ask('and for "missing"?')
    assert session.ask("minimum?")["category"] == "A"
    assert session.ask('how about "B"?')["result"] == "3"
    assert session.ask("overall?")["rows"] == 3
    assert session.ask('total cost for "A"')["result"] == "8"
    assert session.ask("highest time")["category"] is None


def test_unknown_alias_no_state_poisoning(session):
    for name in ("", "cost", "not time", "one;two", "p or q"):
        with pytest.raises(ValueError):
            session.teach(name, "min", 1)
    assert not session.aliases
    with pytest.raises(ValueError):
        session.ask("overall?")


def test_ambiguous_on_all_aggregates():
    dialogue = Dialogue(train(), [["x", "y"], ["1", "1"], ["2", "2"]])
    assert dialogue.teach("z", "max", 2) == ["x", "y"]
    assert dialogue.clarify("z") is None
    with pytest.raises(ValueError, match="ambiguous"):
        dialogue.ask("mean z")


def test_aliases_survive_table_reordering_without_filter_state(session):
    session.teach("latency", "max", 5)
    session.ask('average latency for "A"')
    restored = Dialogue(train(), [["cost", "time", "team"], ["55", "22", "B"]], session.aliases)
    with pytest.raises(ValueError):
        restored.ask('and for "B"?')
    assert restored.ask("average latency")["result"] == "22"
