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


def test_category_probe_resolves_identical_distributions():
    d = Dialogue(train(), [["group", "x", "y"], ["A", "1", "7"], ["B", "7", "1"]])
    assert d.teach("delay", "sum", 8) == ["x", "y"]
    assert d.clarify("delay") is None
    question = d.next_question("delay", ["missing", "A", "B"])
    assert question == {"operation": "min", "category": "A"}
    assert d.teach("delay", expected=7, **question) == ["y"]
    assert d.ask('total delay for "B"')["result"] == "1"


def test_question_graph_reload_and_tolerance(tmp_path):
    import numpy as np
    from tfs.table_dialogue import question_graph
    from tfs.tensor_recurrence import Graph

    g = question_graph(3, 3)
    g.save(tmp_path / "probe")
    loaded = Graph.load(tmp_path / "probe")
    state = loaded.fresh()
    state["numerators"][:] = [[0, 3, 4], [0, 3, 6], [0, 5, 10]]
    state["denominators"][:] = [[2], [1], [2]]
    obs = loaded(state)[1]
    assert obs["scores"].tolist() == [0, 3, 3]
    assert obs["choice"].item() == 1
    state["numerators"][:] = 0
    assert loaded(state)[1]["choice"].item() == -1


def test_hidden_field_needs_three_adaptive_questions():
    # Eight fields share the same histogram. Each category exposes one bit.
    fields = [f"sensor{i}" for i in range(8)]
    groups = list("ABCDEF")
    rows = [[name] + [str(((i >> (j // 2)) & 1) ^ (j % 2)) for i in range(8)]
            for j, name in enumerate(groups)]
    for hidden in range(8):
        d = Dialogue(train(), [["site", *fields], *rows])
        assert d.teach("load", "sum", 3) == fields
        for size in (4, 2, 1):
            question = d.next_question("load", groups)
            row = rows[groups.index(question["category"])]
            candidates = d.teach("load", expected=row[hidden+1], **question)
            assert len(candidates) == size
            assert fields[hidden] in candidates
        assert d.next_question("load", groups) is None
        assert d.ask("maximum load")["field"] == fields[hidden]


def test_bounded_error_survives_first_wrong_answer():
    d = Dialogue(train(), [["site", "x", "y"], ["A", "1", "7"], ["B", "7", "1"]],
                 error_budget=1)
    assert d.teach("delay", "min", 1, "A") == ["x", "y"]
    assert d.teach("delay", "min", 7, "A") == ["x", "y"]
    with pytest.raises(ValueError, match="ambiguous"):
        d.ask("maximum delay")
    before = d.errors["delay"].copy()
    for value, category in [(8, "A"), (7, "missing")]:
        with pytest.raises(ValueError, match="contradicts"):
            d.teach("delay", "min", value, category)
        assert (before == d.errors["delay"]).all()
    assert d.teach("delay", "min", 7, "A") == ["y"]
    assert d.ask('mean delay for "B"')["result"] == "1"


def test_noisy_evidence_graph_roundtrip(tmp_path):
    from tfs.table_dialogue import evidence_graph
    from tfs.tensor_recurrence import Graph

    evidence_graph(3, 1).save(tmp_path / "evidence")
    graph = Graph.load(tmp_path / "evidence")
    state = graph.fresh()
    state["valid"][:] = [1, 1, 0]
    state["match"][:] = [0, 1, 0]
    state, _ = graph(state)
    assert state["possible"].tolist() == [1, 1, 0]
    state, _ = graph(state)
    assert state["possible"].tolist() == [0, 1, 0]


@pytest.mark.parametrize("budget", [-1, True, 2, 0.5])
def test_invalid_error_budget(budget):
    with pytest.raises(ValueError):
        Dialogue(train(), [["x"], ["1"]], error_budget=budget)


def test_serialized_reopening_is_selective(tmp_path):
    from tfs.table_dialogue import evidence_graph
    from tfs.tensor_recurrence import Graph

    evidence_graph(3, 1, track_changes=True).save(tmp_path / "shift")
    graph = Graph.load(tmp_path / "shift")
    state = graph.fresh()
    state["possible"][:] = [1, 0, 0]
    state["errors"][:] = [1, 5, 3]
    state["valid"][:] = [1, 1, 0]
    state["match"][:] = [0, 0, 1]
    unchanged, obs = graph(state)
    assert obs["reopened"].item() == 0
    assert unchanged["errors"].tolist() == [1, 5, 3]
    state["match"][:] = [0, 1, 0]
    updated, obs = graph(state)
    assert obs["reopened"].item() == 1
    assert updated["possible"].tolist() == [1, 1, 0]
    assert updated["errors"].tolist() == [1, 0, 1]
    updated, obs = graph(updated)
    assert obs["reopened"].item() == 0
    assert updated["possible"].tolist() == [0, 1, 0]


def test_verification_graph_cost_minimum(tmp_path):
    from tfs.table_dialogue import verification_graph
    from tfs.tensor_recurrence import Graph

    verification_graph().save(tmp_path / "schedule")
    graph = Graph.load(tmp_path / "schedule")
    for exposure in (16, 20, 64, 256):
        for changes in range(1, 16):
            state = graph.fresh()
            state["changes"][:] = changes
            state["exposure"][:] = exposure
            # Exact expected cost for a linear approximation of the stale probability.
            interval = min(range(1, 9), key=lambda k: 2/k + 4*(k-1)*changes/exposure)
            for age in (interval-1, interval):
                state["uses"][:] = age
                updated, obs = graph(state)
                assert obs["interval"].item() == interval
                assert obs["due"].item() == int(age == interval)
                assert updated["exposure"].item() == exposure
