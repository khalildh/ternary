import pytest

from scripts.research.field_cpu.sqlite_session import evaluate
from tfs.belief_session import Planner, compile_belief
from tfs.hidden_filter import infer
from tfs.tensor_recurrence import Graph


def machine(word):
    value = 0
    result = []
    for action in word:
        if action == 0:
            value = 1
        result.append(value if action == 1 else 0)
    return bytes(result)


def test_invisible_drop_requires_two_actions(tmp_path):
    model = infer(bytes(range(3)), machine, [bytes([0, 1])])
    graph = compile_belief(model, bytes([0]), bytes([1, 2]), bytes([2]))
    graph.save(tmp_path / "belief")
    planner = Planner(Graph.load(tmp_path / "belief"))
    for missed in (0, 1):
        actions = []
        def invoke(slot):
            if slot == 0:
                actions.append(len(actions) != missed)
            else:
                assert slot == 2
            return 0
        status, history = planner.run(invoke, [1, 0], allow_drop=True)
        assert status == "done" and len(history) == 2 and any(actions)
    assert planner.run(lambda _: 0, [1, 0], budget=1, allow_drop=True)[0] == "budget"


def test_impossible_goal_and_unknown_readings():
    model = infer(bytes(range(3)), machine, [bytes([0, 1])])
    graph = compile_belief(model, bytes([0]), bytes([1, 2]), bytes([2]))
    planner = Planner(graph)
    def read_only(slot):
        assert slot == 2
        return 0
    assert planner.run(read_only, [0, 0]) == ("unreachable", [])
    assert planner.run(read_only, [7, 0]) == ("unresolved", [])
    assert planner.run(lambda _: 4, [1, 0]) == ("unresolved", [])
    with pytest.raises(ValueError):
        compile_belief(model, bytes([0]), bytes([1]), bytes([2]))


def test_all_reachable_sqlite_drop_positions():
    scores = evaluate(partial=True)["results"]
    assert scores["strict"]["reported_done"] == 0
    assert scores["partial"]["correct"] == scores["partial_rollback"]["correct"] == 80
    assert scores["dropped"]["correct"] == 64
    assert scores["robust"]["correct"] == 80
    all_drops = scores["all_drop_positions"]
    assert all_drops["tasks"] == all_drops["reported_done"] == all_drops["correct"] == 250
