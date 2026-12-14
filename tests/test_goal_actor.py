import os
from pathlib import Path

import pytest

from scripts.research.field_cpu.goal_actor import Graph, circuit, initial, solve
from scripts.research.field_cpu.goal_eval import cases, shortest


def test_seeded_distances():
    assert sorted(shortest(**case) for case in cases()) == sorted(list(range(-1, 9))*3)


@pytest.fixture(scope="module")
def actor():
    if not os.getenv("TERN_GOAL_ACTOR"):
        pytest.skip("requires saved goal actor graph and numeric circuit")
    root = Path(os.environ["TERN_GOAL_ACTOR"])
    return Graph.load(root / "graph"), circuit(root)


def test_rejection_and_idle(actor):
    graph, net = actor
    for start, target, expected in ((2, 2, "reached"), (2, 3, "unreachable")):
        s = initial(graph, net, start, [target], [(15, 2)])
        assert solve(graph, s)["status"] == expected
    s = initial(graph, net, 2, [4], [(15, 2)])
    # Fault injection: a stale execution model predicts a wrong result.
    s["edges"][2, 0] = 5
    s["goals"][5] = 1
    result = solve(graph, s)
    assert result["status"] == "rejected" and result["trace"] == [] and result["final"] == 2


def test_goal_execution(actor):
    graph, net = actor
    s = initial(graph, net, 3, [23], [(15, 4), (86, 2), (85, 1)])
    row = solve(graph, s)
    assert row["status"] == "reached" and row["distance"] == len(row["trace"]) == 4
    assert row["final"] == 23
    with pytest.raises(ValueError):
        initial(graph, net, 1, [3], [(15, 2)], [1])
