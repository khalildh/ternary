import os

import numpy as np
import pytest

from scripts.research.field_cpu import world_memory
from scripts.research.field_cpu.goal_actor import Graph, solve
from scripts.research.field_cpu.world import ACTIONS, predict


def test_lowered_forecasts():
    g = Graph()
    def port(name, value):
        return g.state(name, value.astype(np.int64))

    rng = np.random.default_rng(84)
    weights = np.column_stack([rng.integers(low, high, len(ACTIONS))
                               for low, high in [(0, 31), (-30, 31), (-1, 9), (10, 32)]])
    g.outputs["edges"] = world_memory.lower(g, weights, len(ACTIONS), port)[0]
    state = g.fresh()
    state["action_ids"][:] = np.arange(len(ACTIONS))
    state["enabled"][:] = 1
    assert np.array_equal(g(state)[0]["edges"], predict(weights))
    state["memory"][0] = 29
    assert g(state)[0]["edges"][0, 0] == 29
    state["permit"][29] = 0
    assert g(state)[0]["edges"][0, 0] == -1


@pytest.fixture(scope="module")
def graph():
    if not os.getenv("TERN_WORLD_GRAPH"):
        pytest.skip("requires actor graph built with even-state training")
    return Graph.load(os.environ["TERN_WORLD_GRAPH"])


def test_recovery(graph):
    options = [(86, 17), (85, 1)]
    cold = world_memory.initial(graph, 1, [17], options)
    assert solve(graph, cold)["status"] == "unreachable"
    task = world_memory.initial(graph, 1, [16], options)
    row, memory = solve(graph, task, return_memory=True)
    assert row["forecasts"] == [16, 16]
    assert row["trace"] == [[86, 17, 17], [85, 1, 16]]
    assert np.count_nonzero(memory != -2) == 2
    warm = world_memory.initial(graph, 1, [17], options[::-1], memory=memory)
    row = solve(graph, warm)
    assert row["forecasts"] == [17] and row["status"] == "reached"


@pytest.mark.parametrize("intervene", [False, True])
def test_rejected_returns_leave_memory_untouched(graph, intervene):
    task = world_memory.initial(graph, 1, [16], [(86, 17)], avoid=[] if intervene else [17])
    if intervene:
        task["intervention_delta"][:] = 1
    row, memory = solve(graph, task, return_memory=True)
    assert row["status"] == "rejected" and row["final"] == 1
    assert np.all(memory == -2)
