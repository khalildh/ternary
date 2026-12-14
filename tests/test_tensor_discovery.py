import numpy as np
import pytest

from tfs.tensor_discovery import Graph, compile_agent, report


def train(graph, run):
    state = graph.fresh()
    for _ in range(1000):
        _, obs = graph(state)
        if obs["ready"].item():
            return state, obs
        state = report(graph, state, run(obs["probe"].item(), obs["before"].item()))
    raise AssertionError("probe budget")


def test_induced_edges_after_reload(tmp_path):
    from scripts.research.field_cpu.transfer_eval import dynamics, step
    import random

    rules = list(dynamics(random.Random(31)).values())
    compile_agent(7, len(rules)).save(tmp_path)
    graph = Graph.load(tmp_path)
    def run(a, x):
        value = step(rules[a], x)
        return -1 if value is None else value

    state, obs = train(graph, run)
    assert np.array_equal(obs["edges"], [[run(a, x) for a in range(12)] for x in range(128)])
    assert sum(state["tried"]+state["flips"]) < 128*12
    assert "edges" not in state
    with pytest.raises(ValueError):
        report(graph, state, 128)


def test_reliability_and_live_correction():
    graph = compile_agent(2, 2, attempts=2)
    state, _ = train(graph, lambda a, x: x | 1)
    state["goals"][[1, 3]] = 1
    for expected in (0, 1, 0, 1):
        assert graph(state)[1]["action"].item() == expected
        state = report(graph, state, -1, live=True)
    assert graph(state)[1]["distance"].item() == -1
    state["misses"][:] = 0
    state = report(graph, state, 2, live=True)
    assert state["current"].item() == 2
    assert state["misses"].tolist() == [1, 0]
    assert graph(state)[1]["successor"].item() == 3


def test_conflicting_effects_and_absent_tool():
    graph = compile_agent(3, 2)
    state, obs = train(graph, lambda a, x: -1 if a else x ^ 1)
    assert obs["conflict"].tolist() == [1, 0]
    assert np.all(obs["edges"] == -1)
    assert state["tried"][1] == 8


def test_hidden_hypotheses_survive_reload_and_switch(tmp_path):
    graph = compile_agent(2, 3, attempts=5)
    state, _ = train(graph, lambda a, x: x | (1 if a < 2 else 2))
    state["goals"][[1, 3]] = 1
    state = report(graph, state, -1, live=True)
    assert state["costs"].tolist() == [2, 0, 0]
    assert graph(state)[1]["action"].item() == 1
    state = report(graph, state, 1, live=True)
    graph.initial.update(state)
    graph.initial["current"] = np.array([0])
    graph.initial["misses"] = np.zeros(3, np.int64)
    graph.save(tmp_path)
    graph = Graph.load(tmp_path)
    state = graph.fresh()
    state["goals"][[1, 3]] = 1
    assert state["costs"].tolist() == [4, 0, 0]
    for _ in range(2):
        assert graph(state)[1]["action"].item() == 1
        state = report(graph, state, -1, live=True)
    assert graph(state)[1]["action"].item() == 0
