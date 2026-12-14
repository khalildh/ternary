import numpy as np
import pytest

from scripts.research.field_cpu.continuous_eval import trial
from tfs.online_session import Online, compile_online
from tfs.tensor_recurrence import Graph


def test_online_path_and_failed_edge_after_reload(tmp_path):
    compile_online(3, 2).save(tmp_path / "session")
    graph = Graph.load(tmp_path / "session")
    state = graph.fresh()
    state["edges"][0, 2] = 1
    state["edges"][1, 1] = 2
    state["goal"] = np.asarray(2)
    state, obs = graph(state)
    assert obs["exploit"].item() and obs["program"].tolist() == [1, 0]
    # A changed interface leaves the state unchanged. The edge is no longer useful.
    state, obs = graph(state)
    assert state["visits"][0, 2] == 1
    assert state["edges"][0, 2] == 0
    assert not obs["exploit"].item()
    assert obs["program"].tolist() != [1, 0]


def test_stop_pair_at_visible_change_and_bound_actions():
    agent = Online(compile_online(2, 2), 2)
    calls = []
    assert agent.run(lambda: int(bool(calls)), calls.append, 1) == ("done", [False])
    assert len(calls) == 1
    assert agent.run(lambda: 1, calls.append, 1) == ("unverified", [])
    assert agent.run(lambda: None, calls.append, 1) == ("unknown", [])
    assert len(calls) == 1
    status, trace = agent.run(lambda: 0, calls.append, 1, budget=5)
    assert status == "budget" and len(trace) == 4
    assert len(calls) == 5


def test_continuous_sqlite():
    blocks = trial(0, True)
    assert len(blocks) == 12
    assert not any(b["false_done"] for b in blocks)
    assert sum(b["correct"] for b in blocks) >= 100
    assert sum(b["planned"] for b in blocks) > 0


def test_capacity():
    with pytest.raises(ValueError):
        compile_online(4, 10, 5)
