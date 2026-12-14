from itertools import product

import numpy as np
import pytest

from tfs.active_observation import Graph, compile_policy, decide


def test_joint_sensing_after_reload(tmp_path):
    sensors = list(product((0, 1), repeat=3))
    policy = compile_policy(sensors, np.eye(8, dtype=int))
    policy.save(tmp_path)
    policy = Graph.load(tmp_path)
    for index, row in enumerate(sensors):
        choice, trace = decide(policy, lambda i: row[i])
        assert choice == index
        assert {i for i, _ in trace} == {0, 1, 2}
        assert len(trace) < policy.meta["budget"]


def test_single_bad_read_and_unsupported():
    policy = compile_policy([[0], [1]], [[0], [1]])
    answers = iter([0, 1, 1, 1, 1])
    choice, trace = decide(policy, lambda _: next(answers))
    assert choice == 0 and len(trace) == 5
    choice, trace = decide(policy, lambda _: 0)
    assert choice == -1 and len(trace) == 3


def test_ambiguous_or_equivalent_actions():
    sensors = [[0], [0]]
    assert decide(compile_policy(sensors, [[1, 0], [0, 1]]), None) == (-1, [])
    assert decide(compile_policy(sensors, [[1, 0], [1, 1]]), None) == (0, [])
    policy = compile_policy([[0], [1]], [[0], [1]], budget=2)
    assert decide(policy, lambda _: 1) == (-1, [[0, 1], [0, 1]])
    with pytest.raises(ValueError):
        decide(policy, lambda _: 2)
    with pytest.raises(ValueError):
        compile_policy([[0], [1]], [[1]])
    with pytest.raises(ValueError):
        compile_policy([[1]], [[0]], confidence=101)


def test_conservative_odds_require_more_evidence():
    policy = compile_policy([[0], [1]], [[1, 0], [0, 1]], odds=3)
    choice, trace = decide(policy, lambda _: 1)
    assert choice == 1 and len(trace) == 5
    with pytest.raises(ValueError):
        compile_policy([[0]], [[1]], odds=0)


def test_large_policy_integer_bounds():
    rows = np.eye(128, dtype=np.int64)
    policy = compile_policy(rows, rows, odds=3, budget=1024)
    state = policy.fresh()
    state["losses"][1:] = 1024
    _, obs = policy(state)
    assert obs["action"].item() == 0
    assert obs["total"].item() == 3**12 + 127
