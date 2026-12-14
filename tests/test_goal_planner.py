from collections import deque

import numpy as np
import pytest

from tfs.goal_planner import Graph, compile_planner, problem


def bfs(edges, start, targets):
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        node, dist = queue.popleft()
        if node in targets:
            return dist
        for nxt in edges[node]:
            if nxt >= 0 and nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, dist+1))
    return -1


def test_export_against_independent_bfs(tmp_path):
    rng = np.random.default_rng(591)
    compile_planner(12, 3).save(tmp_path)
    graph = Graph.load(tmp_path)
    for _ in range(20):
        edges = rng.integers(-10, 12, (12, 3)).clip(-1)
        goals = set(map(int, rng.choice(12, size=2, replace=False)))
        for start in range(12):
            state = problem(edges, start, goals)
            expected = bfs(edges, start, goals)
            for d in range(expected, -2, -1):
                before = state["current"].item()
                state, obs = graph(state)
                assert obs["distance"].item() == d
                if d <= 0:
                    assert obs["action"].item() == -1 and before == state["current"].item()
                    assert bool(obs["reached"].item()) == (d == 0)
                    break
                assert state["current"].item() == edges[before, obs["action"].item()]


def test_replan_on_closed_edge_and_deterministic_ties():
    graph = compile_planner(5, 2)
    s = problem([[1, 1], [4, 2], [3, -1], [4, -1], [-1, -1]], 0, [4])
    s, obs = graph(s)
    assert obs["action"].item() == 0 and obs["distance"].item() == 2
    s["edges"][1, 0] = -1
    s, obs = graph(s)
    assert obs["action"].item() == 1 and obs["distance"].item() == 3
    assert s["current"].item() == 2


@pytest.mark.parametrize("table,start,goals", [([[1]],0,[0]), ([[-2]],0,[0]), ([[0]],1,[0]),
                                             ([[0]],0,[]), ([[0.1]],0,[0])])
def test_invalid_problem(table, start, goals):
    with pytest.raises(ValueError):
        problem(table, start, goals)
