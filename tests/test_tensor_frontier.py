from collections import deque

import numpy as np
import pytest

from tfs.tensor_frontier import Graph, compile_search, decode, encode, grow, solve


def test_binary_encoding():
    values = [b"", bytes(range(256)), b"\0", b""]
    assert list(decode(encode(values, 261))) == values
    with pytest.raises(OverflowError):
        encode(values, 260)
    with pytest.raises(ValueError):
        encode([], 100)


def test_random_finite_domains():
    for seed in range(12):
        table = np.random.default_rng(seed).integers(0, 14, (14, 3))
        queue = deque([0])
        programs = {0: []}
        while queue:
            x = queue.popleft()
            for action, y in enumerate(table[x]):
                if y not in programs:
                    programs[y] = programs[x]+[action]
                    queue.append(y)
        def invoke(action, data):
            return bytes([table[data[0], action]])
        for goal in range(14):
            result = solve([b"\x00"], [bytes([goal])], range(3), invoke,
                           initial=1, limit=14, width=2)
            assert result["status"] == ("solved" if goal in programs else "unreachable")
            assert result["ids"] == programs.get(goal, [])
            assert result["probes"] <= 3*len(programs)


def test_capacity_and_width_are_not_exhaustion():
    def extend(tool, value):
        return value+b"a"
    assert solve([b""], [b"b"], [0], extend, width=3)["status"] == "width"
    row = solve([b""], [b"b"], [0], extend, initial=2, limit=3)
    assert row["status"] == "capacity" and row["probes"] == 3
    row = solve([b""], [b"a"*50], [0], extend, initial=1, limit=51, width=51)
    assert row["ids"] == [0]*50 and row["probes"] == 50
    result = solve([b""], [b"b"], [0], lambda _, x:x, initial=1, limit=1)
    assert result["status"] == "unreachable"


def test_pending_result_after_reload(tmp_path):
    graph = compile_search(2, 1, 8)
    s = graph.fresh()
    s["goal"] = encode([b"answer"], 8)
    s["table"][0] = encode([b"start"], 8)
    s["valid"][:] = 1
    s["result"] = s["goal"].copy()
    assert graph(s)[1]["full"].item()
    graph.initial.update(s)
    graph.save(tmp_path)
    graph = Graph.load(tmp_path)
    graph, s = grow(graph, graph.fresh(), 2)
    s, _ = graph(s)
    assert s["found"].item() and s["count"].item() == 2
    s, _ = graph(s)
    assert graph(s)[1]["done"].item() and s["program"][0] == 0
