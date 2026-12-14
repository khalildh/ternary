from itertools import product

import pytest

from scripts.research.field_cpu.semantic_search import Search
from tfs.goal_planner import compile_planner, problem
from tfs.tensor_recurrence import Graph


def apply(op, data):
    return {"first":data[:1], "last":data[-1:], "swap":data[::-1], "add":data+b"x"}[op]


def test_exact_shortest_programs(tmp_path):
    examples = (b"ab", b"abc")
    search = Search(("first", "last", "swap", "add"), apply)
    stats = search.build(examples, 5)
    search.graph.save(tmp_path)
    search.graph = Graph.load(tmp_path)
    shortest = {}
    for n in range(6):
        for program in product(search.tools, repeat=n):
            values = examples
            for op in program:
                values = tuple(apply(op, v) for v in values)
            shortest.setdefault(values, program)
    assert stats["states"] == len(shortest)
    assert stats["invocations"] < sum(4**n for n in range(1, 6))
    for values, program in shortest.items():
        assert search.plan(values) == program
    assert search.plan([b"unknown"]*2) is None


def test_counterexample_refinement_and_budget():
    s = Search(("first", "last"), apply)
    program, history = s.refine([(b"aba", b"a"), (b"abc", b"c")], 1)
    assert [row["program"] for row in history] == [("first",), ("last",)]
    assert program == ("last",)
    assert s.refine([(b"abc", b"a"), (b"abc", b"c")], 1)[0] is None
    with pytest.raises(ValueError, match="limit"):
        s.build([b"abcd"], 2, limit=1)


def test_horizon():
    for bound, distance in [(0, -1), (1, -1), (2, 2), (None, 2)]:
        graph = compile_planner(3, 1, horizon=bound)
        state = problem([[1], [2], [-1]], 0, [2])
        assert graph(state)[1]["distance"].item() == distance
    with pytest.raises(ValueError, match="horizon"):
        compile_planner(3, 1, horizon=-1)
