from collections import Counter
import random

import numpy as np
import pytest

from tfs.numeric_edit import discovery_graph, discover, predict
from tfs.tensor_recurrence import Graph


def reference(pool, values, fast):
    """Independent set-based policy over all lines through any observed point."""
    trace = list(pool[:2])
    while True:
        lines = {(m, values[x]-m*x) for x in trace for m in range(17)}
        support = {(m, b): sum(m*x+b == values[x] for x in trace) for m, b in lines}
        live = [line for line, n in support.items() if n >= len(trace)-1]
        if len(live) == 1 and (fast or support[live[0]] >= 3):
            return trace, live[0]
        if not live or len(trace) == min(4, len(pool)):
            return trace, None

        def collisions(x):
            groups = Counter(m*x+b for m, b in live)
            return sum(n*(n-1)//2 for n in groups.values())

        trace.append(min((x for x in pool if x not in trace), key=collisions))


def test_randomized_trace_equivalence():
    rng = random.Random(551)
    for i in range(2000):
        fast = bool(i % 2)
        pool = rng.sample(range(32), rng.randint(3, 14))
        slope = rng.randint(0, 16)
        values = {x: 100+slope*x for x in pool}
        for x in rng.sample(pool, (i//2) % 4):
            values[x] += rng.randint(-50, 50)
        trace, line = reference(pool, values, fast)
        seen = []

        def observe(x):
            seen.append(x)
            return values[x]

        if line is None:
            with pytest.raises(ValueError, match="budget"):
                discover(pool, observe, assume_affine=fast)
        else:
            graph, pairs = discover(pool, observe, assume_affine=fast)
            assert pairs == [(x, values[x]) for x in trace]
            assert predict(graph, 43) == line[0]*43 + line[1]
        assert seen == trace


@pytest.mark.parametrize("bad", [False, True])
def test_reload_and_terminal_status(tmp_path, bad):
    discovery_graph([0, 1, 2]).save(tmp_path / "search")
    graph = Graph.load(tmp_path / "search")
    state = graph.fresh()
    for x in range(3):
        assert state["probe"].item() == x
        state["reply"] = np.asarray(4*x + int(bad and x == 2))
        state, obs = graph(state)
    assert state["status"].item() == (-1 if bad else 1)
    assert state["probe"].item() == -1
    assert obs["slope"].item() == (0 if bad else 4)
    again, _ = graph(state)
    for key in state:
        np.testing.assert_array_equal(state[key], again[key])


def test_predictor_roundtrip(tmp_path):
    rule, _ = discover([2, 3, 4, 5], lambda x: 7*x-2)
    rule.save(tmp_path / "rule")
    loaded = Graph.load(tmp_path / "rule")
    assert predict(loaded, 9) == 61
    assert len(loaded.nodes) == 2
