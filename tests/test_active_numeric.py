import pytest

from scripts.research.field_cpu.active_numeric import POOL, evaluate
from tfs.numeric_edit import discover, predict, probe_graph
from tfs.tensor_recurrence import Graph


def test_live_git_measurements():
    rows = evaluate()
    assert sum(row["confirmed_calls"] for row in rows) == 144
    assert sum(row["active_calls"] for row in rows) < sum(row["fixed_calls"] for row in rows)
    assert all(row["correct"] == row["predictions"] == 24 and row["proposals"] == 3
               for row in rows)


def test_adaptive_choice_and_reload(tmp_path):
    graph = probe_graph([(2, 4), (4, 8)], POOL)
    graph.save(tmp_path / "selector")
    loaded = Graph.load(tmp_path / "selector")
    obs = loaded(loaded.fresh())[1]
    assert obs["count"].item() == 33
    assert obs["probe"].item() == 19
    with pytest.raises(ValueError, match="unique"):
        predict(loaded, 7)


def test_one_bad_observation_per_trial():
    for slope in range(17):
        for fault in (None, 0, 1, 2):
            seen = []

            def observe(x):
                seen.append(x)
                return slope*x + 41 - (7 if len(seen)-1 == fault else 0)

            graph, pairs = discover(POOL, observe)
            assert 3 <= len(set(seen)) == len(pairs) <= 4
            assert predict(graph, 33) == slope*33 + 41


def test_no_unsupported_guess():
    with pytest.raises(ValueError, match="budget"):
        discover((2, 4, 3), lambda x: 4*x + int(x == 2))
    with pytest.raises(ValueError, match="budget"):
        discover(POOL, lambda x: x*x)
    with pytest.raises(ValueError, match="distinct"):
        discover((1, 1, 2), lambda x: x)
