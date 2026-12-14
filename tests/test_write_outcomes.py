import pytest

from scripts.research.field_cpu.write_outcomes import drive, evaluate
from tfs.tensor_recurrence import Graph
from tfs.write_outcomes import compile_outcomes


def compile_case(outcomes, *, program=(0,), budget=10):
    width = len(outcomes[0][1])
    samples = [[([0]*width, values) for _, values in outcomes]]
    return compile_outcomes(program, samples, [x for x, _ in outcomes], [0]*width, budget=budget)


def test_two_sensors_and_missing_read_after_reload(tmp_path):
    graph = compile_case([(0, [0, 0]), (1, [1, 1]), (0, [1, -1]), (1, [2, 0])])
    graph.save(tmp_path / "controller")
    replies = iter([1, None, -1, 2, 0])
    trace = []

    def read(i):
        trace.append(i)
        return next(replies)

    status = drive(Graph.load(tmp_path / "controller"), lambda _: trace.append("write"), read)
    assert status == "done"
    assert trace == ["write", 0, 1, 1, "write", 0, 1]


def test_no_retry_after_inconclusive_or_contradictory_observation():
    graph = compile_case([(0, [0]), (1, [1]), (0, [1]), (1, [2])])
    for reply, expected in [(1, "ambiguous"), (3, "conflict"), (None, "exhausted")]:
        calls = []
        assert drive(graph, calls.append, lambda _: reply) == expected
        assert calls == [0]


def test_preflight_checks_later_actions_and_empty_plan():
    pairs = [[([0], [0]), ([0], [1])], [([0], [1]), ([0], [1])]]
    graph = compile_outcomes([0, 1], pairs, [0, 1], [0], budget=5)
    assert drive(graph, None, None) == "ambiguous"
    assert drive(compile_case([(0, [0]), (1, [0])], program=()), None, None) == "done"
    with pytest.raises(ValueError, match="labels"):
        compile_case([(0, [1]), (0, [2])])


def test_budget_boundary_and_state_reset():
    for limit, expected in [(0, "exhausted"), (1, "exhausted"), (2, "done")]:
        graph = compile_case([(0, [0]), (1, [1])], budget=limit)
        for _ in range(2):
            assert drive(graph, lambda _: None, lambda _: 1) == expected


def test_no_receipts_on_sqlite():
    cases = evaluate(trials=5)["results"]
    assert cases["independent"]["done"] == 5
    assert cases["independent"]["applied"] == 60
    assert "uninformative" not in cases["independent"]
    assert cases["same_effect"]["attempts"] == cases["same_effect"]["ambiguous"] == 5
    assert cases["blind"] == {"ambiguous": 5}


def test_terminal_conflicts_do_not_reissue_on_extra_ticks():
    graph = compile_case([(0, [0]), (1, [1]), (2, [2])])
    state, _ = graph(graph.fresh())
    state, _ = graph(state)
    state["reply"][:] = 2
    state["available"][:] = 1
    for _ in range(3):
        state, obs = graph(state)
        assert obs["conflict"].item()
        assert obs["action"].item() == obs["sensor"].item() == -1
