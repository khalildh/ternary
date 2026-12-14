import pytest

from scripts.research.field_cpu.invariant_readback import evaluate
from scripts.research.field_cpu.write_outcomes import drive
from tfs.invariant_readback import compile_readback
from tfs.tensor_recurrence import Graph


IDLE = [(0, 0), (3, -3), (-1, 1)]
SAMPLES = [[((0, 0), (2, 0)), ((0, 0), (-2, 4))]]


def test_reload_and_large_changes_of_either_sign(tmp_path):
    graph = compile_readback([0, 0], IDLE, SAMPLES, (0, 0), budget=7)
    graph.save(tmp_path / "controller")
    graph = Graph.load(tmp_path / "controller")
    # Dropped write, lost snapshot, confirmed retry and one further transfer.
    replies = iter([(100000, -100000), None, (-999999, 1000001), (300002, -299998)])
    calls = []
    assert drive(graph, calls.append, lambda _: next(replies)) == "done"
    assert calls == [0, 0, 0]


def test_preflight_rejects_invisible_later_effect_and_empty_program_succeeds():
    samples = SAMPLES + [[((0, 0), (3, -3)), ((0, 0), (-1, 1))]]
    blocked = compile_readback([0, 1], IDLE, samples, (0, 0), budget=7)
    assert drive(blocked, None, None) == "ambiguous"
    empty = compile_readback([], IDLE, samples, (0, 0), budget=0)
    assert drive(empty, None, None) == "done"


def test_inconsistent_calibration_cannot_authorize_write():
    samples = [[((0, 0), (1, 0)), ((0, 0), (1, 1))]]
    graph = compile_readback([0], IDLE, samples, (0, 0), budget=4)
    assert drive(graph, None, None) == "ambiguous"


def test_outage_and_unexpected_change_never_retry():
    graph = compile_readback([0], IDLE, SAMPLES, (0, 0), budget=5)
    for value, status in [(None, "exhausted"), ((3, 0), "conflict")]:
        calls = []
        assert drive(graph, calls.append, lambda _: value) == status
        assert calls == [0]
    with pytest.raises(ValueError, match="dimensions"):
        compile_readback([0], IDLE, SAMPLES, (0,), budget=1)


def test_sqlite_peer_bursts():
    row = evaluate(trials=3)
    assert row["done"] == row["blocked_controls"] == 3
    assert row["applied"] == 36 and row["peer_commits"] > row["reads"]
