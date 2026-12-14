from itertools import product

import pytest

from scripts.research.field_cpu.moving_observations import evaluate
from scripts.research.field_cpu.write_outcomes import drive
from tfs.tensor_recurrence import Graph
from tfs.write_outcomes import compile_outcomes


def controller(budget=8, bound=1):
    changes = [(0, 0), (1, 1), (1, -1), (2, 0)]
    samples = [[((5, 5), (5+x, 5+y)) for x, y in changes]]
    return compile_outcomes([0], samples, [0, 1, 0, 1], [0, 0],
                            budget=budget, peer_sample=samples[0][2],
                            max_peer_changes=bound)


def test_short_trajectories_after_reload(tmp_path):
    controller().save(tmp_path / "moving")
    graph = Graph.load(tmp_path / "moving")
    for applied in (0, 1):
        for schedule in product(product((0, 1), (0, 1)), repeat=4):
            moves = iter(schedule)
            writes = []
            peer = 0

            def write(slot):
                writes.append(slot)
                # If the first write dropped, the second always succeeds.
                assert len(writes) <= 2-applied

            def read(index):
                nonlocal peer
                increment, lost = next(moves, (0, 0))
                peer += increment
                own = applied + len(writes)-1
                return None if lost else own + (peer if index == 0 else -peer)

            status = drive(graph, write, read)
            assert status in ("done", "exhausted")
            if status == "done":
                assert len(writes) == 2-applied


def test_missing_read_advances_possible_peer_changes():
    # Two peer changes after an initial drop obscure the first observation.
    # The graph must not retry before obtaining additional evidence.
    replies = iter([None, 2, -2, 3, -1])
    events = []

    def read(i):
        events.append(i)
        return next(replies)

    assert drive(controller(12), lambda _: events.append("write"), read) == "done"
    assert events[:4] == ["write", 0, 0, 1]
    assert events.count("write") == 2


def test_unmodeled_reply_and_budget_boundary():
    writes = []
    assert drive(controller(0), writes.append, None) == "exhausted"
    assert not writes
    assert drive(controller(), writes.append, lambda _: 100) == "conflict"
    assert writes == [0]
    with pytest.raises(ValueError, match="peer"):
        controller(4097)


def test_sqlite_writer_commits_between_reads():
    results = evaluate(trials=2)["results"]
    for row in results.values():
        assert row["moving"]["done"] == 2
        assert row["moving"]["applied"] == 24
        assert not row["moving"]["off_plan"] and not row["moving"]["false_done"]
    continuous = results["continuous"]["moving"]
    assert continuous["peer"] == continuous["reads"]


def test_two_peer_updates_can_imitate_a_dropped_write():
    # A successful transfer followed by two peer increments produces
    # (+1, -1), also consistent with a drop and one peer increment.
    # A third observation (+3) does not disambiguate either, so the
    # controller must not retry when the budget runs out.
    writes = []
    readings = iter([1, -1, 3])
    status = drive(controller(4, bound=2), writes.append, lambda _: next(readings))
    assert status == "exhausted"
    assert writes == [0]
