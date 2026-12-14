from contextlib import closing
import sqlite3

import pytest

from scripts.research.field_cpu.ledger_programs import append, balance, create, discover, drive, evaluate
from tfs.ledger_program import controller, plan
from tfs.tensor_recurrence import Graph


TOOLS = [(-1, 1, 0), (0, -1, 1)]
START = (2, 0, 0)
GOAL = (0, 0, 2)


def test_discovery_and_restart():
    result = evaluate(trials=4)
    assert result["verified"] == 4
    assert result["commits"] == 48
    assert result["missing"] > 0 and result["dropped"] > 0


def test_reload_after_ambiguous_write_and_unavailable_reads(tmp_path):
    program = discover(TOOLS, START, GOAL)
    graph = controller(1, program, budget=12)
    graph.save(tmp_path / "graph")
    path = tmp_path / "ledger.db"
    with closing(sqlite3.connect(path)) as db:
        create(db, START)
        status, counts = drive(graph, db, TOOLS, lambda kind, i: "missing" if i == 1 else None)
        assert status == "exhausted"
        assert counts["attempts"] == counts["commits"] == 1
        assert balance(db) == (1, 1, 0)
    with closing(sqlite3.connect(path)) as db:
        restored = Graph.load(tmp_path / "graph")
        status, counts = drive(restored, db, TOOLS)
        assert status == "done" and counts["commits"] == 3
        status, counts = drive(restored, db, TOOLS)
        assert status == "done" and counts["attempts"] == 0
        assert balance(db) == GOAL


def test_race_between_read_and_append_even_if_effect_matches(tmp_path):
    graph = controller(1, discover(TOOLS, START, GOAL))
    path = tmp_path / "race.db"
    with closing(sqlite3.connect(path)) as db, closing(sqlite3.connect(path)) as peer:
        create(db, START)

        def race(kind, seq):
            if kind == "write":
                assert append(peer, TOOLS, seq, 99, 0)

        status, counts = drive(graph, db, TOOLS, race)
        assert status == "conflict"
        assert counts["attempts"] == 1 and counts["commits"] == 0
        assert db.execute("SELECT job FROM events").fetchall() == [(99,)]


def test_changed_slot_does_not_commit_wrong_delta():
    program = discover(TOOLS, START, GOAL)
    with closing(sqlite3.connect(":memory:")) as db:
        create(db, START)
        status, counts = drive(controller(1, program, budget=6), db, [(-2, 2, 0), TOOLS[1]])
        assert status == "exhausted" and counts["commits"] == 0
        assert balance(db) == START


def test_tail_checks_and_budget_boundary():
    with closing(sqlite3.connect(":memory:")) as db:
        create(db, START)
        assert drive(controller(1, [], budget=0), db, TOOLS)[0] == "exhausted"
        assert drive(controller(1, [], budget=1), db, TOOLS)[0] == "done"
        assert append(db, TOOLS, 0, 1, 0)
        assert drive(controller(1, []), db, TOOLS)[0] == "conflict"
        assert append(db, TOOLS, 1, 1, 0)
        assert drive(controller(1, [(0, *TOOLS[0])]), db, TOOLS)[0] == "conflict"


def test_inconsistent_deltas_and_counter_bounds():
    samples = [[[[0], [1]], [[1], [3]]]]
    with pytest.raises(ValueError, match="no matching"):
        plan([0], [1], samples)
    with pytest.raises(ValueError, match="no matching"):
        plan([0], [1], [[[[1], [0]], [[2], [1]]]])
    with pytest.raises(ValueError, match="bounded"):
        plan([256], [1], samples)
