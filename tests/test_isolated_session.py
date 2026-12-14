from types import SimpleNamespace

import pytest

from scripts.research.field_cpu.isolated_session import evaluate, isolated, value
from scripts.research.field_cpu.sqlite_session import database


def attempt(writer, run, target=1):
    path = writer.execute("PRAGMA database_list").fetchone()[2]
    return isolated(path, SimpleNamespace(run=run), [0, 1, 2, 3], target)


@pytest.mark.parametrize("race", ["competing", "restored", "pending", "unrelated"])
def test_competing_edits(race):
    with database() as (writer, reader):
        writer.execute("CREATE TABLE notes(text)")
        def run(read, invoke, target, budget):
            invoke(0)
            invoke(2)
            assert read() == target and value(reader) == 0
            if race == "unrelated":
                writer.execute("INSERT INTO notes VALUES ('other')")
            else:
                writer.execute("UPDATE counter SET value=2")
            if race != "pending":
                writer.commit()
            if race == "restored":
                writer.execute("UPDATE counter SET value=0")
                writer.commit()
            return "done", [False, False]

        assert attempt(writer, run) == ("conflict", 2)
        assert value(reader) == (2 if race == "competing" else 0)
        if race == "pending":
            assert writer.in_transaction and value(writer) == 2
        if race == "unrelated":
            assert reader.execute("SELECT text FROM notes").fetchone() == ("other",)


@pytest.mark.parametrize("failure", ["budget", "exception", "pending", "wrong"])
def test_no_intermediate_publication(failure):
    with database() as (writer, reader):
        revision = reader.execute("PRAGMA data_version").fetchone()
        def run(read, invoke, target, budget):
            invoke(0)
            invoke(2)
            assert read() == target and value(reader) == 0
            invoke(0)
            if failure == "exception":
                raise RuntimeError("interrupted")
            if failure != "pending":
                invoke(2)
            return ("budget" if failure == "budget" else "done"), [False]*4

        if failure == "exception":
            with pytest.raises(RuntimeError):
                attempt(writer, run)
        else:
            assert attempt(writer, run)[0] == ("budget" if failure == "budget" else "unverified")
        assert value(reader) == 0
        assert reader.execute("PRAGMA data_version").fetchone() == revision


def test_trigger_rejected_before_exploration():
    with database() as (writer, _):
        writer.execute("CREATE TRIGGER t AFTER UPDATE ON counter BEGIN SELECT 1; END")
        with pytest.raises(ValueError, match="trigger"):
            attempt(writer, lambda *a, **kw: pytest.fail("unexpected call"))


def test_learning_across_private_copies():
    result = evaluate()
    assert result["outcomes"] == {"budget": 16, "applied": 104}
