import pytest

from scripts.research.field_cpu.git_config_plan import REVIEW, git, repository
from scripts.research.field_cpu.git_discovery import discover
from scripts.research.field_cpu.path_programs import (
    TASKS, TARGET, TOOLS, evaluate, execute, fixture, identify, measure, migrate, plan,
)
from tfs import path_edit, path_program
from tfs.tensor_recurrence import Graph


def test_anonymous_tool_programs_in_git():
    rows = evaluate()
    assert len(rows) == 15
    assert all(row["correct"] and len(row["program"]) == 4 for row in rows)


def test_serialized_search_never_queries_held_out_path(tmp_path):
    calls = []

    def read(tool, path):
        calls.append(path)
        return measure(tool, path)

    rules = [identify(lambda x: read(tool, x), TARGET) for tool in TOOLS]
    assert len(calls) == 8 and TARGET not in calls
    path_program.compile_program(rules, TASKS[3]).save(tmp_path / "program")
    assert path_program.solve(Graph.load(tmp_path / "program")) == [1, 1, 1, 0]
    assert len(calls) == 8


def test_decline_ambiguous_rules_or_unreachable_goals():
    ambiguous = path_edit.train([("a/b", "b")])
    with pytest.raises(ValueError, match="unambiguous"):
        path_program.compile_program([ambiguous], TASKS[0])
    basename = identify(lambda x: measure(TOOLS[0], x), TARGET)
    with pytest.raises(ValueError, match="no matching"):
        path_program.solve(path_program.compile_program([basename], TASKS[0]))
    with pytest.raises(ValueError, match="capacity"):
        path_program.solve(path_program.compile_program([basename], TASKS[0], capacity=1))
    with pytest.raises(ValueError, match="unrecognized"):
        identify(lambda x: "unknown", TARGET)


def test_swapped_tool_cannot_publish():
    _, options = discover()
    readers = [lambda x, t=t: measure(t, x) for t in TOOLS]
    goal, program = plan(readers, TASKS[0], TARGET)
    readers[1] = readers[2]
    with repository(fixture(TARGET)) as root:
        status = migrate(root, goal, options, lambda x: execute(readers, program, x))
        assert status == "rejected"
        assert git(root, "show-ref", "--verify", REVIEW, check=False).returncode


def test_program_length_follows_examples():
    parent = identify(lambda x: measure(TOOLS[1], x), TARGET)
    paths = ("a/b/c/d/e/f/g/h/i", "m/n/o/p/q/r/s/t/u/v")
    for depth in range(9):
        examples = [(path, path.rsplit("/", depth)[0]) for path in paths]
        graph = path_program.compile_program([parent], examples)
        assert path_program.solve(graph) == [0]*depth
