import pytest

from scripts.research.field_cpu.git_config_plan import REVIEW, git, head, repository
from scripts.research.field_cpu.git_discovery import discover
from scripts.research.field_cpu.path_requests import PROBES, TOOLS, evaluate, fixture, measure, migrate
from tfs.path_edit import WIDTH, predict, train
from tfs.tensor_recurrence import Graph


def test_ambiguous_depth_requires_more_evidence(tmp_path):
    pairs = [("one/two", "two"), ("left/right", "right")]
    graph = train(pairs)
    assert predict(graph, "new/name") == "name"
    with pytest.raises(ValueError, match="ambiguous"):
        predict(graph, "new/longer/name")
    train(pairs + [("a/b/c", "c")]).save(tmp_path / "path")
    graph = Graph.load(tmp_path / "path")
    assert predict(graph, "new/longer/name") == "name"
    assert predict(graph, "x/y/x") == "x"


def test_variable_middle_slice_and_undefined_input():
    graph = train([("a/b/c", "b"), ("w/x/y/z", "x/y")])
    assert predict(graph, "src/pkg/main/lib/file") == "pkg/main/lib"
    with pytest.raises(ValueError, match="undefined"):
        predict(graph, "src/file")
    with pytest.raises(ValueError, match="inconsistent"):
        train([("a/b", "b/a")])
    with pytest.raises(ValueError, match="inconsistent"):
        train([("one/two", "one"), ("one/two", "two")])


@pytest.mark.parametrize("path", ["", "/etc", "a/../b", "a//b", "a/-x", "a/b\n", "a/"*WIDTH+"b"])
def test_reject_unsupported_paths(path):
    with pytest.raises(ValueError):
        measure(TOOLS[0], path)


def test_gnu_path_tasks():
    rows = evaluate()
    assert len(rows) == 4
    assert all(row["correct"] == row["tests"] == 3 for row in rows)


def test_tool_change_blocks_review():
    _, options = discover()
    rule = train([(x, measure(TOOLS[0], x)) for x in PROBES])
    with repository(fixture("out/bin/server")) as root:
        base = head(root)
        assert migrate(root, rule, options, lambda x: measure(TOOLS[1], x)) == "rejected"
        assert head(root) == base
        assert git(root, "show-ref", "--verify", REVIEW, check=False).returncode
