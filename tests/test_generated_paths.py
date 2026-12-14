import pytest

from scripts.research.field_cpu.git_config_plan import REVIEW, git, repository
from scripts.research.field_cpu.git_discovery import discover
from scripts.research.field_cpu.path_requests import TESTS, TOOLS, fixture, measure, migrate
from tfs import path_edit
from tfs.tensor_recurrence import Graph


@pytest.mark.parametrize("tool", TOOLS)
def test_cold_migrations(tool):
    _, options = discover()
    for path in TESTS:
        calls = []

        def read(x):
            calls.append(x)
            return measure(tool, x)

        with repository(fixture(path)) as root:
            assert migrate(root, None, options, read) == "created"
            assert len(calls) == 3 and calls[-1] == path and len(set(calls)) == 3
            expected = f"[release]\n\tartifact = {measure(tool, path)}\n[other]\n\tartifact = keep\n"
            assert git(root, "show", REVIEW+":service.conf").stdout == expected.encode()


def test_reloaded_generator_avoids_task_tokens(tmp_path):
    path = "probe0/probe_1/probe__2"
    path_edit.recovery(None, path).save(tmp_path / "cold")
    graph = Graph.load(tmp_path / "cold")
    assert graph.meta["inputs"] == [path]
    choices = []
    for tool in TOOLS:
        seen = []

        def read(x):
            seen.append(x)
            return measure(tool, x)

        state = graph.fresh()
        for _ in range(2):
            state, obs = path_edit.observe(graph, state, read)
        assert obs["replan"] and state["index"] == 0
        assert all(set(x.split("/")).isdisjoint(path.split("/")) for x in seen)
        choices.append(len(seen[1].split("/")))
        rule = path_edit.export_rule(state["hits"])
        assert path_edit.predict(rule, path) == measure(tool, path)
    assert len(set(choices)) > 1


def test_cold_start_then_hidden_switch():
    _, options = discover()
    path = TESTS[0]
    seen = []

    def read(x):
        seen.append(x)
        return measure(TOOLS[0 if len(seen) <= 2 else 1], x)

    with repository(fixture(path)) as root:
        assert migrate(root, None, options, read, attempts=2) == "created"
        assert len(seen) == 6 and seen[2] == seen[5] == path
        assert git(root, "show", REVIEW+":service.conf").stdout == (
            b"[release]\n\tartifact = dist/code/new\n[other]\n\tartifact = keep\n")


def test_impossible_rule_never_reaches_target():
    _, options = discover()
    path = TESTS[0]
    calls = []

    def read(x):
        calls.append(x)
        return "invented"

    with repository(fixture(path)) as root:
        assert migrate(root, None, options, read) == "rejected"
        assert len(calls) == 1 and path not in calls
        assert git(root, "show-ref", "--verify", REVIEW, check=False).returncode


def test_every_initial_span_selects_minimax_depth():
    from collections import Counter
    from itertools import product

    width = path_edit.WIDTH
    graph = path_edit.recovery(None, "new/bin/tool")

    def rank(depth, anchors):
        counts = Counter()
        for i, j in anchors:
            a = i if i >= 0 else depth+i
            b = j if j >= 0 else depth+j
            counts[(a, b) if 0 <= a <= b < depth else None] += 1
        return max(counts.values()), counts[None], depth

    for start in range(width):
        for stop in range(start, width):
            anchors = list(product((start, start-width), (stop, stop-width)))
            expected = min(range(2, width), key=lambda depth: rank(depth, anchors))
            state, _ = path_edit.observe(graph, graph.fresh(),
                                         lambda x: "/".join(x.split("/")[start:stop+1]))
            assert (state["query"] != 0).sum() == expected


def test_generated_fixed_order_control():
    graph = path_edit.recovery(None, "new/bin/tool", adaptive=False)
    state, _ = path_edit.observe(graph, graph.fresh(), lambda x: x.split("/")[-1])
    assert (state["query"] != 0).sum() == path_edit.WIDTH-1
