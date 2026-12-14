import pytest

from scripts.research.field_cpu.git_config_plan import REVIEW, git, head, repository
from scripts.research.field_cpu.git_discovery import discover
from scripts.research.field_cpu.path_requests import PROBES, TOOLS, evaluate, fixture, measure, migrate
from tfs.path_edit import WIDTH, export_rule, observe as advance, predict, recovery, train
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


def test_recover_all_ordered_tool_switches():
    _, options = discover()
    path = "dist/code/new/site.css"
    for initial in TOOLS:
        rule = train([(x, measure(initial, x)) for x in PROBES])
        for current in TOOLS:
            if initial == current:
                continue
            calls = []

            def observe(x):
                calls.append(x)
                return measure(current, x)

            with repository(fixture(path)) as root:
                base = head(root)
                assert migrate(root, rule, options, observe, attempts=2, probes=PROBES) == "created"
                assert calls == [path, *PROBES[:2], path]
                expected = f"[release]\n\tartifact = {measure(current, path)}\n[other]\n\tartifact = keep\n"
                assert git(root, "show", REVIEW+":service.conf").stdout == expected.encode()
                assert head(root) == base


def test_reloaded_controller_relearns_twice_and_stops(tmp_path):
    path = "out/bin/server"
    rule = train([(x, measure(TOOLS[0], x)) for x in PROBES])
    recovery(rule, path, PROBES, attempts=3).save(tmp_path / "controller")
    graph = Graph.load(tmp_path / "controller")
    state = graph.fresh()
    for mode in (1, 2):
        for i in range(3):
            state, obs = advance(graph, state, lambda x: measure(TOOLS[mode], x))
            assert bool(obs["replan"]) == (i == 2)
        assert predict(export_rule(state["hits"]), "new/bin/run") == measure(TOOLS[mode], "new/bin/run")
    state, obs = advance(graph, state, lambda x: measure(TOOLS[3], x))
    assert state["status"] == -1 and not obs["replan"]
    assert state["left"] == 0


def test_unsupported_or_ambiguous_probe_replies():
    path = "out/bin/server"
    rule = train([(x, measure(TOOLS[0], x)) for x in PROBES])
    graph = recovery(rule, path, ("a/b", "c/d"), attempts=2)
    state, _ = advance(graph, graph.fresh(), lambda x: "bin")
    for reply in ("b", "d"):
        state, obs = advance(graph, state, lambda x: reply)
        assert not obs["replan"]
    assert state["status"] == -1
    state, _ = advance(graph, graph.fresh(), lambda x: "bin")
    state, _ = advance(graph, state, lambda x: "invented")
    assert state["status"] == -1


@pytest.mark.parametrize("concurrent", [True, False])
def test_refuse_stale_or_unstable_review(concurrent):
    _, options = discover()
    path = "out/bin/server"
    rule = train([(x, measure(TOOLS[0], x)) for x in PROBES])
    with repository(fixture(path)) as root:
        calls = []

        def observe(x):
            calls.append(x)
            if concurrent and len(calls) == 2:
                git(root, "commit", "--allow-empty", "-m", "Concurrent update")
            return measure(TOOLS[1 if concurrent or len(calls) < 4 else 2], x)

        status = migrate(root, rule, options, observe, attempts=2)
        assert status == ("refused" if concurrent else "rejected")
        assert git(root, "show-ref", "--verify", REVIEW, check=False).returncode
        assert len(calls) == 4
