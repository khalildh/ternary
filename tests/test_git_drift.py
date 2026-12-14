import pytest

from scripts.research.field_cpu.active_numeric import MODES, measure
from scripts.research.field_cpu.config_requests import EXAMPLES
from scripts.research.field_cpu.git_config_plan import REVIEW, git, head, repository
from scripts.research.field_cpu.git_discovery import discover
from scripts.research.field_cpu.git_drift import CHECKS, evaluate, guarded_proposal
from tfs import numeric_edit, rule_monitor
from tfs.edit_language import extend, train
from tfs.tensor_recurrence import Graph


def test_monitor_reload_and_ambiguity(tmp_path):
    double = numeric_edit.train([(1, 2), (2, 4)])
    add = numeric_edit.train([(1, 6), (2, 7)])
    graph = rule_monitor.compile_monitor([double, add], CHECKS)
    graph.save(tmp_path / "monitor")
    graph = Graph.load(tmp_path / "monitor")
    assert rule_monitor.check(graph, 0, lambda x: 2*x) == (True, 0)
    assert rule_monitor.check(graph, 0, lambda x: x+5) == (False, 1)
    assert rule_monitor.check(graph, 1, lambda x: x+6) == (False, -1)
    duplicate = rule_monitor.compile_monitor([double, double], CHECKS)
    assert rule_monitor.check(duplicate, 0, lambda x: 2*x) == (False, -1)
    with pytest.raises(ValueError):
        rule_monitor.check(graph, 0, lambda x: -1)


def test_hidden_changes_and_reuse():
    rows = evaluate()
    assert len(rows) == 9
    for row in rows:
        assert row["correct"] == 4
        assert row["events"] == ["learn", "learn"] + [
            "reuse" if row["delay"] == 0 else "reconfirm"]*2


def test_persistent_switch_refuses_publication():
    _, options = discover()
    grammar = train(extend(EXAMPLES, "size capacity", ("measure", "capacity")))
    rules = tuple(numeric_edit.train([(x, measure(mode, x)) for x in (2, 4)]) for mode in MODES[:2])
    seen = []

    def observe(x):
        mode = 1 - len(seen)//len(CHECKS) % 2
        seen.append(x)
        return measure(MODES[mode], x)

    before = b"[client]\n\tbuffer = 13\n"
    with repository(before) as root:
        base = head(root)
        status, _, _, events = guarded_proposal(
            root, grammar, "size buffer and rename client to service", options, observe, rules, 0)
        assert status == "unstable" and events == ["reuse", "reuse"]
        assert len(seen) == 3*len(CHECKS)
        assert head(root) == base
        assert git(root, "show-ref", "--verify", REVIEW, check=False).returncode


def test_concurrent_commit_during_relearning():
    _, options = discover()
    grammar = train(extend(EXAMPLES, "size capacity", ("measure", "capacity")))
    initial = numeric_edit.train([(2, 8), (4, 16)])
    with repository(b"[client]\n\tbuffer = 13\n") as root:
        seen = []

        def observe(x):
            if len(seen) == len(CHECKS):
                git(root, "commit", "--allow-empty", "-m", "Concurrent update")
            seen.append(x)
            return 9*x

        status, _, _, events = guarded_proposal(
            root, grammar, "size buffer and rename client to service", options, observe, (initial,), 0)
        assert status == "refused" and events == ["learn"]
        assert git(root, "log", "-1", "--format=%s").stdout.strip() == b"Concurrent update"
        assert git(root, "show-ref", "--verify", REVIEW, check=False).returncode
