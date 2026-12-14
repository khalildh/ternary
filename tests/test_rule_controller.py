from itertools import product

import pytest

from tfs import numeric_edit, rule_monitor as monitor
from tfs.tensor_recurrence import Graph


def build(attempts=3):
    rules = [numeric_edit.train([(1, m), (2, 2*m)]) for m in (1, 2)]
    return monitor.controller(rules, (3, 7, 11), 0, attempts)


def tick(graph, state, slope):
    read = None if slope is None else lambda x: slope*x
    new, obs = monitor.advance(graph, state, read)
    return new, monitor.EVENTS[obs["event"].item()]


def test_reload_and_terminal_states(tmp_path):
    build().save(tmp_path / "retry")
    graph = Graph.load(tmp_path / "retry")
    state = graph.fresh()
    for slope, action, event, active, left in [
        (3, monitor.DISCOVER, "", 1, 2),
        (3, monitor.VERIFY, "learn", 3, 2),
        (2, monitor.VERIFY, "reuse", 2, 1),
        (2, monitor.ACCEPT, "", 2, 0),
        (4, monitor.ACCEPT, "", 2, 0),
    ]:
        state, actual = tick(graph, state, slope)
        assert (state["phase"], actual, state["active"], state["left"]) == (
            action, event, active, left)
    assert state["bank"][:state["used"]].tolist() == [[3, 7, 11], [6, 14, 22], [9, 21, 33]]


def test_failed_discovery_does_not_add_a_rule():
    graph = build(2)
    state, _ = tick(graph, graph.fresh(), 3)
    state, event = tick(graph, state, None)
    assert event == "inconclusive" and state["used"] == 2
    state, _ = tick(graph, state, 3)
    assert state["phase"] == monitor.STOP
    state, event = tick(graph, state, 1)
    assert state["phase"] == monitor.STOP and not event
    with pytest.raises(ValueError):
        build(0)


def test_all_two_attempt_traces():
    graph = build(2)
    for sequence in product((0, 1, 2, 3, None), repeat=3):
        state = graph.fresh()
        bank, active, left, phase = [1, 2], 0, 2, monitor.VERIFY
        for slope in sequence:
            state, _ = tick(graph, state, slope)
            if phase == monitor.VERIFY:
                left -= 1
                if slope == bank[active]:
                    phase = monitor.ACCEPT
                elif not left:
                    phase = monitor.STOP
                elif slope in bank:
                    active = bank.index(slope)
                else:
                    phase = monitor.DISCOVER
            elif phase == monitor.DISCOVER:
                if slope is not None:
                    if slope not in bank:
                        bank.append(slope)
                    active = bank.index(slope)
                phase = monitor.VERIFY
            assert (state["phase"], state["active"], state["used"], state["left"]) == (
                phase, active+1, len(bank), left)
        assert phase in (monitor.ACCEPT, monitor.STOP)
