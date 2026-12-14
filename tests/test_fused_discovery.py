import random

import numpy as np

from tfs import numeric_edit, rule_monitor as monitor
from tfs.tensor_recurrence import Graph

CHECKS = (5, 11, 16)
POOL = (2, 4, 3, 7, 9, 12, 19, 23)
RULES = tuple(numeric_edit.train([(1, m), (2, 2*m)]) for m in (1, 2))


def separate(controller, read):
    state = controller.fresh()
    events = []
    while state["phase"].item() in (monitor.VERIFY, monitor.DISCOVER):
        if state["phase"].item() == monitor.VERIFY:
            state, obs = monitor.advance(controller, state, read)
        else:
            try:
                rule, _ = numeric_edit.discover(POOL, read)
            except ValueError:
                state, obs = monitor.advance(controller, state, None)
            else:
                state, obs = monitor.advance(controller, state, lambda x: numeric_edit.predict(rule, x))
        if obs["event"].item():
            events.append(monitor.EVENTS[obs["event"].item()])
    return state, events


def fused(graph, read):
    state = graph.fresh()
    events = []
    for _ in range(3*len(CHECKS) + 2*4):
        state, obs = graph(dict(state, reply=read(state["probe"].item())))
        if obs["write"].item():
            rule = numeric_edit.export_predictor(obs)
            assert [numeric_edit.predict(rule, x) for x in CHECKS] == (
                state["bank"][state["active"]-1].tolist())
        if obs["event"].item():
            events.append(monitor.EVENTS[obs["event"].item()])
        if obs["replan"].item():
            assert state["phase"] == monitor.VERIFY and state["index"] == 0
        if state["probe"] == -1:
            assert state["phase"] in (monitor.ACCEPT, monitor.STOP)
            return state, events
    raise AssertionError("controller exceeded its measurement budget")


def test_reloaded_fused_graph_matches_split_controllers(tmp_path):
    monitor.fused_controller(RULES, CHECKS, 0, 3, POOL).save(tmp_path / "combined")
    graph = Graph.load(tmp_path / "combined")
    outer = monitor.controller(RULES, CHECKS, 0, 3)
    rng = random.Random(552)
    for _ in range(120):
        changes = {0: rng.randrange(1, 6)}
        for i in rng.sample(range(1, 17), rng.randrange(5)):
            changes[i] = rng.randrange(1, 6)
        bad = rng.randrange(18)
        seen = []

        def read(x):
            t = len(seen)
            seen.append(x)
            slope = changes[max(i for i in changes if i <= t)]
            return slope*x + int(t == bad)

        expected, events = separate(outer, read)
        trace = seen.copy()
        seen.clear()
        actual, observed = fused(graph, read)
        assert (seen, observed) == (trace, events)
        for key in ("bank", "active", "used", "phase", "left"):
            np.testing.assert_array_equal(actual[key], expected[key])


def test_failed_search_resets_history_before_second_search():
    graph = monitor.fused_controller(RULES, CHECKS, 0, 3, POOL)
    calls = []

    def read(x):
        calls.append(x)
        return x*x if len(calls) <= 7 else 3*x

    state, events = fused(graph, read)
    assert events == ["inconclusive", "learn"]
    assert state["phase"] == monitor.ACCEPT
    assert calls[-3:] == list(CHECKS)
    again, obs = graph(dict(state, reply=999))
    assert not obs["write"] and not obs["replan"]
    for key in state:
        np.testing.assert_array_equal(state[key], again[key])


def test_out_of_range_prediction_cannot_enter_cache():
    graph = monitor.fused_controller(RULES[:1], (5, 11, 999999), 0, 2, POOL)
    state, events = fused(graph, lambda x: min(999999, 2*x))
    assert events == ["inconclusive"]
    assert state["used"] == 1 and state["phase"] == monitor.STOP
