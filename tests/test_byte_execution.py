import shutil

import numpy as np
import pytest

from scripts.research.field_cpu.byte_execution import drive, evaluate
from tfs.byte_execution import compile_execution
from tfs.byte_program import decoder
from tfs.channel_program import identify
from tfs.tensor_recurrence import Graph


def reverse(data):
    return data[::-1]


def learn(*readers):
    graph = decoder(4, packed=True)
    return [identify(graph, read) for read in readers]


def test_reload_and_route_after_wrong_and_missing_replies(tmp_path):
    rules = learn(bytes.upper, reverse)
    graph = compile_execution(rules, [0, 1], budget=4)
    graph.save(tmp_path / "exec")
    calls = []

    def invoke(slot, data):
        calls.append((slot, data))
        if len(calls) == 1:
            return b""
        if len(calls) == 2:
            return data[::-1]
        return (bytes.upper, reverse)[slot](data)

    output, count = drive(Graph.load(tmp_path / "exec"), invoke, b"abcd")
    assert (output, count) == (b"DCBA", 4)
    assert calls == [(0, b"abcd"), (1, b"abcd"), (0, b"abcd"), (1, b"ABCD")]


def test_matching_reply_at_last_call_and_no_partial_output():
    rules = learn(bytes.upper, reverse)
    graph = compile_execution(rules, [0, 1], budget=2)
    assert drive(graph, lambda i, x: (bytes.upper, reverse)[i](x), b"abcd") == (b"DCBA", 2)
    assert drive(graph, lambda i, x: x.upper(), b"abcd") == (None, 2)
    assert drive(graph, lambda i, x: None, b"abcd") == (None, 2)


def test_learn_mapping_from_unexpected_effects():
    rules = learn(bytes.upper, reverse)
    graph = compile_execution(rules, [0, 1, 1, 1], budget=5)
    slots = []

    def invoke(slot, data):
        slots.append(slot)
        return (reverse, bytes.upper)[slot](data)

    assert drive(graph, invoke, b"abcd") == (b"DCBA", 5)
    assert slots == [0, 1, 0, 0, 0]
    slots.clear()
    retry = compile_execution(rules, [0, 1, 1, 1], budget=5, reroute=False)
    assert drive(retry, invoke, b"abcd") == (None, 5)
    assert slots == [0]*5


def test_ambiguous_evidence_and_zero_budget():
    rules = learn(bytes.upper, reverse)
    graph = compile_execution(rules, [0], budget=1)
    state = graph.fresh()
    state["data"][:] = ord("A")
    state, _ = graph(state)
    state["reply"][:] = ord("A")
    state["available"][:] = 1
    state, _ = graph(state)
    np.testing.assert_array_equal(state["possible"][0], [1, 1])
    for program, result in (([], b"abcD"), ([0], None)):
        graph = compile_execution(rules, program, budget=0)
        assert drive(graph, None, b"abcD") == (result, 0)
    with pytest.raises(ValueError, match="unsupported"):
        compile_execution(rules, [-1], budget=1)


@pytest.mark.skipif(not all(shutil.which(x, path="/usr/bin:/bin") for x in ("magick", "tr")),
                    reason="requires ImageMagick 7 and coreutils")
def test_live_switches_and_loss():
    rows = evaluate(trials=3)["results"]
    assert rows[0]["calls"] == rows[0]["retry_calls"] == [4]*3
    assert all(r["wrong"] == 0 and r["correct"]+r["stopped"] == 3 for r in rows)
    assert rows[2]["correct"] > 0
    assert rows[-1]["stopped"] == 3 and rows[-1]["calls"] == [32]*3
