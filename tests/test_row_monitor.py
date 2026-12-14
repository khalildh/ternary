from itertools import permutations

import pytest

from tfs.pipeline_monitor import encode_trace, row_monitor
from tfs.tensor_recurrence import Graph
from scripts.research.field_cpu.tool_drift import Agent


def test_learn_reverse_slice_after_reload(tmp_path):
    row_monitor(1, 8).save(tmp_path / "rows")
    graph = Graph.load(tmp_path / "rows")
    def pair(x, y):
        return encode_trace([b"\n".join(s.encode() for s in word)+b"\n" for word in (x, y)], 8)

    state = dict(first=pair("abcdef", "edc"), second=pair("wxyz", "y"))
    for value, retry in [("dggcc", 0), ("dgacc", 1), ("dggc", 1)]:
        state["current"] = pair("acccggda", value)
        assert graph(state)[1]["retry"].item() == retry
    state["first"] = state["second"] = pair("aaaa", "aaa")
    state["current"] = pair("aaaa", "aaa")
    assert graph(state)[1]["retry"].item()


def test_rows_preserve_blank_records_and_exact_bytes():
    encoded = encode_trace([b"\n\r\n\n", b"\r\n\n"], 4)
    assert encoded.tolist() == [[1, 2, 1, 0], [2, 1, 0, 0]]
    for blob in (b"", b"abc", b"\n"*5):
        with pytest.raises(ValueError):
            encode_trace([blob], 4)


def test_repeat_and_reassign():
    agent = Agent("rows")
    for layout in permutations(range(3)):
        def invoke(slot, data):
            rows = data.splitlines(keepends=True)
            return b"".join((rows[::-1], rows[1:], sorted(rows))[layout[slot]])

        for data in (b"x\n"*12, b"h\na\na\nd\nh\nb\nb\ni\ne\n"):
            assert agent.answer(invoke, data) == b"".join(data.splitlines(keepends=True)[2:-1])


@pytest.mark.parametrize("persistent", [True, False])
def test_interior_corruption(persistent):
    agent = Agent("rows")
    payload = b"u\nf\nb\nk\nv\nh\ni\na\nd\n"
    injected = False
    def invoke(slot, data):
        nonlocal injected
        rows = data.splitlines(keepends=True)
        result = (rows[::-1], rows[1:], sorted(rows))[slot]
        if data == payload and (persistent or not injected):
            result[4] = b"bad\n"
            injected = True
        return b"".join(result)

    assert agent.answer(invoke, payload) == (None if persistent else b"b\nk\nv\nh\ni\na\n")
    assert agent.counts["retries"] == 1
