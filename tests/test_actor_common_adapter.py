"""Typed argument dispatch and pre-admission semantic bounds in circuit weights."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.calc import Layout


@pytest.fixture(scope='module')
def graph(tmp_path_factory):
    path = tmp_path_factory.mktemp('common_typed_adapter')
    source = path/'export.tern'
    source.write_text('import actor_common_adapter as A\nA.export(A.build([0,1,2,3,4],[10,11,12,13],20000,21000,4096,512),args()[0])\n')
    proc = subprocess.run([sys.executable, '-m', 'tern', str(source), str(path)], cwd=ROOT,
                          env={**os.environ, 'TERN_PATH': str(ROOT/'examples/wire'), 'TERN_NO_GPU': '1'},
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stdout+proc.stderr
    return WireGraph(path)


class Replay:
    def __init__(self, graph, cap, op, args):
        self.graph, self.cap, self.op, self.args = graph, cap, op, args
        self.state = np.zeros(35, np.int64)

    def step(self, event, grant=1, ticket=7, status=0, cap=None, op=None):
        fields = np.zeros((8, 6), np.int64)
        if self.args:
            fields[:len(self.args)] = self.args
        command = np.r_[event, 1, self.cap if cap is None else cap, self.op if op is None else op,
                        3, 2, grant, ticket, len(self.args), fields.ravel(), status]
        out = self.graph.step(np.r_[self.state, command])
        self.state = out[:35]
        return out[35:]


def calc(graph, a=12, b=34, symbol=10):
    return Replay(graph, 1, -1, [[2, 1, a, 0, 0, -1], [3, 1, b, 0, 0, -1], [4, 2, 0, 0, 3, symbol]])


def test_calc_preview_resolves_operation_without_grant_or_state_update(graph):
    for index in range(4):
        r = calc(graph, symbol=10+index)
        before = r.state.copy()
        plan = r.step(4, grant=0, ticket=-1)
        assert plan[[0, 5, 6, 7, 8, 9, 10]].tolist() == [0, 1, index, -1, 3, 2, 0]
        np.testing.assert_array_equal(r.state, before)
        r.op = index
        plan = r.step(0)
        transcript = []
        for _ in range(25):
            if plan[0] == 3:
                break
            assert plan[0] == 1
            transcript.append(int(plan[1]))
            assert plan[5:10].tolist() == [1, index, 7, 3, 2]
            plan = r.step(1)
        else:
            raise AssertionError('unbounded decimal conversion')
        assert transcript == Layout(21000).call(12, ('add', 'sub', 'mul', 'div')[index], 34)
        before = r.state.copy()
        np.testing.assert_array_equal(r.step(5), plan)
        np.testing.assert_array_equal(r.state, before)
        assert r.step(2, status=1)[0] == 4


def test_fs_preview_and_execution_preserve_empty_string_and_exact_byte_spans(graph):
    r = Replay(graph, 0, 0, [[0, 2, 0, 12, 2, -1], [1, 2, 0, 100, 0, -1]])
    before = r.state.copy()
    preview = r.step(4, grant=0, ticket=-1)
    assert preview[[0, 5, 6, 8, 9, 10]].tolist() == [0, 0, 0, 3, 2, 0]
    np.testing.assert_array_equal(r.state, before)
    plan = r.step(0)
    expected = [(1, 20000, 0, 0), (2, 0, 12, 2), (1, 20003, 0, 0),
                (2, 0, 100, 0), (1, 20004, 0, 0), (3, 0, 0, 0)]
    for index, (kind, token, offset, length) in enumerate(expected):
        assert plan[0] == kind
        if kind == 1:
            assert plan[1] == token
        if kind == 2:
            assert plan[2:5].tolist() == [4, offset, length]
        assert plan[5:10].tolist() == [0, 0, 7, 3, 2]
        if index < len(expected)-1:
            plan = r.step(1)
    assert r.step(2, status=1)[0] == 4


@pytest.mark.parametrize('path_len,text_len', [(65, 1), (1, 513), (0, 1)])
def test_fs_limits_are_checked_before_admission_without_native_mutation(graph, path_len, text_len):
    r = Replay(graph, 0, 0, [[0, 2, 0, 0, path_len, -1], [1, 2, 0, 100, text_len, -1]])
    before = r.state.copy()
    plan = r.step(4, grant=0, ticket=-1)
    assert plan[0] == 5 and plan[10] == 121
    np.testing.assert_array_equal(r.state, before)


def test_semantic_operand_errors_unknown_caps_and_disabled_cross_owner_do_not_execute(graph):
    r = calc(graph, a=-1)
    assert r.step(4, grant=0)[10] == 124
    assert np.all(r.state == 0)
    r = Replay(graph, 7, 0, [])
    assert r.step(4, grant=0)[10] == 120
    assert np.all(r.state == 0)
    r = calc(graph)
    r.op = int(r.step(4, grant=0)[6])
    r.step(0)
    before = r.state.copy()
    assert r.step(5, cap=0)[10] == 129
    np.testing.assert_array_equal(r.state, before)
    assert r.step(0)[10] == 125
    np.testing.assert_array_equal(r.state, before)


def test_cancel_retires_program_without_accepting_late_native_result(graph):
    r = calc(graph)
    r.op = int(r.step(4, grant=0)[6])
    r.step(0)
    assert r.step(3, grant=0)[11] == 3
    assert r.state[0] == r.state[10] == 0
    assert r.step(2, status=1)[0] == 0
