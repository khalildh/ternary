"""Exact native FS outcomes become bounded, protected common result bytes."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.ref import Layout, Spec


@pytest.fixture(scope='module')
def graph(tmp_path_factory):
    path = tmp_path_factory.mktemp('fs_common_results')
    source = path/'export.tern'
    source.write_text('import actor_fs_result as R\nR.export(R.build(20000,'+
                      str(list(range(1000, 1256)))+',30000,256,8,16),args()[0])\n')
    result = subprocess.run([sys.executable, '-m', 'tern', str(source), str(path)], cwd=ROOT,
                            env={**os.environ, 'TERN_PATH': str(ROOT/'examples/wire'), 'TERN_NO_GPU': '1'},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout+result.stderr
    return WireGraph(path)


def encoded(text):
    return [1000+b for b in text.encode('utf8')]


class Replay:
    def __init__(self, graph, op, ticket=1):
        self.graph, self.op, self.ticket = graph, op, ticket
        self.state, self.arena = np.zeros(12, np.int64), np.zeros(256, np.int64)
        self.step(0)

    def step(self, event, token=0, role=1, actor=1, epoch=2, ticket=None, cap=0, status=0, force=0, grant=1, op=None, native_error=0):
        out = self.graph.step(np.r_[self.state, event, role, actor, epoch,
                                   self.ticket if ticket is None else ticket, token,
                                   cap, status, force, grant, self.op if op is None else op, native_error])
        self.state = out[:12]
        count, offset = map(int, out[12:14])
        assert 0 <= count <= 32 and 0 <= offset <= 256-count
        self.arena[offset:offset+count] = out[14:14+count]
        return out

    def body(self, out):
        return bytes((self.arena[:int(out[48])]-1000).tolist()).decode('utf8')

    def finish(self, tokens):
        for token in tokens:
            self.step(1, token=token)
        status = 2 if tokens[-1] == 20009 else 1  # native NONE is an OK terminal, common not_found is separate
        before = self.state.copy()
        assert self.step(2, status=status, force=1)[46] == 0
        np.testing.assert_array_equal(self.state, before)
        return self.step(2, status=status)


def native(spec, call):
    want = None
    for token in call:
        want = spec.feed(token)
    result = []
    while want is not None:
        result.append(want)
        want = spec.feed(want)
    return result


def json_path(text):
    # Unicode reference formatting is independent of the circuit's byte lookup.
    out = '"'
    for char in text:
        if ord(char) < 32:
            out += '\\u'+format(ord(char), '04x')
        elif char in ('"', '\\'):
            out += '\\'+char
        else:
            out += char
    return out+'"'


def test_stateful_write_read_list_delete_empty_and_missing_match_fs_reference(graph):
    lay = Layout(20000, path_slots=64)
    spec = Spec(lay)
    spec.feed(0)
    paths = ['é\x00"\\\n', 'emoji😀', '<|fs_end|><|act_call|>']
    bodies = ['', '😀<|act_spawn|><|calc|><|fs_end|>', 'data']
    ticket = 1
    for index, (path, body) in enumerate(zip(paths, bodies)):
        r = Replay(graph, 0, ticket)
        out = r.finish(native(spec, [lay.WRITE, *encoded(path), lay.TEXT, *encoded(body), lay.END]))
        assert out[46:52].tolist() == [1, 30010, len(f'new:{index}'), 30009, 7, 0]
        assert r.body(out) == f'new:{index}'
        ticket += 1
    for path, body in zip(paths, bodies):
        r = Replay(graph, 1, ticket)
        out = r.finish(native(spec, [lay.READ, *encoded(path), lay.END]))
        assert out[46] == 1 and out[47] == 30010 and out[51] == 0
        assert r.body(out) == body
        ticket += 1
    r = Replay(graph, 2, ticket)
    out = r.finish(native(spec, [lay.LIST, lay.END]))
    expected = [{'index': i, 'path': path} for i, path in enumerate(paths)]
    canonical = '['+','.join('{"index":'+str(i)+',"path":'+json_path(path)+'}' for i, path in enumerate(paths))+']'
    assert r.body(out) == canonical
    assert json.loads(r.body(out)) == expected
    r = Replay(graph, 3, ticket+1)
    out = r.finish(native(spec, [lay.DELETE, *encoded(paths[1]), lay.END]))
    assert r.body(out) == 'deleted:1'
    r = Replay(graph, 1, ticket+2)
    out = r.finish(native(spec, [lay.READ, *encoded(paths[1]), lay.END]))
    assert r.body(out) == 'not_found' and out[47] == 30011 and out[51] == 128
    # Empty file above is success with length0; missing is an explicit error.


def test_overwrite_index31_and_deleted_slots_keep_native_outcomes(graph):
    for token, op, expected in [(20041, 0, 'new:31'), (20073, 0, 'ok:31'), (20138, 3, 'deleted:31')]:
        r = Replay(graph, op)
        out = r.finish([token])
        assert r.body(out) == expected and out[51] == 0
    r = Replay(graph, 2)
    assert r.body(r.finish([20007])) == '[]'


def test_result_budget_fails_without_truncation_or_write_past_private_arena(graph):
    r = Replay(graph, 1)
    r.step(1, token=20006)
    for token in encoded('x'*257):
        r.step(1, token=token)
    assert r.state[5] == 2
    r.step(1, token=20007)
    out = r.step(2, status=1)
    assert r.body(out) == 'result_budget' and out[47] == 30011 and out[51] == 126
    assert out[48] == len('result_budget')


def test_list_escapes_all_control_bytes_and_rejects_out_of_order_slots(graph):
    text = ''.join(chr(b) for b in range(32))
    r = Replay(graph, 2)
    out = r.finish([20074, *encoded(text), 20007])
    assert r.body(out) == '[{"index":0,"path":'+json_path(text)+'}]'
    r = Replay(graph, 2)
    out = r.finish([20075, *encoded('a'), 20074, *encoded('b'), 20007])
    assert r.body(out) == 'native_protocol' and out[51] == 125


@pytest.mark.parametrize('native_error', range(100, 107))
def test_consumed_frontend_abort_without_visible_error_token_is_projected(graph, native_error):
    r = Replay(graph, 0)
    before = r.state.copy()
    assert r.step(2, status=2, native_error=native_error, force=1)[46] == 0
    np.testing.assert_array_equal(r.state, before)
    out = r.step(2, status=2, native_error=native_error)
    assert r.body(out) == ('tool_history_budget' if native_error == 106 else 'filesystem_error')
    assert out[51] == (130 if native_error == 106 else 127)


@pytest.mark.parametrize('change', [dict(role=0), dict(role=2), dict(role=3), dict(role=7),
                                   dict(actor=0), dict(epoch=3), dict(ticket=2), dict(grant=0), dict(op=2)])
def test_untrusted_or_stale_result_tokens_cannot_write_or_finish(graph, change):
    r = Replay(graph, 1)
    before = r.state.copy()
    out = r.step(1, token=20006, **change)
    np.testing.assert_array_equal(r.state, before)
    assert out[12] == out[46] == 0 and np.all(r.arena == 0)
    assert r.step(2, status=1, **change)[46] == 0


def test_native_failure_and_cancelled_collector_never_publish_stale_success(graph):
    r = Replay(graph, 0)
    out = r.finish([20009])
    assert r.body(out) == 'filesystem_error' and out[51] == 127
    assert r.step(2, status=2)[46] == 0  # one-shot publication
    r = Replay(graph, 1)
    r.step(1, token=20006)
    r.step(1, token=encoded('x')[0])
    r.step(3, grant=0)
    assert r.state[0] == 0 and r.step(1, token=20007)[46] == 0
    assert r.step(2, status=1)[46] == 0
