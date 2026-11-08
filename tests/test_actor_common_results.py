"""Composite protected results retain original subject, capability and op."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    path = tmp_path_factory.mktemp('common_result_bank')
    source = path/'export.tern'
    calc = [*range(21006, 21016), 21018, 21016, 21017]
    source.write_text('import actor_common_result as R\nR.export(R.build(20000,'+str(calc)+','+
                      str(list(range(1000, 1256)))+',30000,256,8,16,128),args()[0])\n')
    result = subprocess.run([sys.executable, '-m', 'tern', str(source), str(path)], cwd=ROOT,
                            env={**os.environ, 'TERN_PATH': str(ROOT/'examples/wire'), 'TERN_NO_GPU': '1'},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout+result.stderr
    return WireGraph(path)


class Replay:
    def __init__(self, graph):
        self.graph = graph
        self.state, self.bank = np.zeros(20, np.int64), np.zeros(8*256, np.int64)

    def step(self, event, cap=0, op=0, token=0, status=0, actor=3, epoch=2, ticket=1,
             role=1, grant=1, force=0, terminal_cap=None, native_error=0):
        command = [event, role, actor, epoch, ticket, token, cap if terminal_cap is None else terminal_cap,
                   status, force, grant, op, native_error, cap]
        out = self.graph.step(np.r_[self.state, command])
        self.state = out[:20]
        count, offset = map(int, out[20:22])
        assert 0 <= count <= 32 and 0 <= offset <= len(self.bank)-count
        self.bank[offset:offset+count] = out[22:22+count]
        return out

    def text(self, out):
        actor, length = int(out[61]), int(out[56])
        return bytes((self.bank[actor*256:actor*256+length]-1000).tolist()).decode('utf8')


def test_interleaved_capabilities_share_no_collector_history_and_publish_original_subject(compiled):
    r = Replay(compiled)
    r.step(0)
    r.step(1, token=20010)
    out = r.step(2, status=1)
    assert out[54] == 1 and r.text(out) == 'new:0'
    assert out[60:70].tolist() == [8, 3, 1024+3*256, 5, 0, 3, 2, 1, 0, 0]
    fs_before = r.state[:12].copy()
    r.step(0, cap=1, ticket=2)
    for token in (21010, 21012, 21016):
        r.step(1, cap=1, token=token, ticket=2)
    out = r.step(2, cap=1, status=1, ticket=2)
    assert out[54] == 1 and r.text(out) == '46'
    assert out[60:70].tolist() == [8, 3, 1024+3*256, 2, 0, 3, 2, 2, 1, 0]
    np.testing.assert_array_equal(r.state[:12], fs_before)
    assert np.all(r.bank[:3*256] == 0) and np.all(r.bank[4*256:] == 0)


def test_calc_application_error_and_operation_binding(compiled):
    r = Replay(compiled)
    r.step(0, cap=1, op=3)
    before = r.state.copy()
    assert r.step(1, cap=1, op=0, token=21017)[20] == 0
    assert r.step(2, cap=1, op=0, status=2)[54] == 0
    np.testing.assert_array_equal(r.state, before)
    r.step(1, cap=1, op=3, token=21017)
    out = r.step(2, cap=1, op=3, status=2)
    assert r.text(out) == 'not_exact' and out[59] == 123
    assert out[60:70].tolist() == [8, 3, 1024+3*256, 9, 123, 3, 2, 1, 1, 3]


def test_second_open_and_foreign_epoch_cannot_steal_active_result(compiled):
    r = Replay(compiled)
    r.step(0, op=1)
    before = r.state.copy()
    assert r.step(0, cap=1, ticket=2)[54] == 0
    np.testing.assert_array_equal(r.state, before)
    assert r.step(1, op=1, token=20006, actor=4)[20] == 0
    assert r.step(1, op=1, token=20006, epoch=3)[20] == 0
    np.testing.assert_array_equal(r.state, before)
    r.step(1, op=1, token=20006)
    for byte in '😀<|act_call|><|fs_end|>'.encode():
        r.step(1, op=1, token=1000+byte)
    r.step(1, op=1, token=20007)
    out = r.step(2, op=1, status=1)
    assert r.text(out) == '😀<|act_call|><|fs_end|>'


def test_cancelled_or_disabled_capability_never_publishes(compiled):
    for cap in (7, 11, 13, 14):
        r = Replay(compiled)
        before = r.state.copy()
        assert r.step(0, cap=cap)[54] == 0
        np.testing.assert_array_equal(r.state, before)
    r = Replay(compiled)
    r.step(0, op=1)
    r.step(1, op=1, token=20006)
    r.step(3, op=1, grant=0)
    assert r.state[0] == r.state[12] == 0
    assert r.step(1, op=1, token=20007)[20] == 0
    assert r.step(2, op=1, status=1)[54] == 0


def test_actual_frontend_abort_maps_to_original_subject_error(compiled):
    r = Replay(compiled)
    r.step(0)
    out = r.step(2, status=2, native_error=106)
    assert r.text(out) == 'tool_history_budget' and out[54] == 1
    assert out[60:65].tolist() == [8, 3, 1024+3*256, 19, 130]


def test_generic_bank_copy_kernel_uses_compiled_address_without_touching_other_actors(compiled, tmp_path):
    r = Replay(compiled)
    r.step(0)
    write = r.step(1, token=20010)
    np.save(tmp_path/'write.npy', write)
    source = tmp_path/'copy.tern'
    source.write_text('import actor_common_results as R\nlet a=args()\n'+
                      'let out=load_tensor(a[0]+"/write.npy","int64",1)\nlet bank=zeros("int64",[2048])-1\n'+
                      'launch(R.write,1,out,bank,20,len(bank))\nsave_tensor(a[0]+"/bank.npy",bank)\n')
    proc = subprocess.run([sys.executable, '-m', 'tern', str(source), str(tmp_path)], cwd=ROOT,
                          env={**os.environ, 'TERN_PATH': str(ROOT/'examples'), 'TERN_NO_GPU': '1', 'TERN_DEVICE': 'cpu'},
                          capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, proc.stdout+proc.stderr
    bank = np.load(tmp_path/'bank.npy')
    assert bytes((bank[3*256:3*256+5]-1000).tolist()) == b'new:0'
    assert np.count_nonzero(bank != -1) == 5
