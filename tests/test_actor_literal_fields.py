"""Explicit opt-in actor literal framing; legacy build() stays unchanged."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph

@pytest.fixture(scope='module')
def graph(tmp_path_factory):
    path=tmp_path_factory.mktemp('actor_literal')
    source=path/'compile.tern'
    source.write_text('import actor_parser as P\nlet a=args()\nP.export(P.build_literal(1000,64),a[0])\n')
    proc=subprocess.run([sys.executable,'-m','tern',str(source),str(path)],cwd=ROOT,
        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')},capture_output=True,text=True,timeout=60)
    assert proc.returncode == 0,proc.stdout+proc.stderr
    return WireGraph(path)


@pytest.mark.parametrize('opener',[1003,1006])  # spawn and answer

def test_actor_and_runtime_markers_are_literal_payload_until_own_end(graph,opener):
    state=np.zeros(6,np.int64)
    body=[1000,1001,1002,1003,1004,1005,1006,1007,1008,1010,1011,1012,1013,1014,1015,16]
    for position,token in enumerate([opener,*body]):
        out=graph.step(np.r_[state,position,token]);state=out[:6]
        assert out[6] == 0 and out[8] == 0
    out=graph.step(np.r_[state,len(body)+1,1009])
    assert out[6] == 1 and out[7] == opener-1000 and out[9:11].tolist() == [1,len(body)]
    assert not out[:6].any()


def test_call_separator_is_explicit_once_and_body_controls_are_data(graph):
    state=np.zeros(6,np.int64)
    tape=[1001,4,5,1002,1003,1001,1007,1002,1000,1010,1009]
    for position,token in enumerate(tape):
        out=graph.step(np.r_[state,position,token]);state=out[:6]
    assert out[6] == 1 and out[7] == 1 and out[8] == 0
    assert out[9:14].tolist() == [1,2,4,6,2]


def test_own_end_is_delimiter_and_plain_byte_spelling_is_literal(graph):
    state=np.zeros(6,np.int64)
    # Ordinary base IDs spelling the marker text are data; raw END closes.
    tape=[1003,*b'<|act_end|>',1009]
    for position,token in enumerate(tape):
        out=graph.step(np.r_[state,position,token]);state=out[:6]
    assert out[6] == 1 and out[10] == len(b'<|act_end|>')


def test_literal_profile_is_composed_into_actual_actor_controller(tmp_path):
    source=tmp_path/'compile.tern'
    source.write_text('''import actor_system as S
from actor_control import Config
let a=args()
let cfg=Config { actors: 2, inbox: 2, depth: 2, context: 128, work: 256, calls: 8, quantum: 64, turns: 1000 }
S.export(S.build_literal_v2(cfg,1000,64,1),a[0])
''')
    out=tmp_path/'graph';out.mkdir()
    proc=subprocess.run([sys.executable,'-m','tern',str(source),str(out)],cwd=ROOT,
        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')},capture_output=True,text=True,timeout=60)
    assert proc.returncode == 0,proc.stdout+proc.stderr
    net=WireGraph(out);n=64;state=np.zeros(n,np.int64)
    result=net.step(np.r_[state,0,0,0,1,0]);state=result[:n]
    for token in [1003,1001,1007,1010,1016,1018,1009,1005]:
        result=net.step(np.r_[state,16,-1,token,0,0]);state=result[:n]
        assert result[n] == 0
    assert state[0] == 2 and state[1] == 1 and state[8] == 2
    # Slot stride21; child's task is five raw actor-looking payload tokens.
    assert state[8+21+5] == 5
    for token in [1006,1003,1007,1010,1018,1009]:
        result=net.step(np.r_[state,16,-1,token,0,0]);state=result[:n]
        assert result[n] == 0
    assert state[8+21] == 3 and state[8] == 1
