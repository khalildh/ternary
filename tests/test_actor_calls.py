"""Logical calls count starts/complete attempts, not forced token transitions."""
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
N = 27

@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    path = tmp_path_factory.mktemp("actor_calls")
    proc = subprocess.run([sys.executable,"-m","tern",str(ROOT/'examples/wire/actor_calls_export.tern'),str(path)],
        cwd=ROOT,capture_output=True,text=True,timeout=60)
    assert proc.returncode == 0,proc.stdout+proc.stderr
    return WireGraph(path)

class Replay:
    def __init__(self,graph):
        self.graph,self.state = graph,np.zeros(N,np.int64)
        self.step(0)
    def step(self,event,actor=0,epoch=1,cap=0,op=0,role=0,control=1,schema=1,ticket=-1,status=0):
        out = self.graph.step(np.r_[self.state,event,actor,epoch,cap,op,role,control,schema,ticket,status])
        self.state = out[:N]
        return out[N:]


def test_native_start_then_arbitrary_forced_or_opaque_tokens_never_charge(graph):
    r=Replay(graph)
    assert r.step(1).tolist()[:4] == [1,1,1,0]
    for role in [1,2,3,4,5,6,7]:
        out=r.step(1,role=role)
        assert out[0] == 0 and out[2] == 0 and r.state[1] == 1
    assert r.step(1,control=0)[2] == 0
    assert r.step(3,ticket=1,status=1)[3] == 0
    assert r.state[8] == 2


def test_common_bad_unknown_and_disabled_attempts_count_once_no_dispatch(graph):
    r=Replay(graph)
    assert r.step(2,schema=0).tolist()[:4] == [0,1,1,4]
    assert r.step(2,cap=-1,op=-1,schema=0).tolist()[:4] == [0,2,1,3]
    assert r.step(2,cap=2).tolist()[:4] == [0,3,1,3]
    assert r.step(2,cap=1).tolist()[:4] == [1,4,1,0]
    assert r.step(2,cap=1).tolist()[:4] == [0,-1,0,2]
    assert r.state[1] == 4 and r.state[2] == 5


def test_common_adapter_reuses_exact_accepted_ticket_without_second_charge(graph):
    r=Replay(graph);r.step(2,cap=1,op=2)
    for _ in range(5):
        assert r.step(5,cap=1,op=2,role=5,ticket=1).tolist()[:4] == [1,1,0,0]
    assert r.state[1] == 1
    for change in [dict(actor=1),dict(epoch=2),dict(cap=0),dict(op=1),dict(ticket=2),dict(role=0)]:
        args=dict(cap=1,op=2,role=5,ticket=1);args.update(change)
        assert r.step(5,**args)[3] == 5
    r.step(3,cap=1,op=2,ticket=1,status=1)
    assert r.step(5,cap=1,op=2,role=5,ticket=1)[0] == 0


def test_op_hint_resolution_terminal_correlation_and_actor_cancellation(graph):
    r=Replay(graph)
    r.step(1,actor=0,cap=1,op=-1)
    assert r.step(6,cap=1,op=2,ticket=1)[3] == 0
    assert r.state[7] == 2 and r.state[1] == 1
    assert r.step(6,cap=1,op=3,ticket=1)[3] == 5
    assert r.step(3,cap=1,op=2,ticket=1,epoch=2,status=1)[3] == 5
    r.step(1,actor=1,cap=3)
    r.step(1,actor=0,cap=0)
    out=r.step(4,actor=0)
    assert out[4:].tolist() == [1,0,3,0]
    assert r.state[8] == 4 and r.state[14] == 1 and r.state[20] == 4
    assert r.step(3,cap=1,op=2,ticket=1,status=1)[3] == 5
    assert r.step(3,actor=1,cap=3,ticket=2,status=2)[3] == 0
