"""Protected native calculator returns become PR285 common decimal strings."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.calc import Layout,respond

@pytest.fixture(scope='module')
def graph(tmp_path_factory):
    p=tmp_path_factory.mktemp('calc_result');src=p/'export.tern'
    src.write_text('import actor_calc_result as R\nR.export(R.build('+str(list(range(20006,20016)))+
                   ',20018,20016,20017,'+str(list(range(1000,1256)))+',30000,64),args()[0])\n')
    subprocess.run([sys.executable,'-m','tern',str(src),str(p)],cwd=ROOT,
                   env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')},capture_output=True,check=True)
    return WireGraph(p)

class Replay:
    def __init__(self,graph):
        self.graph=graph;self.state=np.zeros(7,np.int64);self.arena=np.zeros(64,np.int64)
        self.step(0)
    def step(self,event,token=0,role=1,actor=1,epoch=2,ticket=3,cap=1,status=0,force=0,grant=1):
        out=self.graph.step(np.r_[self.state,event,role,actor,epoch,ticket,token,cap,status,force,grant])
        self.state=out[:7];count,offset=map(int,out[7:9]);self.arena[offset:offset+count]=out[9:9+count]
        return out

def test_decimal_negative_zero_and_not_exact_common_results(graph):
    lay=Layout(20000)
    for a,op,b in [(12,'add',34),(12,'sub',34),(99999999,'mul',99999999),(0,'mul',7),(7,'div',3),(7,'div',0),(84,'div',7)]:
        r=Replay(graph);call=[0,*lay.call(a,op,b)]
        tokens=respond(lay,call,len(call)-1)
        for token in tokens:r.step(1,token=token)
        status=2 if tokens[-1]==lay.ERR else 1
        # Merely seeing the terminal as next-force does not release a frame.
        before=r.state.copy();out=r.step(2,status=status,force=1)
        assert out[18]==0;np.testing.assert_array_equal(r.state,before)
        out=r.step(2,status=status)
        assert out[18]==1 and out[19]==30000+(11 if status==2 else 10)
        expected='not_exact' if status==2 else str({'add':lambda:a+b,'sub':lambda:a-b,'mul':lambda:a*b,'div':lambda:a//b}[op]())
        assert bytes((r.arena[:int(out[20])]-1000).tolist()).decode()==expected
        assert out[21:23].tolist()==[30009,7] and r.state[0]==0

@pytest.mark.parametrize('change',[dict(role=0),dict(role=2),dict(role=7),dict(actor=0),dict(epoch=3),dict(ticket=4),dict(grant=0)])
def test_untrusted_or_stale_result_source_cannot_write_or_finish(graph,change):
    r=Replay(graph);state=r.state.copy();out=r.step(1,token=20010,**change)
    np.testing.assert_array_equal(r.state,state)
    assert out[7]==0 and out[18]==0 and np.all(r.arena==0)

def test_cancel_retires_private_collector_and_no_later_result_is_published(graph):
    r=Replay(graph);r.step(1,token=20007);r.step(3,grant=0)
    assert r.state[0]==0
    assert r.step(1,token=20016)[18]==0
    assert r.step(2,status=1)[18]==0
