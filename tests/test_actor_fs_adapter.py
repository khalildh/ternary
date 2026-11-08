"""Typed common fields become native TOKEN/SPAN plans in compiled weights."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from test_actor_json_call import parser,parse

@pytest.fixture(scope='module')
def adapter(tmp_path_factory,parser):
    path=tmp_path_factory.mktemp('common_fs_adapter');symbols=parser[1]['symbols']
    source=path/'compile.tern';source.write_text('import actor_fs_adapter as A\nlet a=args()\n'+
        f'A.export(A.build(8,{symbols.index("path")},{symbols.index("text")},20000,4096),a[0])\n')
    proc=subprocess.run([sys.executable,'-m','tern',str(source),str(path)],cwd=ROOT,
        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')},capture_output=True,text=True,timeout=60)
    assert proc.returncode == 0,proc.stdout+proc.stderr
    return WireGraph(path)

class Replay:
    def __init__(self,net,parsed,op=0):
        self.net,self.state=net,np.zeros(10,np.int64);self.parsed=parsed;self.op=op
    def step(self,event=1,grant=1,ticket=7,actor=1,epoch=2,terminal=0):
        p=self.parsed;f=p['state'][13:71]
        out=self.net.step(np.r_[self.state,event,p['valid'],0,self.op,actor,epoch,grant,ticket,f[7],f[10:58],terminal])
        self.state=out[:10]
        return out[10:]


def test_real_json_ir_preserves_utf8_and_controls_as_native_spans(parser,adapter):
    path='é/<|fs_end|>';text='😀<|act_spawn|><|fs_read|>'
    parsed=parse(parser,dict(tool='fs.write',arguments=dict(path=path,text=text)))
    r=Replay(adapter,parsed);plan=r.step(0)
    plans=[plan.copy()]
    for _ in range(5):plans.append(r.step().copy())
    assert [int(p[0]) for p in plans]==[1,2,1,2,1,3]
    assert [int(plans[i][1]) for i in (0,2,4)]==[20000,20003,20004]
    assert plans[1][2]==4 and plans[1][4]==len(path.encode())
    assert plans[3][2]==4 and plans[3][4]==len(text.encode())
    assert all(p[5:10].tolist()==[0,0,7,1,2] for p in plans)
    before=r.state.copy();assert r.step()[0]==5
    np.testing.assert_array_equal(r.state,before)
    done=r.step(2,terminal=1)
    assert done[0]==4 and done[11]==1 and r.state[0]==0


@pytest.mark.parametrize('op,open_token,expected',[ (1,20001,[1,2,1,3]),(2,20002,[1,1,3]),(3,20106,[1,2,1,3]) ])
def test_read_list_delete_programs_are_weight_selected(parser,adapter,op,open_token,expected):
    # Parser production schemas for these operations are separately instantiated;
    # the adapter consumes the same typed path IR and immutable accepted op.
    parsed=parse(parser,dict(tool='fs.write',arguments=dict(path='file',text='')))
    r=Replay(adapter,parsed,op=op);plan=r.step(0);plans=[plan]
    for _ in range(len(expected)-1):plans.append(r.step())
    assert [int(p[0]) for p in plans]==expected and plans[0][1]==open_token
    assert plans[-2][1]==20004


@pytest.mark.parametrize('change',[dict(grant=0),dict(ticket=8),dict(actor=0),dict(epoch=3)])
def test_stale_binding_freezes_replay_and_never_reissues_a_token(parser,adapter,change):
    parsed=parse(parser,dict(tool='fs.write',arguments=dict(path='f',text='data')))
    r=Replay(adapter,parsed);r.step(0);before=r.state.copy()
    assert r.step(**change)[0]==5
    np.testing.assert_array_equal(r.state,before)
    assert r.step()[0]==2  # fresh exact witness advances to the original path span


@pytest.mark.parametrize('path',['','x'*65])
def test_native_fs64_path_bound_rejects_before_any_opener(parser,adapter,path):
    parsed=parse(parser,dict(tool='fs.write',arguments=dict(path=path,text='ok')))
    r=Replay(adapter,parsed);plan=r.step(0)
    assert plan[0]==5 and r.state[0]==0


def test_cancel_invalidates_adapter_without_needing_a_stale_ticket(parser,adapter):
    parsed=parse(parser,dict(tool='fs.write',arguments=dict(path='f',text='data')))
    r=Replay(adapter,parsed);r.step(0)
    done=r.step(3,grant=0)
    assert done[0]==4 and done[11]==3 and r.state[0]==0


def test_native_error_aborts_mid_field_without_replaying_the_rest(parser,adapter):
    parsed=parse(parser,dict(tool='fs.write',arguments=dict(path='f',text='data')))
    r=Replay(adapter,parsed);r.step(0);r.step()
    done=r.step(2,terminal=2)
    assert done[0]==4 and done[11]==2 and r.state[0]==0


def test_poll_preserves_active_plan_and_requires_same_live_ticket(parser,adapter):
    parsed=parse(parser,dict(tool='fs.write',arguments=dict(path='f',text='data')))
    r=Replay(adapter,parsed);plan=r.step(0).copy();state=r.state.copy()
    np.testing.assert_array_equal(r.step(5),plan)
    np.testing.assert_array_equal(r.state,state)
    assert r.step(5,ticket=8)[0]==5
    np.testing.assert_array_equal(r.state,state)
