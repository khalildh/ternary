"""Compiled common integer/enum conversion into existing native calculator ABI."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.actor_registry import definition,export_common_parser
from tfs.act_rt import calc_tool,tool_id
from tfs.calc import Layout
from test_actor_json_call import parse

@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    path=tmp_path_factory.mktemp('common_calc');legacy=calc_tool()
    record=definition(legacy.name,legacy.description,legacy.params,legacy.returns,1,-1,operation_field='op')
    assert record['id']==tool_id(legacy)
    source=path/'parser';meta=export_common_parser([record],source)
    parser=(WireGraph(source),meta);symbols=meta['symbols']
    target=path/'adapter';target.mkdir();program=target/'compile.tern'
    program.write_text('import actor_calc_adapter as A\nlet a=args()\n'+
        f'A.export(A.build(8,{[symbols.index(key) for key in ("a","b","op")]},{[symbols.index(op) for op in ("add","sub","mul","div")]},20000),a[0])\n')
    proc=subprocess.run([sys.executable,'-m','tern',str(program),str(target)],cwd=ROOT,
        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')},capture_output=True,text=True,timeout=60)
    assert proc.returncode==0,proc.stdout+proc.stderr
    return parser,WireGraph(target)

class Replay:
    def __init__(self,compiled,a,b,op):
        parser,self.graph=compiled;self.parsed=parse(parser,dict(tool='calc',arguments=dict(a=a,op=op,b=b)))
        self.state=np.zeros(25,np.int64);self.op=-1
    def step(self,event=1,grant=1,ticket=1,actor=0,epoch=1,terminal=0):
        p=self.parsed;f=p['state'][13:71]
        out=self.graph.step(np.r_[self.state,event,p['valid'],1,self.op,actor,epoch,grant,ticket,f[7],f[10:58],terminal])
        self.state=out[:25];plan=out[25:]
        if event==4:self.op=int(plan[6])
        return plan


def test_decimal_conversion_and_operation_resolution_match_native_protocol(compiled):
    rng=np.random.default_rng(209)
    cases=[(0,0),(1,10),(99999999,99999999),(10000000,1),(10001001,90909090)]
    cases.extend(tuple(map(int,pair)) for pair in rng.integers(0,100000000,size=(50,2)))
    layout=Layout(20000)
    for a,b in cases:
        for index,op in enumerate(('add','sub','mul','div')):
            r=Replay(compiled,a,b,op);preview=r.step(4,grant=0,ticket=-1)
            assert preview[0]==0 and preview[6]==index and r.state[0]==0
            plan=r.step(0);tokens=[]
            for _ in range(25):
                if plan[0]==3:break
                assert plan[0]==1 and plan[5:10].tolist()==[1,index,1,0,1]
                tokens.append(int(plan[1]));plan=r.step()
            else:raise AssertionError('adapter exceeded bounded native call length')
            assert tokens==layout.call(a,op,b)
            assert r.step(2,terminal=1)[0]==4


@pytest.mark.parametrize('a,b',[(-1,0),(0,-1),(100000000,1),(1,2147483647)])
def test_backend_operand_range_fails_before_native_opener(compiled,a,b):
    r=Replay(compiled,a,b,'add');preview=r.step(4,grant=0)
    assert preview[0]==5 and preview[10]==2
    start=r.step(0)
    assert start[0]==5 and start[10]==2 and r.state[0]==0


def test_stale_ticket_cannot_advance_digit_stream(compiled):
    r=Replay(compiled,123,456,'mul');r.step(4,grant=0);r.step(0);before=r.state.copy()
    assert r.step(ticket=2)[0]==5
    np.testing.assert_array_equal(r.state,before)
    assert r.step()[1]==20007  # first digit1, no accidental advance past it


def test_forced_return_poll_preserves_program_and_exact_ticket(compiled):
    r=Replay(compiled,12,34,'add');r.step(4,grant=0);plan=r.step(0)
    before=r.state.copy()
    np.testing.assert_array_equal(r.step(5),plan)
    np.testing.assert_array_equal(r.state,before)
    for _ in range(12):
        if plan[0]==3:break
        plan=r.step()
    assert plan[0]==3
    before=r.state.copy()
    np.testing.assert_array_equal(r.step(5),plan)
    assert r.step(5,ticket=2)[0]==5
    np.testing.assert_array_equal(r.state,before)
