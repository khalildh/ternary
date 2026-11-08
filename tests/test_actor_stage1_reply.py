"""Protected result banks materialize only after context and ownership checks."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.actor_ref import Config
from test_actor_reply import pending

@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    p=tmp_path_factory.mktemp('stage1_reply');src=p/'export.tern'
    cfg=Config(actors=3,inbox=2,context=64)
    src.write_text('import actor_reply as R\nfrom actor_control import Config\n'+
                  f'let c=Config {{ actors:3,inbox:2,depth:{cfg.depth},context:64,work:{cfg.work},calls:{cfg.calls},quantum:{cfg.quantum},turns:{cfg.turns} }}\n'+
                  'R.export(R.build_stage1(c,20000,[0],[2],64,192),args()[0])\n')
    subprocess.run([sys.executable,'-m','tern',str(src),str(p)],cwd=ROOT,
                   env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')},check=True,capture_output=True)
    return WireGraph(p),cfg

def test_result_body_uses_distinct_protected_space_and_no_context_alias(compiled):
    graph,cfg=compiled;n=cfg.size+7*cfg.actors
    state=pending(cfg,4,cfg.actors*cfg.context+7,3)
    out=graph.step(state)
    assert out[n:n+4].tolist()==[1,0,5,0]
    seg=out[n+5:].reshape(-1,4)
    assert seg[1].tolist()==[4,7,state[cfg.at(0,3)]+1,3]
    assert seg[0,1]==20010 and seg[2,1]==20009
    assert out[cfg.at(0,10)]==0 and out[cfg.at(0,3)]==state[cfg.at(0,3)]+5

@pytest.mark.parametrize('source,length,near_end',[(192+64,3,False),(192+63,2,False),(192+7,3,True)])
def test_cross_actor_result_and_context_overflow_fail_before_copy(compiled,source,length,near_end):
    graph,cfg=compiled;n=cfg.size+7*cfg.actors
    state=pending(cfg,4,source,length)
    if near_end:state[cfg.at(0,3)]=62
    out=graph.step(state)
    assert out[n]==0 and out[n+3]==5 and not out[n+5:].any()
