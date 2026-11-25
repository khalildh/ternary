"""Opt-in ABI3 connects native pre-permissions and common CALL suspension."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.actor_ref import Config
from tfs.actor_v2 import Layout

@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    p=tmp_path_factory.mktemp('actor_stage1_control');src=p/'export.tern'
    cfg=Config(actors=2,inbox=2,context=64,calls=3,quantum=2)
    src.write_text('import actor_system as S\nimport actor_control as C\nfrom actor_control import Config\n'+
        f'let cfg=Config {{ actors:2,inbox:2,depth:{cfg.depth},context:64,work:{cfg.work},calls:3,quantum:2,turns:{cfg.turns} }}\n'+
        'S.export(S.build_stage1(cfg,20000,32,2),args()[0])\n')
    subprocess.run([sys.executable,'-m','tern',str(src),str(p)],cwd=ROOT,
                   env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')},capture_output=True,check=True)
    return WireGraph(p),cfg,Layout(20000,2,2)

class Replay:
    def __init__(self,compiled):
        self.graph,self.cfg,self.lay=compiled;self.n=self.cfg.size+7*self.cfg.actors
        self.state=np.zeros(self.n,np.int64);self.step([0,0,0,1,0])
    def step(self,event,gate=1,calls=0,bound=1,latent_error=0):
        out=self.graph.step(np.r_[self.state,event,gate,calls,bound,latent_error]);self.state=out[:self.n]
        return out
    def token(self,token,**kw):return self.step([16,-1,token,0,0],**kw)
    def suffix(self,out):return out[self.n+11:]

def test_common_body_and_completion_suspend_under_original_subject(compiled):
    r=Replay(compiled);L=r.lay.framing
    # Create another runnable actor; the CALL END will rotate to it.
    r.token(L.SPAWN);r.token(44);r.token(L.END)
    r.step([10,1,0,0,0])
    assert r.state[1]==0
    row=r.token(L.CALL);assert r.suffix(row)[2:5].tolist()==[1,0,0]
    for token in (45,L.SPAWN,L.THINK):
        if r.state[1]!=0:r.step([10,int(r.state[1]),0,0,0])
        row=r.token(token);assert r.suffix(row)[2:5].tolist()==[0,1,0]
    if r.state[1]!=0:r.step([10,int(r.state[1]),0,0,0])
    row=r.token(L.END);extra=r.suffix(row)
    assert extra[0]==0 and extra[4]==1 and extra[6]==3 and extra[9]==1
    assert row[r.cfg.at(0)]==6 and row[1]==1 and row[3]==1
    assert row[r.cfg.at(1)]==1  # literal SPAWN did not allocate another actor

def test_native_field_permission_prevents_actor_and_common_interception(compiled):
    r=Replay(compiled);L=r.lay.framing
    for token in (L.SPAWN,L.CALL,L.THINK,L.END):
        row=r.token(token,gate=0,calls=2)
        assert np.all(row[r.cfg.size:r.n]==0)
        assert np.all(r.suffix(row)[2:5]==0)
        assert row[0]==1 and row[3]==2
    assert r.state[2]==4  # raw native-field model work still accounted

def test_bound_profile_common_charge_and_direct_native_budget_mirror(compiled):
    r=Replay(compiled);L=r.lay.framing
    r.token(L.CALL,calls=3);r.token(42,calls=3)
    row=r.token(L.END,calls=3)
    assert row[r.n]==3 and r.suffix(row)[4]==0 and row[3]==3
    assert row[r.cfg.at(0)]==1
    r=Replay(compiled)
    assert r.suffix(r.token(L.CALL,bound=0))[2]==0
    r.token(42,bound=0);row=r.token(L.END,bound=0)
    assert row[r.n]==8 and row[3]==0 and r.suffix(row)[4]==0

def test_name_args_arena_spans_preserved_for_versioned_frontend(compiled):
    r=Replay(compiled);L=r.lay.framing
    r.token(L.CALL);r.token(42);r.token(L.ARGS);r.token(43);r.token(44)
    row=r.token(L.END);extra=r.suffix(row)
    assert extra[4]==1 and extra[6]==1 and extra[8]==2 and extra[9]==2

def test_refused_think_commits_work_with_compiled_named_reason(compiled):
    r=Replay(compiled);row=r.token(r.lay.framing.THINK,latent_error=111)
    assert row[r.n]==111 and row[2]==1 and row[r.cfg.at(0,3)]==3
    assert row[r.cfg.at(0,10):r.cfg.at(0,12)].tolist()==[5,111]
    assert row[3]==0

@pytest.mark.parametrize('change',[dict(calls=-1),dict(calls=4),dict(gate=2),dict(bound=-1),dict(latent_error=999)])
def test_invalid_bound_inputs_never_commit_token_work_or_call_count(compiled,change):
    r=Replay(compiled);row=r.token(r.lay.framing.CALL,**change)
    assert row[2]==0 and row[3]==0 and row[r.cfg.at(0,3)]==2
    assert row[r.n]>0 and row[r.n+10]==0

def test_common_backend_error_wakes_exact_waiting_subject_with_named_error(compiled):
    r=Replay(compiled);L=r.lay.framing
    r.token(L.CALL);r.token(42);r.token(L.END)
    assert r.state[r.cfg.at(0)]==6
    row=r.step([8,0,128,0,123],calls=1)
    assert row[r.cfg.at(0)]==1 and row[r.cfg.at(0,10):r.cfg.at(0,13)].tolist()==[5,123,0]
    # The already-ready actor cannot consume a duplicated physical completion.
    again=r.step([8,0,128,0,123],calls=1)
    assert again[r.n]>0 and again[3]==1

def test_final_answer_feed_ack_updates_cache_without_reopening_terminal_run(compiled):
    r=Replay(compiled);L=r.lay.framing
    r.token(L.ANSWER);r.token(42);row=r.token(L.END)
    assert row[5]==1
    length=int(row[r.cfg.at(0,3)])
    row=r.step([12,0,0,length,0])
    assert row[5]==1 and row[r.cfg.at(0,9)]==length and row[2]==3
    assert row[r.n+10]==0
