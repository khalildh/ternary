"""Compiled precommit policy/accounting; numeric latent math remains separate."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
N = 11

@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    path=tmp_path_factory.mktemp('latent_control')
    proc=subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/actor_latent_control_export.tern'),str(path)],
        cwd=ROOT,capture_output=True,text=True,timeout=60)
    assert proc.returncode == 0,proc.stdout+proc.stderr
    return WireGraph(path)

class Replay:
    def __init__(self,graph):
        self.graph,self.state=graph,np.zeros(N,np.int64)
        self.step(0);self.step(3)
    def step(self,event=1,actor=0,epoch=1,token=107,role=0,idle=1,owner=-1,force=0,pos=10,work=1,ready=1,numeric_pos=None):
        out=self.graph.step(np.r_[self.state,event,actor,epoch,token,role,idle,owner,force,pos,work,ready,pos if numeric_pos is None else numeric_pos])
        self.state=out[:N]
        return dict(ctrl=out[N:N+8],intercept=out[N+8],commit=out[N+9],refusal=out[N+10],work=out[N+11],reset=out[N+12])


def test_success_has_no_commit_and_refusal_preserves_committed_think_semantics(graph):
    r=Replay(graph)
    first=r.step()
    assert first['ctrl'].tolist() == [1,0,0,1,1,1,1,6]
    assert [first[k] for k in ['intercept','commit','refusal','work']] == [1,0,0,1]
    assert r.step()['ctrl'][3] == 2
    refused=r.step()
    assert refused['ctrl'][0] == 0 and refused['ctrl'][2] == 111
    assert [refused[k] for k in ['intercept','commit','refusal','work']] == [1,1,1,1]
    assert r.state[1] == 2  # refusal is work, not a successful latent step
    r.step(2)
    assert r.state[4] == 0 and r.state[5] == 2  # any actual commit resets k only
    assert r.step()['ctrl'][0] == 1
    r.step(2)
    assert r.step()['ctrl'][2] == 111  # actor-total budget remains exhausted


def test_private_actor_k_totals_global_budget_and_revision(graph):
    r=Replay(graph);r.step();r.step()
    r.step(3,actor=1)
    out=r.step(actor=1)
    assert out['ctrl'].tolist() == [1,1,0,1,1,3,3,6]
    assert r.state[4] == 2 and r.state[8] == 1
    assert r.step(actor=1)['ctrl'][0] == 1
    r.step(2,actor=0)
    assert r.step()['ctrl'][2] == 111  # run total exhausted even though k reset


@pytest.mark.parametrize('change',[dict(role=1),dict(role=2),dict(role=3),dict(role=4),dict(role=5),dict(role=7),
    dict(idle=0),dict(owner=0),dict(force=1),dict(token=108)])
def test_forced_opaque_field_or_other_tokens_are_committed_not_intercepted(graph,change):
    r=Replay(graph);before=r.state.copy();out=r.step(**change)
    assert out['intercept'] == 0 and out['commit'] == 1 and out['refusal'] == 0
    np.testing.assert_array_equal(r.state,before)


def test_latent_reencode_is_not_a_real_commit_and_invalid_position_work_refuse(graph):
    r=Replay(graph);r.step();before=r.state.copy()
    assert r.step(2,role=6)['work'] == 0
    assert r.step(1,role=6)['commit'] == 0
    np.testing.assert_array_equal(r.state,before)
    assert r.step(pos=0)['ctrl'][2] == 112
    assert r.step(ready=0)['ctrl'][2] == 112
    assert r.step(numeric_pos=9)['ctrl'][2] == 112
    out=r.step(work=0)
    assert out['work'] == 0 and out['commit'] == 0 and out['ctrl'][2] == 114


def test_cancelled_epoch_is_tombstoned_and_new_actor_binding_resets_numeric(graph):
    r=Replay(graph);r.step();r.step(4)
    assert r.step()['ctrl'][2] == 113
    assert r.step(3,epoch=1)['reset'] == 0  # never resurrect the same epoch
    assert r.step(3,epoch=2)['reset'] == 1
    out=r.step(epoch=2)
    assert out['ctrl'][0] == 1 and out['ctrl'][3:6].tolist() == [1,1,2]


def test_missing_numeric_capability_commits_refused_think(tmp_path,monkeypatch):
    program=tmp_path/'unsupported.tern'
    program.write_text('import actor_latent_control as L\nlet a=args()\nL.export(L.build(2,107,2,3,4,false),a[0])\n')
    target=tmp_path/'graph';target.mkdir()
    proc=subprocess.run([sys.executable,'-m','tern',str(program),str(target)],cwd=ROOT,
        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')},capture_output=True,text=True,timeout=60)
    assert proc.returncode == 0,proc.stdout+proc.stderr
    out=Replay(WireGraph(target)).step()
    assert out['ctrl'][0] == 0 and out['ctrl'][2] == 110 and out['commit'] == 1 and out['refusal'] == 1
