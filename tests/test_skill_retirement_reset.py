"""Monotonic compiled retirement changes matching ownership, not other caps."""
import os
import subprocess
import sys
import numpy as np
import pytest
from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph

@pytest.fixture(scope='module')
def graph(tmp_path_factory):
    p=tmp_path_factory.mktemp('retirement_reset');source=p/'export.tern'
    source.write_text('import skill_retirement as R\nR.export(R.build(3,[0,1,2],[(0,40),(1,50),(2,60)]),args()[0])\n')
    r=subprocess.run([sys.executable,'-m','tern',str(source),str(p)],cwd=ROOT,
        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire'),'TERN_NO_GPU':'1'},
        capture_output=True,text=True,timeout=30)
    assert r.returncode==0,r.stdout+r.stderr
    return WireGraph(p)

def row(owner=0):
    event=[-1,-1,-1,-1,0,0,owner,1,7,owner,owner,0]
    return np.r_[[0,0,0],[1,0,0],[owner,1,7,owner,owner],[1,100],event,[1,1,1],[1,0,1],[0,1,0]]

def test_matching_owner_force_event_and_frontend_are_cleared_without_resetting_others(graph):
    out=graph.step(row())
    assert out[:10].tolist()==[1,0,0,-1,0,-1,-1,-1,0,0]
    assert out[10:22].tolist()==[-1,-1,-1,-1,0,0,-1,0,-1,-1,-1,1]
    assert out[22:25].tolist()==[0,1,1] and out[25:28].tolist()==[0,0,1]
    assert out[28:].tolist()==[1,1,0,1,0,0,1]

def test_unrelated_current_owner_force_and_event_are_bit_exact(graph):
    x=row(owner=1);out=graph.step(x)
    np.testing.assert_array_equal(out[3:8],x[6:11])
    np.testing.assert_array_equal(out[8:10],x[11:13])
    np.testing.assert_array_equal(out[10:22],x[13:25])
    assert out[25:28].tolist()==[0,0,1] and out[-1]==1

def test_retirement_is_monotonic_and_zero_changes_preserve_control(graph):
    x=row(owner=1);x[:3]=[1,0,0];x[3:6]=0
    assert graph.step(x)[:3].tolist()==[1,0,0]
    x[:6]=0;out=graph.step(x)
    np.testing.assert_array_equal(out[3:10],x[6:13])
    np.testing.assert_array_equal(out[10:22],x[13:25])
    np.testing.assert_array_equal(out[22:31],x[25:34])
    assert out[-1]==1

def test_nonbit_request_has_no_valid_apply_witness(graph):
    x=row();x[3]=2
    assert graph.step(x)[-1]==0
