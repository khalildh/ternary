"""Native continuation/terminal arbitration is a compiled decision."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph

@pytest.fixture(scope='module')
def clock(tmp_path_factory):
    path=tmp_path_factory.mktemp('backend_clock')
    src=path/'export.tern'
    src.write_text('import actor_backend_clock as B\nB.export(B.build(18),args()[0])\n')
    subprocess.run([sys.executable,'-m','tern',str(src),str(path)],cwd=ROOT,
                   env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')},check=True,capture_output=True)
    return WireGraph(path)

def step(graph,kind=3,force=0,token=177155,status=0,cap=0):
    p=np.array([kind,177147,4,2,7,0,0,1,0,1,0,0],np.int64)
    stable=np.r_[[(1 if token>>i&1 else -1) for i in range(18)],force,1-force,0]
    event=np.array([-1,-1,-1,cap if status else -1,status,0,-1,0,-1,-1,-1,1])
    return graph.step(np.r_[p,stable,event])

def test_forced_id_decoded_and_polled_without_advancing_adapter(clock):
    assert step(clock,force=1).tolist()==[1,177155,1,4,2,7,5,0,0]

def test_success_requires_consumed_terminal_and_no_post_force(clock):
    assert step(clock,status=1).tolist()==[4,177147,5,4,2,7,2,1,0]
    assert step(clock,status=1,force=1)[0]==1
    assert step(clock,status=1,cap=1)[0]==5
    assert step(clock,status=0)[8]==6

def test_early_error_and_regular_micro_ops(clock):
    assert step(clock,kind=2,status=2)[[0,6,7]].tolist()==[4,2,2]
    assert step(clock,kind=2).tolist()==[2,177147,5,4,2,7,1,0,0]
