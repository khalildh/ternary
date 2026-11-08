import json
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.actor_external import signed_result_profile,manifest

@pytest.fixture(scope='module')
def graph(tmp_path_factory):
    p=tmp_path_factory.mktemp('signed_result');source=p/'export.tern'
    source.write_text('import actor_signed_result as R\nR.export(R.build(),args()[0])\n')
    subprocess.run([sys.executable,'-m','tern',str(source),str(p)],cwd=ROOT,
                   env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')},check=True,capture_output=True)
    return WireGraph(p)

def result(graph,status=2,flags=0,length=0,handle=91):
    cells=np.zeros(25,np.int64);cells[6]=status;cells[16]=flags;cells[11]=length;cells[19]=handle;cells[24]=91
    return graph.step(cells).tolist()

def test_optional_profile_keeps_generic_schema_pin():
    assert manifest()['sha256']=='7e5bb3bad20db560170289a8f89761ee4bc7632d2f4a0c3f32684fbc6f6d4555'
    p=signed_result_profile()
    assert p['live_binding'] is False and p['allowed_flags']==[0,1,3]
    assert p==json.loads((ROOT/'docs/actor_signed_result_v1.json').read_text())

def test_known_exact_and_inexact_partial_stream_results(graph):
    assert result(graph,status=1,length=64)==[1,0,1,-1,0]
    assert result(graph,flags=1)==[1,1,1,91,0]
    assert result(graph,flags=3)==[1,1,0,91,0]
    for status in range(2,7):assert result(graph,status=status)==[1,0,1,-1,0]

@pytest.mark.parametrize('change',[dict(flags=2),dict(flags=4),dict(flags=-1),dict(status=0),dict(status=7),
                                  dict(status=1,flags=1),dict(length=1),dict(handle=92)])
def test_invalid_profile_never_reuses_bound_stream(graph,change):
    actual=result(graph,**change)
    assert actual[0]==0 and actual[2]==0 and actual[3]==91 and actual[4]>0
