import os
import subprocess
import sys

import numpy as np

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph

CPU_ENV=os.environ|{'TERN_NO_GPU':'1','TERN_DEVICE':'cpu'}


def test_actual_selected_ipv4_maps_only_to_private_pinned_fixture(tmp_path):
    # Export all physical fixture weights as well: the target must agree with
    # the actual RunContext bindings, not an unrelated host endpoint table.
    for name in ('context','validator','system','target','finish'):(tmp_path/name).mkdir()
    p=subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/skill_provider_fixture_export.tern'),
        str(tmp_path),'333'],cwd=ROOT,env=CPU_ENV,capture_output=True,text=True,timeout=120)
    assert p.returncode==0,p.stdout+p.stderr
    target=WireGraph(tmp_path/'target')
    for actor in (0,1):
        assert target.step([1,actor,1,1,0,0,0,0,0]).tolist()==[1,actor*2+1,actor*10+11]
        assert target.step([2,actor,1,1,1,93,184,216,34]).tolist()==[1,actor*2+2,actor*10+12]
    good=np.array([2,0,1,1,1,93,184,216,34])
    for index,value in ((0,3),(1,2),(1,-1),(2,2),(3,0),(4,0),(5,127),(8,35)):
        bad=good.copy();bad[index]=value
        assert target.step(bad).tolist()==[0,-1,-1]
    finish=WireGraph(tmp_path/'finish')
    cfg=np.load(tmp_path/'config.npy');ns,ls,pn=map(int,cfg[[9,10,8]])
    core=np.zeros(ns,np.int64);core[0]=1;core[8]=6
    ledger=np.zeros(ls,np.int64);ledger[:3]=1,1,2;ledger[3:9]=1,0,1,7,0,2
    slots=np.zeros(pn,np.int64)
    tail=np.array([0,1,1,7,0,333,1,-1,0,-1,-1,-1,7,1,0,-1,0,-1,-1,-1,1])
    row=np.r_[core,ledger,slots,tail]
    assert finish.step(row).tolist()==[1,8,0,0,0,0]
    at=ns+ls+pn
    for index,value in ((8,0),(ns+8,1),(at+1,2),(at+2,2),(at+5,332),(at+6,0),(at+7,7),(at+8,1),(at+13,2)):
        bad=row.copy();bad[index]=value
        assert finish.step(bad)[0]==0
