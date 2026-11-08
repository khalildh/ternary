"""Versioned retirement routing preserves zero-mask behavior and denied attempts."""
import os
import subprocess
import sys
import numpy as np
import pytest
from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph

@pytest.fixture(scope='module')
def graphs(tmp_path_factory):
    p=tmp_path_factory.mktemp('retired_route')
    names=('old','new','binding_old','binding_new','calls')
    for name in names:(p/name).mkdir()
    source=p/'export.tern'
    source.write_text('import skill_route as R\nimport skill_call_binding as B\nimport actor_calls as C\nlet a=args()\n'+
        'R.export(R.build(3,[0,1,2],[1,1,1],[0,0,0,1,0,0,0,0,0]),a[0]+"/old")\n'+
        'R.export(R.build_retired(3,[0,1,2],[1,1,1],[0,0,0,1,0,0,0,0,0]),a[0]+"/new")\n'+
        'B.export(B.build(3,4),a[0]+"/binding_old")\nB.export(B.build_retired(3,4),a[0]+"/binding_new")\n'+
        'C.export(C.build_checked(8,3,4,[1,1,1]),a[0]+"/calls")\n')
    proc=subprocess.run([sys.executable,'-m','tern',str(source),str(p)],cwd=ROOT,
        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire'),'TERN_NO_GPU':'1'},
        capture_output=True,text=True,timeout=30)
    assert proc.returncode==0,proc.stdout+proc.stderr
    result={name:WireGraph(p/name) for name in names}
    for name in ('old','new'):
        result[name].inputs=np.r_[result[name].inputs,np.load(p/name/'feature_w.npy')]
    return result

def row(start=0,op=0,role=0,token=100,owner=-1,mode=0,force=-1):
    explicit=np.array([owner,mode,-1,force,-1,token,role,1,0,0,0,-1,-1,-1,10,10,10,1,1,1],np.int64)
    return np.r_[explicit,[start,op,0,-1]]

def retired_step(graphs,old,retired=(1,0,0)):
    return graphs['new'].step(np.r_[old[:20],retired,old[20:]])

def test_zero_retirement_is_bit_exact_for_all_old_router_outputs(graphs):
    rng=np.random.default_rng(415)
    for _ in range(500):
        x=row(start=int(rng.integers(-1,3)),op=int(rng.integers(-1,5)),
              role=int(rng.integers(0,8)),token=int(rng.integers(0,5)),
              owner=int(rng.integers(-1,3)),mode=int(rng.integers(0,5)),force=int(rng.integers(-1,3)))
        x[2]=int(rng.integers(-1,8));x[4]=int(rng.integers(-1,3));x[7]=rng.integers(0,2)
        x[8:11]=rng.integers(0,2,size=3);x[11:14]=rng.integers(-1,8,size=3)
        x[14:17]=rng.integers(-1,11,size=3);x[17:20]=rng.integers(0,2,size=3)
        x[22]=rng.integers(0,2);x[23]=rng.integers(-1,3)
        old=graphs['old'].step(x);new=retired_step(graphs,x,(0,0,0))
        np.testing.assert_array_equal(new[:len(old)],old)
        np.testing.assert_array_equal(new[22:27],x[:5])
        assert new[27:].tolist()==[1,1,1]

def test_retired_opener_is_still_a_request_but_never_reaches_frontend_or_clock(graphs):
    x=row(start=0,op=2,owner=0,mode=2,force=0);x[2]=7;x[4]=0
    x[8:11]=1;x[11:14]=[7,8,9]
    out=retired_step(graphs,x)
    assert out[:6].tolist()==[1,0,0,2,-1,-1]
    assert out[10]==out[13]==out[16]==0
    assert out[22:27].tolist()==[-1,0,-1,-1,-1]
    assert out[27:].tolist()==[0,1,1]
    forced=retired_step(graphs,row(start=0,role=1,owner=0,mode=3,force=0))
    assert np.all(forced[:3]==0) and forced[10]==forced[13]==forced[16]==0

def test_bos_and_declared_reader_paths_also_freeze_retired_capability(graphs):
    bos=retired_step(graphs,row(start=-1,token=0))
    assert bos[10:13].tolist()==[0,1,1] and bos[13:16].tolist()==[0,1,1]
    x=row(start=-1,owner=1,mode=1);x[23]=1
    before=graphs['old'].step(x);after=retired_step(graphs,x)
    assert before[13]==1 and after[13]==0  # FS declared observer of cap1 is still retired
    assert after[6]==before[6]==1 and after[14]==before[14]
    assert after[22:27].tolist()==x[:5].tolist()  # unrelated owner/force is preserved

def test_retired_model_opener_is_exactly_one_charged_denial_with_original_op(graphs):
    calls=np.zeros(27,np.int64)
    calls=graphs['calls'].step(np.r_[calls,[0,3,2,0,0,4,1,1,-1,0]])[:27]
    route=retired_step(graphs,row(start=0,op=2))
    event=[-1,-1,-1,-1,0,0,-1,0,-1,-1,-1,1]
    command=np.r_[calls,route[:6],0,1,3,2,1,event,-1,-1,route[27:]]
    out=graphs['binding_new'].step(command)
    assert out[27:37].tolist()==[1,3,2,0,2,0,1,0,-1,0]
    result=graphs['calls'].step(out[:37])
    assert result[27:31].tolist()==[0,1,1,4]
    assert result[1]==1 and result[3:9].tolist()==[1,3,2,0,2,3]
    # Plain zero-retirement router output retains the original binding ABI.
    route=graphs['old'].step(row(start=1,op=-1))
    command=np.r_[calls,route[:6],0,1,3,2,1,event,-1,-1]
    np.testing.assert_array_equal(graphs['binding_new'].step(np.r_[command,[1,1,1]]),graphs['binding_old'].step(command))
