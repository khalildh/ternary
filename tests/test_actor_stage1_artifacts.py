import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.actor_ref import Config
from tfs.actor_stage1 import export_control
from test_actor_reply import pending

@pytest.fixture(scope='module')
def artifacts(tmp_path_factory):
    p=tmp_path_factory.mktemp('stage1_artifacts')/'compiled';cfg=Config(actors=3,inbox=2,context=64)
    meta=export_control(p,cfg,20000,np.arange(1000,1256,dtype=np.int64),[44,45],[(0,2)])
    return p,cfg,meta,WireGraph(p/'reply_src')

def test_explicit_unbound_profile_named_errors_and_old_namespace(artifacts):
    p,cfg,meta,graph=artifacts
    assert meta['version']==3 and not meta['advertised'] and not meta['runtime_bound']
    assert meta==json.loads((p/'actor_stage1.json').read_text())
    for name,digest in meta['files'].items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest
    n=cfg.size+7*cfg.actors;table=np.load(p/'table.npy')
    for code,text in [(110,'unsupported_latent'),(111,'latent_budget'),(112,'no_committed_token_or_stale_numeric_binding'),(123,'not_exact'),(999,'error')]:
        out=graph.step(pending(cfg,5,code));segments=out[n+5:].reshape(-1,4)
        assert out[n]==1 and out[n+2]==len(text)+2
        assert segments[0,1]==20011 and segments[2,1]==20009
        space,start,dest,length=segments[1]
        assert space==2 and bytes((table[start:start+length]-1000).tolist()).decode()==text

def test_private_result_space_copy_keeps_prompt_namespace_and_avoids_context_alias(artifacts,tmp_path):
    p,cfg,meta,graph=artifacts;n=cfg.size+7*cfg.actors
    state=pending(cfg,4,192+7,3);out=graph.step(state)
    np.save(tmp_path/'plan.npy',out)
    src=tmp_path/'copy.tern';src.write_text('import actor_stage1_memory as M\nlet a=args()\n'+
        'let plan=load_tensor(a[0]+"/plan.npy","int64",1)\nlet arena=zeros("int64",[192])-1\n'+
        'let table=zeros("int64",[1])\nlet prompt=tensor([11,12],"int64")\nlet results=zeros("int64",[192])\n'+
        'results[7]=70000\nresults[8]=20001\nresults[9]=90000\nlet dims=tensor([192,1,2,192],"int64")\n'+
        f'launch(M.copy_segments,10,plan,arena,table,prompt,results,{n+5},10,64,dims)\n'+
        'save_tensor(a[0]+"/actual.npy",arena)\n')
    proc=subprocess.run([sys.executable,'-m','tern',str(src),str(tmp_path)],cwd=ROOT,
                        env={**os.environ,'TERN_PATH':str(ROOT/'examples'),'TERN_DEVICE':'cpu','TERN_NO_GPU':'1'},
                        capture_output=True,text=True,timeout=30)
    assert proc.returncode==0,proc.stdout+proc.stderr
    actual=np.load(tmp_path/'actual.npy');dest=int(out[n+4])
    assert actual[dest:dest+5].tolist()==[20010,70000,20001,90000,20009]
    assert np.count_nonzero(actual!=-1)==5
