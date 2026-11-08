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
    meta=export_control(p,cfg,20000,np.arange(1000,1256,dtype=np.int64),[44,45],[(0,2)],
                        namespace_actors=8,namespace_counts=9,latent_capable=True,kmax=2,actor_latent_limit=3,run_latent_limit=3)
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

def test_precommit_gate_uses_current_actor_parser_cache_and_work_witnesses(artifacts):
    p,cfg,meta,_=artifacts;graph=WireGraph(p/'gate_src')
    state=pending(cfg,0);state[cfg.at(0,9)]=state[cfg.at(0,3)]
    assert graph.step(np.r_[state,0]).tolist()==[0,1,1,1,1,0,10,10,1]
    # A pending opaque append must be fed before a new action can be selected.
    unfed=state.copy();unfed[cfg.at(0,9)]-=1
    assert graph.step(np.r_[unfed,0])[[3,4,8]].tolist()==[0,0,0]
    field=state.copy();field[cfg.size]=2
    assert graph.step(np.r_[field,0])[[2,3,5]].tolist()==[0,0,2]
    for role in (2,3,4,5,6,7):assert graph.step(np.r_[state,role])[3]==0
    full=state.copy();full[cfg.at(0,3)]=full[cfg.at(0,9)]=64
    assert graph.step(np.r_[full,0])[[3,4,8]].tolist()==[0,1,0]
    exhausted=state.copy();exhausted[2]=cfg.work
    assert graph.step(np.r_[exhausted,0])[[3,4,8]].tolist()==[0,0,0]

def test_retirement_emits_each_allocated_terminal_actor_once(artifacts):
    p,cfg,meta,_=artifacts;graph=WireGraph(p/'lifecycle_src')
    state=pending(cfg,0);state[cfg.at(1)]=5;state[cfg.at(2)]=3
    first=graph.step(np.r_[np.zeros(3,np.int64),state])
    assert first[:4].tolist()==[0,1,1,2] and first[4:8].tolist()==[1,1,2,1]
    again=graph.step(np.r_[first[:3],state]);assert again[3]==0
    state[cfg.at(0)]=4
    final=graph.step(np.r_[again[:3],state]);assert final[3:6].tolist()==[1,0,1]
    budget=pending(cfg,0);budget[5]=2
    stopped=graph.step(np.r_[np.zeros(3,np.int64),budget])
    assert stopped[:4].tolist()==[1,1,1,3]

def test_bounded_controller_preserves_prepared_eight_handle_count_namespace(artifacts):
    p,cfg,meta,reply=artifacts;n=cfg.size+7*cfg.actors
    assert meta['namespace_actors']==8 and meta['namespace_counts']==9
    row=reply.step(pending(cfg,3));segments=row[n+5:].reshape(-1,4)
    assert segments[1,1]==20000+16+8+2  # two running children; count IDs never shift to runtime capacity3
    system=WireGraph(p/'system_src');state=pending(cfg,0)
    row=system.step(np.r_[state,16,-1,20000+16+7,0,0,1,0,0,0])
    assert row[n]==101  # unused prepared handle7 remains reserved, not prose

def test_actor_sampling_mask_is_separate_conditional_and_keeps_call_unbound(artifacts):
    p,cfg,meta,_=artifacts;graph=WireGraph(p/'mask_src')
    state=pending(cfg,0);state[cfg.at(0,9)]=state[cfg.at(0,3)]
    out=graph.step(np.r_[state,-1,0,0]);assert len(out)==35 and out[:2].tolist()==[1,0]
    deny=out[2:]
    assert deny[[0,4,5,6,7,8]].tolist()==[0]*6
    assert deny[[1,2,9,10,11,12,13,14,15,16,23,24,32]].tolist()==[1]*13
    assert deny[3]==1  # capacity already exhausted
    assert graph.step(np.r_[state,0,0,0])[0]==0  # owned native grammar is preserved
    assert graph.step(np.r_[state,-1,1,0])[0]==0  # forced native readout is preserved
    field=state.copy();field[cfg.size]=4;field[cfg.size+3]=1
    literal=graph.step(np.r_[field,-1,0,0])[2:]
    assert literal[1]==literal[7]==literal[9]==literal[10]==literal[23]==0
    cancel=state.copy();cancel[cfg.size]=9
    choices=graph.step(np.r_[cancel,-1,0,0]);assert choices[:2].tolist()==[1,1]
    assert np.flatnonzero(choices[2:]==0).tolist()==[17,18]
    cancel[cfg.size+3]=1
    assert np.flatnonzero(graph.step(np.r_[cancel,-1,0,0])[2:]==0).tolist()==[9]

def test_mask_transport_never_globally_unmasks_provider_or_native_grammar(artifacts,tmp_path):
    p,cfg,meta,_=artifacts;graph=WireGraph(p/'mask_src')
    state=pending(cfg,0);state[cfg.at(0,9)]=state[cfg.at(0,3)]
    cancel=state.copy();cancel[cfg.size]=9
    permissions=np.stack([graph.step(np.r_[state,-1,0,0]),graph.step(np.r_[state,0,0,0]),graph.step(np.r_[cancel,-1,0,0])])
    np.save(tmp_path/'permissions.npy',permissions)
    source=tmp_path/'merge.tern';source.write_text('import actor_stage1_native as R\nlet a=args()\n'+
        'let p=load_tensor(a[0]+"/permissions.npy","int64",2)\nlet native=zeros("int64",[102])\n'+
        'native[79]=1\nfor i in 40..73 { native[2+i]=1 }\nlet output=zeros("int64",[3,102])\n'+
        'for i in 0..3 { launch(R.compose_mask,2,native,contiguous(p[i]),output[i],100,40,33) }\n'+
        'save_tensor(a[0]+"/merged.npy",output)\n')
    proc=subprocess.run([sys.executable,'-m','tern',str(source),str(tmp_path)],cwd=ROOT,
                        env={**os.environ,'TERN_PATH':str(ROOT/'examples'),'TERN_DEVICE':'cpu','TERN_NO_GPU':'1'},
                        capture_output=True,text=True,timeout=30)
    assert proc.returncode==0,proc.stdout+proc.stderr
    actual=np.load(tmp_path/'merged.npy')
    assert np.all(actual[:,79]==1)  # unrelated provider restriction survives every mode
    assert actual[0,2+41]==1 and actual[0,2+47]==0  # CALL closed, implemented THINK enabled
    assert np.all(actual[1,2+40:2+73]==1)  # native owner keeps complete native actor mask
    assert np.flatnonzero(actual[2,2:]==0).tolist()==[40+17,40+18]  # CANCEL grants only child handles
