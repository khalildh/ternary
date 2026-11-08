"""CPU-only assembly checks: real calculator plus a labelled FS plumbing sink.

This does not certify actual FS semantics, Metal or full-model invocation. The
separate real-vocabulary FS64 conformance report supplies the isolated FS proof.
"""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

from ternary.paths import ROOT
from tfs import tools
from tfs.native import export_net,export_composition
from tfs.session2 import prepare,verify_bundle,refresh_router
from tfs.native import file_sha256
from tfs.skill_manifest import DECLARATIONS
from test_skill_fs_bytes_plumbing import profile


def fixture(tmp_path):
    calc=tools.CalcTool(651,670)
    fs,canonical=profile(tmp_path,extra_tokens=calc.tokens(),code_bits=10)
    step=tmp_path/'step';step.mkdir()
    calc.export(step/'calc');calc.load(step/'calc')
    (step/'tfs').mkdir();(step/'tfs/feat.txt').write_text('\n'.join(fs.net.fnames))
    ts=tools.Toolset(512,[fs,calc],V=670)
    metadata=ts.meta();(step/'tools.json').write_text(json.dumps(metadata))
    base=tmp_path/'base';base.mkdir()
    artifacts=[]
    for tool in (fs,calc):
        artifacts.append(dict(export_net(tool.net,base/(tool.kind+'.npy'),capacity=256,device_token=True),kind=tool.kind))
    comp=export_composition(ts,base/'composition.npy',256)
    (base/'manifest.json').write_text(json.dumps(dict(vocabulary=670,circuits=artifacts,composition=comp)))
    (base/'components.txt').write_text('fs\ncalc\n')
    catalog=dict(capability_order=['fs','calc'],capability_ids={'fs':0,'calc':1},
                 component_capability={'fs':0,'calc':1},operations={key:DECLARATIONS[key]['operations'] for key in ('fs','calc')})
    catalog['sha256']=hashlib.sha256(json.dumps(catalog,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    catalog_file=tmp_path/'catalog.json';catalog_file.write_text(json.dumps(catalog))
    out=tmp_path/'session2'
    prepare(step,base,canonical,catalog_file,out,enabled_native=('fs','calc'))
    return fs,calc,out


def test_cpu_assembly_grants_source_roles_fields_and_consumed_terminals(tmp_path,monkeypatch):
    fs,calc,directory=fixture(tmp_path)
    c,f=calc.lay,fs.lay
    rows=[]
    def put(token,role=0,outer=1,fg=1,cg=1):rows.append([token,role,outer,fg,cg])
    put(0)
    put(42)
    put(c.CALC,cg=0)
    put(c.CALC,outer=0)
    put(c.CALC)
    for token in (c.own[1],c.own[2],c.ADD,c.own[3],c.own[4],c.EQ):put(token)
    # Opaque actor context replay preserves the pending result and both clocks.
    put(f.WRITE,role=3,outer=0)
    for token in (c.own[4],c.own[6],c.DONE):put(token,role=1)
    put(f.WRITE)
    put(c.CALC)  # marker text is FS field data; never a calculator opener
    put(f.END)
    put(c.EQ)  # an unowned delimiter cannot resurrect the previous call
    np.save(tmp_path/'tape.npy',np.array(rows,np.int64))
    monkeypatch.setenv('TERN_PATH',str(ROOT/'examples'))
    result=subprocess.run([sys.executable,'-m','tern',str(ROOT/'tests/skill_session_v2_plumbing.tern'),
                           str(directory),str(tmp_path/'tape.npy'),str(tmp_path/'out.npy')],cwd=ROOT,
                          capture_output=True,text=True,timeout=45,env={**os.environ,'TERN_DEVICE':'cpu'})
    assert result.returncode==0,result.stdout+result.stderr
    out=np.load(tmp_path/'out.npy')
    assert out[:4,16:18].tolist()==[[1,1]]*4
    assert out[2,18:20].tolist()==[0,1] and out[2,0]==-1
    assert out[3,15]==1  # actor-owned MODEL field is opaque to tools
    assert np.flatnonzero(out[:,0]>=0).tolist()==[4,15]
    assert out[4,0:3].tolist()==[1,-1,41]
    assert out[10,12:14].tolist()==[1,c.own[4]]
    np.testing.assert_array_equal(out[11,12:14],out[10,12:14])
    np.testing.assert_array_equal(out[11,16:18],out[10,16:18])
    assert out[12,12:14].tolist()==[1,c.own[6]]
    assert out[13,12:14].tolist()==[1,c.DONE]
    assert out[14,3:6].tolist()==[1,1,0] and out[14,12]==0
    assert out[16,14:16].tolist()==[0,0]
    assert out[16,17]==out[15,17]  # literal foreign opener does not enter calc history
    assert out[18,12]==0 and out[18,0]==-1
    assert np.load(tmp_path/'out.npy.child-state.npy')[:5].tolist()==[-1,0,-1,-1,-1]
    assert np.load(tmp_path/'out.npy.child-clock.npy')[0]==1
    assert np.load(tmp_path/'out.npy.parent-clock.npy')[0]==out[-1,17]
    identity=file_sha256(directory/'manifest.json')
    assert verify_bundle(directory,identity)['vocabulary']==670
    # Static descriptor maps affect device ownership and belong to the sealed
    # runtime identity just as strongly as the circuit tensors themselves.
    (directory/'component_caps.npy').write_bytes(b'corrupted')
    import pytest
    with pytest.raises(ValueError,match='dependency hash/path differs'):
        verify_bundle(directory,identity)


def test_exact_compiled_ledger_resolves_ops_finishes_and_denies_at_budget(tmp_path,monkeypatch):
    from tfs.skill_calls import prepare as prepare_calls
    _,calc,directory=fixture(tmp_path)
    ledger=tmp_path/'calls'
    prepare_calls(directory,file_sha256(directory/'manifest.json'),ledger,max_calls=2,actors=1)
    c=calc.lay
    rows=[[0,0,1,1,1]]
    for _ in range(2):
        rows.extend([token,0,1,1,1] for token in (c.CALC,c.own[1],c.ADD,c.own[2],c.EQ))
        rows.extend([token,1,1,1,1] for token in (c.own[3],c.DONE))
    rows.append([c.CALC,0,1,1,1])
    np.save(tmp_path/'tape.npy',np.array(rows,np.int64))
    monkeypatch.setenv('TERN_PATH',str(ROOT/'examples'))
    result=subprocess.run([sys.executable,'-m','tern',str(ROOT/'tests/skill_session_v2_plumbing.tern'),
                           str(directory),str(tmp_path/'tape.npy'),str(tmp_path/'out.npy'),str(ledger)],cwd=ROOT,
                          capture_output=True,text=True,timeout=45,env={**os.environ,'TERN_DEVICE':'cpu'})
    assert result.returncode==0,result.stdout+result.stderr
    out=np.load(tmp_path/'out.npy');calls=np.load(tmp_path/'out.npy.ledger.npy')
    assert np.flatnonzero(out[:,0]>=0).tolist()==[1,8]
    assert out[1,:3].tolist()==[1,-1,1] and out[8,:3].tolist()==[1,-1,2]
    assert calls[3,8]==0 and calls[10,9]==0  # dynamic ADD resolved once per ticket
    assert calls[7,6]==2 and calls[14,7]==2  # exact consumed DONE closes both tickets
    assert calls[-1,:2].tolist()==[2,3]
    assert calls[-1,2:6].tolist()==[0,-1,0,2]  # no charge/dispatch after budget
    assert out[-1,17]==out[-2,17] and out[-1,0]==-1


def test_common_span_uses_same_global_owner_and_rejects_stale_or_opaque_witness(tmp_path,monkeypatch):
    _,_,directory=fixture(tmp_path)
    body='\u00e9<|calc|>'.encode()
    np.save(tmp_path/'arena.npy',np.frombuffer(b'key'+body,dtype=np.uint8).astype(np.int64))
    monkeypatch.setenv('TERN_PATH',str(ROOT/'examples'))
    result=subprocess.run([sys.executable,'-m','tern',str(ROOT/'tests/skill_session2_common_span.tern'),
                           str(directory),str(tmp_path/'arena.npy'),str(tmp_path/'rows.npy')],cwd=ROOT,
                          capture_output=True,text=True,timeout=30,env={**os.environ,'TERN_DEVICE':'cpu'})
    assert result.returncode==0,result.stdout+result.stderr
    rows=np.load(tmp_path/'rows.npy')
    assert rows[:6,:3].tolist()==[[0,1,41]]*3+[[0,2,41]]*3
    assert rows[:,3].tolist()==[-1]*7  # COMMON binding never charges native start
    assert rows[:,6].tolist()==[2,5,5,6,6,6+len(body),7+len(body)]
    assert rows[:,7].tolist()==[1]*7  # no calculator history even on literal CALC text
    assert rows[-1,:6].tolist()==[-1,0,-1,-1,2,0]  # sink missing-result error clears global owner


def test_router_revision_shares_only_unchanged_immutable_dependencies(tmp_path):
    _,_,directory=fixture(tmp_path)
    identity=file_sha256(directory/'manifest.json')
    before=file_sha256(directory/'router/route.npy')
    revised=tmp_path/'router-revision'
    manifest=refresh_router(directory,identity,tmp_path/'catalog.json',revised)
    assert manifest['previous_router_profile_sha256']==identity and manifest['router']['version']==3
    assert file_sha256(directory/'router/route.npy')==before
    assert file_sha256(directory/'manifest.json')==identity
    assert (directory/'components/calc.npy').stat().st_ino==(revised/'components/calc.npy').stat().st_ino
    assert (directory/'router/available.npy').stat().st_ino!=(revised/'router/available.npy').stat().st_ino
    verify_bundle(revised,file_sha256(revised/'manifest.json'))
    restricted=tmp_path/'restricted'
    plan=refresh_router(directory,identity,tmp_path/'catalog.json',restricted,enabled=[1,0])
    assert plan['available']==[1,0] and plan['additional_restricted_namespaces']==[(651,670)]
    assert plan['artifacts']['composition.npy']!=manifest['artifacts']['composition.npy']
    assert file_sha256(directory/'composition.npy')==manifest['artifacts']['composition.npy']
    assert (directory/'available.npy').stat().st_ino!=(restricted/'available.npy').stat().st_ino
    verify_bundle(restricted,file_sha256(restricted/'manifest.json'))


def test_unbound_actor_control_holes_and_disabled_native_namespaces_are_masked():
    from tfs.session2 import unbound_namespace_ranges
    metadata=dict(V=100,v0=70,tools=[dict(lo=70,S=10),dict(lo=85,S=5)])
    # The hole80..84 and tail90..99 represent control/actor/THINK or padding IDs
    # outside tool rows. Disabling the second native block also denies85..89.
    assert unbound_namespace_ranges(metadata,[0,1],[1,0])==[(80,100)]
    assert unbound_namespace_ranges(metadata,[0,1],[1,1])==[(80,85),(90,100)]
