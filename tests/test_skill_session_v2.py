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
from tfs.session2 import prepare,verify_bundle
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
