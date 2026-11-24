import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from ternary.paths import ROOT
from tfs.native import write_artifact,file_sha256
from tfs.native_history import extend_artifact,validate_cache,semantic_hash
from tfs.native_verify import Circuit
from tfs.native_cpu_stream import Stream


def fixture(path):
    return write_artifact(path,wires=8,constants=[(4,1),(5,0)],feature_wires=[0],
        features=np.arange(8,dtype=np.int64)[:,None],position_wires=[1],position_specs=[(0,0)],
        inputs=[2,3],outputs=[6,7,4,5],token_input=0,capacity=4,
        heads=[dict(depth=1,hd=1,q=[(0,5,1)],k=[(0,5,1)],v=[0],o=[6]),
               dict(depth=1,hd=4,q=[(3,5,1)],k=[(3,5,1)],v=[1],o=[7])])


def test_capacity_extension_rewrites_all_offsets_without_touching_source(tmp_path):
    old=tmp_path/'old.npy';new=tmp_path/'new.npy';meta=fixture(old)
    report=extend_artifact(old,new,12,expected_sha256=meta['sha256'],proved_capacity=12)
    assert file_sha256(old)==meta['sha256']
    a=np.load(old);b=np.load(new);validate_cache(a);validate_cache(b)
    assert semantic_hash(a)==semantic_hash(b)==report['semantic_payload_sha256']
    assert b[8]==12 and b[20]>a[20]
    inputs=np.column_stack([np.arange(4),np.ones(4,dtype=np.int64)])
    np.testing.assert_array_equal(Circuit(old,expected_sha256=meta['sha256']).evaluate(inputs),
                                  Circuit(new,expected_sha256=report['sha256']).evaluate(inputs))
    b[int(b[9])+13+9]-=1
    with pytest.raises(ValueError,match='offsets'):validate_cache(b)
    with pytest.raises(ValueError,match='fresh'):extend_artifact(old,new,12,expected_sha256=meta['sha256'],proved_capacity=12)
    with pytest.raises(ValueError,match='proved'):extend_artifact(old,tmp_path/'bad.npy',13,expected_sha256=meta['sha256'],proved_capacity=12)


def test_extended_native_interpreter_and_existing_cpu_c_match_exact_artifact(tmp_path,monkeypatch):
    monkeypatch.setenv('TERN_NO_GPU','1');old=tmp_path/'old.npy';new=tmp_path/'new.npy';meta=fixture(old)
    report=extend_artifact(old,new,12,expected_sha256=meta['sha256'],proved_capacity=12)
    inputs=np.column_stack([np.arange(8),np.ones(8,dtype=np.int64)])
    with pytest.raises(ValueError,match='capacity'):Circuit(old,expected_sha256=meta['sha256']).evaluate(inputs)
    expected=Circuit(new,expected_sha256=report['sha256']).evaluate(inputs)
    stream=Stream(new,report['sha256'],2,[1],tmp_path/'cpu',len(inputs));actual=[]
    for token,_ in inputs:stream.feed(token);actual.append(stream.outputs())
    stream.close();np.testing.assert_array_equal(actual,expected)
    stream=Stream(new,report['sha256'],2,[1],tmp_path/'cpu',len(inputs),all_outputs=True)
    actual=[]
    for token,_ in inputs:stream.feed(token);actual.append(stream.outputs())
    stream.close();np.testing.assert_array_equal(actual,expected)
    np.save(tmp_path/'inputs.npy',inputs)
    result=subprocess.run([sys.executable,'-m','tern',str(ROOT/'tests/native_history_probe.tern'),str(new),
                           str(tmp_path/'inputs.npy'),str(tmp_path/'actual.npy')],cwd=ROOT,
        env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','TERN_PATH':str(ROOT/'examples')},
        capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    np.testing.assert_array_equal(np.load(tmp_path/'actual.npy'),expected)


def test_every_private_component_requires_its_actual_capacity():
    from tfs.native_history import validate_private_counts
    capacities={'sha':8192,'echo':8192,'find':8192,'find_mask':8192,'calc':1024,'fs':1024}
    used={'sha':4271,'echo':4256,'find':4256,'find_mask':4256,'calc':1,'fs':1}
    validate_private_counts(capacities,used)
    for name in ('find_mask','calc','fs'):
        with pytest.raises(ValueError,match=name):validate_private_counts(capacities,{**used,name:capacities[name]+1})
    with pytest.raises(ValueError,match='every'):validate_private_counts(capacities,{k:v for k,v in used.items() if k!='find_mask'})


def test_disabled_skip_preserves_every_private_state_and_clears_stale_outputs(tmp_path):
    artifact=tmp_path/'net.npy';fixture(artifact)
    source=tmp_path/'disabled.tern'
    source.write_text("""import skill_runtime as S
let a=args()
let slow=S.load(a[0])
let fast=S.new_context(slow)
let input=tensor([3,1],"int64")
S.step(slow,0,0,input)
S.step(fast,0,0,input)
slow.clock[0]=1
fast.clock[0]=1
gpu_batch_begin()
S.queue_enabled(slow,input,tensor([0],"int64"))
S.queue_disabled(fast)
gpu_batch_end()
assert(tsum(abs(slow.output-fast.output))==0,"disabled outputs differ")
assert(tsum(abs(slow.clock-fast.clock))==0,"disabled private clock differs")
assert(tsum(abs(slow.x-fast.x))==0,"disabled graph state differs")
assert(tsum(abs(slow.cache-fast.cache))==0,"disabled KV state differs")
assert(tsum(abs(slow.pages-fast.pages))==0,"disabled virtual page state differs")
assert(tsum(abs(fast.output))==0 & fast.clock[0]==1 & fast.clock[1]==0,"disabled state contract")
print("disabled-parity-ok")
""")
    result=subprocess.run([sys.executable,'-m','tern',str(source),str(artifact)],cwd=ROOT,
        env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','TERN_PATH':str(ROOT/'examples')},
        capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'disabled-parity-ok' in result.stdout


def test_reusable_validator_rejects_unpinned_manifest_before_loading(tmp_path):
    from tfs.native_history import TeacherHistoryValidator
    (tmp_path/'manifest.json').write_text('{}')
    with pytest.raises(ValueError,match='manifest identity'):
        TeacherHistoryValidator(tmp_path,'0'*64)
