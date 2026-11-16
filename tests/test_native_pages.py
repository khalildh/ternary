"""Exact CPU/native-interpreter parity for opt-in private virtual K/V pages."""
import os
import ctypes
import subprocess
import sys
import numpy as np
import pytest
from ternary.paths import ROOT
from tfs.native import write_artifact
from tfs.native_verify import Circuit
from tfs.native_cpu_stream import Stream


def fixture(path,external=False):
    # Deliberately reverse depth order: native descriptor indices must survive
    # the C blob's stable head sorting. Two independent page-reader outputs.
    return write_artifact(path,wires=8,constants=[(4,1),(5,0)],feature_wires=[0],
        features=np.arange(8,dtype=np.int64)[:,None],position_wires=[1],position_specs=[(0,0)],
        inputs=[] if external else [2],outputs=[6,7,4,5],token_input=None if external else 0,capacity=8,
        heads=[dict(depth=2,hd=4,q=[(0,4,1)],k=[(0,5,1)],v=[6],o=[7],virtual_capacity=2),
               dict(depth=1,hd=1,q=[(0,4,1)],k=[(0,5,1)],v=[0],o=[6],virtual_capacity=3)])


@pytest.mark.parametrize('external',[False,True])
def test_virtual_pages_match_native_interpreter_and_stay_context_private(tmp_path,monkeypatch,external):
    monkeypatch.setenv('TERN_NO_GPU','1');path=tmp_path/'engine.npy';meta=fixture(path,external)
    with pytest.raises(ValueError,match='explicit virtual_pages'):Stream(path,meta['sha256'],2,[],tmp_path/'cpu',8)
    make=lambda:Stream(path,meta['sha256'],2,[],tmp_path/'cpu',8,all_outputs=True,virtual_pages=True)
    active,private=make(),make()
    inputs=np.array([[2],[3],[4],[5],[6],[7]],np.int64)
    # Native descriptors can select nonzero offsets into a shared projected map.
    commits=np.array([[1,1,0,1,2,1],[2,0,0,0,4,1],[3,1,1,1,2,0],
                      [4,1,0,1,2,1],[4,0,0,0,4,0],[5,1,0,1,2,1]],np.int64)
    projected=np.array([[99,3000000,11,99,99],[3000000,0,0,0,17],
                        [99,3000000,23,99,99],[99,3000000,31,99,99],
                        [3000000,0,0,0,-9],[99,3000000,2**32,99,99]],np.int64)
    actual=[];counts=[];untouched=[]
    for i,(token,) in enumerate(inputs):
        for desc,values in zip(commits,projected):
            if desc[0]==i:active.page_commit(desc[1:],values)
        active.feed(token);actual.append(active.outputs());counts.append(active.page_counts())
        private.feed(token);untouched.append(private.outputs())
    assert np.array_equal(counts,[[0,0],[0,1],[1,1],[1,2],[1,1],[1,1]])
    assert actual[1][0]==11 and actual[2][1]==17 and actual[3][0]==17
    assert actual[4][:2]==[31,-9] and actual[5][0]>2**26-1
    assert not np.any(private.page_counts())
    reference=tmp_path/'explicit_reference.npy';reference_meta=fixture(reference)
    np.testing.assert_array_equal(untouched,Circuit(reference,expected_sha256=reference_meta['sha256']).evaluate(inputs))
    for name,values in [('inputs',inputs),('commits',commits),('projected',projected)]:np.save(tmp_path/(name+'.npy'),values)
    run=subprocess.run([sys.executable,'-m','tern',str(ROOT/'tests/native_page_history_probe.tern'),str(path),
        *[str(tmp_path/(name+'.npy')) for name in ('inputs','commits','projected','outputs','counts')]],
        cwd=ROOT,env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','TERN_PATH':str(ROOT/'examples')},
        capture_output=True,text=True,timeout=30)
    assert run.returncode==0,run.stdout+run.stderr
    np.testing.assert_array_equal(actual,np.load(tmp_path/'outputs.npy'))
    np.testing.assert_array_equal(counts,np.load(tmp_path/'counts.npy'))
    active.close();private.close()


def test_invalid_page_writes_are_atomic_and_cannot_reveal_stale_slots(tmp_path,monkeypatch):
    monkeypatch.setenv('TERN_NO_GPU','1');path=tmp_path/'engine.npy';meta=fixture(path)
    stream=Stream(path,meta['sha256'],2,[],tmp_path/'cpu',8,all_outputs=True,virtual_pages=True)
    # Existing memoization keys omit provider pages; attaching one must fail.
    stream.lib.tn_reuse_create.argtypes=[ctypes.c_void_p,ctypes.c_uint64,ctypes.c_int64]
    stream.lib.tn_reuse_create.restype=ctypes.c_void_p
    stream.lib.tn_reuse_attach.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
    stream.lib.tn_reuse_attach.restype=ctypes.c_int
    stream.lib.tn_reuse_destroy.argtypes=[ctypes.c_void_p]
    cache=stream.lib.tn_reuse_create(stream.context,1,4096)
    assert cache and stream.lib.tn_reuse_attach(stream.context,cache)!=0
    stream.lib.tn_reuse_destroy(cache)
    values=np.array([3000000,42],np.int64)
    for desc in ([1,1,0,1,0],[1,1,0,1,1],[1,-1,0,1,0],[1,3,0,1,0],
                 [1,0,-1,1,0],[1,0,0,2,0],[0,0,0,1,0],[2,0,0,1,0]):
        with pytest.raises(ValueError):stream.page_commit(desc,values)
        assert not np.any(stream.page_counts())
    stream.page_commit([1,0,0,1,1],values)
    with pytest.raises(ValueError):stream.page_commit([1,2,0,1,0],values)
    with pytest.raises(ValueError):stream.page_commit([1,0,0,1,0],values.astype(float))
    with pytest.raises(ValueError):stream.page_commit([1,0,0,1],values)
    stream.feed(0);assert stream.outputs()[0]==42
    assert np.array_equal(stream.page_counts(),[0,1])
    stream.close()


def test_full_readout_is_independent_of_code_channel_count(tmp_path,monkeypatch):
    monkeypatch.setenv('TERN_NO_GPU','1');path=tmp_path/'wide.npy'
    metadata=write_artifact(path,wires=140,constants=[(i,i-7) for i in range(4,140)],
        feature_wires=[0],features=np.arange(8,dtype=np.int64)[:,None],
        position_wires=[1],position_specs=[(0,0)],inputs=[2],token_input=0,
        outputs=[0,1,4,5,*range(6,140)],capacity=4)
    wide=Stream(path,metadata['sha256'],2,[],tmp_path/'cpu',4,all_outputs=True)
    plain=Stream(path,metadata['sha256'],2,[],tmp_path/'cpu',4)
    actual=[]
    for token in range(4):
        assert wide.feed(token)==plain.feed(token)
        actual.append(wide.outputs())
        assert wide.outputs()[:4]==plain.outputs()
        assert wide.nb==plain.nb==2
    expected=Circuit(path,expected_sha256=metadata['sha256']).evaluate(np.arange(4)[:,None])
    np.testing.assert_array_equal(actual,expected)
    # Bad readout cannot partially replace a caller's output or change clocks.
    wires=np.array([4,999],np.int64);output=np.array([123,456],np.int64)
    wide.lib.tn_context_select(wide.context)
    assert wide.lib.tn_read_outputs(0,wires.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),2,
                                   output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))!=0
    assert output.tolist()==[123,456] and wide.position==4
    wide.close();plain.close()
