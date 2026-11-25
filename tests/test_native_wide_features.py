"""Wide normalized feature values remain exact in C and native CPU kernels."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
import pytest
from ternary.paths import ROOT
from tfs.native import write_artifact
from tfs.native_cpu_stream import Stream,normalized_net
from tfs.native_verify import Circuit
from space.web import toolnets


def test_opt_in_wide_features_preserve_defaults_exceptions_and_signed_values(tmp_path,monkeypatch):
    monkeypatch.setenv('TERN_NO_GPU','1')
    features=np.array([[255,2**40]]*8,np.int64)
    features[:4]=[[0,3],[127,-2**40],[128,255],[-128,-129]]
    path=tmp_path/'wide.npy'
    meta=write_artifact(path,wires=7,feature_wires=[0,1],features=features,
        constants=[(5,0),(6,2)],inputs=[2],outputs=[0,1,5,6],token_input=0,
        position_wires=[3],position_specs=[(0,0)],capacity=8)
    net=normalized_net(path,meta['sha256'],2,[])
    ts=SimpleNamespace(V=8,v0=8,nb=2,M=np.zeros(8,np.int64))
    with pytest.raises(AssertionError,match='past int8'):toolnets.blob(ts,[SimpleNamespace(net=net)])
    stream=Stream(path,meta['sha256'],2,[],tmp_path/'cpu',8,all_outputs=True)
    assert stream.wide_features and int.from_bytes(stream.blob.raw[:8],'little')==toolnets.MAGIC_WIDE
    actual=[]
    for token in range(8):assert stream.feed(token)==-1;actual.append(stream.outputs())
    inputs=np.arange(8,dtype=np.int64)[:,None]
    expected=Circuit(path,expected_sha256=meta['sha256']).evaluate(inputs)
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(np.asarray(actual)[:,:2],features)
    np.save(tmp_path/'inputs.npy',inputs)
    run=subprocess.run([sys.executable,'-m','tern',str(ROOT/'tests/native_history_probe.tern'),str(path),
                        str(tmp_path/'inputs.npy'),str(tmp_path/'native.npy')],cwd=ROOT,
        env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','TERN_PATH':str(ROOT/'examples')},
        capture_output=True,text=True,timeout=30)
    assert run.returncode==0,run.stdout+run.stderr
    np.testing.assert_array_equal(actual,np.load(tmp_path/'native.npy'))
    stream.close()


def test_narrow_default_blob_and_explicit_narrow_choice_are_identical(tmp_path,monkeypatch):
    monkeypatch.setenv('TERN_NO_GPU','1')
    path=tmp_path/'narrow.npy'
    meta=write_artifact(path,wires=6,feature_wires=[0],features=np.arange(8,dtype=np.int64)[:,None],
        constants=[(4,0),(5,1)],inputs=[2],outputs=[0,4,5],token_input=0,
        position_wires=[1],position_specs=[(0,0)],capacity=8)
    net=normalized_net(path,meta['sha256'],1,[])
    ts=SimpleNamespace(V=8,v0=8,nb=1,M=np.zeros(8,np.int64));nets=[SimpleNamespace(net=net)]
    assert toolnets.blob(ts,nets)==toolnets.blob(ts,nets,wide_features=False)
    assert int.from_bytes(toolnets.blob(ts,nets)[:8],'little')==toolnets.MAGIC
    stream=Stream(path,meta['sha256'],1,[],tmp_path/'cpu',8)
    assert not stream.wide_features
    stream.close()
