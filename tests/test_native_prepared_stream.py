"""Immutable graph preparation may be reused; private histories may not."""
import numpy as np
import pytest
from tfs import native_cpu_stream as cpu
from tfs.native import write_artifact
from tfs.native_verify import Circuit
from space.web import toolnets


def fixture(path):
    return write_artifact(path,wires=146,constants=[(i,i-7) for i in range(7,146)],
        feature_wires=[0],features=np.array([[0],[127],[128],[255],[-128],[-129],[12],[2**40]],np.int64),
        position_wires=[1],position_specs=[(0,0)],inputs=[2,3],token_input=0,
        outputs=[4,1,7,8,*range(9,146)],capacity=8,
        heads=[dict(depth=1,hd=1,q=[(0,7,1)],k=[(0,7,1)],v=[0],o=[4],virtual_capacity=2)])


def test_preparation_reused_but_every_context_has_fresh_private_state(tmp_path,monkeypatch):
    monkeypatch.setenv('TERN_NO_GPU','1');path=tmp_path/'engine.npy';meta=fixture(path)
    expected=Circuit(path,expected_sha256=meta['sha256']).evaluate(np.array([[1,5],[2,5],[3,5]],np.int64))
    calls={'normalize':0,'serialize':0}
    normalize,serialize=cpu.normalized_net,toolnets.blob
    def wrapped_normalize(*args,**kwargs):
        calls['normalize']+=1;return normalize(*args,**kwargs)
    def wrapped_serialize(*args,**kwargs):
        calls['serialize']+=1;return serialize(*args,**kwargs)
    monkeypatch.setattr(cpu,'normalized_net',wrapped_normalize)
    monkeypatch.setattr(toolnets,'blob',wrapped_serialize)
    prepared=cpu.PreparedStream(path,meta['sha256'],2,[5],tmp_path/'cpu',all_outputs=True,virtual_pages=True)
    assert prepared.wide_features and prepared.artifact_capacity==8
    blob_before=prepared.blob.raw
    active,private=prepared.new_context(8),prepared.new_context(3)
    assert active.context!=private.context and active.blob is private.blob is prepared.blob
    assert active.lib is private.lib and active.output_values is not private.output_values
    assert not np.any(active.page_counts()) and not np.any(private.page_counts())
    assert not any(private.outputs())
    active.page_commit([0,0,0,1,1],np.array([0,777],np.int64))
    actual=[]
    for token in [1,2,3]:
        active.feed(3);private.feed(token);actual.append(private.outputs())
        assert active.outputs()!=private.outputs()
    np.testing.assert_array_equal(actual,expected)
    assert not np.any(private.page_counts()) and active.page_counts().tolist()==[1]
    with pytest.raises(ValueError,match='exhausted'):private.feed(0)
    private.close();active.feed(4) # Closing a selected sibling cannot invalidate this one.
    active.close()
    short=prepared.new_context(1)
    assert short.position==0 and not np.any(short.page_counts()) and not any(short.outputs())
    short.feed(1);np.testing.assert_array_equal(short.outputs(),expected[0]);short.close()
    assert calls=={'normalize':1,'serialize':1} and prepared.blob.raw==blob_before
    for values in (prepared.output_wires,prepared.page_capacities,prepared.page_head_map):
        assert not values.flags.writeable
    for length in (0,-1,9):
        with pytest.raises(ValueError,match='capacity'):prepared.new_context(length)
    with pytest.raises(TypeError):prepared.new_context(1.5)


def test_preparation_retains_pin_and_fixed_input_contract(tmp_path,monkeypatch):
    monkeypatch.setenv('TERN_NO_GPU','1');path=tmp_path/'engine.npy';meta=fixture(path)
    with pytest.raises(ValueError,match='hash|SHA|sha|identity'):
        cpu.PreparedStream(path,'0'*64,2,[5],tmp_path/'cpu',virtual_pages=True)
    with pytest.raises(ValueError,match='fixed inputs'):
        cpu.PreparedStream(path,meta['sha256'],2,[],tmp_path/'cpu',virtual_pages=True)
