import ctypes
import json
import numpy as np
import pytest

from tfs.flat_reglu import Builder, Network
from tfs.packed_reglu import PackedNetwork, pack, save
from tfs.reglu_export import export
from tfs.reglu_export_build import build
from tfs.native_agent_survey import instrument as survey_instrument
from tfs.native_value_capture import instrument, CaptureProgram, MAX_CAPTURE
from tfs.computation_viewer import Native


@pytest.fixture(scope='module')
def capture(tmp_path_factory):
    root=tmp_path_factory.mktemp('native-capture');b=Builder();x=b.allocate(3)
    y=b.gate(x[:2][None,:],1,x[2:3,None],1)
    z=b.gate(np.tile(x[:1],(1,10)),1,x[2:3,None],1)
    net=PackedNetwork(pack(Network(b.finish(x,np.r_[x,y,z]),{'x':np.zeros(3,np.int64)},
        {'x':dict(start=0,stop=3,shape=[3],dtype='int64')},{'y':dict(start=3,stop=5,shape=[2],dtype='int64')},{})))
    save(net,root/'source.npz');export(root/'source.npz',root/'plain')
    tags=bytearray([255])*int(net.packed['wire_count'][0])
    for w in net.packed['ow']:tags[int(w)]=0
    survey_instrument(root/'plain',root/'survey',tags,['test'])
    instrument(root/'survey',root/'capture');build(root/'capture',jobs=1)
    return root,net,Native(root/'capture'),list(map(int,net.packed['ow']))


def test_real_internal_values_natural_and_intervened(capture):
    root,net,native,wires=capture;native.capture_wires=wires
    for values in ([2,3,4],[2,3,-4],[1<<40,-(1<<40),1],[0,0,0]):
        native.configure();out=native.step(values)
        assert out.tolist()==net.step(np.array(values,np.int64)).tolist()
        assert native.captured_values.tolist()==out.tolist()[3:]
    native.configure('test',mode='close',window=(wires[0],wires[0]+1))
    assert native.step([2,3,4]).tolist()==[2,3,4,0,80]
    assert native.captured_values.tolist()==[0,80]
    # Survey context is always cleared after the capture call.
    assert CaptureProgram(root/'capture').step([2,3,4]).tolist()==[2,3,4,20,80]


def test_bounds_checked_in_python_and_native(capture):
    _,_,p,wires=capture
    for ids in ([-1],[p.manifest['wires']],[True],[0]*(MAX_CAPTURE+1)):
        with pytest.raises(ValueError):p.capture_values([2,3,4],ids)
    values=(ctypes.c_int64*3)(2,3,4);out=(ctypes.c_int64*5)();got=(ctypes.c_int64*1)()
    assert p.library.reglu_step_capture(values,3,out,5,(ctypes.c_uint32*1)(p.manifest['wires']),1,got)==-2
    assert p.library.reglu_step_capture(values,3,out,5,None,MAX_CAPTURE+1,None)==-2
    assert p.capture_values([2,3,4],[])[1].tolist()==[]


def test_overflow_and_immutable_source(capture,tmp_path):
    root,_,p,_=capture
    p.configure()
    with pytest.raises(ArithmeticError):p.step([(1<<63)-1,1,0])
    assert p.step([2,3,4]).tolist()==[2,3,4,20,80]
    bad=tmp_path/'bad';instrument(root/'plain',bad)
    with pytest.raises(ValueError,match='without value capture'):instrument(bad,tmp_path/'again')
