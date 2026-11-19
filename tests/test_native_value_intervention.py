import pytest
import numpy as np
from tfs.flat_reglu import Builder,Network
from tfs.packed_reglu import PackedNetwork,pack,save
from tfs.reglu_export import export
from tfs.reglu_export_build import build
from tfs.reglu_export_runtime import Program
from tfs.native_value_capture import instrument as capture
from tfs.native_value_intervention import instrument,InterventionProgram


@pytest.fixture(scope='module')
def native(tmp_path_factory):
    root=tmp_path_factory.mktemp('intervention');b=Builder();x=b.allocate(3)
    y=b.gate(x[:2][None,:],1,x[2:3,None],1)
    z=b.gate(np.tile(y,(1,10)),1,x[2:3,None],1)
    p=b.finish(x,np.r_[x,y,z]);net=PackedNetwork(pack(Network(p,{'x':np.zeros(3,np.int64)},
        {'x':dict(start=0,stop=3,shape=[3],dtype='int64')},{'y':dict(start=3,stop=5,shape=[2],dtype='int64')},{})))
    save(net,root/'w.npz');export(root/'w.npz',root/'plain');build(root/'plain',jobs=1)
    capture(root/'plain',root/'capture');sites=list(map(int,net.packed['ow']))
    instrument(root/'capture',root/'experiment',sites);build(root/'experiment',jobs=1)
    return Program(root/'plain'),InterventionProgram(root/'experiment'),sites


def test_exact_capture_and_sequential_replacements(native):
    plain,p,sites=native;p.capture_wires=sites
    for x in ([2,3,4],[2,3,-4],[2,3,0],[2**53,0,1]):
        p.configure();assert p.step(x)==plain.step(x)
        assert p.captured_values.tolist()==plain.step(x).tolist()[-2:]
    p.configure([(sites[0],7)])
    assert p.step([2,3,4]).tolist()==[2,3,4,7,280]
    p.configure([(sites[0],7),(sites[1],-13)])
    assert p.step([2,3,4]).tolist()==[2,3,4,7,-13]
    assert p.captured_values.tolist()==[7,-13]


def test_original_checks_precede_replacement_and_context_clears(native):
    plain,p,sites=native;p.configure([(sites[0],0)])
    with pytest.raises(ArithmeticError):p.step([(1<<63)-1,1,0])
    assert Program(p.directory).step([2,3,4])==plain.step([2,3,4])
    for patches in ([(sites[0],1),(sites[0],2)],[(0,1)],[(sites[0],1<<63)]):
        with pytest.raises(ValueError):p.configure(patches)
