import json
import numpy as np
import pytest

from tfs.flat_reglu import Builder,Network
from tfs.packed_reglu import PackedNetwork,pack,save
from tfs.reglu_export import export
from tfs.reglu_export_build import build
from tfs.reglu_export_runtime import Program
from tfs.native_agent_survey import instrument,SurveyProgram


@pytest.fixture(scope='module')
def survey(tmp_path_factory):
    root=tmp_path_factory.mktemp('survey')
    b=Builder();x=b.allocate(3)
    y=b.gate(x[:2][None,:],1,x[2:3,None],1)
    z=b.gate(np.tile(x[:1],(1,10)),1,x[2:3,None],1)
    p=b.finish(x,np.r_[x,y,z])
    net=PackedNetwork(pack(Network(p,{'x':np.zeros(3,np.int64)},
        {'x':dict(start=0,stop=3,shape=[3],dtype='int64')},
        {'y':dict(start=3,stop=5,shape=[2],dtype='int64')},{})))
    save(net,root/'source.npz');export(root/'source.npz',root/'plain')
    tags=bytearray([255])*int(net.packed['wire_count'][0])
    for i,w in enumerate(net.packed['ow']):tags[int(w)]=i
    instrument(root/'plain',root/'survey',tags,['shared','explicit'])
    build(root/'plain',jobs=1);build(root/'survey',jobs=1)
    return root,Program(root/'plain'),SurveyProgram(root/'survey'),list(map(int,net.packed['ow']))


def test_full_source_coverage_and_exactness(survey):
    _,plain,probe,tags=survey
    rng=np.random.default_rng(19)
    for x in rng.integers(-100,100,(50,3)).tolist():
        probe.configure(capture=True)
        assert probe.step(x)==plain.step(x)
        assert sum(probe.counts[::3])==2
        assert [((probe.decisions[t>>3]>>(t&7))&1) for t in tags]==[int(x[2]>0)]*2
        assert sum(v['changed'] for v in probe.profile().values())==0


def test_packed_replay_groups_windows_and_recipient_values(survey):
    _,plain,probe,tags=survey
    probe.configure(capture=True);probe.step([5,6,1]);donor=bytes(probe.decisions)
    probe.configure('explicit',mode='replay',donor=donor)
    assert probe.step([2,3,-4]).tolist()==[2,3,-4,0,-80]
    probe.configure(['shared','explicit'],mode='close',window=(tags[0],tags[0]+1))
    assert probe.step([2,3,4]).tolist()==[2,3,4,0,80]
    probe.configure(['shared','explicit'],mode='close',window=(tags[0],tags[0]))
    assert probe.step([2,3,4])==plain.step([2,3,4])


def test_invalid_metadata_checked_errors_and_cleanup(survey):
    root,plain,probe,tags=survey
    probe.configure('shared',mode='close')
    with pytest.raises(ArithmeticError,match='1$'):probe.step([(1<<63)-1,1,0])
    assert Program(root/'survey').step([2,3,4])==plain.step([2,3,4])
    for kwargs in ({'mode':'replay','components':['shared'],'donor':b''},
                   {'window':(-1,3)},{'window':(3,2)},{'components':['missing']}):
        with pytest.raises(ValueError):probe.configure(**kwargs)
    old=probe.tags[tags[0]];probe.tags[tags[0]]=255
    try:
        probe.configure()
        with pytest.raises(ValueError,match='coverage'):probe.step([2,3,4])
    finally:probe.tags[tags[0]]=old
