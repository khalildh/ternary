import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tfs.flat_reglu import Builder, Network
from tfs.packed_reglu import PackedNetwork, pack, save
from tfs.reglu_export import export
from tfs.reglu_export_build import build
from tfs.reglu_export_runtime import Program
from tfs.native_agent_code import instrument
from tfs.native_agent_runtime import CodeProgram


@pytest.fixture(scope='module')
def code(tmp_path_factory):
    root=tmp_path_factory.mktemp('native-agent')
    b=Builder();x=b.allocate(3)
    y=b.gate(x[:2][None,:],1,x[2:3,None],1)
    # Exercise the explicitly emitted arithmetic path as well as shared helpers.
    z=b.gate(np.tile(x[:1],(1,10)),1,x[2:3,None],1)
    p=b.finish(x,np.r_[x,y,z])
    net=PackedNetwork(pack(Network(p,{'x':np.zeros(3,np.int64)},
        {'x':dict(start=0,stop=3,shape=[3],dtype='int64')},
        {'y':dict(start=3,stop=5,shape=[2],dtype='int64')},{})))
    save(net,root/'source.npz');export(root/'source.npz',root/'plain')
    labels={int(w):name for w,name in zip(net.packed['ow'],('decision','long_expression'))}
    instrument(root/'plain',root/'probe',labels)
    build(root/'plain',jobs=1);build(root/'probe',jobs=1)
    return root,Program(root/'plain'),CodeProgram(root/'probe')


def test_natural_code_and_profile_match_original(code):
    _,plain,probe=code
    rng=np.random.default_rng(1024)
    for x in rng.integers(-100,100,(30,3)).tolist():
        probe.configure()
        assert probe.step(x)==plain.step(x)
        for counts in probe.profile().values():
            assert counts==dict(evaluations=1,positive=int(x[2]>0),changed=0)


def test_branch_closure_and_boolean_replay_use_recipient_arithmetic(code):
    _,plain,probe=code
    probe.configure('decision',mode='close')
    assert probe.step([2,3,4]).tolist()==[2,3,4,0,80]
    assert probe.profile()['decision']['changed']==1
    probe.configure('decision',mode='close',sites=[])
    assert probe.step([2,3,4])==plain.step([2,3,4])
    chosen=[s['id'] for s in probe.sites if s['component']=='decision']
    probe.configure('decision',mode='close',sites=chosen)
    assert probe.step([2,3,4]).tolist()==[2,3,4,0,80]
    probe.configure('long_expression',mode='close')
    assert probe.step([2,3,4]).tolist()==[2,3,4,20,0]
    probe.configure();probe.step([10,20,1]);donor=bytes(probe.decisions)
    probe.configure('decision',mode='replay',donor=donor)
    # Donor's true branch, recipient's negative g and recipient's l: not donor activation patching.
    assert probe.step([2,3,-4]).tolist()==[2,3,-4,-20,0]
    probe.configure();probe.step([10,20,-1]);donor=bytes(probe.decisions)
    probe.configure('decision',mode='replay',donor=donor)
    assert probe.step([2,3,4]).tolist()==[2,3,4,0,80]


def test_overflow_order_and_context_cleanup(code):
    root,plain,probe=code
    for g in (0,1):
        probe.configure('decision',mode='close')
        with pytest.raises(ArithmeticError,match='1$'):probe.step([(1<<63)-1,1,g])
    # Direct callers and other experiment instances do not inherit dangling context.
    raw=Program(root/'probe')
    assert raw.step([2,3,4])==plain.step([2,3,4])
    other=CodeProgram(root/'probe');other.configure()
    assert other.step([2,3,4])==plain.step([2,3,4])


def test_validation_and_immutable_parent(code,tmp_path):
    root,_,probe=code
    for kwargs in ({'mode':'bad'},{'mode':'close'},{'component':'absent'},
                   {'component':'decision','mode':'replay','donor':[1]},
                   {'component':'decision','mode':'replay','donor':[2,0]},
                   {'component':'decision','mode':'close','sites':[999]}):
        with pytest.raises(ValueError):probe.configure(**kwargs)
    manifest=json.loads((root/'plain/manifest.json').read_text())
    from tfs.reglu_export_runtime import sha
    assert all(sha(root/'plain'/name)==digest for name,digest in manifest['files'].items())
    with pytest.raises(FileExistsError):instrument(root/'plain',root/'probe',{1:'bad'})
    with pytest.raises(ValueError,match='absent'):instrument(root/'plain',tmp_path/'missing',{999999:'bad'})


def test_standalone_tools_without_graph_or_site_packages(code,tmp_path):
    root,_,_=code
    for name in ('program.py','program.so','manifest.json','build.json','code_tools.py'):
        shutil.copyfile(root/'probe'/name,tmp_path/name)
    script=tmp_path/'check.py'
    script.write_text('''import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from code_tools import CodeProgram
p=CodeProgram(__import__('pathlib').Path(__file__).parent)
p.configure('decision',mode='close')
assert p.step([2,3,4]).tolist()==[2,3,4,0,80]
assert p.profile()['decision']['changed']==1
print('standalone code intervention passed')
''')
    result=subprocess.run([sys.executable,'-I','-S',str(script)],cwd=tmp_path,
                          check=True,text=True,capture_output=True)
    assert 'passed' in result.stdout


def test_absolute_manifest_path_cannot_overwrite_parent(code,tmp_path):
    root,_,_=code
    source=tmp_path/'source';shutil.copytree(root/'plain',source)
    manifest=json.loads((source/'manifest.json').read_text())
    name=next(iter(manifest['files']))
    manifest['files'][str(source/name)]=manifest['files'].pop(name)
    (source/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='unsafe export source path'):
        instrument(source,tmp_path/'output',{1:'component'})
    assert not (tmp_path/'output').exists()


def test_concurrent_callers_keep_code_policies_separate(code):
    from concurrent.futures import ThreadPoolExecutor
    root,_,_=code
    def worker(close):
        program=CodeProgram(root/'probe')
        program.configure('decision',mode='close' if close else 'natural')
        for _ in range(30):
            assert program.step([2,3,4]).tolist()==[2,3,4,0 if close else 20,80]
            assert program.profile()['decision']['changed']==int(close)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker,(True,False)))
