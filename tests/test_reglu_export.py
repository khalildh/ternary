import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tfs.flat_reglu import Builder,Network
from tfs.packed_reglu import PackedNetwork,pack,save
from tfs.reglu_export import export
from tfs.reglu_export_build import build
from tfs.exported_reglu import ExportedNetwork


def network():
    b=Builder();x=b.allocate(12)
    # Empty sums, negative signs, duplicate edges, long forms and reused wires.
    rng=np.random.default_rng(921)
    y=b.gate(x[rng.integers(0,12,(19,3))],rng.choice([-1,1],(19,3)),
             x[rng.integers(0,12,(19,2))],rng.choice([-1,1],(19,2)))
    z=b.gate(x[None,:],np.ones((1,12),np.int64),np.full((1,1),b.one),1)
    empty=b.gate(np.empty((1,0),np.int64),np.empty((1,0),np.int64),x[:1,None],1)
    neg=b.gate(x[:1,None],-1,np.full((1,1),b.one),1)
    # Must still fault when the left sum overflows and gate activation is zero.
    check=b.gate(np.array([[x[0],x[1]]]),1,x[2:3,None],1)
    outputs=np.r_[x,y,z,empty,neg,check]
    p=b.finish(x,outputs)
    lay={'x':dict(start=0,stop=12,shape=[12],dtype='int64')}
    obs={'y':dict(start=12,stop=len(outputs),shape=[len(outputs)-12],dtype='int64')}
    return PackedNetwork(pack(Network(p,{'x':np.arange(12,dtype=np.int64)},lay,obs,{})))


@pytest.fixture(scope='module')
def exported(tmp_path_factory):
    p=tmp_path_factory.mktemp('direct-code');ref=network();save(ref,p/'source.npz')
    export(p/'source.npz',p/'export',chunk_gates=7)
    build(p/'export',jobs=1)
    return ref,ExportedNetwork(p/'export'),p


def outcome(net,x):
    try:return 0,net.step(x).tolist()
    except ArithmeticError as e:return int(str(e).split()[-1]),None


def test_exact_random_and_checked_edges(exported):
    a,b,p=exported;rng=np.random.default_rng(922)
    xs=list(rng.integers(-1000,1000,(100,12),dtype=np.int64))
    for v in (-(1<<63),(1<<63)-1,1<<32,-(1<<32)):
        for j in range(3):
            x=np.zeros(12,np.int64);x[j]=v;xs.append(x)
    x=np.zeros(12,np.int64);x[:3]=[(1<<63)-1,1,-1];xs.append(x)
    for x in xs:assert outcome(a,x)==outcome(b,x)
    for key in a.initial:np.testing.assert_array_equal(a.initial[key],b.initial[key])


def test_standalone_without_repo_or_site_packages(exported,tmp_path):
    import shutil
    ref,_,p=exported;isolated=tmp_path/'isolated';isolated.mkdir()
    for name in ('program.py','program.so','manifest.json','build.json'):
        shutil.copyfile(p/'export'/name,isolated/name)
    x=np.arange(12,dtype=np.int64);x.astype('<i8').tofile(tmp_path/'input')
    result=subprocess.run([sys.executable,'-I','-S',str(isolated/'program.py'),'--input',str(tmp_path/'input'),
        '--output',str(tmp_path/'output')],cwd=tmp_path,capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)['ticks']==1
    np.testing.assert_array_equal(np.fromfile(tmp_path/'output',dtype='<i8'),ref.step(x))
    assert not list(isolated.glob('*.npz'))


def test_abi_and_immutable_build(exported):
    _,net,p=exported
    with pytest.raises(ValueError):net.step(np.zeros(13,np.int64))
    with pytest.raises(ValueError):net.program.step([0]*11)
    with pytest.raises(FileExistsError):export(p/'source.npz',p/'export')
    with pytest.raises(ValueError):export(p/'source.npz',p/'bad',chunk_gates=0)
    old=(p/'export'/'src'/'entry.c').read_text()
    (p/'export'/'src'/'entry.c').write_text(old+'\n')
    with pytest.raises(ValueError,match='source changed'):build(p/'export',jobs=1)
    (p/'export'/'src'/'entry.c').write_text(old)


def test_separate_negation_and_affine_order(tmp_path):
    # Difference 0 - INT64_MIN is checked before adding it to an opposing term.
    # Also exercise gate-affine and product fault categories independently.
    for i,(lc,gc) in enumerate((([1,-1],[1]),([1],[1,-1]),([1],[1]))):
        initial=np.array([0,1,0,0,0],np.int64)
        li=np.array([2,3][:len(lc)],np.int64);gi=np.array([3,2][:len(gc)],np.int64)
        p=dict(initial=initial,fw=np.array([2,3]),ow=np.array([4]),lp=np.array([0,len(lc)]),li=li,lc=np.array(lc),
               gp=np.array([0,len(gc)]),gi=gi,gc=np.array(gc),yw=np.array([2,3,4]))
        ref=PackedNetwork(pack(Network(p,{'x':np.zeros(2,np.int64)},
            {'x':dict(start=0,stop=2,shape=[2],dtype='int64')},{'y':dict(start=2,stop=3,shape=[1],dtype='int64')},{})))
        source=tmp_path/f'{i}.npz';save(ref,source);dest=tmp_path/str(i);export(source,dest);build(dest,jobs=1)
        net=ExportedNetwork(dest)
        for x in ([0,-(1<<63)],[-(1<<63),0],[(1<<63)-1,2],[-3,-4],[3,4]):
            assert outcome(ref,np.array(x,np.int64))==outcome(net,np.array(x,np.int64))


def test_feedback_narrowing(exported):
    _,net,_=exported
    original=net.program.manifest['layout']
    try:
        net.program.manifest['layout']={
            'i8':dict(start=0,stop=2,dtype='int8'), 'i32':dict(start=2,stop=4,dtype='int32'),
            'bool':dict(start=4,stop=6,dtype='bool')}
        x=[128,-129,1<<31,-(1<<31)-1,0,-5]+[0]*6
        assert net.program.feedback(x).tolist()[:6]==[-128,127,-(1<<31),(1<<31)-1,0,1]
    finally:net.program.manifest['layout']=original


def test_zero_gate_does_not_suppress_left_overflow(tmp_path):
    b=Builder();x=b.allocate(3)
    y=b.gate(x[:2][None,:],1,x[2:3,None],1)
    p=b.finish(x,np.r_[x,y])
    ref=PackedNetwork(pack(Network(p,{'x':np.zeros(3,np.int64)},
        {'x':dict(start=0,stop=3,shape=[3],dtype='int64')},
        {'y':dict(start=3,stop=4,shape=[1],dtype='int64')},{})))
    source=tmp_path/'source.npz';save(ref,source);dest=tmp_path/'export'
    export(source,dest);build(dest,jobs=1);net=ExportedNetwork(dest)
    for gate in (-1,0):
        x=np.array([(1<<63)-1,1,gate],np.int64)
        assert outcome(ref,x)==outcome(net,x)==(1,None)


def test_generated_program_identity_is_checked(exported,tmp_path):
    import shutil
    _,_,p=exported;dest=tmp_path/'copy'
    shutil.copytree(p/'export',dest)
    with (dest/'program.so').open('ab') as f:f.write(b'changed')
    with pytest.raises(ValueError,match='program identity'):ExportedNetwork(dest)
    shutil.copyfile(p/'export'/'program.so',dest/'program.so')
    with (dest/'manifest.json').open('a') as f:f.write(' ')
    with pytest.raises(ValueError,match='manifest identity'):ExportedNetwork(dest)


def test_long_chunk_function_partition_preserves_gate_order(tmp_path):
    b=Builder();x=b.allocate(1010)
    indices=x[np.arange(1000)[:,None]+np.arange(10)[None,:]]
    y=b.gate(indices,1,np.full((1000,1),b.one),1)
    p=b.finish(x,np.r_[x,y])
    ref=PackedNetwork(pack(Network(p,{'x':np.zeros(len(x),np.int64)},
        {'x':dict(start=0,stop=len(x),shape=[len(x)],dtype='int64')},
        {'y':dict(start=len(x),stop=len(x)+len(y),shape=[len(y)],dtype='int64')},{})))
    source=tmp_path/'source.npz';save(ref,source);dest=tmp_path/'export'
    export(source,dest)
    assert 'gates_00000_part_0' in (dest/'src/gates_00000.c').read_text()
    build(dest,jobs=1);net=ExportedNetwork(dest)
    rng=np.random.default_rng(925)
    for _ in range(5):
        v=rng.integers(-100,100,len(x),dtype=np.int64)
        assert outcome(ref,v)==outcome(net,v)
    # A late fault must propagate through every preceding partition.
    v=np.ones(len(x),np.int64);v[1008]=(1<<63)-1
    assert outcome(ref,v)==outcome(net,v)==(1,None)
