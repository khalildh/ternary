import json
import copy
import math
from pathlib import Path
import numpy as np
import pytest
from tern import intref_hybrid as H
from triadic.looped_ffn import integer_init
from triadic.step_loops import integer_matmuls,state_hash
from triadic.sparse_integer import sparse_integer_matmuls
from tfs import joint_actor_block as J,joint_actor_eval as E,actor_mid_data as D,region
from tfs.actor_mid import Clock,Skill
from tfs.actor_graph_curriculum import root_doc


@pytest.fixture(scope='module')
def data(tmp_path_factory):
    p=Path('build/actor-graph-curriculum-v2')
    if not p.exists():
        from tfs.actor_graph_curriculum import build
        p=tmp_path_factory.mktemp('joint')/'data';build(p,per_length=8,test_count=4)
    return p,json.loads((p/'manifest.json').read_text())


def test_carry_broadcast_adjoint():
    rng=np.random.default_rng(4);b=2
    memory=rng.integers(-10,11,(b,J.NAMES,J.DIM),dtype=np.int64)
    state=rng.integers(-10,11,(b,J.DIM),dtype=np.int64);delta=state.copy()
    dy=rng.integers(-10,11,(b,J.T,J.DIM),dtype=np.int64)
    args=(np.array([2,3]),np.array([0,1]),np.array([0,1]))
    dx=(J.inputs(memory,state+delta,*args)-J.inputs(memory,state,*args)).reshape(b,J.T,J.DIM)
    transpose=dy[:,J.NAMES:].sum(axis=1)*J.CARRY
    assert int((dy*dx).sum())==int((transpose*delta).sum())


@pytest.mark.parametrize('normalize',[False,True])
def test_joint_integer_sparse_dense_update_parity(data,normalize):
    _,meta=data;cases=meta['test_tasks']['4']
    a=J.Joint(0,batch=2,steps=4,normalize=normalize);b=J.Joint(0,batch=2,steps=4,normalize=normalize)
    sample=J.batch(np.random.default_rng(2),cases,2)
    with integer_matmuls():a.train_joint(sample)
    with sparse_integer_matmuls():b.train_joint(sample)
    assert state_hash(a)==state_hash(b)
    for n,g in a.last['grads'].items():np.testing.assert_array_equal(g,b.last['grads'][n])
    assert not a.st['E'].P[J.EMPTY].any()
    assert set(a.st)=={'E','0.qkv','0.o','0.xy','0.C','0.ga','0.gm','gf'}


@pytest.mark.parametrize('normalize',[False,True])
def test_future_request_loss_reaches_previous_call(data,normalize):
    _,meta=data
    sample=list(J.batch(np.random.default_rng(19),meta['test_tasks']['8'],2))
    sample[-1]=sample[-1].copy();sample[-1][0]=-1
    assert np.any(sample[-1][1]>=0)
    a=J.Joint(0,batch=2,steps=4,normalize=normalize);b=J.Joint(0,batch=2,steps=4,normalize=normalize)
    original=b.backward
    def detached(f,tok,t):
        f.pop('dxin',None)
        return original(f,tok,t)
    b.backward=detached
    with integer_matmuls():
        a.train_joint(sample);b.train_joint(sample)
    assert np.count_nonzero(a.last['tape'][0]['dxin'])>0
    assert not np.array_equal(a.last['grads']['0.qkv'],b.last['grads']['0.qkv'])
    assert not np.array_equal(a.last['grads']['0.C'],b.last['grads']['0.C'])


@pytest.mark.parametrize('normalize',[False,True])
def test_memory_order_and_judge_targets_do_not_change_predictions(data,normalize):
    _,meta=data;case=meta['test_tasks']['4'][0]
    memory,order=J.encode_program(case,5);state=J.node_state([order[0]])
    tr=J.Joint(0,batch=1,steps=4,normalize=normalize);args=(state,np.array([case['start']]),np.array([0]),np.array([0]))
    with integer_matmuls():
        a=tr.forward_call(memory[None],*args)
        perm=np.random.default_rng(8).permutation(J.NAMES)
        b=tr.forward_call(memory[perm][None],*args,targets=np.zeros((1,J.T),np.int64))
    np.testing.assert_array_equal(a['logits'][J.NAMES:],b['logits'][J.NAMES:])


def test_carry_normalization_preserves_direction_and_bounds_scale():
    state=np.random.default_rng(3).integers(-1000000,1000001,(2,J.DIM),dtype=np.int64)
    a=J.carry(state,True);b=J.carry(state*8,True)
    assert a.dtype==np.int64 and np.max(np.abs(a-b))<=4
    assert not a[:,J.CARRY==0].any()
    for row in a:assert abs(math.isqrt(int((row*row).sum()))-J.UNIT)<=256
    dy=a*J.CARRY
    radial=H.B.inorm_bwd(state*J.CARRY,np.full(J.DIM,4096,np.int64),dy,J.DIM)[0]*J.CARRY
    assert np.max(np.abs(radial))<=8


@pytest.mark.parametrize('length',[4,16])
def test_protocol_clock_matches_original_compiled_state(data,length):
    path,meta=data;case=meta['test_tasks'][str(length)][0]
    nets=region.Nets(path/'actors',94);skill=Skill(path)
    nets.control.fast=nets.permission.fast=True
    cfg=H.Cfg(*np.load(path/'cfg.npy').tolist());par=integer_init(cfg,0)
    old=Clock(cfg,par,nets,skill,'token',capacity=1024,registry=False)
    new=E.ProtocolClock(nets,skill);tape=root_doc(case,'token',flat=True)[0]
    with integer_matmuls():
        old.feed(tape);new.feed(tape)
    assert new.state==old.state and new.tokens==old.tokens and new.owners==old.owners
    assert new.positions==old.positions and new.events==old.events
    np.testing.assert_array_equal(new.skill_state,old.skill_state)
    assert new.cross_owner_visible==0 and not hasattr(new.base,'KT')


def test_same_bank_receives_navigation_request_and_child_gradients(data):
    _,meta=data;case=meta['test_tasks']['4'][0];memory,order=J.encode_program(case,5)
    tr=J.Joint(0,batch=1,steps=4);tok=np.full(J.T,J.EMPTY,np.int64)
    gradients=[]
    with integer_matmuls():
        for kind in ('navigation','request','child'):
            targets=np.full((1,J.T),-1,np.int64);mode=int(kind=='child')
            if kind=='navigation':targets[0,J.NAMES]=J.NODE+order[1]
            else:
                s=case['steps'][0]
                frame=J.frame(case['start'],s['token'],s['right'],0,child=bool(mode))
                targets[0,J.NAMES+1:J.NAMES+1+len(frame)]=frame
            f=tr.forward_call((np.zeros_like(memory) if mode else memory)[None],
                J.node_state([order[0]]),np.array([case['start']]),np.array([0]),np.array([mode]),targets)
            g=tr.backward(f,tok,1);gradients.append(g)
            assert np.count_nonzero(g['0.qkv']) and np.count_nonzero(g['0.C']) and np.count_nonzero(g['E'])
    assert not np.array_equal(gradients[0]['0.qkv'],gradients[1]['0.qkv'])


@pytest.mark.parametrize('interval',[1,2])
def test_runtime_uses_actual_returns_not_judge_values(data,monkeypatch,interval):
    path,meta=data;case=meta['test_tasks']['4'][0]
    nets=region.Nets(path/'actors',94);nets.control.fast=nets.permission.fast=True
    skill=Skill(path);_,order=J.encode_program(case,51)
    # Scripted predictions test the host boundary, not learned competence.
    frames=[];value=case['start']
    for i,s in enumerate(case['steps']):
        frames.append((int(order[i+1]),np.array(J.frame(value,s['token'],s['right'],case['book'])),value,0))
        frames.append((0,np.array(J.frame(s['value'],D.RET,0,2,True)),s['value'],1))
        value=s['value']
    frames.append((0,np.array(J.frame(value,D.RET,0,case['book'])),value,0))
    def forbidden(*a,**kw):raise AssertionError('runtime called the training formatter')
    monkeypatch.setattr(J,'frame',forbidden)
    def execute(c):
        cursor=iter(frames)
        def predictor(tr,memory,state,value,book,mode):
            pc,tokens,want_value,want_mode=next(cursor)
            assert (value,mode)==(want_value,want_mode)
            return pc,tokens,state+17
        return E.run(None,nets,skill,c,51,interval,predictor)
    with integer_matmuls():
        reference=execute(case)
        poisoned=copy.deepcopy(case)
        for s in poisoned['steps']:s['value']=(s['value']+1)%31
        altered=execute(poisoned)
    assert reference['complete_chain'] and not altered['complete_chain']
    for field in ('actual_requests','events','root_frames','child_frames','latent_hashes','answer','filesystem'):
        assert reference[field]==altered[field]
    assert reference['cross_owner_visible_rows']==0
