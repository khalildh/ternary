import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tern import intref_hybrid_decode as HD
from tern.compiler import build
from ternary.paths import ROOT
from tfs import actor_mid_data as D
from tfs.actor_mid import Clock as Previous,Skill
from tfs.actor_mid_checks import scripted
from tfs.region import Nets as Actors
from tfs.compiled_clock import Clock,Nets,export,SCALARS
from tests.test_hybrid_decode import make_ckpt


def cpu_env():return {**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_THREADS':'2'}


@pytest.fixture(scope='module')
def fixture(tmp_path_factory):
    p=tmp_path_factory.mktemp('compiled_clock')
    d=Path(os.environ['TERN_CLOCK_DATA']) if os.environ.get('TERN_CLOCK_DATA') else p/'data'
    if not d.exists():D.build(d)
    ckpt=Path(os.environ['TERN_CLOCK_CHECKPOINT']) if os.environ.get('TERN_CLOCK_CHECKPOINT') else make_ckpt(p,[D.V,128,4,4,8,4,1,40])
    cfg,params=HD.load_params(ckpt)
    nd=Path(os.environ['TERN_CLOCK_NETS']) if os.environ.get('TERN_CLOCK_NETS') else export(p/'clock')
    return p,cfg,params,Actors(d/'actors',D.V),Skill(d),Nets(nd),nd


def inputs(nets):
    x={k:0 for k in SCALARS}
    x.update({k:np.zeros(nets.capacity,np.int64) for k in ('p','t','o','j','c')})
    x['l']=np.zeros(D.V,np.int64);x['budget']=nets.capacity
    return x


from tfs.compiled_clock_checks import compare

def frozen(c):
    return (c.state.copy(),c.at,c.fault,c.tokens,c.owners,c.positions,c.memory['c'].tobytes(),
        tuple(c.memory[k].tobytes() for k in sorted(c.memory)),
        c.logits.tobytes(),c.pending.tobytes(),c.base.pos,
        tuple(getattr(c.base,k).tobytes() for k in ('KT','KS','VT','VS')),
        list(c.records),list(c.events),list(c.registry_tokens),list(c.registry_events),c.model_calls)


def test_argmax_ties_signed_extremes_and_priority(fixture):
    *_,nets,_=fixture
    x=inputs(nets);rng=np.random.default_rng(321)
    rows=[np.zeros(D.V,np.int64),np.full(D.V,2147483647,np.int64)]
    for i in range(D.V):
        row=np.full(D.V,-2147483648,np.int64);row[i]=2147483647;rows.append(row)
    rows += [rng.integers(-2147483647,2147483648,D.V,dtype=np.int64) for _ in range(200)]
    for row in rows:
        x['l']=row;r=nets.decision(x)
        assert r['argmax'][0]==np.argmax(row) and r['token'][0]==np.argmax(row)
    x['pending_valid']=1;x['pending_token']=34
    assert nets.decision(x)['token'][0]==34
    x.update(forced=1,literal=D.RESULT)
    assert nets.decision(x)['token'][0]==D.RESULT
    x.update(copy=1,source=3,at=7);x['t'][3]=61
    r=nets.decision(x);assert r['token'][0]==61 and r['skill_forced'][0]==0
    x.update(prompt_length=8);x['p'][7]=61
    r=nets.decision(x);assert r['active'][0]==1 and r['token'][0]==61 and r['from_prompt'][0]==1
    x['p'][7]=60;r=nets.decision(x)
    assert r['fault'][0]==1 and r['active'][0]==0 and r['next_at'][0]==7
    assert np.array_equal(r['t'],x['t'])


def test_bad_addresses_sticky_fault_and_empty_budget(fixture):
    _,cfg,params,actors,skill,nets,_=fixture
    for source in (-1,7,nets.capacity):
        x=inputs(nets);x.update(at=7,forced=1,copy=1,source=source)
        r=nets.decision(x)
        assert r['fault'][0]==1 and r['active'][0]==0
        assert r['next_at'][0]==7 and np.array_equal(r['t'],x['t'])
    for owner in (-1,nets.capacity):
        x=inputs(nets);x['owner']=owner
        r=nets.decision(x);assert r['fault'][0]==1 and r['active'][0]==0
    x=inputs(nets);x['fault']=1
    r=nets.decision(x);assert r['fault'][0]==1 and r['active'][0]==0
    c=Clock(cfg,params,actors,skill,nets);c.run([],limit=0,fixed_ticks=True)
    assert c.at==c.model_calls==c.base.pos==0 and not c.tokens
    assert not np.any(c.base.KT) and not np.any(c.base.VT)


def test_address_counter_mask_and_tail_are_compiled(fixture):
    *_,nets,_=fixture
    x=inputs(nets);x.update(at=7,owner=2)
    x['o'][:7]=[2,0,2,1,2,1,0];x['j'][:7]=[0,0,1,0,2,1,1]
    x['t'][:7]=[31,70,32,71,33,72,73];x['c'][2]=3;x['l'][34]=100
    r=nets.decision(x)
    assert r['local'][0]==3 and r['address'][0]==7 and r['next_at'][0]==8
    assert r['tail'].tolist()==[D.PAD]*3+[31,32,33,34]
    assert np.flatnonzero(r['k']).tolist()==[0,2,4,7]
    assert r['t'][7]==34 and r['o'][7]==2 and r['j'][7]==3
    expected=x['c'].copy();expected[2]+=1;assert np.array_equal(r['c'],expected)
    for net in (nets.decision.net,nets.commit.net):
        assert set(net.op_l[2])<={-1,1} and set(net.op_g[2])<={-1,1} and not net.heads


@pytest.mark.parametrize('mode',['inline','token'])
def test_full_traces_budget_cuts_and_absorbing_stop(fixture,mode):
    _,cfg,params,actors,skill,nets,_=fixture
    for case in [('nested',4,7,0),('chain',2,3,0,4),('siblings',4,7,1,2,9),('deep',4,7,0)]:
        oracle=scripted(Previous(cfg,params,actors,skill,mode,capacity=nets.capacity),case)
        c=Clock(cfg,params,actors,skill,nets,mode)
        c.run(oracle.tokens,limit=len(oracle.tokens),fixed_ticks=True);compare(oracle,c)
        snapshot=frozen(c)
        for _ in range(8):assert c.tick()['active']==0
        assert frozen(c)==snapshot
    # Native model policy (whatever the fixture weights produce), not teacher
    # actions, must also agree when the budget cuts across controller phases.
    prompt=D.prompt(('chain',2,3,0,4))
    for limit in (len(prompt),len(prompt)+1,len(prompt)+8,31,52,54,80):
        a=Previous(cfg,params,actors,skill,mode,capacity=nets.capacity);a.run(prompt,limit)
        b=Clock(cfg,params,actors,skill,nets,mode);b.run(prompt,limit,fixed_ticks=True)
        compare(a,b);snapshot=frozen(b)
        for _ in range(3):b.tick()
        assert frozen(b)==snapshot


def test_quotation_private_scratch_and_rejected_input(fixture):
    _,cfg,params,actors,skill,nets,_=fixture
    for secret,scratch in [([31],[32]),([33,34,35],[36,37])]:
        a=Previous(cfg,params,actors,skill,capacity=nets.capacity)
        a.feed([D.BOS,*secret,D.QUOTE,*D.leaf(2,3,0),D.PUBLISH,D.QUOTE,
                D.ASK,*D.leaf(4,7,0),D.GO]);a.drain()
        a.feed([*scratch,D.PUBLISH,D.encoded(11,0),D.RET]);a.drain()
        a.feed([D.PUBLISH,D.encoded(11,0),D.RET])
        b=Clock(cfg,params,actors,skill,nets);b.run(a.tokens,limit=len(a.tokens));compare(a,b)
    a=Previous(cfg,params,actors,skill,capacity=nets.capacity);a.feed([D.BOS,D.ASK,D.GO])
    with pytest.raises(ValueError,match='readout'):a.append(D.NUM)
    b=Clock(cfg,params,actors,skill,nets)
    with pytest.raises(ValueError,match='compiled clock'):b.run([D.BOS,D.ASK,D.GO,D.NUM],limit=8)
    compare(a,b);assert b.fault==1
    # A full physical cache must freeze, without invoking the decoder at N.
    a=Previous(cfg,params,actors,skill,capacity=nets.capacity);a.feed([D.BOS]*nets.capacity)
    b=Clock(cfg,params,actors,skill,nets);b.run(a.tokens,limit=nets.capacity)
    compare(a,b);snapshot=frozen(b);b.tick();assert frozen(b)==snapshot


def test_no_host_argmax_and_commit_gate(fixture,monkeypatch):
    _,cfg,params,actors,skill,nets,_=fixture
    def forbidden(*a,**kw):raise AssertionError('host argmax called')
    monkeypatch.setattr(np,'argmax',forbidden)
    c=Clock(cfg,params,actors,skill,nets,registry=False)
    c.run(D.prompt(('leaf',2,3,0)),limit=30)
    old=np.array([-2147483647,2147483647,0],np.int64);new=-old
    assert np.array_equal(nets.blend(old,new,0),old)
    assert np.array_equal(nets.blend(old,new,1),new)


def test_native_exports_and_execution_match_weights(fixture):
    p,_,_,_,_,nets,nd=fixture
    for name,source,args in [('decision','clock_net.tern',[str(D.V),str(nets.capacity)]),('commit','clock_commit_net.tern',[])]:
        src=ROOT/'examples/wire'/source;exe=p/name;out=p/(name+'_native');out.mkdir()
        build(src.read_text(),str(exe),str(src))
        subprocess.run([str(exe),*args,str(out)],env=cpu_env(),check=True,timeout=120)
        reference=nd/name
        assert {f.name for f in out.iterdir()}=={f.name for f in reference.iterdir()}
        assert all(f.read_bytes()==(out/f.name).read_bytes() for f in reference.iterdir())
    src=ROOT/'examples/clock_weights_probe.tern';exe=p/'probe'
    build(src.read_text(),str(exe),str(src))
    rows=[];expected=[];rng=np.random.default_rng(1109)
    indexes={int(w):i for i,w in enumerate(nets.decision.net.fw)}
    for j in range(12):
        x=inputs(nets);x['l']=rng.integers(-2147483647,2147483648,D.V,dtype=np.int64)
        x.update(at=j,owner=2);x['c'][2]=j
        x['t'][:j]=np.arange(j)+D.NUM;x['o'][:j]=2;x['j'][:j]=np.arange(j)
        if j%3==1:x.update(forced=1,copy=1,source=0)
        if j==11:x['halt']=1
        r=nets.decision(x)
        values=np.zeros(len(nets.decision.net.fnames),np.int64)
        for key,wires in nets.decision.inputs.items():values[[indexes[int(w)] for w in wires]]=x[key]
        rows.append(values)
        # Named wires may alias; take the computed output by wire identity.
        by_wire={int(w):int(v) for group,wireids in nets.decision.outputs.items() for w,v in zip(wireids,r[group])}
        expected.append([by_wire[w] for w in nets.decision.net.names.values()])
    np.save(p/'inputs.npy',np.array(rows,np.int64))
    subprocess.run([str(exe),str(nd/'decision'),str(p/'inputs.npy'),str(p/'outputs.npy')],env=cpu_env(),check=True,timeout=120)
    assert np.array_equal(np.load(p/'outputs.npy'),np.array(expected,np.int64))
