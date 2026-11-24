import math
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tern import intref as R, intref_train as RT, intref_hybrid as H
from tern import intref_hybrid_decode as HD
from tern.compiler import build
from ternary.paths import ROOT
from tfs.arithmetic_circuits import export,load,SPECS
from tfs.lower_arithmetic import Builder,lower,REMOVED
from tfs.tensor_recurrence import Graph,OPS
from tfs.recurrent_actor import Run,compile_graph,export_phase
from tfs.actor_mid_eval import flat_teacher
from tfs import actor_mid_data as D
from tfs.actor_mid import Skill
from tfs.compiled_clock import Nets,export as export_clock
from tfs.region import Nets as Actors
from tests.test_hybrid_decode import make_ckpt


def cpu_env():return {**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_THREADS':'2'}


@pytest.fixture(scope='module')
def fixture(tmp_path_factory):
    p=tmp_path_factory.mktemp('recurrent_arithmetic')
    directory=Path(os.environ['TERN_ARITHMETIC_NETS']) if os.environ.get('TERN_ARITHMETIC_NETS') else export(p/'arithmetic')
    return p,load(directory),directory


@pytest.fixture(scope='module')
def models(fixture):
    p,nets,_=fixture
    if os.environ.get('TERN_RECURRENT_BASE'):
        base={m:Graph.load(Path(os.environ['TERN_RECURRENT_BASE'])/m) for m in ('inline','token','zero')}
    else:
        data=p/'data';D.build(data);checkpoint=make_ckpt(p,[D.V,128,4,4,8,4,1,40])
        cfg,params=HD.load_params(checkpoint);clocks=Nets(export_clock(p/'clock'))
        actors=Actors(data/'actors',D.V);skill=Skill(data);phase=export_phase(p/'phase')
        base={m:compile_graph(cfg,params,actors,skill,clocks,phase,m) for m in ('inline','token','zero')}
    changed={}
    for mode,g in base.items():
        revised=lower(g,nets);revised.save(p/mode);changed[mode]=Graph.load(p/mode)
    return base,changed


def compare(a,b):
    assert a.records==b.records and a.events==b.events
    assert a.ticks==b.ticks and a.skill_calls==b.skill_calls and a.layer_checks==b.layer_checks
    assert a.forbidden_nonzero==b.forbidden_nonzero==0
    assert set(a.state)==set(b.state)
    for k in a.state:
        assert a.state[k].dtype==b.state[k].dtype and np.array_equal(a.state[k],b.state[k]),k
    if a.trace and b.trace:
        assert a.phases==b.phases and len(a.blocks)==len(b.blocks)
        for x,y in zip(a.blocks,b.blocks):assert x[:2]==y[:2] and np.array_equal(x[2],y[2])


def test_division_exhaustive_and_full_width(fixture):
    nets=fixture[1]
    with pytest.raises(ValueError,match='Expected 2 features'):
        nets['div63'](np.array([1],np.int64))
    aa,bb=np.meshgrid(np.arange(-128,128,dtype=np.int64),np.arange(-128,128,dtype=np.int64),indexing='ij')
    result=nets['div63'](aa,bb);live=bb!=0
    assert np.array_equal(result['valid'],live)
    assert np.array_equal(result['q'][live],aa[live]//bb[live])
    assert np.array_equal(result['r'][live],aa[live]%bb[live])
    assert np.all(result['q'][~live]==0) and np.all(result['r'][~live]==0)
    rng=np.random.default_rng(1310);M=2**63-1
    edges=np.array([0,1,-1,2**31,-2**31,2**32,-2**32,2**62,-2**62,M,-M],np.int64)
    a,b=np.meshgrid(edges,edges,indexing='ij');a=a.ravel();b=b.ravel();keep=b!=0
    a=np.concatenate([a[keep],rng.integers(-M,M,12000,dtype=np.int64)])
    b=np.concatenate([b[keep],rng.integers(-M,M,12000,dtype=np.int64)]);b=np.where(b==0,1,b)
    result=nets['div63'](a,b)
    assert np.all(result['valid']==1)
    assert np.array_equal(result['q'],a//b) and np.array_equal(result['r'],a%b)
    # INT64_MIN is outside the declared signed-magnitude domain: checked
    # generic arithmetic must reject it, never silently wrap or invoke C UB.
    with pytest.raises(ArithmeticError):nets['div63'](np.array([-2**63],np.int64),np.array([1],np.int64))
    for bits in (3,6,16,19,26,33):
        den=rng.integers(1,1<<min(25,63-bits),500,dtype=np.int64)
        q=rng.integers(0,1<<bits,500,dtype=np.int64);rem=rng.integers(0,100,500,dtype=np.int64)%den
        num=(q*den+rem)*rng.choice(np.array([-1,1],np.int64),500);den*=rng.choice(np.array([-1,1],np.int64),500)
        actual=nets[f'small{bits}'](num,den)
        assert np.all(actual['valid']==1) and np.array_equal(actual['q'],num//den)
        assert np.array_equal(actual['r'],num%den)
    assert nets['small3'](np.array([100]),np.array([1]))['valid'][0]==0


def test_square_root_exhaustive_and_square_boundaries(fixture):
    net=fixture[1]['sqrt63'];rng=np.random.default_rng(1311)
    roots=[0,1,2,3,15,16,255,256,65535,65536,2**30,2**31,3037000499]
    values=list(range(65536))
    for root in roots:
        values.extend(x for x in (root*root-1,root*root,root*root+1) if 0<=x<2**63)
    values.extend(rng.integers(0,2**63-1,12000,dtype=np.int64).tolist())
    values=np.array(values,np.int64);result=net(values)
    expected=np.array([math.isqrt(int(x)) for x in values],np.int64)
    assert np.array_equal(result['root'],expected)
    assert np.array_equal(result['remainder'],values-expected*expected)


def test_norm_rounding_saturation_and_extremes(fixture):
    rng=np.random.default_rng(1312);g=Graph();b=Builder(g,fixture[1])
    x=g.state('x',np.zeros((1,128),np.int64));gain=g.state('gain',np.ones((1,128),np.int64))
    q,a,rms=b.norm(x,gain,128);g.outputs=dict(q=q,a=a,rms=rms)
    rows=[];gains=[]
    for value in (0,1,-1,127,-128,32767,32768,-32768,-32769,2**24-1,2**24,2**31-1,-2**31):
        for scale in (0,1,-1,65536,-65536,2**31-1,-2**31):
            rows.append(np.full(128,value,np.int64));gains.append(np.full(128,scale,np.int64))
    rows.extend(rng.integers(-2**31,2**31,(256,128),dtype=np.int64))
    gains.extend(rng.integers(-2**31,2**31,(256,128),dtype=np.int64))
    # One large component exercises varying shift, epsilon and sparse norms.
    for bit in range(32):
        row=np.zeros(128,np.int64);row[bit]=min(1<<bit,2**31-1)
        rows.append(row);gains.append(np.full(128,65536,np.int64))
    state=dict(x=np.array(rows),gain=np.array(gains));actual,_=g(state)
    expected=RT.inorm(state['x'],state['gain'],128)
    assert all(np.array_equal(actual[k],v) for k,v in zip(('q','a','rms'),expected))
    g.save(fixture[0]/'normalization');restored=Graph.load(fixture[0]/'normalization')
    again,_=restored(state);assert all(np.array_equal(again[k],v) for k,v in actual.items())


def test_helpers_have_no_hidden_division_or_sqrt(fixture):
    rng=np.random.default_rng(1313);g=Graph();b=Builder(g,fixture[1])
    x=g.state('x',rng.integers(-H.QKV_MAX,H.QKV_MAX+1,(8,128),dtype=np.int64))
    p=g.state('p',rng.integers(-H.P_MAX,H.P_MAX+1,(8,16),dtype=np.int64))
    e=g.state('e',rng.integers(0,1073682384,(4,160),dtype=np.int64))
    d=g.state('d',np.array([0,-1,-45425,-45426,-45427,-40*45426,-41*45426,-2**60],np.int64))
    quant=b.quant(x);codes=b.codes(p,8,127,None);levels=b.levels(x,4,32,4)
    total=g.op('sum',e,axis=-1,keepdims=True)
    g.outputs=dict(quant0=quant[0],quant1=quant[1],codes0=codes[0],codes1=codes[1],levels=levels,
        exp=b.exp(d),probabilities=b.probabilities(e,total,g.const(np.array(15))))
    state=g.fresh();out,_=g(state)
    qr=H.quant(state['x']);cr=H.gated_codes(state['p'],type('Cfg',(),dict(F=8,CQ=127))(),None)[1:3]
    assert all(np.array_equal(out[f'quant{i}'],v) for i,v in enumerate(qr))
    assert all(np.array_equal(out[f'codes{i}'],v) for i,v in enumerate(cr))
    assert np.array_equal(out['levels'],H.kv_quant(state['x'],type('Cfg',(),dict(H=4,DH=32,KVQ=4))()))
    assert np.array_equal(out['exp'],R.iexp(state['d']))
    assert np.array_equal(out['probabilities'],H.qprobs(state['e'],state['e'].sum(-1,keepdims=True),15))


@pytest.mark.parametrize('mode',['inline','token'])
def test_full_actors_microstates_and_intervention(models,mode):
    base,changed=models
    for case in [('nested',4,7,0),('chain',2,3,0,4),('siblings',4,7,1,2,9),('deep',4,7,0)]:
        a=Run(base[mode],trace=True);b=Run(changed[mode],trace=True)
        prompt=flat_teacher(case,mode)
        a.run(prompt,len(prompt));b.run(prompt,len(prompt));compare(a,b)
        before={k:v.copy() for k,v in b.state.items()}
        for _ in range(7):b.tick()
        assert all(np.array_equal(before[k],v) for k,v in b.state.items())
    for delta in (0,1):
        a=Run(base[mode]);b=Run(changed[mode])
        for run in (a,b):run.state['intervention_delta'][:]=delta;run.run(D.prompt(('chain',2,3,0,4)),80)
        compare(a,b)
    # Directly compare all 42 recurrent tensors at every microtick, not only
    # completed-token boundaries, including a live skill and the final halt.
    a=Run(base[mode]);b=Run(changed[mode]);prompt=flat_teacher(('chain',2,3,0,4),mode)
    for run in (a,b):
        run.state['p'][:len(prompt)]=prompt;run.state['prompt_length'][:]=len(prompt);run.state['budget'][:]=len(prompt)
    for _ in range(6*len(prompt)+1):a.tick();b.tick();compare(a,b)


def test_loaded_lowering_cannot_call_old_arithmetic(models,monkeypatch):
    base,changed=models;prompt=flat_teacher(('chain',2,3,0,4),'inline')
    a=Run(base['inline']);a.run(prompt,len(prompt))
    def forbidden(*args,**kwargs):raise AssertionError('old arithmetic callback executed')
    for name in REMOVED:monkeypatch.setitem(OPS,name,forbidden)
    for module,name in [(R,'isqrt'),(math,'isqrt'),(R,'iexp'),(RT,'inorm'),(H,'quant'),(H,'kv_quant'),(H,'gated_codes'),(H,'qprobs'),(H,'cube')]:
        monkeypatch.setattr(module,name,forbidden)
    b=Run(changed['inline']);b.run(prompt,len(prompt));compare(a,b)
    assert not REMOVED.intersection(n['op'] for n in changed['inline'].nodes)


def test_native_exporters_and_ternary_coefficients(fixture):
    p,nets,directory=fixture;src=ROOT/'examples/wire/arithmetic_net.tern';exe=p/'arithmetic_export'
    build(src.read_text(),str(exe),str(src))
    for name,(kind,bits) in SPECS.items():
        out=p/name;out.mkdir()
        subprocess.run([str(exe),kind,str(bits),str(out)],check=True,env=cpu_env(),timeout=120)
        files=list((directory/name).iterdir())
        assert {x.name for x in files}=={x.name for x in out.iterdir()}
        assert all(x.read_bytes()==(out/x.name).read_bytes() for x in files)
        program=nets[name].program
        assert set(program[5])<={-1,1} and set(program[8])<={-1,1}


def test_budget_and_fault_absorption(models):
    base,changed=models
    for mode in ('inline','token'):
        for limit in (0,16,31):
            prompt=[] if limit==0 else D.prompt(('chain',2,3,0,4))
            a=Run(base[mode]);b=Run(changed[mode]);a.run(prompt,limit);b.run(prompt,limit);compare(a,b)
            before={k:v.copy() for k,v in b.state.items()};b.tick()
            assert all(np.array_equal(before[k],v) for k,v in b.state.items())
    for delta,prompt in [(0,[D.BOS,D.ASK,D.GO,D.NUM]),(100,flat_teacher(('chain',2,3,0,4),'inline'))]:
        a=Run(base['inline']);b=Run(changed['inline'])
        for run in (a,b):
            run.state['intervention_delta'][:]=delta
            with pytest.raises(ValueError):run.run(prompt,len(prompt)+1)
        compare(a,b);before={k:v.copy() for k,v in b.state.items()}
        for _ in range(7):b.tick()
        assert all(np.array_equal(before[k],v) for k,v in b.state.items())
