import os
from pathlib import Path
import numpy as np
import pytest
from tfs.flat_reglu import Builder,Network
from tfs.lower_reglu import lower
from tfs.reglu_cpu import evaluate
from tfs.tensor_recurrence import Graph,OPS
from tfs.recurrent_actor import Run
from tfs.lower_arithmetic import compare_runs
from tfs.actor_mid_eval import flat_teacher
from tfs import actor_mid_data as D
from tests.test_recurrent_arithmetic import fixture,models as arithmetic_models


def test_scalar_shifts_and_modular_casts():
    b=Builder();x=b.allocate(1);outputs=[];spec=[]
    for shift in (0,1,8,14,16,23,24,32,34,40,62):
        for rounded in (False,True):
            outputs.extend(b.shift(x,shift,rounded));spec.append(('shift',shift,rounded))
    for dtype in ('int8','int32'):
        outputs.extend(b.cast(x,dtype));spec.append(('cast',dtype))
    p=b.finish(x,outputs);rng=np.random.default_rng(901)
    values=np.r_[np.arange(-260,261),[-2**60,2**60,-2**31-1,-2**31,2**31-1,2**31,2**32-1],rng.integers(-2**60,2**60,512)].astype(np.int64)
    actual=evaluate(*(p[k] for k in Network.ORDER),values)
    for result,s in zip(actual,spec):
        if s[0]=='shift':
            _,shift,rounded=s;half=(1<<(shift-1)) if rounded and shift else 0
            expected=(values+half)>>shift
        else:expected=values.astype(s[1]).astype(np.int64)
        assert np.array_equal(result,expected),s
    assert set(p['lc'])<={-1,1} and set(p['gc'])<={-1,1}


def test_tensor_contractions_routing_and_roundtrip(tmp_path):
    g=Graph();a=g.state('a',np.zeros((2,3),np.int64));w=g.state('w',np.zeros((3,4),np.int64));mask=g.state('mask',np.zeros((2,4),np.int64))
    product=g.op('matmul',a,w);selected=g.op('where',mask,product,g.op('mul',product,g.const(np.array(-3))))
    g.outputs={k:'s:'+k for k in g.initial}
    g.observers=dict(product=product,selected=selected,maximum=g.op('max',selected,axis=-1,keepdims=True),
        sum=g.op('sum',selected,axis=0),transpose=g.op('transpose',selected,axes=[1,0]),
        gather=g.op('take',selected,g.const(np.array([3,1,0,1])),axis=1),
        narrow=g.op('cast',selected,dtype='int8'),sign=g.op('sign',selected))
    n=lower(g,None);n.save(tmp_path/'flat');n=Network.load(tmp_path/'flat');rng=np.random.default_rng(902)
    for _ in range(30):
        state=dict(a=rng.integers(-200,201,(2,3)),w=rng.integers(-200,201,(3,4)),mask=rng.integers(0,2,(2,4)))
        expected,eo=g(state);actual,ao=n(state)
        for k in eo:assert np.array_equal(eo[k],ao[k]),k
        for k in expected:assert np.array_equal(expected[k],actual[k]),k


def test_invalid_native_program_is_rejected():
    b=Builder();x=b.allocate(1);y=b.mul(x,b.const(3));p=b.finish(x,y)
    Network.validate(p)
    for key,value in [('li',len(p['initial'])),('gc',2),('gi',-1)]:
        bad={k:v.copy() for k,v in p.items()};bad[key][0]=value
        with pytest.raises(ValueError):Network.validate(bad)


@pytest.fixture(scope='module')
def models(request,tmp_path_factory):
    root=os.environ.get('TERN_FLAT_BASE');flat=os.environ.get('TERN_FLAT_NETS')
    if bool(root)!=bool(flat):raise ValueError('Supply both flat artifact directories')
    if root:
        return ({m:Graph.load(Path(root)/m) for m in ('inline','token','zero')},
                {m:Network.load(Path(flat)/m) for m in ('inline','token','zero')})
    _,base=request.getfixturevalue('arithmetic_models')
    nets=request.getfixturevalue('fixture')[1];directory=tmp_path_factory.mktemp('flat')
    compiled={}
    for mode,g in base.items():
        n=lower(g,nets['div63'].program);n.save(directory/mode)
        compiled[mode]=Network.load(directory/mode)
    return base,compiled


@pytest.mark.parametrize('mode',['inline','token'])
def test_all_microstates_and_raw_feedback(models,mode):
    reference,compiled=models;a=Run(reference[mode],trace=True);b=Run(compiled[mode],trace=True)
    prompt=flat_teacher(('chain',2,3,0,4),mode)
    for r in (a,b):
        r.state['p'][:len(prompt)]=prompt;r.state['prompt_length'][:]=len(prompt);r.state['budget'][:]=len(prompt)
    n=compiled[mode];flat=np.concatenate([v.astype(np.int64).ravel() for v in b.state.values()])
    for _ in range(6*len(prompt)+3):
        expected=a.tick();output=n.step(flat);flat=output[:len(flat)]
        # Compare values before the ABI's narrow dtype conversions, so those
        # conversions cannot conceal missing compiled modular casts.
        want=np.concatenate([a.state[k].astype(np.int64).ravel() for k in n.initial])
        assert np.array_equal(flat,want)
        for k,v in n.layout.items():b.state[k]=flat[v['start']:v['stop']].astype(v['dtype']).reshape(v['shape'])
        for k,v in n.observer_layout.items():
            assert np.array_equal(output[v['start']:v['stop']].reshape(v['shape']),expected[k]),k
    frozen=flat.copy()
    for _ in range(7):flat=n.step(flat)[:len(flat)]
    assert np.array_equal(flat,frozen)


def test_no_tensor_or_arithmetic_dispatch_at_runtime(models,monkeypatch):
    base,nets=models;case=('chain',2,3,0,4);prompt=flat_teacher(case,'inline')
    a=Run(base['inline']);a.run(prompt,len(prompt))
    def forbidden(*a,**kw):raise AssertionError('Tensor numerical dispatcher executed')
    for name in OPS:monkeypatch.setitem(OPS,name,forbidden)
    monkeypatch.setattr(np,'matmul',forbidden);monkeypatch.setattr(np,'einsum',forbidden)
    b=Run(nets['inline']);b.run(prompt,len(prompt));compare_runs(a,b)
    assert nets['inline'].meta['runtime_opcodes']==['affine_times_relu_affine']


def test_budget_fault_isolation_and_ternary_weights(models):
    base,nets=models
    for mode in ('inline','token'):
        for limit in (0,17):
            prompt=[] if not limit else D.prompt(('chain',2,3,0,4))
            a=Run(base[mode]);b=Run(nets[mode]);a.run(prompt,limit);b.run(prompt,limit);compare_runs(a,b)
        a=Run(base[mode]);b=Run(nets[mode]);prompt=flat_teacher(('chain',2,3,0,4),mode)
        for r in (a,b):
            r.state['intervention_delta'][:]=100
            with pytest.raises(ValueError):r.run(prompt,len(prompt))
        compare_runs(a,b)
        before={k:v.copy() for k,v in b.state.items()}
        for _ in range(7):b.tick()
        assert all(np.array_equal(v,b.state[k]) for k,v in before.items())
        p=nets[mode].program
        assert set(np.unique(p['lc']))<={-1,1} and set(np.unique(p['gc']))<={-1,1}
        assert len(p['fw'])==sum(v.size for v in nets[mode].initial.values())
        assert np.array_equal(np.sort(p['ow']),np.unique(p['ow']))
