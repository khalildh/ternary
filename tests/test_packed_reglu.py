import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pytest
from ternary.paths import ROOT
from tfs.flat_reglu import Builder,Network
from tfs.packed_reglu import PackedNetwork,pack,unpack,save,program_digest
from tfs.recurrent_actor import Run
from tfs.lower_arithmetic import compare_runs
from tfs import actor_mid_data as D

ARTIFACTS=ROOT/'examples/weights/recurrent_reglu'
from tfs.reglu_weights import ensure as _ensure_weights   # the archives live on Hugging Face
try:
    _ensure_weights(ARTIFACTS)
except RuntimeError as _e:
    pytest.skip(f"the ReGLU weights are not available: {_e}", allow_module_level=True)


def small_network():
    rng=np.random.default_rng(8401);b=Builder();x=b.allocate(17)
    y=b.gate(x[rng.integers(0,17,(37,3))],rng.choice([-1,1],(37,3)),
             x[rng.integers(0,17,(37,2))],rng.choice([-1,1],(37,2)))
    p=b.finish(x,np.r_[x,y]);layout={'x':dict(start=0,stop=17,shape=[17],dtype='int64')}
    obs={'y':dict(start=17,stop=54,shape=[37],dtype='int64')}
    return Network(p,{'x':np.arange(17,dtype=np.int64)-8},layout,obs,{})


def reference(mode,packed):
    external=os.environ.get('TERN_PACKED_REFERENCE')
    return Network.load(Path(external)/mode) if external else unpack(packed)


def test_signed_bytes_roundtrip_and_noncontiguous_arrays(tmp_path):
    a=small_network();data=pack(a)
    # Constructor must not hand strided uint32 views to a contiguous native ABI.
    for key in ('li','gi'):
        storage=np.zeros(2*len(data[key]),np.uint32);storage[::2]=data[key];data[key]=storage[::2]
    b=PackedNetwork(data);path=tmp_path/'packed.npz';save(b,path);b=PackedNetwork.load(path)
    restored=unpack(b);assert program_digest(a)==program_digest(restored)
    assert np.array_equal(a.initial['x'],restored.initial['x'])
    rng=np.random.default_rng(8402)
    for _ in range(100):
        x=rng.integers(-10**6,10**6,17,dtype=np.int64)
        assert np.array_equal(a.step(x),b.step(x))
    with pytest.raises(ValueError):b.packed['li'][0]=0
    with pytest.raises(TypeError):b.packed['li']=np.zeros(1,np.uint32)


@pytest.mark.parametrize('side',['left','gate','product'])
def test_checked_int64_overflow(side):
    b=Builder();x=b.allocate(1)
    if side=='left':y=b.gate(x[:,None],-1,np.full((1,1),b.one),1)
    elif side=='gate':y=b.gate(np.full((1,1),b.one),1,x[:,None],-1)
    else:y=b.mul(x,b.const(7))
    p=b.finish(x,y);a=Network(p,{'x':np.zeros(1,np.int64)},
        {'x':dict(start=0,stop=1,shape=[1],dtype='int64')},{},{})
    packed=PackedNetwork(pack(a))
    for value in (0,1,-1,2**31,-2**31,-2**63,2**63-1):
        result=[]
        for net in (a,packed):
            try:result.append(('value',net.step(np.array([value],np.int64)).tolist()))
            except ArithmeticError:result.append(('overflow',))
        assert result[0]==result[1]


@pytest.mark.parametrize('damage',['index','dtype','offsets','sign_length','padding','duplicate_input','state','port','format'])
def test_invalid_artifact_fails_before_native(damage):
    p=pack(small_network())
    if damage=='index':p['li'][0]=p['wire_count'][0]
    elif damage=='dtype':p['li']=p['li'].astype(np.int64)
    elif damage=='offsets':p['lp'][-1]=0
    elif damage=='sign_length':p['lc_sign']=p['lc_sign'][:-1]
    elif damage=='padding':p['lc_sign'][-1]|=128
    elif damage=='duplicate_input':p['fw'][1]=p['fw'][0]
    elif damage=='state':p['state_index'][0]=len(p['fw'])
    else:
        d=json.loads(p['metadata'].tobytes())
        if damage=='port':d['layout']['x']['stop']+=1
        else:d['format']='unknown'
        p['metadata']=np.frombuffer(json.dumps(d).encode(),np.uint8)
    with pytest.raises(ValueError):PackedNetwork(p)


def test_packer_rejects_narrowing_and_nonternary_edges():
    for key,value in [('li',1<<32),('lc',0)]:
        n=small_network();n.program[key][0]=value
        with pytest.raises(ValueError):pack(n)


@pytest.mark.parametrize('mode',['inline','token','zero'])
def test_committed_artifacts_are_exact(mode):
    manifest=json.loads((ARTIFACTS/'manifest.json').read_text())['artifacts'][mode]
    path=ARTIFACTS/manifest['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['sha256']
    packed=PackedNetwork.load(path);a=reference(mode,packed);b=unpack(packed)
    assert program_digest(a)==program_digest(b)==manifest['program_sha256']
    for k,v in a.program.items():assert np.array_equal(v,b.program[k]),k
    for k,v in a.initial.items():assert np.array_equal(v,b.initial[k]) and v.dtype==b.initial[k].dtype,k
    assert sum(v.nbytes for v in packed.packed.values())==manifest['packed_array_bytes']


@pytest.mark.parametrize('mode',['inline','token'])
def test_every_microtick_and_intervention(mode):
    p=PackedNetwork.load(ARTIFACTS/(mode+'.npz'));a=reference(mode,p);nf=len(p.packed['fw'])
    answers=[]
    for delta in (0,1):
        state=p.fresh();prompt=D.prompt(('chain',2,3,0,4))
        state['p'][:len(prompt)]=prompt;state['prompt_length'][:]=len(prompt);state['budget'][:]=80;state['intervention_delta'][:]=delta
        x=np.concatenate([v.astype(np.int64).ravel() for v in state.values()]);y=x.copy()
        for _ in range(481):
            ax=a.step(x);by=p.step(y)
            assert np.array_equal(ax,by)  # All state and observer values, before ABI narrowing.
            x=ax[:nf];y=by[:nf]
            if by[p.observer_layout['stopped']['start']]:break
        run=Run(p);run.state={k:y[v['start']:v['stop']].astype(v['dtype']).reshape(v['shape']) for k,v in p.layout.items()}
        assert run.regs['halt'];assert run.public_answer()==[D.encoded(9+delta,0)]
        answers.append(run.public_answer());frozen=y.copy()
        for _ in range(7):y=p.step(y)[:nf]
        assert np.array_equal(y,frozen)
    assert answers[0]!=answers[1]


def test_inference_does_not_expand_program(monkeypatch):
    import tfs.packed_reglu as module
    def forbidden(*a,**kw):raise AssertionError('Packed inference expanded its program')
    monkeypatch.setattr(np,'unpackbits',forbidden);monkeypatch.setattr(module,'unpack',forbidden)
    monkeypatch.setattr(Network,'__init__',forbidden)
    n=PackedNetwork.load(ARTIFACTS/'inline.npz');x=np.concatenate([v.astype(np.int64).ravel() for v in n.initial.values()])
    for _ in range(7):x=n.step(x)[:len(x)]
    assert all(n.packed[k].dtype==np.uint32 for k in module.INDEX_KEYS)
    assert n.packed['lc_sign'].dtype==np.uint8 and 'initial' not in n.packed


def test_disabled_skill_fault_and_budget():
    for mode in ('inline','zero'):
        p=PackedNetwork.load(ARTIFACTS/(mode+'.npz'));ref=reference(mode,p)
        case=('chain',2,3,0,4)
        for limit in (0,17):
            prompt=[] if not limit else D.prompt(case)
            a=Run(ref);b=Run(p);a.run(prompt,limit);b.run(prompt,limit);compare_runs(a,b)
        if mode=='zero':
            a=Run(ref);b=Run(p);a.run(D.prompt(case),80);b.run(D.prompt(case),80);compare_runs(a,b)
            assert b.public_answer()!=D.teacher(case,'inline')[3]
        else:
            a=Run(ref);b=Run(p)
            for r in (a,b):
                r.state['intervention_delta'][:]=100
                with pytest.raises(ValueError):r.run(D.prompt(case),80)
            compare_runs(a,b)
