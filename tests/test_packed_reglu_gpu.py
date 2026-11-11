"""Real Metal tests: no device or compilation error is silently skipped."""
import concurrent.futures
import os
import sys
import numpy as np
import pytest
from ternary.paths import ROOT
from tfs.flat_reglu import Builder,Network
from tfs.packed_reglu import PackedNetwork,pack
from tfs.packed_reglu_gpu import MetalPackedNetwork
from tfs.recurrent_actor import Run
from tfs.lower_arithmetic import compare_runs
from tfs import actor_mid_data as D

pytestmark=pytest.mark.skipif(sys.platform!='darwin',reason='Requires Apple Metal')
WEIGHTS=ROOT/'examples/weights/recurrent_reglu'
from tfs.reglu_weights import ensure as _ensure_weights   # the archives live on Hugging Face
try:
    _ensure_weights(WEIGHTS)
except RuntimeError as _e:
    pytest.skip(f"the ReGLU weights are not available: {_e}", allow_module_level=True)


def network(builder,x,y):
    nx=len(x);ny=len(y)
    return Network(builder.finish(x,np.r_[x,y]),{'x':np.zeros(nx,np.int64)},
        {'x':dict(start=0,stop=nx,shape=[nx],dtype='int64')},
        {'y':dict(start=nx,stop=nx+ny,shape=[ny],dtype='int64')},{})


def test_wide_narrow_dependencies_and_concurrent_calls():
    b=Builder();x=b.allocate(1025);y=x
    for _ in range(5):y=b.add(y,b.one)
    # Deep narrow path followed by late independent rows forces reordering.
    z=y[:37]
    for _ in range(35):z=b.add(z,b.one)
    y=np.r_[y,z,b.neg(x)]
    cpu=PackedNetwork(pack(network(b,x,y)))
    with MetalPackedNetwork(cpu.packed) as gpu:
        rng=np.random.default_rng(941);inputs=[rng.integers(-1000,1000,len(x),dtype=np.int64) for _ in range(12)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:outputs=list(pool.map(gpu.step,inputs))
        for a,out in zip(inputs,outputs):assert np.array_equal(out,cpu.step(a))
        info=gpu.info();assert info['levels']>=35 and info['submissions']==12
        assert info['last_gpu_seconds']>0 and not info['cpu_fallback']
    gpu.close()
    with pytest.raises(RuntimeError,match='closed'):gpu.step(inputs[0])


@pytest.mark.parametrize('kind',['left','gate','product'])
def test_int64_boundary_and_overflow(kind):
    b=Builder();x=b.allocate(4)
    if kind=='left':y=b.gate(np.array([[x[0],x[1]]]),[1,-1],np.array([[b.one]]),1)
    elif kind=='gate':y=b.gate(np.array([[b.one]]),1,np.array([[x[0],x[1]]]),[1,-1])
    else:y=b.gate(np.array([[x[0]]]),1,np.array([[x[1]]]),1)
    cpu=PackedNetwork(pack(network(b,x,y)))
    values=[-2**63,-2**63+1,-2**32,-1,0,1,2,2**31,2**32,2**62,2**63-1]
    rng=np.random.default_rng(942)
    pairs=[(a,c) for a in values for c in values]+[(int(a),int(c)) for a,c in rng.integers(-2**63,2**63-1,(128,2))]
    with MetalPackedNetwork(cpu.packed) as gpu:
        for a,c in pairs:
            inp=np.array([a,c,0,0],np.int64);results=[]
            for net in (cpu,gpu):
                try:results.append(('value',net.step(inp).tolist()))
                except ArithmeticError:results.append(('overflow',))
            assert results[0]==results[1],(kind,a,c,results)


def test_explicit_device_guard_and_invalid_input(monkeypatch):
    b=Builder();x=b.allocate(2);p=pack(network(b,x,b.neg(x)))
    monkeypatch.setenv('TERN_NO_GPU','1')
    with pytest.raises(RuntimeError,match='forbids Metal'):MetalPackedNetwork(p)
    monkeypatch.delenv('TERN_NO_GPU')
    p['li'][0]=p['wire_count'][0]
    with pytest.raises(ValueError):MetalPackedNetwork(p)


@pytest.mark.parametrize('mode',['inline','token'])
def test_full_model_every_microtick_and_intervention(mode):
    cpu=PackedNetwork.load(WEIGHTS/(mode+'.npz'));nf=len(cpu.packed['fw'])
    with MetalPackedNetwork(cpu.packed) as gpu:
        for delta in (0,1):
            state=cpu.fresh();prompt=D.prompt(('chain',2,3,0,4))
            state['p'][:len(prompt)]=prompt;state['prompt_length'][:]=len(prompt)
            state['budget'][:]=80;state['intervention_delta'][:]=delta
            x=np.concatenate([v.astype(np.int64).ravel() for v in state.values()]);y=x.copy()
            for _ in range(481):
                a=cpu.step(x);c=gpu.step(y);assert np.array_equal(a,c)
                x=a[:nf];y=c[:nf]
                if c[gpu.observer_layout['stopped']['start']]:break
            run=Run(gpu);run.state={k:y[v['start']:v['stop']].astype(v['dtype']).reshape(v['shape']) for k,v in gpu.layout.items()}
            assert run.regs['halt'] and run.public_answer()==[D.encoded(9+delta,0)]
            for _ in range(5):assert np.array_equal(gpu.step(y)[:nf],y)


def test_real_execution_without_cpu_gate_or_unpack_fallback(monkeypatch):
    import tfs.packed_reglu as module
    def forbidden(*a,**kw):raise AssertionError('CPU fallback or weight expansion')
    monkeypatch.setattr(PackedNetwork,'step',forbidden);monkeypatch.setattr(module,'kernel',forbidden)
    monkeypatch.setattr(module,'unpack',forbidden);monkeypatch.setattr(np,'unpackbits',forbidden)
    with MetalPackedNetwork.load(WEIGHTS/'inline.npz') as gpu:
        x=np.concatenate([v.astype(np.int64).ravel() for v in gpu.fresh().values()])
        for _ in range(7):x=gpu.step(x)[:len(x)]
        info=gpu.info();assert info['submissions']==7 and info['last_gpu_seconds']>0
        assert gpu.packed['li'].dtype==np.uint32 and gpu.packed['lc_sign'].dtype==np.uint8


def test_budget_fault_and_disabled_skill():
    for mode in ('inline','zero'):
        cpu=PackedNetwork.load(WEIGHTS/(mode+'.npz'))
        with MetalPackedNetwork(cpu.packed) as gpu:
            for budget in (0,17):
                prompt=[] if budget==0 else D.prompt(('chain',2,3,0,4))
                a,b=Run(cpu),Run(gpu);a.run(prompt,budget);b.run(prompt,budget);compare_runs(a,b)
            a,b=Run(cpu),Run(gpu);prompt=D.prompt(('chain',2,3,0,4))
            if mode=='zero':
                a.run(prompt,80);b.run(prompt,80);compare_runs(a,b)
                assert b.public_answer()!=D.teacher(('chain',2,3,0,4),'inline')[3]
            else:
                for run in (a,b):
                    run.state['intervention_delta'][:]=100
                    with pytest.raises(ValueError):run.run(prompt,80)
                compare_runs(a,b)
