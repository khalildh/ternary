import numpy as np
import pytest
from tfs import shared_actor as S
from tfs import actor_mid_data as D
from tfs.actor_mid_eval import flat_teacher
from tfs.recurrent_actor import Run, compare, compile_graph
from tfs.tensor_recurrence import Graph, OPS
from triadic.step_loops import integer_matmuls


@pytest.fixture(scope='module')
def model(tmp_path_factory):
    path=tmp_path_factory.mktemp('shared_actor')
    return path,S.build(path)


@pytest.fixture(autouse=True)
def integers():
    old=OPS['matmul']
    with integer_matmuls():
        OPS['matmul']=np.matmul
        try:yield
        finally:OPS['matmul']=old


def same(a,b):
    assert a.keys()==b.keys()
    for k in a:
        assert a[k].dtype==b[k].dtype and np.array_equal(a[k],b[k]),k


@pytest.mark.parametrize('mode',['inline','token','zero'])
def test_unrolled_reference_and_actor_traces(model,mode):
    _,(cfg,params,actors,skill,clock,graphs,baseline)=model
    for case in [('leaf',2,3,0),('nested',4,7,0),('chain',2,3,0,4),
                 ('siblings',4,7,1,2,9),('deep',4,7,0)]:
        for supplied in (False,True):
            prompt=flat_teacher(case,mode) if supplied else D.prompt(case)
            limit=len(prompt) if supplied else 80
            a=S.Clock(cfg,S.tied_parameters(params),actors,skill,clock,mode,registry=False,trace=True)
            b=Run(graphs[mode],trace=True)
            a.run(prompt,limit);b.run(prompt,limit);compare(a,b)
    same(baseline.initial,graphs['inline'].initial)
    assert sum(x.nbytes for x in graphs['inline'].constants.values()) < sum(x.nbytes for x in baseline.constants.values())


def test_live_skill_snapshot_and_cache_isolation(model):
    path,(_,_,_,_,_,graphs,_)=model
    g=graphs['inline'];r=Run(g)
    prompt=flat_teacher(('chain',2,3,0,4),'inline')
    r.state['p'][:len(prompt)]=prompt;r.state['prompt_length'][:]=len(prompt);r.state['budget'][:]=len(prompt)
    snapshots=0
    for _ in range(6*len(prompt)+1):
        before={k:v.copy() for k,v in r.state.items()}
        obs=r.tick()
        for k in ('KT','KS','VT','VS'):
            for l in range(4):
                if not obs['block'][l]:assert np.array_equal(before[k][l],r.state[k][l])
                else:
                    outside=np.arange(g.meta['capacity'])!=int(before['ctx_address'][0])
                    assert np.array_equal(before[k][l,outside],r.state[k][l,outside])
        if obs['block'][D.CUT] and obs['skill'][0]:
            snapshots+=1
            # Skill enters the residual mid-pass, with explicit actor state
            # untouched; the following shared attention read sees its effect.
            disabled,_=graphs['zero'](before)
            assert not np.array_equal(disabled['x'],r.state['x'])
            for k in ('regs','o','j','c','KT','KS','VT','VS'):
                assert np.array_equal(disabled[k],r.state[k]),k
            after,_=g(r.state);without,_=g(disabled)
            assert any(not np.array_equal(after[k][D.CUT+1],without[k][D.CUT+1])
                       for k in ('KT','KS','VT','VS'))
            np.savez(path/'snapshot.npz',**r.state)
            with np.load(path/'snapshot.npz') as f:restored={k:f[k] for k in f.files}
            s,_=Graph.load(path/'inline')(restored);expected,_=g(r.state);same(s,expected)
    assert snapshots>=2 and r.forbidden_nonzero==0
    stopped={k:v.copy() for k,v in r.state.items()}
    for _ in range(3):r.tick();same(stopped,r.state)


def test_intervention_and_no_host_policy(model,monkeypatch):
    path,(cfg,params,actors,skill,clock,graphs,_)=model
    prompt=flat_teacher(('chain',2,3,0,4),'inline')
    oracle=S.Clock(cfg,S.tied_parameters(params),actors,skill,clock,'inline',registry=False,
        override=lambda owner,value:value+1 if owner==1 else None)
    oracle.run(prompt,len(prompt))
    def forbidden(*a,**kw):raise AssertionError('host policy called')
    monkeypatch.setattr(S.Clock,'tick',forbidden)
    monkeypatch.setattr(S.Actors,'tick',forbidden)
    monkeypatch.setattr(S.Skill,'__call__',forbidden)
    from tern import intref_hybrid_decode as HD
    monkeypatch.setattr(HD,'Decoder',forbidden)
    monkeypatch.setattr(np,'argmax',forbidden)
    r=Run(Graph.load(path/'inline'));r.state['intervention_delta'][:]=1
    r.run(prompt,len(prompt));compare(oracle,r)
    baseline=Run(graphs['inline']);baseline.run(prompt,len(prompt))
    assert baseline.events!=r.events
    # Reuse weights, not caches: all four iteration banks still exist.
    assert r.state['KT'].shape[0]==4
    loaded=Graph.load(path/'inline');state=loaded.fresh()
    state['p'][:len(prompt)]=prompt;state['prompt_length'][:]=len(prompt);state['budget'][:]=len(prompt)
    state['intervention_delta'][:]=1
    for _ in range(6*len(prompt)+1):state,_=loaded(state)
    same(state,r.state)


def test_shared_layer_validation(model):
    path,(cfg,params,actors,skill,clock,graphs,_)=model
    for bad in (-1,4,True):
        with pytest.raises(ValueError,match='shared_layer'):
            compile_graph(cfg,params,actors,skill,clock,path/'phase',shared_layer=bad)


@pytest.mark.parametrize('shared_layer',[None,0])
def test_weight_state_preserves_shared_and_per_layer_execution(model,shared_layer):
    path,(cfg,params,actors,skill,clock,graphs,baseline)=model
    reference=compile_graph(cfg,params,actors,skill,clock,path/'phase',shared_layer=shared_layer)
    mutable=compile_graph(cfg,params,actors,skill,clock,path/'phase',
                          weights_as_state=True,shared_layer=shared_layer)
    a,b=reference.fresh(),mutable.fresh()
    weights={k:v.copy() for k,v in b.items() if k.startswith('w_')}
    assert weights
    prompt=D.prompt(('leaf',2,3,0))[:2]
    for state in (a,b):
        state['p'][:len(prompt)]=prompt
        state['prompt_length'][:]=len(prompt)
        state['budget'][:]=len(prompt)
    for _ in range(6*len(prompt)+1):
        a,ao=reference(a);b,bo=mutable(b)
        same(a,{k:v for k,v in b.items() if k not in weights})
        same(ao,bo)
        same(weights,{k:b[k] for k in weights})
