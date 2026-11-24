import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tern import intref_hybrid_decode as HD
from tern.compiler import build
from ternary.paths import ROOT
from tfs import actor_mid_data as D
from tfs.actor_mid import Skill
from tfs.actor_mid_eval import flat_teacher
from tfs.region import Nets as Actors
from tfs.compiled_clock import Clock,Nets,export
from tfs.recurrent_actor import compile_graph,export_phase,Run,compare
from tfs.tensor_recurrence import Graph
from tests.test_hybrid_decode import make_ckpt


def cpu_env():return {**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_THREADS':'2'}


@pytest.fixture(scope='module')
def fixture(tmp_path_factory):
    p=tmp_path_factory.mktemp('recurrent_actor')
    data=Path(os.environ['TERN_CLOCK_DATA']) if os.environ.get('TERN_CLOCK_DATA') else p/'data'
    if not data.exists():D.build(data)
    checkpoint=Path(os.environ['TERN_CLOCK_CHECKPOINT']) if os.environ.get('TERN_CLOCK_CHECKPOINT') else make_ckpt(p,[D.V,128,4,4,8,4,1,40])
    cfg,params=HD.load_params(checkpoint)
    nd=Path(os.environ['TERN_CLOCK_NETS']) if os.environ.get('TERN_CLOCK_NETS') else export(p/'clock')
    nets=Nets(nd);actors=Actors(data/'actors',D.V);skill=Skill(data)
    phase=export_phase(p/'phase',nets.capacity)
    graphs={}
    for mode in ('inline','token','zero'):
        g=compile_graph(cfg,params,actors,skill,nets,phase,mode);g.save(p/mode);graphs[mode]=Graph.load(p/mode)
    return p,cfg,params,actors,skill,nets,graphs


def old(fixture,mode='inline',**kw):
    _,cfg,params,actors,skill,nets,_=fixture
    return Clock(cfg,params,actors,skill,nets,mode,registry=False,**kw)


def state_bytes(s):return {k:(v.shape,v.dtype.str,v.tobytes()) for k,v in s.items()}


@pytest.mark.parametrize('mode',['inline','token'])
def test_full_conversations_all_blocks_and_intervention(fixture,mode):
    graphs=fixture[-1]
    for case in [('leaf',2,3,0),('nested',4,7,0),('chain',2,3,0,4),('siblings',4,7,1,2,9),('deep',4,7,0)]:
        a=old(fixture,mode,trace=True);b=Run(graphs[mode],trace=True)
        # Full supplied traces check all phase boundaries even for the default
        # random fixture; free generation is separately compared below.
        prompt=flat_teacher(case,mode);a.run(prompt,len(prompt));b.run(prompt,len(prompt));compare(a,b)
        assert b.ticks==6*len(prompt)+1
        snapshot=state_bytes(b.state)
        for _ in range(9):assert b.tick()['stopped'][0]
        assert state_bytes(b.state)==snapshot
    for amount in (0,1):
        a=old(fixture,mode,trace=True,override=lambda owner,value:value+amount if owner==1 else None)
        b=Run(graphs[mode],trace=True);b.state['intervention_delta'][:]=amount
        prompt=D.prompt(('chain',2,3,0,4));a.run(prompt,80);b.run(prompt,80);compare(a,b)


def test_every_microphase_is_explicit_and_snapshot_resumes(fixture):
    g=fixture[-1]['inline'];r=Run(g)
    prompt=D.prompt(('chain',2,3,0,4));r.state['p'][:len(prompt)]=prompt
    r.state['prompt_length'][:]=len(prompt);r.state['budget'][:]=80
    for i in range(12):
        before=state_bytes(r.state);prior={k:v.copy() for k,v in r.state.items()}
        s,o=g(r.state)
        assert state_bytes(r.state)==before  # No mutation of input state.
        assert int(s['phase'][0])==(i+1)%6
        changed=[l for l in range(4) if any(not np.array_equal(prior[k][l],s[k][l]) for k in ('KT','KS','VT','VS'))]
        allowed=np.flatnonzero(o['block']).tolist()
        assert all(l in allowed for l in changed)
        if allowed:
            at=int(prior['ctx_address'][0]);l=allowed[0]
            for k in ('KT','KS','VT','VS'):
                outside=np.arange(g.meta['capacity'])!=at
                assert np.array_equal(prior[k][l,outside],s[k][l,outside])
        # A serialized mid-forward snapshot has no hidden decoder continuation.
        path=fixture[0]/'snapshot.npz';np.savez(path,**s)
        restored=dict(np.load(path));a,_=g(s);b,_=g(restored)
        assert state_bytes(a)==state_bytes(b)
        r.state=s


def test_budget_cuts_empty_full_cache_and_fault(fixture):
    for mode in ('inline','token'):
        for limit in (0,12,20,31,53):
            prompt=[] if limit==0 else D.prompt(('chain',2,3,0,4))
            a=old(fixture,mode);b=Run(fixture[-1][mode])
            a.run(prompt,limit);b.run(prompt,limit,fixed_ticks=True);compare(a,b)
            snapshot=state_bytes(b.state);b.tick();assert state_bytes(b.state)==snapshot
    a=old(fixture);b=Run(fixture[-1]['inline']);prompt=[D.BOS]*b.graph.meta['capacity']
    a.run(prompt,len(prompt));b.run(prompt,len(prompt));compare(a,b)
    snapshot=state_bytes(b.state);b.tick();assert state_bytes(b.state)==snapshot
    a=old(fixture);b=Run(fixture[-1]['inline']);prompt=[D.BOS,D.ASK,D.GO,D.NUM]
    with pytest.raises(ValueError):a.run(prompt,8)
    with pytest.raises(ValueError):b.run(prompt,8)
    compare(a,b);assert b.state['fault'][0]==1


def test_loaded_graph_needs_no_decoder_or_policy_callbacks(fixture,monkeypatch):
    g=fixture[-1]['inline'];r=Run(g);prompt=flat_teacher(('chain',2,3,0,4),'inline')
    a=old(fixture);a.run(prompt,len(prompt))
    def forbidden(*args,**kw):raise AssertionError('policy/decoder callback executed')
    monkeypatch.setattr(HD,'Decoder',forbidden)
    monkeypatch.setattr(Clock,'tick',forbidden)
    monkeypatch.setattr(Skill,'__call__',forbidden)
    monkeypatch.setattr(Actors,'tick',forbidden)
    monkeypatch.setattr(np,'argmax',forbidden)
    loaded=Graph.load(fixture[0]/'inline');r=Run(loaded)
    r.run(prompt,len(prompt));compare(a,r)
    assert not {'decoder','actor','clock','skill','block','conditional','callback'} & {n['op'] for n in loaded.nodes}
    # Raw generic feedback, without Run or any event observers, agrees too.
    s=loaded.fresh();s['p'][:len(prompt)]=prompt;s['prompt_length'][:]=len(prompt);s['budget'][:]=len(prompt)
    for _ in range(6*len(prompt)+1):s,_=loaded(s)
    assert state_bytes(s)==state_bytes(r.state)


def test_native_phase_and_result_exporters(fixture):
    p=fixture[0]
    for name,source,args,reference in [
        ('phase','recurrent_phase_net.tern',[str(fixture[5].capacity),str(D.V),'4'],p/'phase'),
        ('result','recurrent_result_net.tern',[],p/'phase/result')]:
        src=ROOT/'examples/wire'/source;exe=p/(name+'_export');out=p/(name+'_native');out.mkdir()
        build(src.read_text(),str(exe),str(src))
        subprocess.run([str(exe),*args,str(out)],env=cpu_env(),check=True,timeout=120)
        files=[f for f in reference.iterdir() if f.is_file()]
        assert {f.name for f in files}=={f.name for f in out.iterdir()}
        assert all(f.read_bytes()==(out/f.name).read_bytes() for f in files)


def test_resume_after_live_midlayer_skill(fixture):
    g=fixture[-1]['inline'];prompt=flat_teacher(('chain',2,3,0,4),'inline')
    expected=old(fixture);expected.run(prompt,len(prompt))
    r=Run(g);r.state['p'][:len(prompt)]=prompt;r.state['prompt_length'][:]=len(prompt);r.state['budget'][:]=len(prompt)
    for tick in range(6*len(prompt)):
        obs=r.tick()
        if obs['block'][D.CUT] and obs['skill'][0]:break
    else:raise AssertionError('never reached a live mid-layer skill')
    assert r.state['phase'][0]==D.CUT+2
    path=fixture[0]/'live_skill_snapshot.npz';np.savez(path,**r.state)
    restored=dict(np.load(path));loaded=Graph.load(fixture[0]/'inline')
    for _ in range(6*len(prompt)+1-(tick+1)):restored,_=loaded(restored)
    # Continue the original observer path for full per-token comparisons.
    for _ in range(6*len(prompt)+1-(tick+1)):r.tick()
    compare(expected,r);assert state_bytes(restored)==state_bytes(r.state)


def test_quote_and_private_scratch_do_not_change_graph_semantics(fixture):
    from tfs.actor_mid import Clock as Scripted
    _,cfg,params,actors,skill,nets,graphs=fixture
    for secret,scratch in [([31],[32]),([33,34,35],[36,37])]:
        oracle=Scripted(cfg,params,actors,skill,capacity=nets.capacity)
        oracle.feed([D.BOS,*secret,D.QUOTE,*D.leaf(2,3,0),D.PUBLISH,D.QUOTE,
            D.ASK,*D.leaf(4,7,0),D.GO]);oracle.drain()
        oracle.feed([*scratch,D.PUBLISH,D.encoded(11,0),D.RET]);oracle.drain()
        oracle.feed([D.PUBLISH,D.encoded(11,0),D.RET])
        a=old(fixture,trace=True);b=Run(graphs['inline'],trace=True)
        a.run(oracle.tokens,len(oracle.tokens));b.run(oracle.tokens,len(oracle.tokens));compare(a,b)


def test_midforward_fault_freezes_all_state(fixture):
    r=Run(fixture[-1]['inline']);r.state['intervention_delta'][:]=100
    # A supplied canonical trace guarantees a live actor1 skill even with a
    # random checkpoint. Its out-of-range intervention raises mid-forward.
    prompt=flat_teacher(('chain',2,3,0,4),'inline')
    with pytest.raises(ValueError,match='recurrent graph'):r.run(prompt,len(prompt))
    assert r.state['fault'][0]==1 and r.state['phase'][0]==D.CUT+2
    snapshot=state_bytes(r.state)
    for _ in range(7):assert r.tick()['stopped'][0]==1
    assert state_bytes(r.state)==snapshot


def test_other_shapes_only_with_toy_only_false(fixture):
    # docs/reglu_scaling.md re-lowers the program at other widths; the default keeps the toy's shape check.
    import copy
    p,_,_,actors,skill,nets,graphs=fixture
    (p/'d64').mkdir(exist_ok=True)
    cfg,params=HD.load_params(make_ckpt(p/'d64',[D.V,64,4,4,8,4,1,40]))
    narrow=copy.copy(skill);narrow.projection=np.random.default_rng(1).choice([-1,1],(31,64)).astype(np.int64)*65536
    with pytest.raises(ValueError,match='toy only'):compile_graph(cfg,params,actors,narrow,nets,p/'phase')
    with pytest.raises(ValueError,match='projection'):compile_graph(cfg,params,actors,skill,nets,p/'phase',toy_only=False)
    g=compile_graph(cfg,params,actors,narrow,nets,p/'phase',toy_only=False)
    assert g.initial['KT'].shape==(4,nets.capacity,4,16) and g.initial['x'].shape==(1,64)
    assert len(g.nodes)==len(graphs['inline'].nodes)
    prompt=flat_teacher(('leaf',2,3,0),'inline');r=Run(g);r.run(prompt,len(prompt))   # it runs at the other width
    assert r.ticks==6*len(prompt)+1
