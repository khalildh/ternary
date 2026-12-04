import json
from pathlib import Path
import numpy as np
import pytest
from tern import intref_hybrid_decode as HD
from triadic.step_loops import integer_matmuls
from tfs import actor_boundary_reset as B, actor_mid_data as D, region
from tfs.actor_graph_curriculum import prompt,requests,leaf_doc
from tfs.actor_mid import Clock as Original,Skill

DATA=Path('build/actor-boundary-reset-v2')


tape=B.scripted_trace


@pytest.fixture(scope='module',autouse=True)
def data(tmp_path_factory):
    global DATA
    if not DATA.exists():
        from tfs.actor_graph_curriculum import build
        p=tmp_path_factory.mktemp('actor_boundary')
        build(p/'source',per_length=8,test_count=4)
        DATA=p/'paired';B.build(p/'source',DATA)
    return DATA


@pytest.fixture(scope='module')
def model(data):
    from tern import intref_hybrid as H
    from triadic.looped_ffn import integer_init
    from tfs.shared_actor import tied_parameters
    cfg=H.Cfg(*np.load(DATA/'control/cfg.npy').tolist());params=tied_parameters(integer_init(cfg,0))
    data=DATA/'control';actors=region.Nets(data/'actors',94);skill=Skill(data)
    return cfg,params,actors,skill,B.Boundary(DATA/'boundary'),json.loads((data/'manifest.json').read_text())


def test_matched_targets_and_padding():
    for key in (16,32,64,128):
        a=np.load(DATA/f'control/b{key}.targets.npy');b=np.load(DATA/f'reset/b{key}.targets.npy')
        assert a.shape==b.shape
        for x,y in zip(a,b):assert np.array_equal(x[x>=0],y[y>=0])
    a=json.loads((DATA/'control/manifest.json').read_text())
    b=json.loads((DATA/'reset/manifest.json').read_text())
    assert a['test_tasks']==b['test_tasks']


@pytest.mark.parametrize('reset,replay_all',[(False,False),(False,True),(True,False)])
def test_scripted_cache_isolation_and_conditioning(model,reset,replay_all):
    cfg,params,actors,skill,boundary,meta=model;case=meta['test_tasks']['4'][0]
    class Audited(B.Clock):
        def rebuild(self):
            registers=self.state.copy();filesystem=self.skill_state.copy();tokens=self.tokens.copy()
            other=np.ones(self.base.tmax,bool);other[np.flatnonzero(np.array(self.owners)==0)]=False
            caches={name:getattr(self.base,name)[:,other].copy() for name in ('KT','KS','VT','VS')}
            super().rebuild()
            assert self.state==registers and self.tokens==tokens
            assert np.array_equal(filesystem,self.skill_state)
            for name,old in caches.items():assert np.array_equal(getattr(self.base,name)[:,other],old)
    with integer_matmuls():
        c=Audited(cfg,params,actors,skill,boundary,reset=reset,replay_all=replay_all,registry=False,capacity=512)
        c.task_end=len(prompt(case));script=tape(case);seen=[]
        docs=B.documents(case,reset)
        for token in script:
            c.append(token)
            if c.state['owner']==0 and c.memo['started'] and c.memo['pending']==0 and token==D.QEND:
                _,keep=c.view(len(c.tokens)-1,1)
                visible=np.asarray(c.tokens)[keep[0]].tolist()
                i=c.memo['progress'];expected=docs[i][0][:-sum(docs[i][1])]
                assert visible==expected
                fresh=HD.Decoder(cfg,params,tmax=512)
                for t in visible:expected_logits=fresh.step([t])[0]
                assert np.array_equal(c.logits,expected_logits)
                seen.append(i)
        assert seen==list(range(5))
        assert c.state['halt'] and c.state['serial']==4 and c.forbidden_nonzero==0
        assert [e['result'] for e in c.events]==[s['value'] for s in case['steps']]
        assert len(c.resets)==(4 if reset or replay_all else 0)
        if not reset:
            original=Original(cfg,params,actors,skill,'token',registry=False,capacity=512)
            original.feed(script)
            assert c.tokens==original.tokens and c.state==original.state
            assert np.array_equal(c.logits,original.logits)
            for name in ('KT','KS','VT','VS'):assert np.array_equal(getattr(c.base,name),getattr(original.base,name))


def test_boundary_provenance(model):
    *_,boundary,meta=model
    state=dict(started=1,progress=2,pending=0,latest=10)
    for owner in (0,1):
        for mode in (0,1,2,3,4):
            r=boundary(**state,owner=owner,mode=mode,token=D.DONE,at=20,enabled=1)
            trusted=owner==0 and mode==4
            assert int(r['reset'])==trusted
            assert int(r['next_progress'])==2+trusted
    r=boundary(**state,query_owner=0,key_owner=np.array([0,0,1,0]),query_at=20,
               key_at=np.array([1,8,12,15]),task_end=5,active=1)
    assert r['keep'].tolist()==[1,0,0,1]


def test_rejected_request_keeps_latest_error(model):
    cfg,params,actors,skill,boundary,_=model
    with integer_matmuls():
        c=B.Clock(cfg,params,actors,skill,boundary,reset=True,registry=False,capacity=512)
        request=[D.BOS,D.CHAIN,D.BOOK_A,D.NUM,D.PLUS,D.NUM,D.QEND]
        c.task_end=len(request);c.feed(request+B.memo(0))
        c.feed([D.ASK,D.GO]) # Empty request is rejected by the actor circuit.
        c.drain()
        assert c.memo['progress']==1 and c.state['serial']==0
        _,keep=c.view(len(c.tokens)-1,1)
        visible=np.asarray(c.tokens)[keep[0]].tolist()
        assert visible==request+[D.ERROR,D.DONE]+B.memo(1)
        assert not c.events and not c.skill_state.any()


def test_bounded_boundary_truth_table(model):
    import itertools
    *_,boundary,_=model
    rows=np.array(list(itertools.product(range(31),range(4),range(2),range(6),
        (D.BOS,D.QEND,D.RESULT,D.DONE,D.ERROR),range(2),range(2))),np.int64)
    progress,pending,owner,mode,token,started,enabled=rows.T
    r=boundary(progress=progress,pending=pending,owner=owner,mode=mode,token=token,
               started=started,enabled=enabled,at=40,latest=12)
    boot=(owner==0)&(mode==0)&(token==D.QEND)&(started==0)
    returned=(owner==0)&(mode==4)&(token==D.DONE)
    payload=(owner==0)&(((mode==3)&(token==D.RESULT))|((mode==5)&(token==D.ERROR)))
    expected=dict(next_started=started|boot,next_progress=progress+returned,
        next_pending=np.where(boot|returned,1,(pending+1)%4*(pending>0)),
        next_latest=np.where(payload,40,12),reset=returned&enabled.astype(bool),forced=pending>0,
        literal=np.where(pending==1,D.DEEP,np.where(pending==2,D.NUM+progress,np.where(pending==3,D.QEND,0))))
    for name,value in expected.items():assert np.array_equal(r[name],value),name
    assert len(rows)==29760
