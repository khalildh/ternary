import hashlib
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
from tfs.actor_mid import Clock,Skill
from tfs.actor_mid_checks import check,scripted
from tfs.actor_mid_eval import flat_teacher
from tfs.region import Nets
from tests.test_hybrid_decode import make_ckpt


def cpu_env():
    # Keep environment setup out of assertion tracebacks: the suite's generic
    # GPU-skip hook matches its disabled-GPU variable even in displayed source.
    return {**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_THREADS':'2'}


@pytest.fixture(scope='module')
def fixture(tmp_path_factory):
    p=tmp_path_factory.mktemp('actor_mid')
    data=Path(os.environ['TERN_ACTOR_MID_DATA']) if os.environ.get('TERN_ACTOR_MID_DATA') else p/'data'
    manifest=json.loads((data/'manifest.json').read_text()) if data.exists() else D.build(data)
    ckpt=Path(os.environ['TERN_ACTOR_MID_CHECKPOINT']) if os.environ.get('TERN_ACTOR_MID_CHECKPOINT') else make_ckpt(p,[D.V,D.WIDTH,4,4,8,4,1,D.SEQ])
    cfg,params=HD.load_params(ckpt)
    return p,data,manifest,ckpt,cfg,params,Nets(data/'actors',D.V),Skill(data)


def test_composed_isolation_gates_and_replay(fixture):
    *_,cfg,params,nets,skill=fixture
    assert check(cfg,params,nets,skill)['replay_and_all_owner_cache_exact']


def test_earlier_injection_remains_reproducible(fixture):
    _,data,_,_,cfg,params,nets,_=fixture
    early=Skill(data);early.inline_stage='eq'
    assert early(D.leaf(4,7,0),1)['sum']==11
    assert check(cfg,params,nets,early)['replay_and_all_owner_cache_exact']


def test_exhaustive_skill_and_compiled_weights(fixture):
    *_,nets,skill=fixture
    a,b=np.indices((31,31));a=a.ravel();b=b.ravel()
    for book in range(3):
        out=skill.net(t0=D.BOS,t1=D.BOOK_A+book,t2=D.NUM+a,t3=D.PLUS,t4=D.NUM+b,t5=D.EQ,t6=D.PUBLISH,live=1,token_mode=0)
        assert np.array_equal(out['valid'],(a+b<=30).astype(np.int64))
        assert np.array_equal(out['sum'],np.where(a+b<=30,a+b,0))
        assert np.array_equal(sum(out[f'y{i}'] for i in range(31)),out['valid'])
        token=skill.net(t0=D.PAD,t1=D.BOS,t2=D.BOOK_A+book,t3=D.NUM+a,t4=D.PLUS,t5=D.NUM+b,t6=D.EQ,live=1,token_mode=1)
        assert all(np.array_equal(out[k],token[k]) for k in out)
    request=D.leaf(4,7,0)+([] if skill.inline_stage=='eq' else [D.PUBLISH])
    assert skill(request,1)['valid']==1 and skill(request,0)['valid']==0
    for j in range(len(request)):
        bad=request.copy();bad[j]=D.PAD
        assert skill(bad,1)['valid']==0
    for net in (nets.control.net,nets.permission.net,skill.net.net):
        assert not net.heads
        assert set(net.op_l[2])<={-1,1} and set(net.op_g[2])<={-1,1}


def test_curriculum_no_arithmetic_pair_or_chain_leakage(fixture):
    _,data,manifest,*_=fixture
    train={tuple(c) for c in manifest['train_cases']}
    assert not train.intersection(tuple(c) for c in manifest['test_tasks']['chain'])
    forbidden={(a,b) for _,a,b,_ in manifest['test_tasks']['leaf']}
    tokens=np.load(data/'train.tokens.npy');targets=np.load(data/'train.targets.npy');shifts=np.load(data/'train.shifts.npy',mmap_mode='r')
    assert len(tokens)%2==0
    leaf_rows=tokens[tokens[:,1]<D.DELEGATE]
    assert all((int(r[2]-D.NUM),int(r[4]-D.NUM)) not in forbidden for r in leaf_rows)
    assert not np.any(shifts[1::2])
    assert np.count_nonzero(np.any(shifts[::2]!=0,axis=2))==len(leaf_rows)//2
    for i,r in enumerate(tokens):
        if r[1] in (D.BOOK_A,D.BOOK_B,D.BOOK_RAW):
            assert targets[i,5]==(D.PUBLISH if i%2==0 else -1)
            if i%2==0:
                at=5 if fixture[-1].inline_stage=='eq' else 6
                out=fixture[-1](r[:at+1],1)
                assert np.array_equal(shifts[i,at],fixture[-1].encode(out))
    # Copies are loss-masked; each independent actor logical view starts at BOS.
    assert np.all(tokens[:,0]==D.BOS)
    assert not np.any(targets[tokens==D.PAD]>=0)
    leaves=np.load(data/'leaf.pairs.npy')
    rows=np.stack([2*leaves,2*leaves+1],axis=1).reshape(-1)
    for name,full in [('tokens',tokens),('targets',targets),('shifts',shifts)]:
        assert np.array_equal(np.load(data/f'warm.{name}.npy'),full[rows,:10])
    assert np.all(np.isin(tokens[2*leaves,1],[D.BOOK_A,D.BOOK_B,D.BOOK_RAW]))


def test_native_training_forward_matches_live_actor_passes(fixture):
    p,_,_,ckpt,cfg,params,nets,skill=fixture
    src=ROOT/'examples/mid_skill_probe.tern';exe=p/'probe'
    build(src.read_text(),str(exe),str(src))
    for mode in ('inline','token'):
        c=scripted(Clock(cfg,params,nets,skill,mode,trace=True),('chain',2,3,0,4))
        assert c.tokens==flat_teacher(('chain',2,3,0,4),mode)
        for owner in range(3):
            ix=np.flatnonzero(np.array(c.owners)==owner);tokens=np.array(c.tokens)[ix]
            ledger=np.zeros((len(ix),cfg.D),np.int32)
            if mode=='inline':
                for e in c.events:
                    if e['owner']==owner:ledger[list(ix).index(e['at'])]=skill.projection[e['delivered']]
            np.save(p/'tokens.npy',tokens);np.save(p/'ledger.npy',ledger)
            prefix=p/f'{mode}_{owner}'
            subprocess.run([str(exe),str(ckpt),str(p/'tokens.npy'),str(p/'ledger.npy'),str(prefix)],
                env=cpu_env(),check=True,timeout=60)
            for row,at in zip(np.load(str(prefix)+'.logits.npy'),ix):
                # Native saves int32, the reference stores identical values in
                # int64. Hash one canonical representation, not storage widths.
                assert hashlib.sha256(row.astype(np.int64).tobytes()).hexdigest()==c.records[at]['logit_sha256']
            for layer in range(cfg.NL):
                actual=np.concatenate([x for at,l,x in c.blocks if l==layer and c.owners[at]==owner])
                assert np.array_equal(actual,np.load(str(prefix)+f'.block{layer}.npy'))


def test_native_circuit_exports_are_identical(fixture):
    p,data,*_=fixture
    for name,source,args,reference in [('controller','region_net.tern',[str(D.V)],data/'actors/controller'),
                                      ('skill','actor_mid_add_net.tern',[],data/'skill')]:
        src=ROOT/'examples/wire'/source;exe=p/name;out=p/(name+'_native');out.mkdir()
        build(src.read_text(),str(exe),str(src))
        subprocess.run([str(exe),*args,str(out)],env=cpu_env(),check=True,timeout=60)
        assert {f.name for f in out.iterdir()}=={f.name for f in reference.iterdir()}
        assert all(f.read_bytes()==(out/f.name).read_bytes() for f in reference.iterdir())
