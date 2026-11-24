import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tern import intref_hybrid_decode as HD
from tern.compiler import build
from ternary.paths import ROOT
from tfs import mid_skill_data as D
from tfs.mid_skill import Runner, Skill
from tests.test_hybrid_decode import make_ckpt


@pytest.fixture(scope='module')
def fixture(tmp_path_factory):
    p=tmp_path_factory.mktemp('mid_skill')
    manifest=D.build(p/'data')
    ckpt=Path(os.environ['TERN_MID_SKILL_CHECKPOINT']) if os.environ.get('TERN_MID_SKILL_CHECKPOINT') else make_ckpt(p,[D.V,D.WIDTH,4,4,8,4,1,D.SEQ])
    cfg,params=HD.load_params(ckpt)
    return p,ckpt,cfg,params,Skill(p/'data'),manifest


def test_exact_skill_and_invalid_requests(fixture):
    *_,skill,manifest=fixture
    for a in range(31):
        for b in range(31):
            r=skill(D.question(a,b,0))
            assert r['valid']==int(a+b<=30)
            y=[r[f'y{j}'] for j in range(31)]
            assert sum(y)==r['valid']
            if a+b<=30:
                assert r['sum']==a+b and r['token']==D.NUM+a+b and y[a+b]==1
    prompt=D.question(2,3,0)
    for i in range(6):
        bad=prompt.copy();bad[i]=D.PAD
        assert skill(bad)['valid']==0
    for n in range(6):
        assert skill(prompt[:n])['valid']==0
    net=skill.net.net
    assert set(net.op_l[2])<={-1,1} and set(net.op_g[2])<={-1,1}
    train={tuple(x) for x in manifest['train']}
    assert all(tuple(x) not in train and (x[1],x[0],x[2]) not in train for x in manifest['test'])


def test_real_midblock_effect_and_disabled_parity(fixture):
    _,_,cfg,params,skill,_=fixture
    prompt=D.question(5,9,1)
    runners={m:Runner(cfg,params,skill,m,trace=True) for m in ('inline','zero','off')}
    ordinary=HD.Decoder(cfg,params,tmax=128)
    for t in prompt:
        plain=ordinary.step([t])[0]
        for r in runners.values():r.feed(t)
        assert np.array_equal(runners['zero'].logits,plain)
        assert np.array_equal(runners['off'].logits,plain)
    on,off=runners['inline'],runners['off']
    assert len(on.events)==1 and on.events[0]['after_block']==2
    assert np.array_equal(on.events[0]['before'],off.blocks[-3][2])
    assert np.any(on.events[0]['after']!=on.events[0]['before'])
    assert np.array_equal(on.base.KT[:2],off.base.KT[:2])
    assert np.array_equal(on.base.KS[:2],off.base.KS[:2])
    assert any(not np.array_equal(getattr(on.base,k)[2:],getattr(off.base,k)[2:]) for k in ('KT','KS','VT','VS'))
    assert not np.array_equal(on.blocks[-1][2],off.blocks[-1][2])
    assert not np.array_equal(on.logits,off.logits)


def test_private_prefix_isolation_and_causality(fixture):
    _,_,cfg,params,skill,_=fixture
    logs=[];runners=[]
    for secret in ([D.NUM+10],[D.NUM+20,D.NUM+2,D.PAD]):
        r=Runner(cfg,params,skill,trace=True);r.isolate()
        for t in secret:r.feed(t,owner=0)
        rows=[]
        for t in D.question(3,8,1):rows.append(r.feed(t,owner=1).copy())
        logs.append(rows);runners.append(r)
    assert np.array_equal(logs[0],logs[1])
    for key in ('KT','KS','VT','VS'):
        a,b=runners
        ka=getattr(a.base,key)[:,np.flatnonzero(np.array(a.owners)==1)]
        kb=getattr(b.base,key)[:,np.flatnonzero(np.array(b.owners)==1)]
        assert np.array_equal(ka,kb)
    before=runners[0].events[0]['after'].copy()
    runners[0].feed(D.NUM+30,owner=0)
    assert np.array_equal(before,runners[0].events[0]['after'])


def test_native_training_forward_matches_live_skill(fixture):
    p,ckpt,cfg,params,skill,_=fixture
    src=ROOT/'examples/mid_skill_probe.tern';exe=p/'probe'
    build(src.read_text(),str(exe),str(src))
    for mode in ('inline','token'):
        prompt=D.question(4,7,0)
        tokens=prompt+([] if mode=='inline' else [D.NUM+11])+[D.LABEL+int(D.codebooks()[0,11])]
        ledger=np.zeros((len(tokens),D.WIDTH),np.int32)
        if mode=='inline':ledger[5]=skill.encode(skill(prompt))
        np.save(p/'tokens.npy',np.array(tokens,np.int64));np.save(p/'ledger.npy',ledger)
        prefix=p/mode
        subprocess.run([str(exe),str(ckpt),str(p/'tokens.npy'),str(p/'ledger.npy'),str(prefix)],
                       env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_THREADS':'2'},check=True,timeout=60)
        r=Runner(cfg,params,skill,mode,trace=True)
        logits=np.stack([r.feed(t) for t in tokens])
        assert np.array_equal(logits,np.load(str(prefix)+'.logits.npy'))
        for layer in range(cfg.NL):
            states=np.concatenate([x for _,l,x in r.blocks if l==layer])
            assert np.array_equal(states,np.load(str(prefix)+f'.block{layer}.npy'))


def test_hook_rejects_invalid_residual(fixture):
    _,_,cfg,params,_,_=fixture
    for callback in (lambda l,x,p:x.astype(np.float32),
                     lambda l,x,p:x[:,:-1],
                     lambda l,x,p:np.full_like(x,np.iinfo(np.int64).min)):
        d=HD.Decoder(cfg,params,tmax=128);d.block_transform=callback
        with pytest.raises(ValueError,match='block transform'):
            d.step([D.BOS])
