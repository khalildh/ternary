"""Exact compiled Tern unroll/backward/trit update and policy-phase contracts."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_hybrid_decode as HD
from tern import intref_latent as L
from tern import intref_latent_bwd as B
from tests.test_hybrid_latent_native import grouped_step,TOKENS

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def train_binary(tmp_path_factory):
    out=tmp_path_factory.mktemp('trainbin')/'train'
    r=subprocess.run([sys.executable,'-m','tern.compiler',str(ROOT/'tests/latent_train_probe.tern'),'-o',str(out)],
                     cwd=ROOT,env={**os.environ,'TERN_PATH':str(ROOT/'examples'),'TERN_DEVICE':'cpu'},
                     text=True,capture_output=True,timeout=90)
    assert r.returncode==0,r.stdout+r.stderr
    return out


def run_train(binary,base,latent,out,targets,ledger,z0,steps=3,policy=False,device='cpu',frozen=False):
    out.mkdir()
    for name,value in [('tokens',TOKENS),('targets',targets),('ledger',ledger.astype(np.int32)),('z0',z0.astype(np.int32))]:
        np.save(out/(name+'.npy'),value)
    args=[str(binary),str(base),str(latent),*[str(out/(s+'.npy')) for s in ['tokens','targets','ledger','z0']],
          str(out),str(steps),*(['policy=1'] if policy else [])]
    r=subprocess.run(args,cwd=ROOT,env={**os.environ,'TERN_PATH':str(ROOT/'examples'),'TERN_DEVICE':device,'TERN_GC_MAX_MB':'512',
                                     'TERN_LATENT_FROZEN':str(int(frozen))},
                     text=True,capture_output=True,timeout=90)
    assert r.returncode==0,r.stdout+r.stderr
    return out


@pytest.mark.parametrize('image_width',[0,32])
def test_native_frozen_base_keeps_latent_trainable(train_binary,tmp_path,image_width):
    base=grouped_step(tmp_path)
    if image_width:
        cfgv=np.load(base.parent/'cfg.npy');cfgv[9]=image_width
        np.save(base.parent/'cfg.npy',cfgv)
        np.save(base/'proj.npy',np.zeros((32,image_width),np.int16))
        np.save(base/'proj.e.npy',np.full(32,1<<24,np.int64))
    cfg,par=HD.load_params(str(base))
    lp=L.make_trit_params(cfg,0,init='zero',seed=2)
    L.save(lp,base)
    phase,ledger,z0=data(cfg)
    out=run_train(train_binary,base,base,tmp_path/'frozen',phase,ledger,z0,steps=2,frozen=True)
    reference=B.TritTrainer(cfg,par,lp,gain_lr=0)
    for i in range(2):
        result=reference.step(TOKENS,phase,ledger,z0[0])
        np.testing.assert_array_equal(np.load(out/f'{i}.grad.npy'),result['weight'])
        np.testing.assert_array_equal(np.load(out/f'{i}.master.npy'),reference.lp.P)


def data(cfg,targets=(5,5,9),history=False):
    phase=np.full((len(targets),len(TOKENS)),-1,np.int64);phase[:,-1]=targets
    rng=np.random.default_rng(71)
    ledger=rng.integers(-32768,32769,(len(TOKENS),cfg.D),dtype=np.int32) if history else np.zeros((len(TOKENS),cfg.D),np.int32)
    z0=rng.integers(-32768,32769,(1,cfg.D),dtype=np.int32) if history else np.zeros((1,cfg.D),np.int32)
    return phase,ledger,z0


@pytest.mark.parametrize('init,history',[('zero',False),('random',True)])
def test_native_backward_updates_and_resume_exact(train_binary,tmp_path,init,history):
    base=grouped_step(tmp_path)
    cfg,par=HD.load_params(str(base))
    lp=L.make_trit_params(cfg,0,init=init,seed=2)
    L.save(lp,base)
    phase,ledger,z0=data(cfg,history=history)
    out=run_train(train_binary,base,base,tmp_path/'whole',phase,ledger,z0,steps=3)
    reference=B.TritTrainer(cfg,par,lp,gain_lr=0)
    for i in range(3):
        result=reference.step(TOKENS,phase,ledger,z0[0])
        for name,want in [('z',result['tape'].z),('h',result['tape'].h),('loss',result['tape'].losses),
                          ('grad',result['weight']),('dg',result['gain'][None,:]),('master',reference.lp.P),('w',reference.lp.W8)]:
            np.testing.assert_array_equal(np.load(out/f'{i}.{name}.npy'),np.asarray(want),err_msg=f'{i}:{name}')
    np.testing.assert_array_equal(np.load(out/'saved/latent/trit.meta.npy'),reference.state()['trit.meta'])
    np.testing.assert_array_equal(np.load(out/'saved/latent/trit.acc.npy'),reference.ts.acc)
    loaded=L.load(out/'saved',cfg)
    assert loaded.trained and loaded.quantization=='trit' and loaded.effective_updates>0
    # Resume produces exactly the same fourth gradient, trits and accumulator.
    resumed=run_train(train_binary,base,out/'saved',tmp_path/'resume',phase,ledger,z0,steps=1)
    result=reference.step(TOKENS,phase,ledger,z0[0])
    np.testing.assert_array_equal(np.load(resumed/'0.grad.npy'),result['weight'])
    np.testing.assert_array_equal(np.load(resumed/'0.master.npy'),reference.lp.P)
    np.testing.assert_array_equal(np.load(resumed/'saved/latent/trit.meta.npy'),reference.state()['trit.meta'])
    np.testing.assert_array_equal(np.load(resumed/'saved/latent/trit.acc.npy'),reference.ts.acc)


def test_h0_think_loss_has_real_grouped_policy_gradient_without_think_input(train_binary,tmp_path):
    base=grouped_step(tmp_path);cfg,_=HD.load_params(str(base));L.save(L.make_trit_params(cfg,0),base)
    final,ledger,z0=data(cfg,targets=(-1,9))
    think=final.copy();think[0,-1]=5
    a=run_train(train_binary,base,base,tmp_path/'with_think',think,ledger,z0,steps=1,policy=True)
    b=run_train(train_binary,base,base,tmp_path/'final_only',final,ledger,z0,steps=1,policy=True)
    assert np.load(a/'phase0.head.npy').any()
    assert not np.load(b/'phase0.head.npy').any()
    assert not np.array_equal(np.load(a/'head.sum.npy'),np.load(b/'head.sum.npy'))
    np.testing.assert_array_equal(np.load(a/'tokens.npy'),TOKENS)
    np.testing.assert_array_equal(np.load(a/'0.h.npy'),np.load(b/'0.h.npy'))
    assert np.load(a/'targets.npy').shape==(2,len(TOKENS))  # no extra THINK input/position


@pytest.mark.skipif(os.environ.get('TERN_LATENT_GPU')!='1',reason='requires explicit single-job GPU lease')
def test_gpu_native_backward_and_trit_updates(train_binary,tmp_path):
    base=grouped_step(tmp_path);cfg,par=HD.load_params(str(base))
    lp=L.make_trit_params(cfg,0);L.save(lp,base)
    phase,ledger,z0=data(cfg,history=True)
    out=run_train(train_binary,base,base,tmp_path/'gpu',phase,ledger,z0,steps=3,device='gpu')
    reference=B.TritTrainer(cfg,par,lp,gain_lr=0)
    for i in range(3):
        result=reference.step(TOKENS,phase,ledger,z0[0])
        for name,want in [('z',result['tape'].z),('h',result['tape'].h),('loss',result['tape'].losses),
                          ('grad',result['weight']),('dg',result['gain'][None,:]),('master',reference.lp.P),('w',reference.lp.W8)]:
            np.testing.assert_array_equal(np.load(out/f'{i}.{name}.npy'),np.asarray(want),err_msg=f'GPU {i}:{name}')
    np.testing.assert_array_equal(np.load(out/'saved/latent/trit.meta.npy'),reference.state()['trit.meta'])
    np.testing.assert_array_equal(np.load(out/'saved/latent/trit.acc.npy'),reference.ts.acc)
