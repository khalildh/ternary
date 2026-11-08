"""Native integer latent recurrence: CPU parity first; GPU runs require a queue lease."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tern import intref_hybrid as H
from tern import intref_hybrid_decode as HD
from tern import intref_head2 as H2
from tern import intref_latent as LT
from tests.test_hybrid_decode import make_ckpt, SMALL

ROOT = Path(__file__).resolve().parents[1]
TOKENS = np.array([0,5,69,12,12,40,3,7],np.int64)


def grouped_step(tmp_path):
    run = tmp_path / 'model'
    run.mkdir()
    step = make_ckpt(run, SMALL)
    cfgv = np.array(SMALL+[127,0,32,10],np.int64)
    np.save(run/'cfg.npy',cfgv)
    groups = np.arange(70,dtype=np.int64)//7
    np.save(step/'groups.npy',groups)
    p,e = H2.init_grp(np.load(step/'E.npy'),np.load(step/'E.e.npy'),groups)
    np.save(step/'grp.npy',p.astype(np.int16))
    np.save(step/'grp.e.npy',e.astype(np.int64))
    return step


@pytest.fixture(scope='module')
def native_binary(tmp_path_factory):
    out = tmp_path_factory.mktemp('latentbin')/'probe'
    env = {**os.environ,'TERN_PATH':str(ROOT/'examples'),'TERN_DEVICE':'cpu','TERN_GC_MAX_MB':'512'}
    r = subprocess.run([sys.executable,'-m','tern.compiler',str(ROOT/'tests/latent_native_probe.tern'),'-o',str(out)],
                       cwd=ROOT,env=env,text=True,capture_output=True,timeout=90)
    assert r.returncode == 0,r.stdout+r.stderr
    return out


def native_run(binary,step,tmp_path,k=2,device='cpu'):
    tokenfile=tmp_path/'tokens.npy'
    np.save(tokenfile,TOKENS)
    prefix=tmp_path/'probe'
    env={**os.environ,'TERN_PATH':str(ROOT/'examples'),'TERN_DEVICE':device,'TERN_GC_MAX_MB':'512'}
    r=subprocess.run([str(binary),str(step),str(tokenfile),str(prefix),str(k)],cwd=ROOT,env=env,
                     text=True,capture_output=True,timeout=90)
    assert r.returncode == 0,r.stdout+r.stderr
    return prefix


def saved(prefix,phase,name):
    return np.load(f'{prefix}.{phase}.{name}.npy')


@pytest.mark.parametrize('kind,init',[('legacy','zero'),('legacy','random'),('trit','zero'),('trit','random')])
def test_native_grouped_recurrence_cpu(native_binary,tmp_path,kind,init):
    step=grouped_step(tmp_path)
    cfg,par=HD.load_params(str(step))
    lp=LT.make_params(cfg,0,kmax=4,init=init,seed=8,scale=0.2) if kind=='legacy' else \
       LT.make_trit_params(cfg,0,kmax=4,init=init,seed=8,row_scale=1<<27)
    LT.save(lp,step)
    prefix=native_run(native_binary,step,tmp_path)
    d=HD.Decoder(cfg,par)
    st=LT.new_state(cfg)
    lg=d.prefill(TOKENS[:,None])
    for k in range(3):
        if k: lg=LT.reason_step(d,lp,st)
        np.testing.assert_array_equal(saved(prefix,k,'z')[0],st.z)
        np.testing.assert_array_equal(saved(prefix,k,'h'),d.xlast)
        np.testing.assert_array_equal(saved(prefix,k,'logits'),lg)
        np.testing.assert_array_equal(saved(prefix,k,'groups'),d.gl)
        np.testing.assert_array_equal(saved(prefix,k,'token'),[TOKENS[-1]])
        np.testing.assert_array_equal(saved(prefix,k,'position'),[len(TOKENS)]*2)
    # Refused control cannot modify a single numerical/cache/control field.
    for path in tmp_path.glob('probe.2.*.npy'):
        name=path.name.removeprefix('probe.2.')
        np.testing.assert_array_equal(np.load(path),np.load(tmp_path/f'probe.refused.{name}'))
    for l in range(cfg.NL):
        for field in ['k','v','ks','vs']:
            before=saved(prefix,0,f'{field}{l}')
            after=saved(prefix,2,f'{field}{l}')
            np.testing.assert_array_equal(before[:len(TOKENS)-1],after[:len(TOKENS)-1])
            np.testing.assert_array_equal(before[len(TOKENS):],after[len(TOKENS):])
            if l <= lp.layer: np.testing.assert_array_equal(before,after)
    # z persists when a REAL token commits, while earlier steering stays fixed.
    LT.commit(st)
    LT.apply(d,lp,st)
    lg=d.step([9])
    np.testing.assert_array_equal(saved(prefix,'commit','logits'),lg)
    ledger=saved(prefix,'commit','ledger')
    np.testing.assert_array_equal(ledger[:-2],0)
    np.testing.assert_array_equal(ledger[-2],st.z)
    np.testing.assert_array_equal(ledger[-1],st.z)
    for path in tmp_path.glob('probe.continued.*.npy'):
        name=path.name.removeprefix('probe.continued.')
        np.testing.assert_array_equal(np.load(path),np.load(tmp_path/f'probe.restored.{name}'))
    if init=='zero':
        assert not saved(prefix,2,'z').any()
        np.testing.assert_array_equal(saved(prefix,0,'logits'),saved(prefix,2,'logits'))
    else:
        assert saved(prefix,2,'z').any()


def test_v2_trained_claim_requires_effective_updates(tmp_path):
    cfg=H.Cfg(*SMALL)
    lp=LT.make_trit_params(cfg,0)
    lp.trained=True
    with pytest.raises(ValueError,match='effective trit updates'):
        LT.save(lp,tmp_path)


@pytest.mark.skipif(os.environ.get('TERN_LATENT_GPU')!='1',reason='requires explicit single-job GPU lease')
def test_gpu_native_recurrence(native_binary,tmp_path):
    step=grouped_step(tmp_path);cfg,par=HD.load_params(str(step))
    lp=LT.make_trit_params(cfg,0,init='random',seed=8,row_scale=1<<27);LT.save(lp,step)
    prefix=native_run(native_binary,step,tmp_path,device='gpu')
    d=HD.Decoder(cfg,par);st=LT.new_state(cfg);lg=d.prefill(TOKENS[:,None])
    for k in range(3):
        if k: lg=LT.reason_step(d,lp,st)
        np.testing.assert_array_equal(saved(prefix,k,'z')[0],st.z)
        np.testing.assert_array_equal(saved(prefix,k,'h'),d.xlast)
        np.testing.assert_array_equal(saved(prefix,k,'logits'),lg)
        np.testing.assert_array_equal(saved(prefix,k,'groups'),d.gl)
        np.testing.assert_array_equal(saved(prefix,k,'position'),[len(TOKENS)]*2)
        np.testing.assert_array_equal(saved(prefix,k,'token'),[TOKENS[-1]])
    for path in tmp_path.glob('probe.2.*.npy'):
        np.testing.assert_array_equal(np.load(path),np.load(tmp_path/path.name.replace('probe.2.','probe.refused.')))
    for path in tmp_path.glob('probe.continued.*.npy'):
        np.testing.assert_array_equal(np.load(path),np.load(tmp_path/path.name.replace('probe.continued.','probe.restored.')))
