"""Real same-position phase-policy updates and complete optimizer continuation."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_hybrid_decode as HD, intref_latent as L, intref_head2 as H2
from tests.test_hybrid_latent_native import grouped_step, TOKENS
from tests.test_hybrid_latent_train_native import data

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def policy_binary(tmp_path_factory):
    out=tmp_path_factory.mktemp('policybin')/'policy'
    r=subprocess.run([sys.executable,'-m','tern.compiler',str(ROOT/'examples/latent_policy_train.tern'),'-o',str(out)],
                     cwd=ROOT,text=True,capture_output=True,timeout=90)
    assert r.returncode==0,r.stdout+r.stderr
    return out

def run(binary,base,latent,dataset,out,steps,carry=False,etrit=False,device='cpu'):
    r=subprocess.run([str(binary),'latent-policy',str(base),str(latent),str(dataset),str(out),str(steps),
                      f'from_opt={int(carry)}',f'etrit={int(etrit)}','egamma=0.05'],cwd=ROOT,
                     env={**os.environ,'TERN_DEVICE':device,'TERN_GC_MAX_MB':'512'},text=True,capture_output=True,timeout=45)
    assert r.returncode==0,r.stdout+r.stderr
    return out/f'step_{steps+(1 if carry else 0)}'

@pytest.mark.parametrize('etrit',[False,True])
def test_joint_updates_and_exact_resume(policy_binary,tmp_path,etrit):
    base=grouped_step(tmp_path);cfg,_=HD.load_params(str(base))
    if etrit:
        # Explicit valid trit checkpoint fixture; avoid changing the model's
        # quantization during a test of optimizer continuation.
        np.save(base/'E.npy',(np.sign(np.load(base/'E.npy'))*256).astype(np.int16))
        np.save(base/'E.e.npy',np.full(cfg.V,1<<25,np.int64))
    L.save(L.make_trit_params(cfg,0),base)
    y,h,z=data(cfg,targets=(5,5,9))
    d=tmp_path/'data';d.mkdir()
    for name,v in [('tokens',TOKENS[None]),('targets',y[None]),('ledger',h[None]),('initial_z',z)]:
        np.save(d/(name+'.npy'),v)
    whole=run(policy_binary,base,base,d,tmp_path/'whole',2,etrit=etrit)
    first=run(policy_binary,base,base,d,tmp_path/'first',1,etrit=etrit)
    resumed=run(policy_binary,first,first,d,tmp_path/'resumed',1,carry=True,etrit=etrit)
    paths=list(whole.rglob('*.npy'))
    for p in paths:
        np.testing.assert_array_equal(np.load(p),np.load(resumed/p.relative_to(whole)),err_msg=str(p))
    assert len(paths)>90
    assert not np.array_equal(np.load(base/'grp.npy'),np.load(whole/'grp.npy'))
    assert not np.array_equal(np.load(base/'E.npy'),np.load(whole/'E.npy'))
    assert np.load(whole/'latent/meta.npy')[7]>0
    np.testing.assert_array_equal(np.load(d/'tokens.npy'),TOKENS[None])
    assert np.load(whole/'policy.meta.npy')[5:7].tolist()==[len(TOKENS),2]
    assert not json.loads((whole/'policy.json').read_text())['encoded_think_inputs']
    assert json.loads((first/'policy.json').read_text())['optimizer_restart']
    assert not json.loads((resumed/'policy.json').read_text())['optimizer_restart']
    if etrit:
        assert (whole/'E.tacc.npy').exists()
        assert np.load(whole/'E.tst.npy')[0]==2
        assert set(np.unique(np.load(whole/'E.npy')))<={-256,0,256}


def test_tiny_policy_learns_same_position_think_think_action(policy_binary,tmp_path):
    base=grouped_step(tmp_path);cfg,par=HD.load_params(str(base))
    L.save(L.make_trit_params(cfg,0),base)
    before=HD.Decoder(cfg,par);logits=before.prefill(TOKENS[:,None])
    assert np.argmax(H2.logprobs(before.gl,logits,cfg.groups)[0])!=5
    y,h,z=data(cfg,targets=(5,5,9))
    d=tmp_path/'data';d.mkdir()
    for name,v in [('tokens',TOKENS[None]),('targets',y[None]),('ledger',h[None]),('initial_z',z)]:
        np.save(d/(name+'.npy'),v)
    trained=run(policy_binary,base,base,d,tmp_path/'fit',20)
    cfg,par=HD.load_params(str(trained));decoder=HD.Decoder(cfg,par)
    latent=L.load(trained,cfg);state=L.new_state(cfg)
    logits=decoder.prefill(TOKENS[:,None]);choices=[]
    for k in range(3):
        if k:logits=L.reason_step(decoder,latent,state)
        choices.append(int(np.argmax(H2.logprobs(decoder.gl,logits,cfg.groups)[0])))
        assert decoder.pos==len(TOKENS)
    assert choices==[5,5,9]  # synthetic fixture IDs, not real actor autonomy


@pytest.mark.skipif(os.environ.get('TERN_LATENT_GPU')!='1',reason='requires explicit single-job GPU lease')
@pytest.mark.parametrize('etrit',[False,True])
def test_gpu_phase_accumulation_matches_cpu_and_resume(policy_binary,tmp_path,etrit):
    base=grouped_step(tmp_path);cfg,_=HD.load_params(str(base))
    if etrit:
        np.save(base/'E.npy',(np.sign(np.load(base/'E.npy'))*256).astype(np.int16))
        np.save(base/'E.e.npy',np.full(cfg.V,1<<25,np.int64))
    L.save(L.make_trit_params(cfg,0),base)
    y,h,z=data(cfg,targets=(5,5,9))  # different head groups expose stale off-row G
    d=tmp_path/'data';d.mkdir()
    for name,v in [('tokens',TOKENS[None]),('targets',y[None]),('ledger',h[None]),('initial_z',z)]:
        np.save(d/(name+'.npy'),v)
    cpu=run(policy_binary,base,base,d,tmp_path/'cpu',2,etrit=etrit)
    gpu=run(policy_binary,base,base,d,tmp_path/'gpu',2,etrit=etrit,device='gpu')
    first=run(policy_binary,base,base,d,tmp_path/'first',1,etrit=etrit,device='gpu')
    resumed=run(policy_binary,first,first,d,tmp_path/'resumed',1,carry=True,etrit=etrit,device='gpu')
    for f in cpu.rglob('*.npy'):
        np.testing.assert_array_equal(np.load(f),np.load(gpu/f.relative_to(cpu)),err_msg='cpu/gpu:'+str(f))
        np.testing.assert_array_equal(np.load(gpu/f.relative_to(cpu)),np.load(resumed/f.relative_to(cpu)),err_msg='gpu resume:'+str(f))
