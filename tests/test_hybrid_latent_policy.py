"""Real same-position phase-policy updates and complete optimizer continuation."""
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_hybrid_decode as HD, intref_latent as L, intref_head2 as H2, intref_latent_bwd as B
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

def run(binary,base,latent,dataset,out,steps,carry=False,etrit=False,device='cpu',cadence=100,base_seed=0):
    r=subprocess.run([str(binary),'latent-policy',str(base),str(latent),str(dataset),str(out),str(steps),
                      f'from_opt={int(carry)}',f'etrit={int(etrit)}','egamma=0.05',f'ckpt_every={cadence}',f'base_seed={base_seed}'],cwd=ROOT,
                     env={**os.environ,'TERN_DEVICE':device,'TERN_GC_MAX_MB':'512'},text=True,capture_output=True,timeout=45)
    assert r.returncode==0,r.stdout+r.stderr
    initial=int(np.load(base/'policy.meta.npy')[1]) if carry and (base/'policy.meta.npy').exists() else 0
    return out/f'step_{steps+initial}'


def cadence_case(binary,tmp_path,etrit,device):
    base=grouped_step(tmp_path);cfg,_=HD.load_params(str(base))
    if etrit:
        np.save(base/'E.npy',(np.sign(np.load(base/'E.npy'))*256).astype(np.int16))
        np.save(base/'E.e.npy',np.full(cfg.V,1<<25,np.int64))
    L.save(L.make_trit_params(cfg,0),base)
    y,h,z=data(cfg,targets=(5,5,9));ys=np.repeat(y[None],3,axis=0);ys[1,-1,-1]=15;ys[2,-1,-1]=24
    d=tmp_path/'data';d.mkdir()
    for name,v in [('tokens',np.repeat(TOKENS[None],3,axis=0)),('targets',ys),('ledger',np.repeat(h[None],3,axis=0)),('initial_z',np.repeat(z,3,axis=0))]:
        np.save(d/(name+'.npy'),v)
    dense=run(binary,base,base,d,tmp_path/'dense',4,etrit=etrit,device=device,cadence=1,base_seed=123)
    sparse=run(binary,base,base,d,tmp_path/'sparse',4,etrit=etrit,device=device,base_seed=123)
    first=run(binary,base,base,d,tmp_path/'first',2,etrit=etrit,device=device,cadence=0,base_seed=123)
    resumed=run(binary,first,first,d,tmp_path/'resumed',2,carry=True,etrit=etrit,device=device,base_seed=123)
    others=[dense,resumed]
    if device=='gpu':others.append(run(binary,base,base,d,tmp_path/'cpu',4,etrit=etrit,base_seed=123))
    for f in sparse.rglob('*.npy'):
        for other in others:
            np.testing.assert_array_equal(np.load(f),np.load(other/f.relative_to(sparse)),err_msg=str(other)+':'+str(f))
    assert sorted(p.name for p in sparse.parent.glob('step_*'))==['step_4']
    assert sorted(p.name for p in first.parent.glob('step_*'))==['step_2']
    assert len(list(dense.parent.glob('step_*')))==4
    assert not (sparse/'phase.loss.npy').exists()
    sparse_metrics=[json.loads(line) for line in (sparse.parent/'metrics.jsonl').read_text().splitlines()]
    dense_metrics=[json.loads(line) for line in (dense.parent/'metrics.jsonl').read_text().splitlines()]
    assert sparse_metrics==dense_metrics
    assert [m['step'] for m in sparse_metrics]==[1,2,3,4]
    assert [m['next_cursor'] for m in sparse_metrics]==[1,2,0,1]
    assert np.load(sparse/'policy.meta.npy')[2]==1
    assert np.load(sparse/'policy.seeds.npy').tolist()==[123,0]
    inventory='phase-bucket-v1\n'
    for name,dtype in [('tokens.npy','<i8'),('targets.npy','<i8'),('ledger.npy','<i4'),('initial_z.npy','<i4')]:
        f=d/name;raw=f.read_bytes()
        inventory+=f'{name}:{dtype}:{json.dumps(list(np.load(f).shape))}:{len(raw)}:{hashlib.sha256(raw).hexdigest()}\n'
    inventory+='phase_metadata.jsonl:absent\nphase_manifest.json:absent\n'
    assert (sparse/'dataset.pin').read_text()==hashlib.sha256(inventory.encode()).hexdigest()+'\n'


@pytest.mark.parametrize('etrit',[False,True])
def test_sparse_checkpoint_cadence_and_resume(policy_binary,tmp_path,etrit):
    cadence_case(policy_binary,tmp_path,etrit,'cpu')


@pytest.mark.skipif(os.environ.get('TERN_LATENT_GPU')!='1',reason='requires explicit single-job GPU lease')
@pytest.mark.parametrize('etrit',[False,True])
def test_gpu_sparse_checkpoint_cadence_and_resume(policy_binary,tmp_path,etrit):
    cadence_case(policy_binary,tmp_path,etrit,'gpu')


def test_refuses_existing_alias_and_source_descendant_outputs(policy_binary,tmp_path):
    base=grouped_step(tmp_path);cfg,_=HD.load_params(str(base));L.save(L.make_trit_params(cfg,0),base)
    y,h,z=data(cfg);d=tmp_path/'data';d.mkdir()
    for name,v in [('tokens',TOKENS[None]),('targets',y[None]),('ledger',h[None]),('initial_z',z)]:np.save(d/(name+'.npy'),v)
    existing=tmp_path/'existing';existing.mkdir();(existing/'step_1').mkdir();(existing/'step_1/sentinel').write_text('preserved')
    alias=tmp_path/'alias';alias.symlink_to(base,target_is_directory=True)
    before={f.relative_to(base):f.read_bytes() for f in base.rglob('*') if f.is_file()}
    for out in [base,alias,base/'new_run',existing]:
        result=subprocess.run([str(policy_binary),'latent-policy',str(base),str(base),str(d),str(out),'1','from_opt=0'],
                              cwd=ROOT,env={**os.environ,'TERN_DEVICE':'cpu'},text=True,capture_output=True,timeout=10)
        assert result.returncode!=0,result.stdout+result.stderr
        assert 'fresh output' in result.stderr or 'aliases or descends' in result.stderr
    assert not (base/'new_run').exists()
    assert (existing/'step_1/sentinel').read_text()=='preserved'
    assert before=={f.relative_to(base):f.read_bytes() for f in base.rglob('*') if f.is_file()}


def test_resume_rejects_changed_data_or_authorization_and_wrong_dtype(policy_binary,tmp_path):
    base=grouped_step(tmp_path);cfg,_=HD.load_params(str(base));L.save(L.make_trit_params(cfg,0),base)
    y,h,z=data(cfg);d=tmp_path/'data';d.mkdir()
    for name,v in [('tokens',TOKENS[None]),('targets',y[None]),('ledger',h[None]),('initial_z',z)]:np.save(d/(name+'.npy'),v)
    (d/'phase_metadata.jsonl').write_text('{"authorized":true}\n')
    (d/'phase_manifest.json').write_text('{"kind":"synthetic_test"}\n')
    first=run(policy_binary,base,base,d,tmp_path/'first',1)
    def refuse(out,expected,base_seed=0):
        r=subprocess.run([str(policy_binary),'latent-policy',str(first),str(first),str(d),str(out),'1','from_opt=1',f'base_seed={base_seed}'],
                         cwd=ROOT,env={**os.environ,'TERN_DEVICE':'cpu'},text=True,capture_output=True,timeout=10)
        assert r.returncode!=0
        assert expected in r.stderr,r.stdout+r.stderr
    refuse(tmp_path/'seed_changed','base/latent seed mismatch',base_seed=7)
    (d/'phase_metadata.jsonl').write_text('{"authorized":false}\n')
    refuse(tmp_path/'metadata_changed','dataset pin mismatch')
    (d/'phase_metadata.jsonl').write_text('{"authorized":true}\n')
    modified=y[None].copy();modified[0,-1,-1]=15;np.save(d/'targets.npy',modified)
    refuse(tmp_path/'data_changed','dataset pin mismatch')
    np.save(d/'targets.npy',y[None].astype(np.float64))
    refuse(tmp_path/'dtype_changed','dtype mismatch')


def test_capture_witness_checked_before_any_update(policy_binary,tmp_path):
    base=grouped_step(tmp_path);cfg,par=HD.load_params(str(base));lp=L.make_trit_params(cfg,0);L.save(lp,base)
    y,h,z=data(cfg);d=tmp_path/'data';d.mkdir()
    for name,v in [('tokens',TOKENS[None]),('targets',y[None]),('ledger',h[None]),('initial_z',z)]:np.save(d/(name+'.npy'),v)
    expected=np.asarray(B.Unroll(cfg,par,lp).forward(TOKENS,y,h,z[0]).h,dtype=np.int32)
    witness=tmp_path/'witness.npy';np.save(witness,expected)
    def invoke(out):
        return subprocess.run([str(policy_binary),'latent-policy',str(base),str(base),str(d),str(out),'1','from_opt=0',f'capture_h={witness}'],
                              cwd=ROOT,env={**os.environ,'TERN_DEVICE':'cpu'},text=True,capture_output=True,timeout=10)
    out=tmp_path/'accepted';r=invoke(out);assert r.returncode==0,r.stdout+r.stderr
    assert (out/'capture_match.txt').read_text().strip()==hashlib.sha256(witness.read_bytes()).hexdigest()
    np.testing.assert_array_equal(np.load(out/'capture_actual.h.npy'),expected)
    expected[0,0]+=1;np.save(witness,expected)
    out=tmp_path/'rejected';r=invoke(out)
    assert r.returncode!=0 and 'hidden mismatch before update' in r.stderr
    assert not list(out.glob('step_*')) and not (out/'metrics.jsonl').exists()
    assert (out/'capture_actual.h.npy').exists() and (out/'capture_actual.z.npy').exists()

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
