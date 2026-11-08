"""Exact-N/K context transitions versus an explicit checkpoint at every step."""
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_hybrid_decode as HD, intref_latent as L
from tests.test_hybrid_latent_native import grouped_step,TOKENS

ROOT=Path(__file__).resolve().parents[1]

def pin(path):
    inventory='phase-bucket-v1\n'
    for name in ['tokens.npy','targets.npy','ledger.npy','initial_z.npy']:
        p=path/name;a=np.load(p);raw=p.read_bytes()
        inventory+=f'{name}:{a.dtype.str}:{json.dumps(list(a.shape))}:{len(raw)}:{hashlib.sha256(raw).hexdigest()}\n'
    inventory+='phase_metadata.jsonl:absent\nphase_manifest.json:absent\n'
    return hashlib.sha256(inventory.encode()).hexdigest()

def fixture(tmp_path,etrit):
    base=grouped_step(tmp_path);c,_=HD.load_params(str(base))
    if etrit:
        np.save(base/'E.npy',(np.sign(np.load(base/'E.npy'))*256).astype(np.int16))
        np.save(base/'E.e.npy',np.full(c.V,1<<25,np.int64))
    L.save(L.make_trit_params(c,0,kmax=2),base)
    entries=[]
    for i,(n,k,s) in enumerate([(6,1,2),(8,2,3)]):
        p=tmp_path/f'data{i}';p.mkdir()
        tokens=np.repeat(TOKENS[None,:n],s,axis=0)
        tokens[:,-1]=np.arange(s)+20
        targets=np.full((s,k+1,n),-1,np.int64);targets[:,:,-1]=5;targets[:,-1,-1]=np.arange(s)+9
        for name,v in [('tokens',tokens),('targets',targets),('ledger',np.zeros((s,n,c.D),np.int32)),('initial_z',np.zeros((s,c.D),np.int32))]:np.save(p/(name+'.npy'),v)
        entries.append(dict(path=p.name,N=n,K=k,S=s,pin=pin(p)))
    schedule=tmp_path/'schedule.json';schedule.write_text(json.dumps(dict(version=1,kind='exact-phase-schedule',buckets=entries,order=[0,1,0,1]),indent=2)+'\n')
    return base,schedule

@pytest.fixture(scope='module')
def binary(tmp_path_factory):
    out=tmp_path_factory.mktemp('bucketbin')/'bucket'
    p=subprocess.run([sys.executable,'-m','tern.compiler',str(ROOT/'examples/latent_bucket_train.tern'),'-o',str(out)],cwd=ROOT,text=True,capture_output=True,timeout=90)
    assert p.returncode==0,p.stdout+p.stderr
    return out

def run(binary,base,latent,schedule,out,steps,carry=False,etrit=False,device='cpu',cadence=100,origin=None):
    command=[str(binary),'latent-buckets',str(base),str(latent),str(schedule),str(out),str(steps),f'from_opt={int(carry)}',f'etrit={int(etrit)}','egamma=0.05','base_seed=123','seed=0','allow_synthetic=1',f'ckpt_every={cadence}']
    if origin is not None:command.append('latent_origin='+origin)
    p=subprocess.run(command,cwd=ROOT,env={**os.environ,'TERN_DEVICE':device,'TERN_GC_MAX_MB':'512','TERN_THREADS':'4'},text=True,capture_output=True,timeout=45)
    assert p.returncode==0,p.stdout+p.stderr
    initial=int(np.load(base/'bucket.meta.npy')[1]) if carry else 0
    return out/f'step_{initial+steps}'

def compare(want,actual):
    for f in want.rglob('*.npy'):
        np.testing.assert_array_equal(np.load(f),np.load(actual/f.relative_to(want)),err_msg=str(f)+' vs '+str(actual))
    assert (want/'latent_origin.json').read_text()==(actual/'latent_origin.json').read_text()

def prove(binary,tmp_path,etrit,device):
    base,schedule=fixture(tmp_path,etrit)
    whole=run(binary,base,base,schedule,tmp_path/'whole',6,etrit=etrit,device=device)
    dense=run(binary,base,base,schedule,tmp_path/'dense',6,etrit=etrit,device=device,cadence=1)
    compare(whole,dense)
    previous=base
    for i in range(6):
        previous=run(binary,previous,previous,schedule,tmp_path/f'explicit{i}',1,carry=i>0,etrit=etrit,device=device)
    compare(whole,previous)
    first=run(binary,base,base,schedule,tmp_path/'first',3,etrit=etrit,device=device)
    resumed=run(binary,first,first,schedule,tmp_path/'resume',3,carry=True,etrit=etrit,device=device)
    compare(whole,resumed)
    if device=='gpu':compare(whole,run(binary,base,base,schedule,tmp_path/'cpu',6,etrit=etrit))
    assert np.load(whole/'bucket.cursors.npy').tolist()==[1,0]
    assert np.load(whole/'bucket.meta.npy').tolist()[:3]==[2,6,2]
    metrics=[json.loads(s) for s in (whole.parent/'metrics.jsonl').read_text().splitlines()]
    assert [(m['N'],m['K'],m['record']) for m in metrics]==[(6,1,0),(8,2,0),(6,1,1),(8,2,1),(6,1,0),(8,2,2)]
    assert [m['context_rebuilt'] for m in metrics]==[0,1,1,1,1,1]
    assert len(list(whole.parent.glob('step_*')))==1
    origin=json.loads((whole/'latent_origin.json').read_text())
    assert origin['initialization_declaration']=='fresh_zero' and origin['initial_optimizer_steps']==0
    assert not origin['certificate_verified']

@pytest.mark.parametrize('etrit',[False,True])
def test_cpu_bucket_transitions_match_explicit_resume(binary,tmp_path,etrit):prove(binary,tmp_path,etrit,'cpu')

@pytest.mark.skipif(os.environ.get('TERN_LATENT_GPU')!='1',reason='requires explicit single-job GPU lease')
@pytest.mark.parametrize('etrit',[False,True])
def test_gpu_bucket_transitions_match_explicit_resume(binary,tmp_path,etrit):prove(binary,tmp_path,etrit,'gpu')

def test_resume_rejects_schedule_changes(binary,tmp_path):
    base,schedule=fixture(tmp_path,False)
    saved=run(binary,base,base,schedule,tmp_path/'first',3)
    spec=json.loads(schedule.read_text());spec['order']=[1,0,1,0];schedule.write_text(json.dumps(spec))
    with pytest.raises(AssertionError,match='schedule pin mismatch'):
        run(binary,saved,saved,schedule,tmp_path/'changed',1,carry=True)

def test_rejects_out_of_vocabulary_bucket_before_training(binary,tmp_path):
    base,schedule=fixture(tmp_path,False)
    target=tmp_path/'data0/targets.npy';values=np.load(target);values[0,-1,-1]=70;np.save(target,values)
    spec=json.loads(schedule.read_text());spec['buckets'][0]['pin']=pin(target.parent);schedule.write_text(json.dumps(spec))
    with pytest.raises(AssertionError,match='vocabulary bounds'):
        run(binary,base,base,schedule,tmp_path/'invalid',1)

def test_carried_origin_is_unreviewed_and_cannot_be_relabeled(binary,tmp_path):
    base,schedule=fixture(tmp_path,False)
    saved=run(binary,base,base,schedule,tmp_path/'first',1)
    donor=tmp_path/'bare_donor';donor.mkdir();shutil.copytree(saved/'latent',donor/'latent')
    carried=run(binary,base,donor,schedule,tmp_path/'carried',1)
    metadata=json.loads((carried/'latent_origin.json').read_text())
    assert metadata['initialization_declaration']=='carried_unreviewed'
    assert metadata['initial_optimizer_steps']==1 and not metadata['certificate_verified']
    with pytest.raises(AssertionError,match='fresh_zero declaration'):
        run(binary,base,donor,schedule,tmp_path/'false_zero',1,origin='fresh_zero')
    with pytest.raises(AssertionError,match='cannot be relabeled'):
        run(binary,saved,saved,schedule,tmp_path/'false_certified',1,carry=True,origin='certified_prior')
