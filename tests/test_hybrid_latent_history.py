"""Real state histories: no generated numeric ledger/z in the positive proof."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_hybrid_decode as HD,intref_latent as L
from tests.test_hybrid_latent_native import grouped_step,TOKENS

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def binaries(tmp_path_factory):
    out=tmp_path_factory.mktemp('historybin');results=[]
    for program in ['latent_history_probe','latent_history_reference']:
        binary=out/program
        p=subprocess.run([sys.executable,'-m','tern.compiler',str(ROOT/'examples'/(program+'.tern')),'-o',str(binary)],cwd=ROOT,text=True,capture_output=True,timeout=90)
        assert p.returncode==0,p.stdout+p.stderr
        results.append(binary)
    return results

def compare_files(root,before,after,exclude=()):
    count=0
    for f in root.glob(before+'.*.npy'):
        suffix=f.name[len(before):]
        if any(suffix=='.'+name+'.npy' for name in exclude):continue
        np.testing.assert_array_equal(np.load(f),np.load(root/(after+suffix)),err_msg=f.name)
        count+=1
    assert count>35
    return count

def verify(root,prefix_a,prefix_b,think,upper):
    pairs=[('A_park_before','A_park_after'),('B_park_before','B_park_after'),('A_resume_before','A_resume_after'),('B_restore_before','B_restore_after')]
    counts=[]
    for before,after in pairs:
        assert np.load(root/(before+'.z.npy')).any()
        counts.append(compare_files(root,before,after))
    # OUT and SAT are sampler/cumulative diagnostics, not saved cache semantics.
    restored=compare_files(root,'continued','restored',exclude=('OUT','SAT'))
    lengths=[len(prefix_a)+2,len(prefix_b)+1,len(prefix_a)+3,len(prefix_a)+3]
    for r,n in enumerate(lengths):
        pre=root/f'record{r}'
        tokens=np.load(str(pre)+'.tokens.npy');ledger=np.load(str(pre)+'.ledger.npy');z=np.load(str(pre)+'.initial_z.npy')
        assert len(tokens)==n and np.all(tokens!=think)
        assert z.any() and ledger.any()
        assert np.unique(ledger,axis=0).shape[0]>=2
        if r in [0,2,3]:assert np.unique(ledger[np.any(ledger!=0,axis=1)],axis=0).shape[0]>=2
        prefix=prefix_b if r==1 else prefix_a
        np.testing.assert_array_equal(tokens[:len(prefix)],prefix)
        assert np.all((tokens[len(prefix):]>=0)&(tokens[len(prefix):]<upper))
        np.testing.assert_array_equal(np.load(str(pre)+'.positions.npy'),n)
        for field in ['h','z']:
            np.testing.assert_array_equal(np.load(str(pre)+f'.{field}.npy'),np.load(str(pre)+f'.reference.{field}.npy'))
        assert not np.array_equal(np.load(str(pre)+'.h.npy')[0],np.load(str(pre)+'.flattened.h.npy')[0])
    for field in ['h','z','tokens','ledger','initial_z','positions']:
        np.testing.assert_array_equal(np.load(root/f'record2.{field}.npy'),np.load(root/f'record3.{field}.npy'))
    assert (root/'complete.txt').exists() and (root/'reference_complete.txt').exists()
    return dict(other_file_comparisons=sum(counts),other_files_per_pair=counts,restored_semantic_file_comparisons=restored,positions=lengths,numeric_only=True,controller_authorization_tested=False,learned_autonomy_claimed=False)

def execute(binaries,base,latent,inputs,out,device):
    env={**os.environ,'TERN_DEVICE':device,'TERN_GC_MAX_MB':'512','TERN_THREADS':'4','VECLIB_MAXIMUM_THREADS':'4'}
    commands=[[str(binaries[0]),str(base),str(latent),str(inputs),str(out)],
              [str(binaries[1]),'history-reference',str(base),str(latent),str(out)]]
    for i,command in enumerate(commands):
        p=subprocess.run(command,cwd=ROOT,env=env,text=True,capture_output=True,timeout=90)
        (out.parent/f'{out.name}.{i}.log').write_text(p.stdout+p.stderr)
        assert p.returncode==0,p.stdout+p.stderr

def fixture(tmp_path):
    base=grouped_step(tmp_path);cfg,_=HD.load_params(str(base))
    L.save(L.make_trit_params(cfg,0,kmax=2,init='random',seed=8,row_scale=1<<26),base)
    inputs=tmp_path/'inputs';inputs.mkdir()
    pa=TOKENS[:4];pb=TOKENS[:6]
    for name,value in [('tokens_A',pa),('tokens_B',pb),('think',np.array([68],np.int64)),('ordinary_upper',np.array([70],np.int64))]:np.save(inputs/(name+'.npy'),value)
    return base,inputs,pa,pb

def test_native_real_nonzero_history_and_private_restore_cpu(binaries,tmp_path):
    base,inputs,pa,pb=fixture(tmp_path);out=tmp_path/'capture'
    execute(binaries,base,base,inputs,out,'cpu')
    result=verify(out,pa,pb,68,70)
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')

@pytest.mark.skipif(os.environ.get('TERN_LATENT_GPU')!='1',reason='requires explicit single-job GPU lease')
def test_gpu_native_real_nonzero_history_and_private_restore(binaries,tmp_path):
    base,inputs,pa,pb=fixture(tmp_path);out=tmp_path/'capture'
    execute(binaries,base,base,inputs,out,'gpu')
    verify(out,pa,pb,68,70)
