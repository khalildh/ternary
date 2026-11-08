"""Explicit verified launcher for unpromoted local-training Session2 evaluation.

The caller owns the exclusive GPU lease and process-tree/free-memory guard.
No legacy initial seal, untrusted donor receipt or fixture is auto-upgraded.
"""
import os
from pathlib import Path
import subprocess

import numpy as np

from crowd import agent_package as P
from crowd import agent_joint_contract as C
from tfs import native_training_archive as A

MODE='bound-native-training-v1'


def generation_spec(package,expected_package_id,*,binary,expected_binary_sha256,prefixes,lengths,
                    expected_input_pins,case,out,budget,max_package_bytes=128<<20):
    """Verify bytes and prepare argv; no process, directories or model are created."""
    inputs=A.verified_model_inputs(package,expected_package_id,max_package_bytes=max_package_bytes)
    binary,prefixes,lengths,out=map(Path,(binary,prefixes,lengths,out))
    P._require(isinstance(expected_binary_sha256,str) and P.SHA.fullmatch(expected_binary_sha256)
               and binary.is_file() and not binary.is_symlink() and P.J.file_sha(binary)==expected_binary_sha256,
               'native generation executable differs from trusted pin')
    P._require(isinstance(expected_input_pins,dict) and set(expected_input_pins)=={'prefixes','lengths'},
               'independent prompt input pins required')
    for key,path in (('prefixes',prefixes),('lengths',lengths)):
        pin=expected_input_pins[key]
        P._require(isinstance(pin,str) and P.SHA.fullmatch(pin) and path.is_file() and not path.is_symlink()
                   and path.stat().st_size<=4<<20 and P.J.file_sha(path)==pin,'native prompt input differs from trusted pin')
    rows=np.load(prefixes,mmap_mode='r',allow_pickle=False)
    sizes=np.load(lengths,mmap_mode='r',allow_pickle=False)
    P._require(rows.ndim==2 and sizes.shape==(len(rows),),'native prompt input geometry differs')
    C._header(prefixes,'int64',rows.shape);C._header(lengths,'int64',sizes.shape)
    P._require(type(case) is int and 0<=case<len(rows) and type(budget) is int and 0<budget<=1024,
               'bounded native generation case/budget required')
    count=int(sizes[case])
    cfg=np.load(Path(inputs['checkpoint'])/'cfg.npy',allow_pickle=False)
    P._require(1<count<=rows.shape[1] and int(rows[case,0])==0
               and rows[case,:count].min()>=0 and rows[case,:count].max()<int(cfg[0]),
               'native generation requires bounded explicit-BOS prompt tokens')
    for source in (Path(package),binary,prefixes,lengths):P._disjoint(source,out)
    for suffix in ('','.partial.npy','.ledger.npy','.progress','.stopped'):
        target=Path(str(out)+suffix)
        P._require(not target.exists() and not target.is_symlink(),'fresh native generation output prefix required')
    command=[str(binary.resolve()),inputs['checkpoint'],str(prefixes.resolve()),str(lengths.resolve()),str(case),
             str(out.resolve()),str(budget),MODE,inputs['current_manifest_sha256']]
    return dict(command=command,current_package_id=expected_package_id,
        current_manifest_sha256=inputs['current_manifest_sha256'],binary_sha256=expected_binary_sha256,
        prompt_input_pins=expected_input_pins,case=case,budget=budget,required_device='gpu',
        qualification=inputs['qualification'],independent_numerical_replay_verified=False,
        quality_promotion=False,serving_advertised=False)


def run_generation(package,expected_package_id,*,opted_in,timeout=120,**kwargs):
    """Actually run under the caller's external exclusive resource guard."""
    P._require(opted_in is True,'explicit native evaluation opt-in required')
    P._require(os.environ.get('TERN_NO_GPU')!='1','GPU execution disabled by current lease')
    P._require(type(timeout) is int and 0<timeout<=120,'bounded native generation timeout required')
    spec=generation_spec(package,expected_package_id,**kwargs)
    result=subprocess.run(spec['command'],capture_output=True,text=True,timeout=timeout,
        env={**os.environ,'TERN_DEVICE':'gpu','TERN_THREADS':'1','TERN_GC_MAX_MB':'256','TERN_GC_GROWTH':'2'})
    P._require(result.returncode==0,'native current-state generation failed: '+(result.stdout+result.stderr)[-4000:])
    return spec | dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,
                       gpu_execution_certified=False)
