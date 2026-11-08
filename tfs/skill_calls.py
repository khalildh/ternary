"""Offline exact call-ledger binding to one sealed native Session2 profile."""
import json
from pathlib import Path

import numpy as np

from .native import file_sha256
from .session2 import compile_wire,verify_bundle


def prepare(bundle,identity,out,*,max_calls=32,actors=8,enabled=None):
    manifest=verify_bundle(bundle,identity)
    if type(max_calls) is not int or not 1<=max_calls<=1024 or type(actors) is not int or actors<1:
        raise ValueError('call-ledger actor/budget bound differs')
    available=np.array(manifest['available'],np.int64)
    enabled=available if enabled is None else np.array(enabled,np.int64)
    if enabled.shape!=available.shape or not np.isin(enabled,[0,1]).all() or (enabled>available).any():
        raise ValueError('call ledger may only restrict Session2 availability')
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise ValueError('call ledger needs a fresh versioned directory')
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/'enabled.npy',enabled)
    artifacts={}
    for name,module,args in [('ledger','skill_calls',[actors,max_calls,out/'enabled.npy']),
                             ('binding','skill_call_binding',[len(enabled),max_calls]),
                             ('grant','skill_call_grant',[len(enabled)])]:
        artifacts[name+'.npy']=compile_wire(module,out/(name+'.npy'),args)['sha256']
    np.save(out/'config.npy',np.array([1,len(enabled),max_calls,actors,3+6*max_calls],np.int64))
    artifacts['config.npy']=file_sha256(out/'config.npy');artifacts['enabled.npy']=file_sha256(out/'enabled.npy')
    result=dict(version=1,session2_manifest_sha256=identity,max_calls=max_calls,actors=actors,
                capabilities=len(enabled),enabled=enabled.tolist(),artifacts=artifacts,
                actor_calls_source_sha256=file_sha256(Path(__file__).resolve().parents[1]/'examples/wire/actor_calls.tern'),
                accounting='MODEL opener event1; dynamic op6; consumed-terminal exact ticket event3; no force-edge counting',
                scope='native call accounting; common attempt/cancellation/provider ledger paths require their actor binding')
    (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
