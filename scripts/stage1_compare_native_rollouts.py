"""Compare ordinary and optimized native GPU execution on identical requests.

This is a runtime parity/performance check, not a held-out policy benchmark.
It never supplies assistant actions or substitutes expected tool outputs.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from ternary.tokens import Tokenizer, build_prompt
from tfs.graph_rl import dump
from tfs.native_rollouts import NativeRollouts
from tfs.native import file_sha256
from tfs.workflow_rl import package_pins


def compare(left,right):
    for key in ('prompt','reply','written','executed','status','native_status'):
        if left[key] != right[key]:raise ValueError('optimized rollout differs: '+key)
    for key in ('trace','ledger','decisions'):
        np.testing.assert_array_equal(np.load(left[key]),np.load(right[key]),err_msg=key)
    if len(left['mask_files']) != len(right['mask_files']):raise ValueError('mask count differs')
    for a,b in zip(left['mask_files'],right['mask_files']):
        np.testing.assert_array_equal(np.load(a),np.load(b),err_msg='native admission mask')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('step','package','binary','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--seconds',type=int,default=900)
    a=p.parse_args();step,package,binary,out=map(lambda x:Path(x).resolve(),(a.step,a.package,a.binary,a.out))
    out.mkdir(parents=True,exist_ok=True)
    # Explicit owner dispatch is performed by the caller; no background lease
    # acquisition, external messages, network or filesystem side-effect tools.
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from native_qualification_guard import run
    pins=package_pins(step,package);tok=Tokenizer(step/'tokenizer.json')
    binding='Use operand binding: add 47 and 25, then multiply that result by 3.'
    specs=[(binding,128,0,91),(binding,128,65536,91),(binding,128,65536,91),
           ("Compute SHA-256 on the exact bytes given by hexadecimal '61'.",1024,0,92),
           ("Compute SHA-256 on the exact bytes given by hexadecimal ''.",1024,0,93)]
    requests=[]
    for text,budget,temp,seed in specs:
        prompt=build_prompt(tok,[dict(role='user',content=text)])[0]
        requests.append(dict(prompt=prompt,user_span=[2,len(prompt)-2],budget=budget,seed=seed,temp_q16=temp))
    results={}
    for label,flag in [('ordinary','0'),('optimized','1')]:
        def runner(command,env,directory):
            code=run(command,directory/'guard',seconds=a.seconds,rss_mib=6144,environment=env,
                     lease='root-exclusive-native-rollout-parity')
            if code:raise RuntimeError('native GPU parity guard failed; retain completed attempts')
        environment=dict(TERN_DEVICE='gpu',TERN_NO_GPU='0',TERN_THREADS='4',TERN_GC_MAX_MB='256',
                         TERN_METAL_HEAP_WINDOW_MB='16',OMP_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4',
                         TERN_NATIVE_SKIP_IDLE=flag,TERN_NATIVE_FORCED_PREFILL=flag)
        api=NativeRollouts(step,package,package/'binding_v2',binary,out/label,pins,
                           environment=environment,runner=runner)
        results[label]=api.rollout(requests)
        # Same request, same package and checkpoint: no rerun or changed payload.
        assert api.rollout(requests)==results[label]
    for left,right in zip(results['ordinary'],results['optimized']):compare(left,right)
    for label in results:
        aa,bb=results[label][1:3]
        for key in ('reply','written','executed','status'):
            if aa[key]!=bb[key]:raise ValueError('repeated-seed private contexts differ')
    def summary(rows):
        return [dict(status=s['status'],events=len(s['reply']),forced=len(s['written'])-sum(s['written']),
                     charged_calls=int(np.load(s['ledger'])[1]),timing=s['timing'],
                     trace=s['trace']) for s in rows]
    report=dict(exact_parity=True,scope='Runtime comparison on fixed development probes; not held-out model accuracy',
                requests=requests,pins=pins,binary_sha256=file_sha256(binary),
                results={k:summary(v) for k,v in results.items()},
                long_forced_history_exercised=any(sum(not x for x in s['written'])>=256 for s in results['ordinary']))
    dump(out/'result.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('requests','pins')}),flush=True)


if __name__=='__main__':main()
