"""Run isolated full-M5c launch studies on the Mac's GPU with resource guards.

The campaign directory must already contain the pinned Mac native executables.
Public model promotion and cloud verification are not changed by this command.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--arms',default='base,short,long,long_low_lr,long_language,extended')
    p.add_argument('--offset',type=int,default=8)
    p.add_argument('--seed-index',type=int)
    p.add_argument('--source',type=Path)
    p.add_argument('--evaluation',choices=['valid','heldout','none'],default='valid')
    a=p.parse_args();a.campaign=a.campaign.resolve();a.output=a.output.resolve()
    from crowd import agent_package as P
    model=P.check_package(a.campaign/'package')
    for name,key in [('hybrid_int_train','trainer_sha256'),('crowd_llm_tool','tool_sha256')]:
        if P.J.file_sha(a.campaign/'native'/name)!=model['replay_pins'][key]:raise ValueError('native binary differs from pin')
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from native_qualification_guard import run
    a.output.mkdir(parents=True,exist_ok=True)
    env={**os.environ,'TERN_DEVICE':'gpu','TERN_THREADS':'1','TERN_GPU_LOG':'1','TERN_METAL_LOG':'1',
        'TERN_METAL_HEAP_WINDOW_MB':'16','TERN_GPU_RESIDENT':'0','TERN_GPU_BATCH_MB':'64',
        'TERN_GPU_POOL_MB':'0','TERN_GC_MAX_MB':'128','TERN_H2_LOW_MEMORY':'1',
        'OMP_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1',
        'TERN_GPU_EVIDENCE_LOG':str(a.output/'gpu-evidence.jsonl')}
    for arm in a.arms.split(','):
        (a.output/'current.json').write_text(json.dumps(dict(arm=arm,stage='running',time=time.time(),pid=os.getpid())))
        command=[sys.executable,'-m','scripts.webgpu_train.launch_tuning',str(a.campaign),str(a.output/arm),arm,
                 '--offset',str(a.offset),'--evaluation',a.evaluation]
        if a.seed_index is not None: command.extend(['--seed-index',str(a.seed_index)])
        if a.source is not None: command.extend(['--source',str(a.source.resolve())])
        code=run(command,a.output/(arm+'-guard'),seconds=2100,rss_mib=14000,environment=env,
            lease='user requested Mac GPU configuration study for launch; isolated full model, no promotion')
        print(arm,code,flush=True)
        if code:
            (a.output/'current.json').write_text(json.dumps(dict(arm=arm,stage='failed',code=code,time=time.time())))
            raise SystemExit(code)
    (a.output/'current.json').write_text(json.dumps(dict(stage='completed',time=time.time())))

if __name__=='__main__':main()
