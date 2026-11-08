"""Exclusive GPU lease only: fullmodel actor proof, bounded90s/6GiB/25%free."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from ternary.paths import BUILD
from tfs.native import file_sha256
from tfs.session2 import verify_bundle

p=Path(sys.argv[1]) if len(sys.argv)>1 else BUILD/'stage1/native_actor_v6'
m=json.loads((p/'staging.json').read_text())
for name,digest in m['files'].items():assert file_sha256(p/name)==digest,name
for name,digest in m['latent_files'].items():assert file_sha256(Path(m['latent'])/name)==digest,name
assert file_sha256(Path(m['base'])/'cfg.npy')==m['base_cfg_sha256']
assert file_sha256(Path(m['base'])/'tokenizer.json')==m['tokenizer_sha256']
assert file_sha256(m['local_operator_profile'])==m['local_operator_sha256']
verify_bundle(m['session2'],m['session2_sha256'])
assert not (p/'execution.json').exists(),'preserve terminal attempt evidence; stage a fresh directory'
out=p/'coordination/actual'
assert not out.with_suffix('.trace.npy').exists()
def free():
    raw=subprocess.check_output(['memory_pressure','-Q'],text=True)
    return int(raw.split('free percentage: ')[1].split('%')[0])
minimum=free();assert minimum>25
command=[str(p/'actor_stage1_run'),m['base'],m['latent'],str(p/'actors'),m['session2'],str(p/'calls'),
         str(p/'coordination/prompt.npy'),str(p/'coordination/tape.npy'),str(out)]
environment={'TERN_DEVICE':'gpu','TERN_GPU_LOG':'1','TERN_GC_MAX_MB':'256','TERN_GC_GROWTH':'2',
             'TERN_THREADS':'4','VECLIB_MAXIMUM_THREADS':'4','OMP_NUM_THREADS':'4'}
assert m['execution_environment']==environment
env={**os.environ,**environment}
env.pop('TERN_GPU_PIN_MB',None)  # Match the measured one-actor package's runtime default.
start=time.monotonic();peak=0;reason=None
with (p/'native.log').open('w') as log:
    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    try:
        while process.poll() is None:
            minimum=min(minimum,free())
            raw=subprocess.check_output(['ps','-axo','pgid=,rss='],text=True)
            rss=sum(int(row.split()[1])*1024 for row in raw.splitlines() if len(row.split())==2 and int(row.split()[0])==process.pid)
            peak=max(peak,rss)
            if minimum<=25:reason='25% free system memory floor'
            if rss>6*1024**3:reason='6GiB processgroup RSS bound'
            if time.monotonic()-start>90:reason='90s processgroup deadline'
            if reason:os.killpg(process.pid,signal.SIGKILL);break
            time.sleep(.2)
        code=process.wait()
    finally:
        if process.poll() is None:os.killpg(process.pid,signal.SIGKILL);process.wait()
result=dict(command=command,seconds=time.monotonic()-start,returncode=code,stop_reason=reason,
            min_free_percent=minimum,peak_group_rss_bytes=peak,binary_sha256=file_sha256(p/'actor_stage1_run'),
            staging_sha256=file_sha256(p/'staging.json'),scope=m['scope'],execution_environment=environment,
            gpu_pin_override=None,status='terminal; not yet independently certified')
(p/'execution.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
assert code==0 and reason is None
assert 'gpu: kernel' in (p/'native.log').read_text()
