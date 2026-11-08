"""Run only with a GPU lease. Hard45s processgroup/800MiB/25%free guard."""
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from ternary.paths import BUILD

p=Path(sys.argv[1]) if len(sys.argv)>1 else BUILD/'stage1/actor_common_fs_v1'
meta=json.loads((p/'staging.json').read_text())
for name,digest in meta['files'].items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest,name
if 'ingress' in meta:
    ingress=meta['ingress'];codec=Path(ingress['codec'])
    for name,digest in ingress['embedding']['files'].items():assert hashlib.sha256((codec/name).read_bytes()).hexdigest()==digest,name
    assert hashlib.sha256(Path(ingress['tokenizer']).read_bytes()).hexdigest()==ingress['embedding']['tokenizer_sha256']
def memory():
    raw=subprocess.check_output(['memory_pressure','-Q'],text=True)
    return int(re.search(r'free percentage:\s*(\d+)%',raw)[1])
minimum=memory();assert minimum>25
command=[str(p/'actor_common_fs_probe'),str(p),meta['profile']]
env={**os.environ,'TERN_DEVICE':'gpu','TERN_GPU_LOG':'1','TERN_GC_MAX_MB':'128','TERN_GPU_PIN_MB':'64','TERN_CPU_THREADS':'2'}
start=time.monotonic();peak=0;reason=None
with (p/'native.log').open('w') as log:
    child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    try:
        while child.poll() is None:
            minimum=min(minimum,memory())
            ps=subprocess.check_output(['ps','-axo','pgid=,rss='],text=True)
            rss=sum(int(row.split()[1])*1024 for row in ps.splitlines() if len(row.split())==2 and int(row.split()[0])==child.pid)
            peak=max(peak,rss)
            if minimum<=25:reason='25% system memory floor'
            if rss>800*1024*1024:reason='800MiB processgroup ceiling'
            if time.monotonic()-start>45:reason='45s processgroup deadline'
            if reason:os.killpg(child.pid,signal.SIGKILL);break
            time.sleep(.2)
        code=child.wait()
    finally:
        if child.poll() is None:os.killpg(child.pid,signal.SIGKILL);child.wait()
report=dict(command=command,seconds=time.monotonic()-start,returncode=code,stop_reason=reason,min_free_percent=minimum,
            peak_group_rss_bytes=peak,binary_sha256=hashlib.sha256((p/'actor_common_fs_probe').read_bytes()).hexdigest())
(p/'gpu_report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
assert code==0 and reason is None
assert 'gpu: kernel' in (p/'native.log').read_text()
