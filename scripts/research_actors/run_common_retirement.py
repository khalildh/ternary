"""Lease-only component runner; one bounded process group at a time, no retries."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from ternary.paths import BUILD
from tfs.native import file_sha256
from tfs.session2 import verify_bundle
from tfs.skill_retirement import verify_calls,verify_extension


def memory():
    return int(re.search(r'free percentage:\s*(\d+)%',subprocess.check_output(['memory_pressure','-Q'],text=True))[1])


def run(directory):
    p=Path(directory);meta=json.loads((p/'staging.json').read_text())
    assert not (p/'execution.json').exists(),'preserve terminal evidence; do not retry a stopped run'
    minimum=memory();assert minimum>25
    started=time.monotonic();peak=0;reports=[]
    for name,digest in meta['files'].items():assert file_sha256(p/name)==digest,name
    verify_bundle(meta['bundle'],meta['bundle_sha256'])
    verify_extension(p/'extension',meta['extension_sha256'],meta['bundle_sha256'],meta['calls_sha256'])
    verify_calls(meta['calls'],meta['calls_sha256'],meta['bundle_sha256'])
    env={**os.environ,'TERN_DEVICE':'gpu','TERN_GPU_LOG':'1','TERN_GC_MAX_MB':'256','TERN_GC_GROWTH':'2','TERN_CPU_THREADS':'4'}
    for mode,command in enumerate(meta['commands']):
        minimum=min(minimum,memory());assert minimum>25
        reason=None;start=time.monotonic()
        log=p/('baseline.log' if mode==0 else 'adverse.log')
        with log.open('w') as output:
            child=subprocess.Popen(command,stdout=output,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            try:
                while child.poll() is None:
                    minimum=min(minimum,memory())
                    ps=subprocess.check_output(['ps','-axo','pgid=,rss='],text=True)
                    rss=sum(int(row.split()[1])*1024 for row in ps.splitlines() if len(row.split())==2 and int(row.split()[0])==child.pid)
                    peak=max(peak,rss)
                    if minimum<=25:reason='25% system memory floor'
                    if rss>meta['bounds']['group_rss_bytes']:reason='processgroup RSS ceiling'
                    if time.monotonic()-started>meta['bounds']['seconds']:reason='aggregate processgroup deadline'
                    if reason:os.killpg(child.pid,signal.SIGKILL);break
                    time.sleep(.2)
                code=child.wait()
            finally:
                if child.poll() is None:os.killpg(child.pid,signal.SIGKILL);child.wait()
        reports.append(dict(mode=mode,command=command,returncode=code,stop_reason=reason,seconds=time.monotonic()-start))
        report=dict(status='runtime-passed-awaiting-independent-certification' if len(reports)==2 and code==0 and reason is None else 'incomplete',
                    seconds=time.monotonic()-started,min_free_percent=minimum,peak_group_rss_bytes=peak,
                    staging_sha256=file_sha256(p/'staging.json'),runs=reports)
        (p/'execution.json').write_text(json.dumps(report,indent=2)+'\n')
        assert code==0 and reason is None,report
        assert 'gpu: kernel' in log.read_text(),'native Metal launch evidence absent'
    return report


if __name__=='__main__':
    print(json.dumps(run(sys.argv[1] if len(sys.argv)>1 else BUILD/'stage1/common_retirement_v1'),indent=2))
