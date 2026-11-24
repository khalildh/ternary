"""Lease-only CPU staging supervisor:90s/3GiB/strict25%free, whole tree."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from ternary.paths import BUILD, ROOT
from tfs.native import file_sha256


def memory():
    raw=subprocess.check_output(['memory_pressure','-Q'],text=True,timeout=5)
    return int(re.search(r'free percentage:\s*(\d+)%',raw)[1])


def members(group):
    raw=subprocess.check_output(['ps','-axo','pid=,pgid=,rss=,comm='],text=True,timeout=5)
    rows=[row.split(None,3) for row in raw.splitlines()]
    return [dict(pid=int(row[0]),rss_bytes=int(row[2])*1024,command=row[3]) for row in rows
            if len(row)==4 and int(row[1])==group]


def run(out):
    out=Path(out)
    receipt=Path(str(out)+'.stage-execution.json')
    assert not out.exists() and not receipt.exists(),'preserve partial/terminal staging; choose a fresh path'
    source=ROOT/'scripts/research_actors/stage_common_retirement.py'
    assert file_sha256(source)=='93c77d7dd79146f1942983c4dd73379509c2708d926fee9faca5dc43c633ed68'
    assert file_sha256(ROOT/'examples/skill_retirement_probe.tern')=='093c859622a04667640b07c1d8ee118749d0c4c38585720a8a3423defb487808'
    command=[sys.executable,str(source),str(out)]
    env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','TERN_GC_MAX_MB':'256','TERN_GC_GROWTH':'2','TERN_CPU_THREADS':'4'}
    start=time.monotonic();minimum=memory();peak=0;reason=None;code=None;child=None;leftovers=[]
    try:
        if minimum<=25:reason='25% system memory floor before launch'
        else:
            with Path(str(out)+'.stage.log').open('w') as log:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                while child.poll() is None:
                    minimum=min(minimum,memory())
                    rss=sum(row['rss_bytes'] for row in members(child.pid));peak=max(peak,rss)
                    if minimum<=25:reason='25% system memory floor'
                    if rss>3*1024**3:reason='3GiB processgroup ceiling'
                    if time.monotonic()-start>90:reason='90s processgroup deadline'
                    if reason:os.killpg(child.pid,signal.SIGKILL);break
                    time.sleep(.2)
                code=child.wait()
                leftovers=members(child.pid)
                if leftovers:
                    reason=reason or 'leftover descendants after stage'
                    os.killpg(child.pid,signal.SIGKILL)
    except Exception as error:
        reason=reason or type(error).__name__+': '+str(error)
    finally:
        if child is not None:
            if child.poll() is None:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                code=child.wait()
            remaining=members(child.pid)
            if remaining:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                time.sleep(.1)
            remaining=members(child.pid)
        else:remaining=[]
        report=dict(status='staged' if code==0 and reason is None and not remaining else 'stopped',
                    command=command,returncode=code,stop_reason=reason,seconds=time.monotonic()-start,
                    min_free_percent=minimum,peak_group_rss_bytes=peak,
                    leftovers_before_cleanup=leftovers,leftovers_after_cleanup=remaining,
                    source_sha256=file_sha256(source),probe_source_sha256=file_sha256(ROOT/'examples/skill_retirement_probe.tern'))
        if (out/'staging.json').exists():report['staging_sha256']=file_sha256(out/'staging.json')
        receipt.write_text(json.dumps(report,indent=2)+'\n')
    assert report['status']=='staged',report
    return report


if __name__=='__main__':
    print(json.dumps(run(sys.argv[1] if len(sys.argv)>1 else BUILD/'stage1/common_retirement_v1'),indent=2))
